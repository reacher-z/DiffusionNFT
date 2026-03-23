# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from train_nft_sd3.py for QwenImageEdit model.

from collections import defaultdict
import os
import datetime
from concurrent import futures
import time
import json
from absl import app, flags
import logging
from diffusers import QwenImageEditPipeline
import numpy as np
import flow_grpo.rewards
from flow_grpo.stat_tracking import PerPromptStatTracker
from flow_grpo.diffusers_patch.pipeline_qwenimage_edit_with_logprob import qwenimage_edit_pipeline_with_logprob
from flow_grpo.diffusers_patch.solver import run_sampling
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import wandb
from functools import partial
import tqdm
import tempfile
from PIL import Image
from peft import LoraConfig, get_peft_model, PeftModel
import random
from torch.utils.data import Dataset, DataLoader, Sampler
from flow_grpo.ema import EMAModuleWrapper
from ml_collections import config_flags
from torch.cuda.amp import GradScaler, autocast as torch_autocast

tqdm = partial(tqdm.tqdm, dynamic_ncols=True)


FLAGS = flags.FLAGS
config_flags.DEFINE_config_file("config", "config/base.py", "Training configuration.")

logger = logging.getLogger(__name__)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")


def setup_distributed(rank, lock_rank, world_size):
    os.environ["MASTER_ADDR"] = os.getenv("MASTER_ADDR", "localhost")
    os.environ["MASTER_PORT"] = os.getenv("MASTER_PORT", "12355")
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(lock_rank)


def cleanup_distributed():
    dist.destroy_process_group()


def is_main_process(rank):
    return rank == 0


def set_seed(seed: int, rank: int = 0):
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    torch.cuda.manual_seed_all(seed + rank)


class ImageEditDataset(Dataset):
    """Dataset for image editing: (source_image, edit_instruction) pairs."""

    def __init__(self, dataset_dir, split="train"):
        self.dataset_dir = dataset_dir
        self.file_path = os.path.join(dataset_dir, f"{split}.jsonl")
        self.data = []
        with open(self.file_path, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line.strip())
                self.data.append(item)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        image_path = item["image_path"]
        if not os.path.isabs(image_path):
            image_path = os.path.join(self.dataset_dir, image_path)
        image = Image.open(image_path).convert("RGB")
        return {
            "prompt": item["prompt"],
            "image": image,
            "metadata": item.get("metadata", {}),
            "image_path_raw": image_path,
        }

    @staticmethod
    def collate_fn(examples):
        prompts = [ex["prompt"] for ex in examples]
        images = [ex["image"] for ex in examples]
        metadatas = [ex["metadata"] for ex in examples]
        image_paths_raw = [ex["image_path_raw"] for ex in examples]
        return prompts, images, metadatas, image_paths_raw


class DistributedKRepeatSampler(Sampler):
    def __init__(self, dataset, batch_size, k, num_replicas, rank, seed=0):
        self.dataset = dataset
        self.batch_size = batch_size
        self.k = k
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed

        self.total_samples = self.num_replicas * self.batch_size
        assert (
            self.total_samples % self.k == 0
        ), f"k can not div n*b, k{k}-num_replicas{num_replicas}-batch_size{batch_size}"
        self.m = self.total_samples // self.k
        self.epoch = 0

    def __iter__(self):
        while True:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(self.dataset), generator=g)[: self.m].tolist()
            repeated_indices = [idx for idx in indices for _ in range(self.k)]

            shuffled_indices = torch.randperm(len(repeated_indices), generator=g).tolist()
            shuffled_samples = [repeated_indices[i] for i in shuffled_indices]

            per_card_samples = []
            for i in range(self.num_replicas):
                start = i * self.batch_size
                end = start + self.batch_size
                per_card_samples.append(shuffled_samples[start:end])
            yield per_card_samples[self.rank]

    def set_epoch(self, epoch):
        self.epoch = epoch


def gather_tensor_to_all(tensor, world_size):
    gathered_tensors = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered_tensors, tensor)
    return torch.cat(gathered_tensors, dim=0).cpu()


def calculate_zero_std_ratio(prompts, gathered_rewards):
    prompt_array = np.array(prompts)
    unique_prompts, inverse_indices, counts = np.unique(prompt_array, return_inverse=True, return_counts=True)
    grouped_rewards = gathered_rewards["avg"][np.argsort(inverse_indices), 0]
    split_indices = np.cumsum(counts)[:-1]
    reward_groups = np.split(grouped_rewards, split_indices)
    prompt_std_devs = np.array([np.std(group) for group in reward_groups])
    zero_std_count = np.count_nonzero(prompt_std_devs == 0)
    zero_std_ratio = zero_std_count / len(prompt_std_devs)
    return zero_std_ratio, prompt_std_devs.mean()


def return_decay(step, decay_type):
    if decay_type == 0:
        flat = 0
        uprate = 0.0
        uphold = 0.0
    elif decay_type == 1:
        flat = 0
        uprate = 0.001
        uphold = 0.5
    elif decay_type == 2:
        flat = 75
        uprate = 0.0075
        uphold = 0.999
    else:
        assert False

    if step < flat:
        return 0.0
    else:
        decay = (step - flat) * uprate
        return min(decay, uphold)


def encode_prompts_for_qwenimage(pipeline, prompts, source_images, device, max_sequence_length=512):
    """Encode prompts + source images using QwenImageEdit's text encoder on CPU.

    Text encoder stays on CPU (too large for GPU alongside transformer).
    Results are moved to the target GPU device after encoding.
    """
    all_prompt_embeds = []
    all_prompt_masks = []
    has_mask = False

    for prompt, image in zip(prompts, source_images):
        # Encode on CPU where the text encoder lives
        prompt_embeds, prompt_embeds_mask = pipeline.encode_prompt(
            image=image,
            prompt=prompt,
            device="cpu",  # encode on CPU
            num_images_per_prompt=1,
            max_sequence_length=max_sequence_length,
        )
        all_prompt_embeds.append(prompt_embeds)
        if prompt_embeds_mask is not None:
            has_mask = True
            all_prompt_masks.append(prompt_embeds_mask)
        else:
            # None mask means all tokens are valid — create an all-True mask
            all_prompt_masks.append(torch.ones(prompt_embeds.shape[:2], dtype=torch.bool))

    prompt_embeds = torch.cat(all_prompt_embeds, dim=0).to(device)
    if has_mask:
        prompt_embeds_mask = torch.cat(all_prompt_masks, dim=0).to(device)
    else:
        # All prompts had all-valid tokens, pass None (transformer handles this)
        prompt_embeds_mask = None
    return prompt_embeds, prompt_embeds_mask


def encode_source_images(pipeline, images, height, width, device, dtype, generator=None):
    """Encode source images with VAE and pack into latents.

    Images are resized to (height, width) to match the noise latent resolution.
    """
    all_image_latents = []
    num_channels_latents = pipeline.transformer.config.in_channels // 4

    for img in images:
        img_resized = pipeline.image_processor.resize(img, height, width)
        img_tensor = pipeline.image_processor.preprocess(img_resized, height, width)
        img_tensor = img_tensor.unsqueeze(2).to(device=device, dtype=torch.float32)  # VAE runs in float32

        # Encode with VAE (includes normalization)
        image_latents = pipeline._encode_vae_image(image=img_tensor, generator=generator)

        # Pack into patch format
        latent_h, latent_w = image_latents.shape[3:]
        image_latents = pipeline._pack_latents(
            image_latents, 1, num_channels_latents, latent_h, latent_w
        )
        all_image_latents.append(image_latents)

    return torch.cat(all_image_latents, dim=0)


def precompute_all_embeddings(pipeline, train_dataset, test_dataset, device, config, mixed_precision_dtype):
    """Pre-compute all text encoder + VAE embeddings on GPU before loading transformer.

    With only ~10 dataset items, we compute all embeddings once and cache them,
    eliminating the CPU text encoding bottleneck during training.
    """
    logger.info("Pre-computing text encoder embeddings on GPU...")
    start_time = time.time()

    # Move text encoder to GPU temporarily (16.6 GB fits alone on 46 GB GPU)
    pipeline.text_encoder.to(device)

    prompt_cache = {}  # (prompt, image_path) -> (prompt_embeds, prompt_embeds_mask)
    image_latent_cache = {}  # image_path -> image_latents

    # Collect all unique items from both datasets
    all_items = []
    for dataset in [train_dataset, test_dataset]:
        for idx in range(len(dataset)):
            all_items.append(dataset[idx])

    # Pre-compute prompt embeddings on GPU
    for item in all_items:
        key = (item["prompt"], item["image_path_raw"])
        if key not in prompt_cache:
            with torch.no_grad():
                prompt_embeds, prompt_embeds_mask = pipeline.encode_prompt(
                    image=item["image"],
                    prompt=item["prompt"],
                    device=device,
                    num_images_per_prompt=1,
                    max_sequence_length=512,
                )
                # Store on CPU to save GPU memory for transformer later
                prompt_cache[key] = (
                    prompt_embeds.cpu(),
                    prompt_embeds_mask.cpu() if prompt_embeds_mask is not None else None,
                )

    # Pre-compute VAE image latents (VAE is already on device)
    num_channels_latents = pipeline.transformer.config.in_channels // 4
    for item in all_items:
        img_path = item["image_path_raw"]
        if img_path not in image_latent_cache:
            with torch.no_grad():
                img = item["image"]
                img_resized = pipeline.image_processor.resize(img, config.resolution, config.resolution)
                img_tensor = pipeline.image_processor.preprocess(img_resized, config.resolution, config.resolution)
                img_tensor = img_tensor.unsqueeze(2).to(device=device, dtype=torch.float32)
                image_latents = pipeline._encode_vae_image(image=img_tensor, generator=None)
                latent_h, latent_w = image_latents.shape[3:]
                image_latents = pipeline._pack_latents(
                    image_latents, 1, num_channels_latents, latent_h, latent_w
                )
                image_latent_cache[img_path] = image_latents.cpu()

    # Move text encoder back to CPU, aggressively free GPU for transformer
    pipeline.text_encoder.to("cpu")
    import gc
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()

    elapsed = time.time() - start_time
    logger.info(
        f"Pre-computed {len(prompt_cache)} prompt embeddings and "
        f"{len(image_latent_cache)} image latents in {elapsed:.1f}s"
    )
    return prompt_cache, image_latent_cache


def lookup_cached_embeddings(prompt_cache, prompts, image_paths_raw, device):
    """Look up pre-computed prompt embeddings from cache."""
    all_prompt_embeds = []
    all_prompt_masks = []
    has_mask = False

    for prompt, img_path in zip(prompts, image_paths_raw):
        embeds, mask = prompt_cache[(prompt, img_path)]
        all_prompt_embeds.append(embeds)
        if mask is not None:
            has_mask = True
            all_prompt_masks.append(mask)
        else:
            all_prompt_masks.append(torch.ones(embeds.shape[:2], dtype=torch.bool))

    # Pad to max sequence length in batch if needed
    max_seq = max(e.shape[1] for e in all_prompt_embeds)
    padded_embeds = []
    padded_masks = []
    for embeds, mask in zip(all_prompt_embeds, all_prompt_masks):
        seq_len = embeds.shape[1]
        if seq_len < max_seq:
            pad = torch.zeros(embeds.shape[0], max_seq - seq_len, embeds.shape[2], dtype=embeds.dtype)
            embeds = torch.cat([embeds, pad], dim=1)
            mask_pad = torch.zeros(mask.shape[0], max_seq - seq_len, dtype=torch.bool)
            mask = torch.cat([mask, mask_pad], dim=1)
        padded_embeds.append(embeds)
        padded_masks.append(mask)

    prompt_embeds = torch.cat(padded_embeds, dim=0).to(device)
    if has_mask:
        prompt_embeds_mask = torch.cat(padded_masks, dim=0).to(device)
    else:
        prompt_embeds_mask = None
    return prompt_embeds, prompt_embeds_mask


def lookup_cached_image_latents(image_latent_cache, image_paths_raw, device, dtype):
    """Look up pre-computed VAE image latents from cache."""
    all_latents = []
    for img_path in image_paths_raw:
        all_latents.append(image_latent_cache[img_path])
    return torch.cat(all_latents, dim=0).to(device=device, dtype=dtype)


def eval_fn(
    pipeline,
    test_dataloader,
    config,
    device,
    rank,
    world_size,
    global_step,
    reward_fn,
    executor,
    mixed_precision_dtype,
    ema,
    transformer_trainable_parameters,
    prompt_cache,
    image_latent_cache,
):
    if config.train.ema and ema is not None:
        ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)

    pipeline.transformer.eval()

    all_rewards = defaultdict(list)

    test_sampler = (
        DistributedSampler(test_dataloader.dataset, num_replicas=world_size, rank=rank, shuffle=False)
        if world_size > 1
        else None
    )
    eval_loader = DataLoader(
        test_dataloader.dataset,
        batch_size=config.sample.test_batch_size,
        sampler=test_sampler,
        collate_fn=test_dataloader.collate_fn,
        num_workers=0,
    )

    for test_batch in tqdm(
        eval_loader,
        desc="Eval: ",
        disable=not is_main_process(rank),
        position=0,
    ):
        prompts, source_images, prompt_metadata, image_paths_raw = test_batch

        # Look up pre-computed embeddings
        prompt_embeds, prompt_embeds_mask = lookup_cached_embeddings(
            prompt_cache, prompts, image_paths_raw, device
        )

        # Look up pre-computed image latents
        with torch.no_grad():
            image_latents = lookup_cached_image_latents(
                image_latent_cache, image_paths_raw, device, prompt_embeds.dtype
            )

        with torch_autocast(enabled=(config.mixed_precision in ["fp16", "bf16"]), dtype=mixed_precision_dtype):
            with torch.no_grad():
                images, _, _ = qwenimage_edit_pipeline_with_logprob(
                    pipeline,
                    image=source_images,
                    prompt=prompts,
                    prompt_embeds=prompt_embeds,
                    prompt_embeds_mask=prompt_embeds_mask,
                    image_latents=image_latents,
                    height=config.resolution,
                    width=config.resolution,
                    num_inference_steps=config.sample.eval_num_steps,
                    guidance_scale=config.sample.guidance_scale,
                    true_cfg_scale=1.0,  # No CFG during eval
                    output_type="pt",
                    noise_level=config.sample.noise_level,
                    deterministic=True,
                    solver="flow",
                )

        rewards_future = executor.submit(reward_fn, images, prompts, prompt_metadata, only_strict=False)
        time.sleep(0)
        rewards, reward_metadata = rewards_future.result()

        for key, value in rewards.items():
            rewards_tensor = torch.as_tensor(value, device=device).float()
            gathered_value = gather_tensor_to_all(rewards_tensor, world_size)
            all_rewards[key].append(gathered_value.numpy())

    if is_main_process(rank):
        final_rewards = {key: np.concatenate(value_list) for key, value_list in all_rewards.items()}
        wandb.log(
            {
                **{f"eval_reward_{key}": np.mean(value[value != -10]) for key, value in final_rewards.items()},
            },
            step=global_step,
        )

    if config.train.ema and ema is not None:
        ema.copy_temp_to(transformer_trainable_parameters)

    if world_size > 1:
        dist.barrier()


def save_ckpt(
    save_dir, transformer_ddp, global_step, rank, ema, transformer_trainable_parameters, config, optimizer, scaler
):
    if is_main_process(rank):
        save_root = os.path.join(save_dir, "checkpoints", f"checkpoint-{global_step}")
        save_root_lora = os.path.join(save_root, "lora")
        os.makedirs(save_root_lora, exist_ok=True)

        model_to_save = transformer_ddp.module

        if config.train.ema and ema is not None:
            ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)

        model_to_save.save_pretrained(save_root_lora)

        torch.save(optimizer.state_dict(), os.path.join(save_root, "optimizer.pt"))
        if scaler is not None:
            torch.save(scaler.state_dict(), os.path.join(save_root, "scaler.pt"))

        if config.train.ema and ema is not None:
            ema.copy_temp_to(transformer_trainable_parameters)
        logger.info(f"Saved checkpoint to {save_root}")


def main(_):
    config = FLAGS.config

    # --- Distributed Setup ---
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])

    setup_distributed(rank, local_rank, world_size)
    device = torch.device(f"cuda:{local_rank}")

    unique_id = datetime.datetime.now().strftime("%Y.%m.%d_%H.%M.%S")
    if not config.run_name:
        config.run_name = unique_id
    else:
        config.run_name += "_" + unique_id

    if is_main_process(rank):
        log_dir = os.path.join(config.logdir, config.run_name)
        os.makedirs(log_dir, exist_ok=True)
        wandb.init(project="diffusion-nft-qwenimage", name=config.run_name, config=config.to_dict(), dir=log_dir)
    logger.info(f"\n{config}")

    set_seed(config.seed, rank)

    # --- Mixed Precision Setup ---
    mixed_precision_dtype = None
    if config.mixed_precision == "fp16":
        mixed_precision_dtype = torch.float16
    elif config.mixed_precision == "bf16":
        mixed_precision_dtype = torch.bfloat16

    enable_amp = mixed_precision_dtype is not None
    scaler = GradScaler(enabled=(mixed_precision_dtype == torch.float16))

    # --- Load pipeline ---
    logger.info(f"Loading QwenImageEditPipeline from {config.pretrained.model}")
    pipeline = QwenImageEditPipeline.from_pretrained(
        config.pretrained.model,
        torch_dtype=mixed_precision_dtype or torch.float32,
    )

    # Freeze non-trainable components
    pipeline.vae.requires_grad_(False)
    pipeline.text_encoder.requires_grad_(False)
    pipeline.transformer.requires_grad_(not config.use_lora)

    pipeline.set_progress_bar_config(
        position=1,
        disable=not is_main_process(rank),
        leave=False,
        desc="Timestep",
        dynamic_ncols=True,
    )

    # --- Datasets (created early for pre-computation) ---
    train_dataset = ImageEditDataset(config.dataset, "train")
    test_dataset = ImageEditDataset(config.dataset, "test")

    # Memory strategy: pre-compute ALL text encoder + VAE embeddings on GPU at startup,
    # then move text encoder off GPU and load transformer.
    # Text encoder (8.3B bf16 = ~16.6GB) + VAE (127M) fit on GPU for pre-compute.
    # Transformer (~20.4B bf16 = ~40.8GB) + VAE (127M) fit on GPU for training.
    pipeline.vae.to(device, dtype=torch.float32)

    # Pre-compute all embeddings on GPU (text encoder moves to GPU temporarily)
    prompt_cache, image_latent_cache = precompute_all_embeddings(
        pipeline, train_dataset, test_dataset, device, config, mixed_precision_dtype,
    )
    # Text encoder is back on CPU after precompute; keep it there
    pipeline.text_encoder.to("cpu", dtype=mixed_precision_dtype or torch.float32)
    if hasattr(pipeline, 'processor'):
        pipeline.processor

    # Ensure GPU is fully freed before loading transformer
    import gc
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()

    # --- Transformer to GPU ---
    transformer = pipeline.transformer.to(device)

    # Enable gradient checkpointing for memory efficiency
    transformer.enable_gradient_checkpointing()

    # --- LoRA Setup ---
    if config.use_lora:
        target_modules = [
            "attn.to_q",
            "attn.to_k",
            "attn.to_v",
            "attn.to_out.0",
            "attn.add_q_proj",
            "attn.add_k_proj",
            "attn.add_v_proj",
            "attn.to_add_out",
        ]
        transformer_lora_config = LoraConfig(
            r=16,  # Lower rank for 20B model to save memory
            lora_alpha=32,
            init_lora_weights="gaussian",
            target_modules=target_modules,
        )
        if config.train.lora_path:
            transformer = PeftModel.from_pretrained(transformer, config.train.lora_path)
            transformer.set_adapter("default")
        else:
            transformer = get_peft_model(transformer, transformer_lora_config)
        transformer.add_adapter("old", transformer_lora_config)
        transformer.set_adapter("default")

    transformer_ddp = DDP(transformer, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
    transformer_ddp.module.set_adapter("default")
    transformer_trainable_parameters = list(filter(lambda p: p.requires_grad, transformer_ddp.module.parameters()))
    transformer_ddp.module.set_adapter("old")
    old_transformer_trainable_parameters = list(filter(lambda p: p.requires_grad, transformer_ddp.module.parameters()))
    transformer_ddp.module.set_adapter("default")

    if config.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # --- Optimizer ---
    optimizer = torch.optim.AdamW(
        transformer_trainable_parameters,
        lr=config.train.learning_rate,
        betas=(config.train.adam_beta1, config.train.adam_beta2),
        weight_decay=config.train.adam_weight_decay,
        eps=config.train.adam_epsilon,
    )

    train_sampler = DistributedKRepeatSampler(
        dataset=train_dataset,
        batch_size=config.sample.train_batch_size,
        k=config.sample.num_image_per_prompt,
        num_replicas=world_size,
        rank=rank,
        seed=config.seed,
    )
    train_dataloader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        num_workers=0,
        collate_fn=train_dataset.collate_fn,
        pin_memory=True,
    )

    test_sampler = (
        DistributedSampler(test_dataset, num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=config.sample.test_batch_size,
        sampler=test_sampler,
        collate_fn=test_dataset.collate_fn,
        num_workers=0,
        pin_memory=True,
    )

    if config.sample.num_image_per_prompt == 1:
        config.per_prompt_stat_tracking = False
    if config.per_prompt_stat_tracking:
        stat_tracker = PerPromptStatTracker(config.sample.global_std)
    else:
        stat_tracker = None

    executor = futures.ThreadPoolExecutor(max_workers=4)

    # Load reward models on CPU — GPU is fully occupied by 20B transformer
    reward_fn = getattr(flow_grpo.rewards, "multi_score")("cpu", config.reward_fn)
    eval_reward_fn = getattr(flow_grpo.rewards, "multi_score")("cpu", config.reward_fn)

    # --- Resume ---
    first_epoch = 0
    global_step = 0
    if config.resume_from:
        logger.info(f"Resuming from {config.resume_from}")
        lora_path = os.path.join(config.resume_from, "lora")
        if os.path.exists(lora_path):
            transformer_ddp.module.load_adapter(lora_path, adapter_name="default", is_trainable=True)
            transformer_ddp.module.load_adapter(lora_path, adapter_name="old", is_trainable=False)

        opt_path = os.path.join(config.resume_from, "optimizer.pt")
        if os.path.exists(opt_path):
            optimizer.load_state_dict(torch.load(opt_path, map_location=device))

        scaler_path = os.path.join(config.resume_from, "scaler.pt")
        if os.path.exists(scaler_path) and enable_amp:
            scaler.load_state_dict(torch.load(scaler_path, map_location=device))

        try:
            global_step = int(os.path.basename(config.resume_from).split("-")[-1])
        except ValueError:
            global_step = 0

    ema = None
    if config.train.ema:
        ema = EMAModuleWrapper(transformer_trainable_parameters, decay=0.9, update_step_interval=1, device=device)

    num_train_timesteps = int(config.sample.num_steps * config.train.timestep_fraction)

    samples_per_epoch = config.sample.train_batch_size * world_size * config.sample.num_batches_per_epoch
    total_train_batch_size = config.train.batch_size * world_size * config.train.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num Epochs = {config.num_epochs}")
    logger.info(f"  Sample batch size per device = {config.sample.train_batch_size}")
    logger.info(f"  Train batch size per device = {config.train.batch_size}")
    logger.info(f"  Gradient Accumulation steps = {config.train.gradient_accumulation_steps}")
    logger.info(f"  Total number of samples per epoch = {samples_per_epoch}")
    logger.info(f"  Total train batch size = {total_train_batch_size}")

    train_iter = iter(train_dataloader)
    optimizer.zero_grad()

    # Copy default adapter weights to old adapter
    for src_param, tgt_param in zip(
        transformer_trainable_parameters, old_transformer_trainable_parameters, strict=True
    ):
        tgt_param.data.copy_(src_param.detach().data)
        assert src_param is not tgt_param

    for epoch in range(first_epoch, config.num_epochs):
        if hasattr(train_sampler, "set_epoch"):
            train_sampler.set_epoch(epoch)

        # ==================== SAMPLING ====================
        pipeline.transformer.eval()
        samples_data_list = []

        for i in tqdm(
            range(config.sample.num_batches_per_epoch),
            desc=f"Epoch {epoch}: sampling",
            disable=not is_main_process(rank),
            position=0,
        ):
            transformer_ddp.module.set_adapter("default")
            if hasattr(train_sampler, "set_epoch") and isinstance(train_sampler, DistributedKRepeatSampler):
                train_sampler.set_epoch(epoch * config.sample.num_batches_per_epoch + i)

            prompts, source_images, prompt_metadata, image_paths_raw = next(train_iter)

            if i == 0 and epoch % config.eval_freq == 0 and not config.debug:
                eval_fn(
                    pipeline,
                    test_dataloader,
                    config,
                    device,
                    rank,
                    world_size,
                    global_step,
                    eval_reward_fn,
                    executor,
                    mixed_precision_dtype,
                    ema,
                    transformer_trainable_parameters,
                    prompt_cache,
                    image_latent_cache,
                )

            if i == 0 and epoch % config.save_freq == 0 and is_main_process(rank) and not config.debug:
                save_ckpt(
                    config.save_dir,
                    transformer_ddp,
                    global_step,
                    rank,
                    ema,
                    transformer_trainable_parameters,
                    config,
                    optimizer,
                    scaler,
                )

            # --- Look up pre-computed embeddings ---
            with torch.no_grad():
                prompt_embeds, prompt_embeds_mask = lookup_cached_embeddings(
                    prompt_cache, prompts, image_paths_raw, device
                )

                image_latents = lookup_cached_image_latents(
                    image_latent_cache, image_paths_raw, device, prompt_embeds.dtype
                )

                # Compute img_shapes for transformer
                h_latent = config.resolution // pipeline.vae_scale_factor // 2
                w_latent = config.resolution // pipeline.vae_scale_factor // 2
                img_shapes = [
                    [(1, h_latent, w_latent), (1, h_latent, w_latent)]
                ] * len(prompts)

            # --- Sample with old policy ---
            # No true CFG during training sampling (like SD3 uses guidance_scale=1.0)
            # This avoids needing text encoder on GPU for negative prompt encoding
            transformer_ddp.module.set_adapter("old")
            with torch_autocast(enabled=enable_amp, dtype=mixed_precision_dtype):
                with torch.no_grad():
                    images, latents, _ = qwenimage_edit_pipeline_with_logprob(
                        pipeline,
                        image=source_images,
                        prompt=prompts,
                        prompt_embeds=prompt_embeds,
                        prompt_embeds_mask=prompt_embeds_mask,
                        image_latents=image_latents,
                        num_inference_steps=config.sample.num_steps,
                        guidance_scale=config.sample.guidance_scale,
                        true_cfg_scale=1.0,  # No CFG during training sampling
                        output_type="pt",
                        height=config.resolution,
                        width=config.resolution,
                        noise_level=config.sample.noise_level,
                        deterministic=config.sample.deterministic,
                        solver=config.sample.solver,
                    )
            transformer_ddp.module.set_adapter("default")

            latents = torch.stack(latents, dim=1)
            timesteps = pipeline.scheduler.timesteps.repeat(len(prompts), 1).to(device)

            rewards_future = executor.submit(reward_fn, images, prompts, prompt_metadata, only_strict=True)
            time.sleep(0)

            # Tokenize prompts for stat tracking
            prompt_tokens = pipeline.tokenizer(
                prompts, padding="max_length", max_length=256, truncation=True, return_tensors="pt"
            ).input_ids.to(device)

            samples_data_list.append(
                {
                    "prompt_ids": prompt_tokens,
                    "prompt_embeds": prompt_embeds,
                    "prompt_embeds_mask": prompt_embeds_mask,
                    "image_latents": image_latents,
                    "img_shapes": img_shapes,
                    "timesteps": timesteps,
                    "next_timesteps": torch.concatenate(
                        [timesteps[:, 1:], torch.zeros_like(timesteps[:, :1])], dim=1
                    ),
                    "latents_clean": latents[:, -1],  # Clean edited latent (packed)
                    "rewards_future": rewards_future,
                }
            )

        # --- Collect rewards ---
        for sample_item in tqdm(
            samples_data_list, desc="Waiting for rewards", disable=not is_main_process(rank), position=0
        ):
            rewards, reward_metadata = sample_item["rewards_future"].result()
            sample_item["rewards"] = {k: torch.as_tensor(v, device=device).float() for k, v in rewards.items()}
            del sample_item["rewards_future"]

        # Collate samples (skip non-tensor fields like img_shapes, and handle None values)
        tensor_keys = [k for k in samples_data_list[0].keys() if isinstance(samples_data_list[0][k], (torch.Tensor, dict))]
        collated_samples = {}
        for k in tensor_keys:
            if isinstance(samples_data_list[0][k], dict):
                collated_samples[k] = {
                    sk: torch.cat([s[k][sk] for s in samples_data_list], dim=0)
                    for sk in samples_data_list[0][k]
                }
            else:
                tensors = [s[k] for s in samples_data_list]
                # Pad prompt_embeds to max seq_len if they differ (different prompts → different lengths)
                if k == "prompt_embeds" and len(set(t.shape[1] for t in tensors)) > 1:
                    max_seq = max(t.shape[1] for t in tensors)
                    padded = []
                    masks = []
                    for t in tensors:
                        orig_len = t.shape[1]
                        if orig_len < max_seq:
                            pad = torch.zeros(t.shape[0], max_seq - orig_len, t.shape[2],
                                              device=t.device, dtype=t.dtype)
                            t = torch.cat([t, pad], dim=1)
                        padded.append(t)
                        # Create attention mask: True for valid tokens, False for padding
                        mask = torch.ones(t.shape[0], max_seq, device=t.device, dtype=torch.bool)
                        mask[:, orig_len:] = False
                        masks.append(mask)
                    tensors = padded
                    # Override prompt_embeds_mask with proper padding mask
                    collated_samples["prompt_embeds_mask"] = torch.cat(masks, dim=0)
                collated_samples[k] = torch.cat(tensors, dim=0)
        # Preserve None-valued keys (e.g. prompt_embeds_mask when all tokens are valid)
        none_keys = [k for k in samples_data_list[0].keys() if samples_data_list[0][k] is None]
        for k in none_keys:
            collated_samples[k] = None

        # Collect img_shapes (list of lists)
        all_img_shapes = []
        for s in samples_data_list:
            all_img_shapes.extend(s["img_shapes"])
        collated_img_shapes = all_img_shapes

        # Logging
        if epoch % 10 == 0 and is_main_process(rank):
            images_to_log = images.cpu()
            prompts_to_log = prompts
            rewards_to_log = collated_samples["rewards"]["avg"][-len(images_to_log):].cpu()

            with tempfile.TemporaryDirectory() as tmpdir:
                num_to_log = min(15, len(images_to_log))
                for idx in range(num_to_log):
                    img_data = images_to_log[idx]
                    pil = Image.fromarray((img_data.float().numpy().transpose(1, 2, 0) * 255).astype(np.uint8))
                    pil = pil.resize((config.resolution, config.resolution))
                    pil.save(os.path.join(tmpdir, f"{idx}.jpg"))

                wandb.log(
                    {
                        "images": [
                            wandb.Image(
                                os.path.join(tmpdir, f"{idx}.jpg"),
                                caption=f"{prompts_to_log[idx]:.100} | avg: {rewards_to_log[idx]:.2f}",
                            )
                            for idx in range(num_to_log)
                        ],
                    },
                    step=global_step,
                )

        collated_samples["rewards"]["avg"] = (
            collated_samples["rewards"]["avg"].unsqueeze(1).repeat(1, num_train_timesteps)
        )

        # Gather rewards
        gathered_rewards_dict = {}
        for key, value_tensor in collated_samples["rewards"].items():
            gathered_rewards_dict[key] = gather_tensor_to_all(value_tensor, world_size).float().numpy()

        if is_main_process(rank):
            wandb.log(
                {
                    "epoch": epoch,
                    **{
                        f"reward_{k}": v.mean()
                        for k, v in gathered_rewards_dict.items()
                        if "_strict_accuracy" not in k and "_accuracy" not in k
                    },
                },
                step=global_step,
            )

        # Compute advantages
        if stat_tracker is not None:
            prompt_ids_all = gather_tensor_to_all(collated_samples["prompt_ids"], world_size)
            prompts_all_decoded = pipeline.tokenizer.batch_decode(
                prompt_ids_all.cpu().numpy(), skip_special_tokens=True
            )
            advantages = stat_tracker.update(prompts_all_decoded, gathered_rewards_dict["avg"])

            if is_main_process(rank):
                group_size, trained_prompt_num = stat_tracker.get_stats()
                zero_std_ratio, reward_std_mean = calculate_zero_std_ratio(prompts_all_decoded, gathered_rewards_dict)
                wandb.log(
                    {
                        "group_size": group_size,
                        "trained_prompt_num": trained_prompt_num,
                        "zero_std_ratio": zero_std_ratio,
                        "reward_std_mean": reward_std_mean,
                    },
                    step=global_step,
                )
            stat_tracker.clear()
        else:
            avg_rewards_all = gathered_rewards_dict["avg"]
            advantages = (avg_rewards_all - avg_rewards_all.mean()) / (avg_rewards_all.std() + 1e-4)

        samples_per_gpu = collated_samples["timesteps"].shape[0]
        if advantages.ndim == 1:
            advantages = advantages[:, None]

        if advantages.shape[0] == world_size * samples_per_gpu:
            collated_samples["advantages"] = torch.from_numpy(
                advantages.reshape(world_size, samples_per_gpu, -1)[rank]
            ).to(device)

        if is_main_process(rank):
            logger.info(f"Advantages mean: {collated_samples['advantages'].abs().mean().item()}")

        del collated_samples["rewards"]
        del collated_samples["prompt_ids"]

        num_batches = config.sample.num_batches_per_epoch * config.sample.train_batch_size // config.train.batch_size

        total_batch_size_filtered, num_timesteps_filtered = collated_samples["timesteps"].shape

        # ==================== TRAINING ====================
        transformer_ddp.train()

        effective_grad_accum_steps = config.train.gradient_accumulation_steps * num_train_timesteps

        current_accumulated_steps = 0
        gradient_update_times = 0

        for inner_epoch in range(config.train.num_inner_epochs):
            perm = torch.randperm(total_batch_size_filtered, device=device)
            # Shuffle tensor samples (preserve None values)
            shuffled_samples = {
                k: (v[perm] if isinstance(v, torch.Tensor) else v)
                for k, v in collated_samples.items()
                if isinstance(v, (torch.Tensor, type(None)))
            }
            # Shuffle img_shapes by perm
            shuffled_img_shapes = [collated_img_shapes[p] for p in perm.cpu().tolist()]

            perms_time = torch.stack(
                [torch.randperm(num_timesteps_filtered, device=device) for _ in range(total_batch_size_filtered)]
            )
            for key in ["timesteps", "next_timesteps"]:
                shuffled_samples[key] = shuffled_samples[key][
                    torch.arange(total_batch_size_filtered, device=device)[:, None], perms_time
                ]

            training_batch_size = total_batch_size_filtered // num_batches

            samples_batched_list = []
            img_shapes_batched_list = []
            for k_batch in range(num_batches):
                batch_dict = {}
                start = k_batch * training_batch_size
                end = (k_batch + 1) * training_batch_size
                for key, val_tensor in shuffled_samples.items():
                    batch_dict[key] = val_tensor[start:end] if val_tensor is not None else None
                samples_batched_list.append(batch_dict)
                img_shapes_batched_list.append(shuffled_img_shapes[start:end])

            info_accumulated = defaultdict(list)

            for i, (train_sample_batch, batch_img_shapes) in tqdm(
                list(enumerate(zip(samples_batched_list, img_shapes_batched_list))),
                desc=f"Epoch {epoch}.{inner_epoch}: training",
                position=0,
                disable=not is_main_process(rank),
            ):
                current_micro_batch_size = len(train_sample_batch["prompt_embeds"])

                embeds = train_sample_batch["prompt_embeds"]
                embeds_mask = train_sample_batch["prompt_embeds_mask"]
                batch_image_latents = train_sample_batch["image_latents"]

                # Handle guidance embedding (only if model supports it)
                if pipeline.transformer.config.guidance_embeds and (config.sample.guidance_scale is not None):
                    guidance = torch.full(
                        [current_micro_batch_size], config.sample.guidance_scale or 1.0,
                        device=device, dtype=torch.float32
                    )
                else:
                    guidance = None

                # Loop over timesteps
                for j_idx in tqdm(
                    range(num_train_timesteps),
                    desc="Timestep",
                    position=1,
                    leave=False,
                    disable=not is_main_process(rank),
                ):
                    x0 = train_sample_batch["latents_clean"]  # packed: [B, num_patches, dim]

                    t = train_sample_batch["timesteps"][:, j_idx] / 1000.0

                    t_expanded = t.view(-1, *([1] * (len(x0.shape) - 1)))

                    noise = torch.randn_like(x0.float())

                    xt = (1 - t_expanded) * x0 + t_expanded * noise

                    # Concatenate with source image latents for transformer input
                    xt_with_image = torch.cat([xt, batch_image_latents], dim=1)

                    with torch_autocast(enabled=enable_amp, dtype=mixed_precision_dtype):
                        # --- Old policy prediction (bypass DDP since no_grad) ---
                        transformer_ddp.module.set_adapter("old")
                        with torch.no_grad():
                            old_prediction = transformer_ddp.module(
                                hidden_states=xt_with_image,
                                timestep=train_sample_batch["timesteps"][:, j_idx] / 1000.0,
                                guidance=guidance,
                                encoder_hidden_states_mask=embeds_mask,
                                encoder_hidden_states=embeds,
                                img_shapes=batch_img_shapes,
                                return_dict=False,
                            )[0]
                            old_prediction = old_prediction[:, :x0.size(1)].detach()

                        # --- Current policy prediction ---
                        transformer_ddp.module.set_adapter("default")
                        forward_prediction = transformer_ddp(
                            hidden_states=xt_with_image,
                            timestep=train_sample_batch["timesteps"][:, j_idx] / 1000.0,
                            guidance=guidance,
                            encoder_hidden_states_mask=embeds_mask,
                            encoder_hidden_states=embeds,
                            img_shapes=batch_img_shapes,
                            return_dict=False,
                        )[0]
                        forward_prediction = forward_prediction[:, :x0.size(1)]

                        # --- Reference model prediction (bypass DDP since no_grad) ---
                        with torch.no_grad():
                            if config.use_lora:
                                with transformer_ddp.module.disable_adapter():
                                    ref_forward_prediction = transformer_ddp.module(
                                        hidden_states=xt_with_image,
                                        timestep=train_sample_batch["timesteps"][:, j_idx] / 1000.0,
                                        guidance=guidance,
                                        encoder_hidden_states_mask=embeds_mask,
                                        encoder_hidden_states=embeds,
                                        img_shapes=batch_img_shapes,
                                        return_dict=False,
                                    )[0]
                                transformer_ddp.module.set_adapter("default")
                                ref_forward_prediction = ref_forward_prediction[:, :x0.size(1)]
                            else:
                                assert False, "Full model training not supported, use LoRA"

                    # ==================== NFT Loss ====================
                    loss_terms = {}

                    advantages_clip = torch.clamp(
                        train_sample_batch["advantages"][:, j_idx],
                        -config.train.adv_clip_max,
                        config.train.adv_clip_max,
                    )
                    if hasattr(config.train, "adv_mode"):
                        if config.train.adv_mode == "positive_only":
                            advantages_clip = torch.clamp(advantages_clip, 0, config.train.adv_clip_max)
                        elif config.train.adv_mode == "negative_only":
                            advantages_clip = torch.clamp(advantages_clip, -config.train.adv_clip_max, 0)
                        elif config.train.adv_mode == "one_only":
                            advantages_clip = torch.where(
                                advantages_clip > 0, torch.ones_like(advantages_clip), torch.zeros_like(advantages_clip)
                            )
                        elif config.train.adv_mode == "binary":
                            advantages_clip = torch.sign(advantages_clip)

                    normalized_advantages_clip = (advantages_clip / config.train.adv_clip_max) / 2.0 + 0.5
                    r = torch.clamp(normalized_advantages_clip, 0, 1)

                    loss_terms["x0_norm"] = torch.mean(x0**2).detach()
                    loss_terms["old_deviate"] = torch.mean((forward_prediction - old_prediction) ** 2).detach()

                    positive_prediction = config.beta * forward_prediction + (1 - config.beta) * old_prediction.detach()
                    implicit_negative_prediction = (
                        1.0 + config.beta
                    ) * old_prediction.detach() - config.beta * forward_prediction

                    # Adaptive weighting
                    x0_prediction = xt[:, :x0.size(1)] - t_expanded * positive_prediction
                    with torch.no_grad():
                        weight_factor = (
                            torch.abs(x0_prediction.double() - x0.double())
                            .mean(dim=tuple(range(1, x0.ndim)), keepdim=True)
                            .clip(min=0.00001)
                        )
                    positive_loss = ((x0_prediction - x0) ** 2 / weight_factor).mean(dim=tuple(range(1, x0.ndim)))

                    negative_x0_prediction = xt[:, :x0.size(1)] - t_expanded * implicit_negative_prediction
                    with torch.no_grad():
                        negative_weight_factor = (
                            torch.abs(negative_x0_prediction.double() - x0.double())
                            .mean(dim=tuple(range(1, x0.ndim)), keepdim=True)
                            .clip(min=0.00001)
                        )
                    negative_loss = ((negative_x0_prediction - x0) ** 2 / negative_weight_factor).mean(
                        dim=tuple(range(1, x0.ndim))
                    )

                    ori_policy_loss = r * positive_loss / config.beta + (1.0 - r) * negative_loss / config.beta
                    policy_loss = (ori_policy_loss * config.train.adv_clip_max).mean()

                    loss = policy_loss
                    loss_terms["policy_loss"] = policy_loss.detach()

                    kl_div_loss = ((forward_prediction - ref_forward_prediction) ** 2).mean(
                        dim=tuple(range(1, x0.ndim))
                    )

                    loss += config.train.beta * torch.mean(kl_div_loss)
                    loss_terms["kl_div_loss"] = torch.mean(kl_div_loss).detach()
                    loss_terms["total_loss"] = loss.detach()

                    scaled_loss = loss / effective_grad_accum_steps
                    if mixed_precision_dtype == torch.float16:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                    current_accumulated_steps += 1

                    for k_info, v_info in loss_terms.items():
                        info_accumulated[k_info].append(v_info)

                    if current_accumulated_steps % effective_grad_accum_steps == 0:
                        if mixed_precision_dtype == torch.float16:
                            scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(transformer_ddp.module.parameters(), config.train.max_grad_norm)
                        if mixed_precision_dtype == torch.float16:
                            scaler.step(optimizer)
                        else:
                            optimizer.step()
                        gradient_update_times += 1
                        if mixed_precision_dtype == torch.float16:
                            scaler.update()
                        optimizer.zero_grad()

                        log_info = {k: torch.mean(torch.stack(v_list)).item() for k, v_list in info_accumulated.items()}
                        info_tensor = torch.tensor([log_info[k] for k in sorted(log_info.keys())], device=device)
                        dist.all_reduce(info_tensor, op=dist.ReduceOp.AVG)
                        reduced_log_info = {k: info_tensor[ki].item() for ki, k in enumerate(sorted(log_info.keys()))}
                        if is_main_process(rank):
                            wandb.log(
                                {
                                    "step": global_step,
                                    "gradient_update_times": gradient_update_times,
                                    "epoch": epoch,
                                    "inner_epoch": inner_epoch,
                                    **reduced_log_info,
                                }
                            )

                        global_step += 1
                        info_accumulated = defaultdict(list)

                if (
                    config.train.ema
                    and ema is not None
                    and (current_accumulated_steps % effective_grad_accum_steps == 0)
                ):
                    ema.step(transformer_trainable_parameters, global_step)

        if world_size > 1:
            dist.barrier()

        # Update old policy
        with torch.no_grad():
            decay = return_decay(global_step, config.decay_type)
            for src_param, tgt_param in zip(
                transformer_trainable_parameters, old_transformer_trainable_parameters, strict=True
            ):
                tgt_param.data.copy_(tgt_param.detach().data * decay + src_param.detach().clone().data * (1.0 - decay))

    if is_main_process(rank):
        wandb.finish()
    cleanup_distributed()


if __name__ == "__main__":
    app.run(main)
