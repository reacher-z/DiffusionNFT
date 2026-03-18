import imp
import os

base = imp.load_source("base", os.path.join(os.path.dirname(__file__), "base.py"))


def get_config(name):
    return globals()[name]()


def _get_config(n_gpus=4, gradient_step_per_epoch=1, dataset="image_edit", reward_fn={}, name=""):
    config = base.get_config()

    config.base_model = "qwenimage_edit"
    config.dataset = os.path.join(os.getcwd(), f"dataset/{dataset}")

    # QwenImageEdit model
    config.pretrained.model = "Qwen/Qwen-Image-Edit"
    config.sample.num_steps = 20  # fewer steps for efficiency (orig 50)
    config.sample.eval_num_steps = 50
    config.sample.guidance_scale = 1.0  # no guidance distillation by default
    config.true_cfg_scale = 4.0  # true CFG scale for QwenImageEdit
    config.resolution = 512  # start with 512 for memory
    config.train.beta = 0.0001  # KL regularization weight

    # NFT-specific
    config.sample.noise_level = 0.7
    config.decay_type = 1
    config.beta = 1.0  # NFT positive/negative interpolation
    config.train.adv_mode = "all"

    # Sampling
    config.sample.guidance_scale = 1.0
    config.sample.deterministic = True
    config.sample.solver = "dpm2"

    # Batch sizes - conservative for 20B model on 4xL40S
    bsz = 1  # per-GPU batch size (20B model is large)
    config.sample.num_image_per_prompt = 4  # fewer for memory
    num_groups = 8

    config.sample.train_batch_size = bsz
    config.sample.num_batches_per_epoch = num_groups * config.sample.num_image_per_prompt // (n_gpus * bsz)
    config.train.batch_size = bsz
    config.train.gradient_accumulation_steps = config.sample.num_batches_per_epoch // gradient_step_per_epoch

    config.sample.test_batch_size = 1

    config.prompt_fn = "image_edit"

    config.run_name = f"nft_qwenimage_edit_{name}"
    config.save_dir = f"logs/nft/qwenimage_edit/{name}"
    config.reward_fn = reward_fn

    # Learning rate - lower for large model
    config.train.learning_rate = 1e-4

    # Mixed precision
    config.mixed_precision = "bf16"

    return config


def qwenimage_edit_pickscore():
    reward_fn = {
        "pickscore": 1.0,
    }
    config = _get_config(
        n_gpus=4,
        gradient_step_per_epoch=1,
        dataset="image_edit",
        reward_fn=reward_fn,
        name="pickscore",
    )
    return config


def qwenimage_edit_aesthetic():
    reward_fn = {
        "aesthetic": 1.0,
    }
    config = _get_config(
        n_gpus=4,
        gradient_step_per_epoch=1,
        dataset="image_edit",
        reward_fn=reward_fn,
        name="aesthetic",
    )
    return config


def qwenimage_edit_multi_reward():
    reward_fn = {
        "pickscore": 1.0,
        "aesthetic": 1.0,
    }
    config = _get_config(
        n_gpus=4,
        gradient_step_per_epoch=1,
        dataset="image_edit",
        reward_fn=reward_fn,
        name="multi_reward",
    )
    config.beta = 0.1
    return config
