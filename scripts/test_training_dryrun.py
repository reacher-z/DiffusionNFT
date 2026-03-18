"""Dry-run test: load model, setup LoRA, do one forward + backward pass."""
import os
os.environ["HF_HOME"] = "/project/6105736/reacher/work/.hf_cache"

import torch
from diffusers import QwenImageEditPipeline
from peft import LoraConfig, get_peft_model
from PIL import Image

def main():
    device = torch.device("cuda:0")
    dtype = torch.bfloat16

    print("1. Loading pipeline...")
    pipeline = QwenImageEditPipeline.from_pretrained(
        "Qwen/Qwen-Image-Edit", torch_dtype=dtype,
    )
    pipeline.vae.to(device, dtype=torch.float32)
    pipeline.vae.requires_grad_(False)
    pipeline.text_encoder.requires_grad_(False)

    transformer = pipeline.transformer.to(device)
    transformer.requires_grad_(False)
    transformer.enable_gradient_checkpointing()

    print(f"   GPU memory after loading transformer: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")

    print("2. Setting up LoRA...")
    target_modules = [
        "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
        "attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj", "attn.to_add_out",
    ]
    lora_config = LoraConfig(r=16, lora_alpha=32, init_lora_weights="gaussian", target_modules=target_modules)
    transformer = get_peft_model(transformer, lora_config)
    trainable_params = list(filter(lambda p: p.requires_grad, transformer.parameters()))
    print(f"   Trainable params: {sum(p.numel() for p in trainable_params) / 1e6:.1f}M")
    print(f"   GPU memory after LoRA: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")

    print("3. Encoding prompt (text encoder on CPU)...")
    # Keep text encoder on CPU - too large for GPU alongside transformer
    pipeline.text_encoder.to("cpu", dtype=dtype)
    source_image = Image.new("RGB", (512, 512), color=(100, 150, 200))
    prompt = "Change the color to green"
    prompt_embeds, prompt_mask = pipeline.encode_prompt(
        image=source_image, prompt=prompt, device="cpu", num_images_per_prompt=1,
    )
    prompt_embeds = prompt_embeds.to(device)
    prompt_mask = prompt_mask.to(device) if prompt_mask is not None else None
    print(f"   prompt_embeds shape: {prompt_embeds.shape}")
    print(f"   prompt_mask: {prompt_mask.shape if prompt_mask is not None else 'None (all tokens valid)'}")
    print(f"   GPU memory (text encoder on CPU): {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")

    print("4. Encoding source image with VAE...")
    resolution = 512
    img_resized = pipeline.image_processor.resize(source_image, resolution, resolution)
    img_tensor = pipeline.image_processor.preprocess(img_resized, resolution, resolution)
    img_tensor = img_tensor.unsqueeze(2).to(device=device, dtype=torch.float32)  # VAE runs in float32

    with torch.no_grad():
        image_latents = pipeline._encode_vae_image(image=img_tensor, generator=None)
    latent_h, latent_w = image_latents.shape[3:]
    num_channels = pipeline.transformer.config.in_channels // 4
    image_latents = pipeline._pack_latents(image_latents, 1, num_channels, latent_h, latent_w)
    print(f"   image_latents shape: {image_latents.shape}")

    print("5. Creating fake noisy latent for forward pass...")
    h = resolution // pipeline.vae_scale_factor // 2
    w = resolution // pipeline.vae_scale_factor // 2
    num_patches = h * w
    latent_dim = num_channels * 4
    x0 = torch.randn(1, num_patches, latent_dim, device=device, dtype=dtype)
    t = torch.tensor([0.5], device=device, dtype=dtype)
    noise = torch.randn_like(x0)
    xt = (1 - t.view(-1, 1, 1)) * x0 + t.view(-1, 1, 1) * noise

    xt_with_image = torch.cat([xt, image_latents], dim=1)
    img_shapes = [[(1, h, w), (1, h, w)]]

    print(f"   xt_with_image shape: {xt_with_image.shape}")
    print(f"   GPU memory before forward: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")

    print("6. Forward pass...")
    from torch.cuda.amp import autocast as torch_autocast
    with torch_autocast(enabled=True, dtype=dtype):
        prediction = transformer(
            hidden_states=xt_with_image,
            timestep=t,
            encoder_hidden_states=prompt_embeds,
            encoder_hidden_states_mask=prompt_mask,
            img_shapes=img_shapes,
            return_dict=False,
        )[0]
        prediction = prediction[:, :num_patches]

    print(f"   prediction shape: {prediction.shape}")
    print(f"   GPU memory after forward: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")
    print(f"   GPU peak memory: {torch.cuda.max_memory_allocated(0) / 1e9:.2f} GB")

    print("7. Computing loss and backward...")
    loss = ((prediction - noise[:, :num_patches]) ** 2).mean()
    loss.backward()
    print(f"   loss: {loss.item():.4f}")
    print(f"   GPU memory after backward: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")
    print(f"   GPU peak memory: {torch.cuda.max_memory_allocated(0) / 1e9:.2f} GB")

    # Check gradients
    grad_norm = sum(p.grad.norm().item() ** 2 for p in trainable_params if p.grad is not None) ** 0.5
    print(f"   grad norm: {grad_norm:.4f}")

    print("\nAll dry-run tests passed!")


if __name__ == "__main__":
    main()
