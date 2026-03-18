"""Quick smoke test for QwenImageEdit pipeline loading and inference."""
import os
import sys
import torch
from PIL import Image

os.environ["HF_HOME"] = "/project/6105736/reacher/work/.hf_cache"


def main():
    from diffusers import QwenImageEditPipeline

    print("Loading QwenImageEditPipeline...")
    pipeline = QwenImageEditPipeline.from_pretrained(
        "Qwen/Qwen-Image-Edit",
        torch_dtype=torch.bfloat16,
    )
    # Don't load everything to one GPU - text encoder is too large
    # Use enable_model_cpu_offload for memory efficiency
    pipeline.enable_model_cpu_offload()
    pipeline.set_progress_bar_config(disable=None)

    # Check model sizes
    transformer_params = sum(p.numel() for p in pipeline.transformer.parameters())
    text_encoder_params = sum(p.numel() for p in pipeline.text_encoder.parameters())
    vae_params = sum(p.numel() for p in pipeline.vae.parameters())
    print(f"Transformer params: {transformer_params / 1e9:.2f}B")
    print(f"Text encoder params: {text_encoder_params / 1e9:.2f}B")
    print(f"VAE params: {vae_params / 1e6:.0f}M")

    # Check GPU memory
    for i in range(torch.cuda.device_count()):
        mem = torch.cuda.memory_allocated(i) / 1e9
        print(f"GPU {i}: {mem:.2f} GB allocated")

    # Test inference with a simple image
    image = Image.new("RGB", (512, 512), color=(100, 150, 200))
    prompt = "Change the color to green"

    print(f"\nRunning inference with prompt: '{prompt}'")
    with torch.inference_mode():
        output = pipeline(
            image=image,
            prompt=prompt,
            negative_prompt=" ",
            true_cfg_scale=4.0,
            num_inference_steps=10,  # fast test
            generator=torch.manual_seed(42),
        )
        output_image = output.images[0]
        output_image.save("test_output.png")
        print(f"Output saved to test_output.png")

    # Check GPU memory after inference
    for i in range(torch.cuda.device_count()):
        mem = torch.cuda.memory_allocated(i) / 1e9
        peak = torch.cuda.max_memory_allocated(i) / 1e9
        print(f"GPU {i}: {mem:.2f} GB allocated, {peak:.2f} GB peak")

    # Test LoRA setup
    print("\nTesting LoRA setup...")
    from peft import LoraConfig, get_peft_model
    target_modules = [
        "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
        "attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj", "attn.to_add_out",
    ]
    lora_config = LoraConfig(r=16, lora_alpha=32, init_lora_weights="gaussian", target_modules=target_modules)
    transformer = get_peft_model(pipeline.transformer, lora_config)
    trainable = sum(p.numel() for p in transformer.parameters() if p.requires_grad)
    total = sum(p.numel() for p in transformer.parameters())
    print(f"LoRA trainable: {trainable / 1e6:.1f}M / {total / 1e9:.2f}B ({100 * trainable / total:.2f}%)")

    print("\nAll tests passed!")


if __name__ == "__main__":
    main()
