"""
QwenImageEdit sampling pipeline for DiffusionNFT.

Returns clean latents (x0) and decoded images for reward computation.
Log probs from sampling are not needed for NFT (only for GRPO).
"""

import torch
import numpy as np
from diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3 import retrieve_timesteps
from .solver import run_sampling


def calculate_shift(
    image_seq_len,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
):
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    mu = image_seq_len * m + b
    return mu


@torch.no_grad()
def qwenimage_edit_pipeline_with_logprob(
    self,
    image=None,
    prompt=None,
    prompt_embeds=None,
    prompt_embeds_mask=None,
    image_latents=None,
    height=None,
    width=None,
    num_inference_steps=50,
    guidance_scale=None,
    true_cfg_scale=1.0,
    negative_prompt=None,
    negative_prompt_embeds=None,
    negative_prompt_embeds_mask=None,
    num_images_per_prompt=1,
    generator=None,
    latents=None,
    output_type="pil",
    max_sequence_length=512,
    noise_level=0.7,
    deterministic=False,
    solver="flow",
):
    """
    Sample from QwenImageEditPipeline and return images + clean latents.

    Returns:
        images: decoded PIL/tensor images
        all_latents: list of latents at each denoising step (last is x0)
        all_log_probs: list of log probs (empty for deterministic solvers)
    """
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit import calculate_dimensions

    # Determine dimensions from source image
    if image is not None:
        if hasattr(image, 'size'):
            image_size = image.size
        elif isinstance(image, list):
            image_size = image[0].size
        elif isinstance(image, torch.Tensor):
            image_size = (image.shape[-1], image.shape[-2])
        else:
            image_size = (512, 512)
        calculated_width, calculated_height, _ = calculate_dimensions(1024 * 1024, image_size[0] / image_size[1])
    else:
        calculated_height = height or 512
        calculated_width = width or 512

    height = height or calculated_height
    width = width or calculated_width

    multiple_of = self.vae_scale_factor * 2
    width = width // multiple_of * multiple_of
    height = height // multiple_of * multiple_of

    self._guidance_scale = guidance_scale
    self._attention_kwargs = {}
    self._current_timestep = None
    self._interrupt = False

    if prompt is not None and isinstance(prompt, str):
        batch_size = 1
    elif prompt is not None and isinstance(prompt, list):
        batch_size = len(prompt)
    elif prompt_embeds is not None:
        batch_size = prompt_embeds.shape[0]
    else:
        batch_size = 1

    # Use transformer's device (not _execution_device, which may return CPU
    # when text_encoder is on CPU for memory reasons)
    device = next(self.transformer.parameters()).device

    # Encode prompt if not provided
    if prompt_embeds is None:
        # Preprocess image for text encoder (use target height/width)
        prompt_image = image
        if image is not None and not (isinstance(image, torch.Tensor) and image.size(1) == self.latent_channels):
            prompt_image = self.image_processor.resize(image, height, width)

        prompt_embeds, prompt_embeds_mask = self.encode_prompt(
            image=prompt_image,
            prompt=prompt,
            device=device,
            num_images_per_prompt=num_images_per_prompt,
            max_sequence_length=max_sequence_length,
        )

    # Handle negative prompt for true CFG
    do_true_cfg = true_cfg_scale > 1 and negative_prompt is not None
    if do_true_cfg and negative_prompt_embeds is None:
        prompt_image = image
        if image is not None and not (isinstance(image, torch.Tensor) and image.size(1) == self.latent_channels):
            prompt_image = self.image_processor.resize(image, height, width)
        negative_prompt_embeds, negative_prompt_embeds_mask = self.encode_prompt(
            image=prompt_image,
            prompt=negative_prompt,
            device=device,
            num_images_per_prompt=num_images_per_prompt,
            max_sequence_length=max_sequence_length,
        )

    # Prepare latents (noise + source image encoding)
    num_channels_latents = self.transformer.config.in_channels // 4

    # Skip VAE encoding if image_latents already provided (saves memory + avoids device issues)
    if image_latents is not None:
        image_for_vae = None  # Don't re-encode
    elif image is not None and not (isinstance(image, torch.Tensor) and image.size(1) == self.latent_channels):
        image_for_vae = self.image_processor.preprocess(
            self.image_processor.resize(image, height, width),
            height, width,
        )
        image_for_vae = image_for_vae.unsqueeze(2)  # Add temporal dim
    elif isinstance(image, torch.Tensor):
        image_for_vae = image
    else:
        image_for_vae = None

    latents, image_latents_local = self.prepare_latents(
        image_for_vae,
        batch_size * num_images_per_prompt,
        num_channels_latents,
        height,
        width,
        prompt_embeds.dtype,
        device,
        generator,
        latents,
    )

    # Use provided image_latents if available (pre-computed)
    if image_latents is not None:
        image_latents_local = image_latents

    # Both noise and source image are at the same resolution (height x width)
    img_shapes = [
        [
            (1, height // self.vae_scale_factor // 2, width // self.vae_scale_factor // 2),
            (1, height // self.vae_scale_factor // 2, width // self.vae_scale_factor // 2),
        ]
    ] * (batch_size * num_images_per_prompt)

    # Prepare timesteps
    sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
    image_seq_len = latents.shape[1]
    mu = calculate_shift(
        image_seq_len,
        self.scheduler.config.get("base_image_seq_len", 256),
        self.scheduler.config.get("max_image_seq_len", 4096),
        self.scheduler.config.get("base_shift", 0.5),
        self.scheduler.config.get("max_shift", 1.15),
    )
    timesteps, num_inference_steps = retrieve_timesteps(
        self.scheduler,
        num_inference_steps,
        device,
        sigmas=sigmas,
        mu=mu,
    )

    sigma_schedule = self.scheduler.sigmas.float()

    # Handle guidance
    if self.transformer.config.guidance_embeds and guidance_scale is not None:
        guidance = torch.full([1], guidance_scale, device=device, dtype=torch.float32)
        guidance = guidance.expand(latents.shape[0])
    else:
        guidance = None

    def v_pred_fn(z, sigma):
        latent_model_input = z
        if image_latents_local is not None:
            latent_model_input = torch.cat([z, image_latents_local], dim=1)

        timestep_val = torch.full([latent_model_input.shape[0]], sigma * 1000, device=z.device, dtype=z.dtype)

        noise_pred = self.transformer(
            hidden_states=latent_model_input,
            timestep=timestep_val / 1000,
            guidance=guidance,
            encoder_hidden_states_mask=prompt_embeds_mask,
            encoder_hidden_states=prompt_embeds,
            img_shapes=img_shapes,
            return_dict=False,
        )[0]
        # Only take the noise prediction part (not the image conditioning part)
        noise_pred = noise_pred[:, :z.size(1)]

        if do_true_cfg:
            neg_noise_pred = self.transformer(
                hidden_states=latent_model_input,
                timestep=timestep_val / 1000,
                guidance=guidance,
                encoder_hidden_states_mask=negative_prompt_embeds_mask,
                encoder_hidden_states=negative_prompt_embeds,
                img_shapes=img_shapes,
                return_dict=False,
            )[0]
            neg_noise_pred = neg_noise_pred[:, :z.size(1)]
            comb_pred = neg_noise_pred + true_cfg_scale * (noise_pred - neg_noise_pred)
            cond_norm = torch.norm(noise_pred, dim=-1, keepdim=True)
            noise_norm = torch.norm(comb_pred, dim=-1, keepdim=True)
            noise_pred = comb_pred * (cond_norm / noise_norm)

        return noise_pred

    # Run sampling
    all_latents = [latents]
    all_log_probs = []

    latents, all_latents, all_log_probs = run_sampling(
        v_pred_fn, latents, sigma_schedule, solver, deterministic, noise_level
    )

    # Decode latents to images (move to VAE device/dtype)
    unpacked_latents = self._unpack_latents(latents, height, width, self.vae_scale_factor)
    unpacked_latents = unpacked_latents.to(device=self.vae.device, dtype=self.vae.dtype)

    latents_mean = (
        torch.tensor(self.vae.config.latents_mean)
        .view(1, self.vae.config.z_dim, 1, 1, 1)
        .to(unpacked_latents.device, unpacked_latents.dtype)
    )
    latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, self.vae.config.z_dim, 1, 1, 1).to(
        unpacked_latents.device, unpacked_latents.dtype
    )
    denorm_latents = unpacked_latents / latents_std + latents_mean
    image_out = self.vae.decode(denorm_latents, return_dict=False)[0][:, :, 0]
    image_out = self.image_processor.postprocess(image_out, output_type=output_type)

    self.maybe_free_model_hooks()

    return image_out, all_latents, all_log_probs
