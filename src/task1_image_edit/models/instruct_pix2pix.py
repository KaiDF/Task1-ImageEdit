from __future__ import annotations

from .base import InferenceRequest, load_rgb_image, parse_dtype, prepare_output_path


class InstructPix2PixRunner:
    def __init__(
        self,
        model_name_or_path: str = "timbrooks/instruct-pix2pix",
        device: str = "cuda",
        dtype: str = "fp16",
        lora_path: str | None = None,
        offload: bool = False,
    ) -> None:
        import torch
        from diffusers import StableDiffusionInstructPix2PixPipeline

        self.device = device
        self.dtype = parse_dtype(dtype)
        self.pipeline = StableDiffusionInstructPix2PixPipeline.from_pretrained(
            model_name_or_path,
            torch_dtype=self.dtype,
            safety_checker=None,
        )

        if lora_path:
            self.pipeline.load_lora_weights(lora_path)

        if offload:
            self.pipeline.enable_model_cpu_offload()
        else:
            self.pipeline.to(device)

        self._torch = torch

    def run(self, request: InferenceRequest) -> str:
        image = load_rgb_image(request.input_image)
        generator_device = "cuda" if self.device.startswith("cuda") else "cpu"
        generator = self._torch.Generator(generator_device).manual_seed(request.seed)
        result = self.pipeline(
            request.prompt,
            image=image,
            num_inference_steps=request.num_inference_steps,
            image_guidance_scale=request.image_guidance_scale,
            guidance_scale=request.guidance_scale,
            generator=generator,
        ).images[0]
        output_path = prepare_output_path(request.output_path)
        result.save(output_path)
        return str(output_path)
