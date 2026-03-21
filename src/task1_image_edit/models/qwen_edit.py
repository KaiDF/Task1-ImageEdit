from __future__ import annotations

import re
from pathlib import Path

from .base import InferenceRequest, load_rgb_image, prepare_output_path

QWEN_EDIT_REPO_ID = "Qwen/Qwen-Image-Edit"
QWEN_IMAGE_REPO_ID = "Qwen/Qwen-Image"


def _calculate_dimensions(target_area: int, ratio: float) -> tuple[int, int]:
    import math

    width = math.sqrt(target_area * ratio)
    height = width / ratio
    width = round(width / 32) * 32
    height = round(height / 32) * 32
    return int(width), int(height)


def _resolve_inference_size(image_size: tuple[int, int], edit_image_auto_resize: bool) -> tuple[int, int]:
    if not edit_image_auto_resize:
        return image_size
    width, height = image_size
    return _calculate_dimensions(1024 * 1024, width / height)


def _resolve_lora_checkpoint(path: str | None) -> str | None:
    if path is None:
        return None
    checkpoint_path = Path(path).resolve()
    if checkpoint_path.is_file():
        return str(checkpoint_path)
    candidates = sorted(
        checkpoint_path.glob("epoch-*.safetensors"),
        key=lambda item: int(re.search(r"epoch-(\d+)", item.name).group(1)) if re.search(r"epoch-(\d+)", item.name) else -1,
    )
    if not candidates:
        raise FileNotFoundError(f"No DiffSynth LoRA checkpoint found in {checkpoint_path}")
    return str(candidates[-1])


def _resolve_model_name_or_path(path_like: str) -> tuple[str, Path | None]:
    candidate = Path(path_like).expanduser()
    if candidate.exists():
        resolved = candidate.resolve()
        return str(resolved), resolved
    return path_like, None


def _local_component_exists(local_root: Path | None, relative_path: str) -> bool:
    if local_root is None:
        return False
    normalized = relative_path.rstrip("/")
    if "*" in normalized or "?" in normalized or "[" in normalized:
        return any(local_root.glob(normalized))
    return (local_root / normalized).exists()


def _select_model_source(local_root: Path | None, relative_path: str, fallback_repo_id: str) -> str:
    if _local_component_exists(local_root, relative_path):
        return str(local_root)
    return fallback_repo_id


class QwenEditRunner:
    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen-Image-Edit",
        device: str = "cuda",
        dtype: str = "bf16",
        lora_path: str | None = None,
        offload: bool = False,
        low_vram: bool = False,
        zero_cond_t: bool = False,
    ) -> None:
        import torch
        from diffsynth.pipelines.qwen_image import ModelConfig, QwenImagePipeline

        self.device = device
        resolved_model_name_or_path, local_model_root = _resolve_model_name_or_path(model_name_or_path)
        self.model_name_or_path = resolved_model_name_or_path
        self.zero_cond_t = zero_cond_t or ("2511" in resolved_model_name_or_path)
        torch_dtype = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "fp16": torch.float16, "float16": torch.float16}.get(dtype.lower())
        if torch_dtype is None:
            raise ValueError(f"Unsupported dtype for DiffSynth qwen-edit: {dtype}")

        common_model_kwargs = {}
        pipeline_kwargs = {}
        if low_vram or offload:
            if not device.startswith("cuda"):
                raise ValueError("DiffSynth low-vram mode currently expects a CUDA device")
            common_model_kwargs = {
                "offload_dtype": "disk",
                "offload_device": "disk",
                "onload_dtype": torch.float8_e4m3fn,
                "onload_device": "cpu",
                "preparing_dtype": torch.float8_e4m3fn,
                "preparing_device": device,
                "computation_dtype": torch_dtype,
                "computation_device": device,
            }
            pipeline_kwargs["vram_limit"] = torch.cuda.mem_get_info(device)[1] / (1024**3) - 0.5

        model_configs = [
            ModelConfig(
                model_id=resolved_model_name_or_path,
                origin_file_pattern="transformer/diffusion_pytorch_model*.safetensors",
                **common_model_kwargs,
            ),
            ModelConfig(
                model_id=_select_model_source(local_model_root, "text_encoder/model*.safetensors", QWEN_IMAGE_REPO_ID),
                origin_file_pattern="text_encoder/model*.safetensors",
                **common_model_kwargs,
            ),
            ModelConfig(
                model_id=_select_model_source(local_model_root, "vae/diffusion_pytorch_model.safetensors", QWEN_IMAGE_REPO_ID),
                origin_file_pattern="vae/diffusion_pytorch_model.safetensors",
                **common_model_kwargs,
            ),
        ]
        processor_config = ModelConfig(
            model_id=_select_model_source(local_model_root, "processor/", QWEN_EDIT_REPO_ID),
            origin_file_pattern="processor/",
        )

        self.pipeline = QwenImagePipeline.from_pretrained(
            torch_dtype=torch_dtype,
            device=device,
            model_configs=model_configs,
            processor_config=processor_config,
            **pipeline_kwargs,
        )

        resolved_lora = _resolve_lora_checkpoint(lora_path)
        if resolved_lora:
            self.pipeline.load_lora(self.pipeline.dit, resolved_lora)

    def run(self, request: InferenceRequest) -> str:
        image = load_rgb_image(request.input_image)
        width, height = _resolve_inference_size(image.size, request.edit_image_auto_resize)
        effective_zero_cond_t = self.zero_cond_t or request.zero_cond_t
        edit_image = [image] if effective_zero_cond_t else image
        result = self.pipeline(
            prompt=request.prompt,
            negative_prompt=request.negative_prompt or "",
            edit_image=edit_image,
            edit_image_auto_resize=request.edit_image_auto_resize,
            cfg_scale=request.true_cfg_scale,
            seed=request.seed,
            num_inference_steps=request.num_inference_steps,
            height=height,
            width=width,
            zero_cond_t=effective_zero_cond_t,
        )
        output_path = prepare_output_path(request.output_path)
        result.save(output_path)
        return str(output_path)
