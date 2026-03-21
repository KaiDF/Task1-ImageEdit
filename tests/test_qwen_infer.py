from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from PIL import Image

from task1_image_edit.models.base import InferenceRequest
from task1_image_edit.models.qwen_edit import QwenEditRunner


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_infer_module():
    spec = importlib.util.spec_from_file_location("test_scripts_infer", REPO_ROOT / "scripts" / "infer.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _DummyGeneratedImage:
    def save(self, path: str | Path) -> None:
        Path(path).write_bytes(b"stub")


class _RecordingPipeline:
    def __init__(self) -> None:
        self.last_kwargs = None

    def __call__(self, **kwargs):
        self.last_kwargs = kwargs
        return _DummyGeneratedImage()


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--guidance-scale", "7.0"),
        ("--image-guidance-scale", "1.8"),
        ("--max-sequence-length", "1024"),
    ],
)
def test_parse_args_rejects_qwen_unsupported_options(option: str, value: str) -> None:
    infer = _load_infer_module()
    with pytest.raises(ValueError, match="qwen_edit does not use"):
        infer.parse_args(
            [
                "--model",
                "qwen",
                "--input-image",
                "input.png",
                "--output",
                "output.png",
                option,
                value,
            ]
        )


def test_parse_args_rejects_qwen_npy_manifest() -> None:
    infer = _load_infer_module()
    with pytest.raises(ValueError, match=r"does not support --manifest with a bid->pid \.npy index"):
        infer.parse_args(
            [
                "--model",
                "qwen",
                "--manifest",
                "data/index.npy",
                "--output-dir",
                "outputs/qwen_batch",
            ]
        )


def test_qwen_runner_preserves_original_size_when_auto_resize_disabled(tmp_path: Path) -> None:
    input_path = tmp_path / "input.png"
    output_path = tmp_path / "output.png"
    Image.new("RGB", (123, 77), color="white").save(input_path)

    runner = object.__new__(QwenEditRunner)
    runner.pipeline = _RecordingPipeline()
    runner.zero_cond_t = False

    request = InferenceRequest(
        input_image=str(input_path),
        output_path=str(output_path),
        prompt="extract the garment",
        edit_image_auto_resize=False,
    )
    saved_path = runner.run(request)

    assert Path(saved_path) == output_path.resolve()
    assert output_path.exists()
    assert runner.pipeline.last_kwargs is not None
    assert runner.pipeline.last_kwargs["width"] == 123
    assert runner.pipeline.last_kwargs["height"] == 77
    assert runner.pipeline.last_kwargs["edit_image_auto_resize"] is False
    assert not isinstance(runner.pipeline.last_kwargs["edit_image"], list)


def test_qwen_runner_uses_effective_zero_cond_t_for_edit_image(tmp_path: Path) -> None:
    input_path = tmp_path / "input.png"
    output_path = tmp_path / "output.png"
    Image.new("RGB", (64, 64), color="white").save(input_path)

    runner = object.__new__(QwenEditRunner)
    runner.pipeline = _RecordingPipeline()
    runner.zero_cond_t = False

    request = InferenceRequest(
        input_image=str(input_path),
        output_path=str(output_path),
        prompt="extract the garment",
        zero_cond_t=True,
    )
    runner.run(request)

    assert runner.pipeline.last_kwargs is not None
    assert runner.pipeline.last_kwargs["zero_cond_t"] is True
    assert isinstance(runner.pipeline.last_kwargs["edit_image"], list)
    assert len(runner.pipeline.last_kwargs["edit_image"]) == 1
