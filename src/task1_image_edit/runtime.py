from __future__ import annotations

import importlib
import importlib.metadata
import os
import sys
from pathlib import Path

from task1_image_edit.io import project_root


def resolve_diffsynth_root(path_like: str | Path | None = None) -> Path:
    if path_like not in (None, ""):
        return Path(path_like).expanduser().resolve()
    env_path = os.environ.get("DIFFSYNTH_DIR")
    if env_path:
        return Path(env_path).expanduser().resolve()
    return (project_root() / "external" / "DiffSynth-Studio").resolve()


def prepend_pythonpath(path_like: str | Path) -> Path:
    resolved = Path(path_like).expanduser().resolve()
    resolved_str = str(resolved)
    if resolved_str not in sys.path:
        sys.path.insert(0, resolved_str)
    return resolved


def ensure_diffsynth_available(diffsynth_root: str | Path | None = None) -> Path | None:
    try:
        importlib.import_module("diffsynth")
        return None
    except ModuleNotFoundError as exc:
        if exc.name != "diffsynth":
            raise

    resolved_root = resolve_diffsynth_root(diffsynth_root)
    if not resolved_root.exists():
        raise ModuleNotFoundError(
            "qwen_edit requires the 'diffsynth' package. "
            "Install DiffSynth-Studio or point --diffsynth-root / DIFFSYNTH_DIR to a local checkout. "
            f"Looked for: {resolved_root}"
        )

    prepend_pythonpath(resolved_root)
    try:
        importlib.import_module("diffsynth")
    except ModuleNotFoundError as exc:
        if exc.name == "diffsynth":
            raise ModuleNotFoundError(
                "Found a DiffSynth-Studio checkout but still could not import 'diffsynth'. "
                f"Check that {resolved_root} is a valid DiffSynth-Studio repository."
            ) from exc
        raise
    return resolved_root


def _installed_version(package_name: str) -> str:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _exception_chain_messages(exc: BaseException) -> list[str]:
    messages: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        text = str(current).strip()
        if text:
            messages.append(text)
        next_exc = current.__cause__ or current.__context__
        current = next_exc if isinstance(next_exc, BaseException) else None
    return messages


def raise_if_diffusers_dependency_error(exc: BaseException, model_name: str) -> None:
    combined = "\n".join(_exception_chain_messages(exc))
    if "clear_device_cache" in combined and "accelerate.utils.memory" in combined:
        diffusers_version = _installed_version("diffusers")
        accelerate_version = _installed_version("accelerate")
        raise RuntimeError(
            f"{model_name} failed to import diffusers because the current environment has "
            f"an incompatible diffusers/accelerate combination "
            f"(diffusers=={diffusers_version}, accelerate=={accelerate_version}).\n"
            "The installed diffusers build expects accelerate.utils.memory.clear_device_cache(), "
            "but that symbol does not exist in the current accelerate package.\n"
            "Fix this by using the project environment from scripts/setup_env.sh / environment.yml, "
            "or upgrade accelerate in the active environment, for example:\n"
            "  pip install -U 'accelerate>=1.2.0'\n"
            "If you still see import issues after that, reinstall the project's recommended stack so "
            "diffusers, transformers, peft, and torch are resolved together."
        ) from exc
    if "numpy>=1.17,<2.0 is required" in combined and "transformers" in combined:
        diffusers_version = _installed_version("diffusers")
        transformers_version = _installed_version("transformers")
        numpy_version = _installed_version("numpy")
        raise RuntimeError(
            f"{model_name} failed to import diffusers because the current environment has "
            f"an incompatible transformers/numpy combination "
            f"(diffusers=={diffusers_version}, transformers=={transformers_version}, numpy=={numpy_version}).\n"
            "The installed transformers build still expects NumPy < 2.0, but the active environment has NumPy 2.x.\n"
            "Fix this by using the project environment from scripts/setup_env.sh / environment.yml, "
            "or by reinstalling a compatible stack in the active environment, for example:\n"
            "  pip install -U transformers\n"
            "  pip install 'numpy<2'\n"
            "If other imports still fail afterwards, reinstall diffusers, peft, and torch together in the same environment."
        ) from exc
    if "cannot import name 'HybridCache' from 'transformers'" in combined:
        diffusers_version = _installed_version("diffusers")
        peft_version = _installed_version("peft")
        transformers_version = _installed_version("transformers")
        raise RuntimeError(
            f"{model_name} failed to import diffusers because the current environment has "
            f"an incompatible peft/transformers combination "
            f"(diffusers=={diffusers_version}, peft=={peft_version}, transformers=={transformers_version}).\n"
            "The installed peft build expects transformers.HybridCache, but that symbol does not exist in the current transformers package.\n"
            "Fix this by reinstalling a compatible stack in the same environment, for example:\n"
            "  pip install -U 'transformers>=4.57.0' 'peft>=0.18.0'\n"
            "If the environment was upgraded incrementally, a clean reinstall of diffusers, transformers, peft, "
            "accelerate, and huggingface_hub together is safer than mixing old and new wheels."
        ) from exc
    if "cannot import name 'is_offline_mode' from 'huggingface_hub'" in combined:
        transformers_version = _installed_version("transformers")
        hub_version = _installed_version("huggingface_hub")
        raise RuntimeError(
            f"{model_name} failed to import diffusers because transformers is picking up an incompatible "
            f"huggingface_hub build (transformers=={transformers_version}, huggingface_hub=={hub_version}).\n"
            "This often happens when a conda environment is polluted by packages from ~/.local/lib/python*/site-packages.\n"
            "Try one of these fixes:\n"
            "  PYTHONNOUSERSITE=1 python scripts/infer.py ...\n"
            "  python -m pip uninstall huggingface_hub\n"
            "Then reinstall huggingface_hub inside the active environment so all Hugging Face packages come from one site-packages directory."
        ) from exc
