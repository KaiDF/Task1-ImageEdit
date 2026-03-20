#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_SRC = Path(__file__).resolve().parents[1] / "src"
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from task1_image_edit.io import project_root
from task1_image_edit.trainers.common import build_training_env, ensure_diffusers_script, run_command


def parse_args():
    parser = argparse.ArgumentParser(description="Launch official diffusers InstructPix2Pix training.")
    parser.add_argument(
        "--manifest",
        required=True,
        help="Training manifest path (.jsonl or bid->pid .npy index resolved by task1_image_edit.io.load_manifest).",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--diffusers-root",
        default=os.environ.get("DIFFUSERS_DIR", str(project_root() / "external" / "diffusers")),
    )
    parser.add_argument("--pretrained-model-name-or-path", default="timbrooks/instruct-pix2pix")
    parser.add_argument("--accelerate-config", default=None)
    parser.add_argument("--mixed-precision", default="fp16")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--train-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--max-train-steps", type=int, default=15000)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--conditioning-dropout-prob", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enable-xformers-memory-efficient-attention", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--validation-prompt", default=None)
    parser.add_argument("--val-image-url", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    script_path = ensure_diffusers_script(
        args.diffusers_root,
        "examples/instruct_pix2pix/train_instruct_pix2pix.py",
    )
    dataset_script = project_root() / "hf_datasets" / "instruct_pix2pix_manifest" / "instruct_pix2pix_manifest.py"
    command = ["accelerate", "launch"]
    if args.accelerate_config:
        command.extend(["--config_file", args.accelerate_config])
    command.extend(
        [
            "--mixed_precision",
            args.mixed_precision,
            str(script_path),
            "--pretrained_model_name_or_path",
            args.pretrained_model_name_or_path,
            "--dataset_name",
            str(dataset_script),
            "--original_image_column",
            "original_image",
            "--edited_image_column",
            "edited_image",
            "--edit_prompt_column",
            "edit_prompt",
            "--output_dir",
            str(Path(args.output_dir).resolve()),
            "--mixed_precision",
            args.mixed_precision,
            "--resolution",
            str(args.resolution),
            "--train_batch_size",
            str(args.train_batch_size),
            "--gradient_accumulation_steps",
            str(args.gradient_accumulation_steps),
            "--max_train_steps",
            str(args.max_train_steps),
            "--learning_rate",
            str(args.learning_rate),
            "--max_grad_norm",
            "1",
            "--lr_warmup_steps",
            "0",
            "--conditioning_dropout_prob",
            str(args.conditioning_dropout_prob),
            "--seed",
            str(args.seed),
        ]
    )
    if args.enable_xformers_memory_efficient_attention:
        command.append("--enable_xformers_memory_efficient_attention")
    if args.gradient_checkpointing:
        command.append("--gradient_checkpointing")
    if args.validation_prompt:
        command.extend(["--validation_prompt", args.validation_prompt])
    if args.val_image_url:
        command.extend(["--val_image_url", args.val_image_url])

    env = build_training_env(args.manifest)
    run_command(command, env=env, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
