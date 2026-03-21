# Task1-ImageEdit

这个目录提供 3 个 image-edit baseline 的统一落地：

- `Qwen/Qwen-Image-Edit`
- `meituan-longcat/LongCat-Image-Edit-Turbo`
- `black-forest-labs/FLUX.1-Kontext-dev`

目标任务是：输入一张模特穿搭图，输出模特身上所有单品的 `正面平铺视角 + 白色背景` 商品图。

## 1. 目录结构

```text
.
├── configs
├── environment.yml
├── examples
├── hf_datasets
├── requirements
├── scripts
└── src/task1_image_edit
```

核心入口：

- `scripts/infer.py`: 统一 inference CLI
- `scripts/train_longcat_edit.py`: 官方 `LongCat-Image` `edit_lora` / `edit_sft` launcher
- `scripts/train_flux_kontext.py`: 官方 diffusers `Kontext` LoRA 训练 launcher
- `scripts/train_qwen_edit.py`: `Qwen-Edit` 的 `DiffSynth-Studio` 原生训练 launcher
- `scripts/enrich_manifest.py`: 给已有 manifest 自动补齐 3 个模型对应 prompt
- `scripts/prepare_dataset.py`: 从 `data/` 原始目录生成 `train/val/test` manifest

## 2. 环境配置

推荐 Linux + CUDA 12.4 + Python 3.11。`FLUX.1-Kontext-dev` 是 gated model，训练/推理前先执行 `hf auth login` 并申请模型访问权限。

### 2.1 Conda

```bash
conda env create -f environment.yml
conda activate task1-image-edit
```

### 2.2 一键脚本

```bash
bash scripts/setup_env.sh
source .venv/bin/activate
hf auth login
```

这个脚本会：

1. 建立 `.venv`
2. 安装 PyTorch 2.5.1 CUDA 12.4
3. 安装本项目依赖
4. clone `diffusers` 到 `external/diffusers`
5. clone `LongCat-Image` 到 `external/LongCat-Image`
6. clone `DiffSynth-Studio` 到 `external/DiffSynth-Studio`
7. 以 editable 方式安装 `diffusers`、`LongCat-Image`、`DiffSynth-Studio` 和本项目
8. 安装 `dreambooth` 官方 example 依赖

## 3. 数据格式

本仓库现在支持两种数据入口：

1. 原始目录 `data/`
2. 统一的 `manifest.jsonl`

### 3.1 原始目录 `data/`

如果你的数据已经按题目要求放在 `data/` 下，推荐直接使用原始目录入口：

```text
data/
├── Male_1-300/
│   ├── bid_pid_dict.npy
│   ├── label.csv
│   ├── look.csv
│   └── photos/
├── Female_1-500/
└── Child_1-200/
```

说明：

- `bid_pid_dict.npy`: outfit `bid` 到单品 `pid` 的映射
- `photos/`: 同时包含 outfit 图和单品图
- `label.csv`: 单品属性表，其中 `category` 会直接作为 prompt 输入
- `look.csv`: 仅用于读取 outfit 下单品顺序，不再使用其中的 summary 文案构造 prompt
- 数据会按每个大类目录分别做 outfit-level `7:1:2` 切分，生成 `train/val/test`

你可以先手动生成 manifest：

```bash
python scripts/prepare_dataset.py \
  --data-root data \
  --output-dir output/manifests
```

### 3.2 统一 `manifest.jsonl`

如果你已经有整理好的 manifest，也可以继续直接使用。每一行一个样本，最少包含：

```json
{
  "sample_id": "look_0001",
  "source_image": "path/to/model.jpg",
  "target_image": "path/to/flatlay.png",
  "items": ["cropped denim jacket", "white ribbed tank top", "black pleated mini skirt"],
  "outfit_summary": "blue denim cropped jacket layered over a white tank top with a black pleated mini skirt"
}
```

说明：

- `source_image`: 模特穿搭图
- `target_image`: 你用于 SFT 的目标平铺图
- `items`: 当前实现里通常就是单个单品类别，例如 `["outerwear"]`
- `outfit_summary`: 可选，但当前从 `data/` 原始目录自动生成时不会使用
- `width` / `height`: 可选。`LongCat` 导出训练数据时会优先复用；如果不提供，就读取 `target_image` 的真实尺寸
- `output_subpath`: 可选。批量推理时如果提供，会按这个相对路径保存结果

示例见 [examples/train_manifest.example.jsonl](/Users/fengkaidong/Desktop/FashionData/Baselines/Task1-ImageEdit/examples/train_manifest.example.jsonl)。

如果你已经有自己的 manifest，想自动补齐三套 prompt：

```bash
python scripts/enrich_manifest.py \
  --input examples/train_manifest.example.jsonl \
  --output data/manifest/train_enriched.jsonl
```

## 4. Prompt 设计

### 4.1 Qwen-Edit prompt

当前默认按单个单品生成：

```text
A professional e-commerce product flat-lay photography of the isolated outerwear worn by the model in the source image. Top-down view, completely cut out and perfectly positioned on a pure solid white (#FFFFFF) background. Reconstruct the full shape of this outerwear, including the collar and sleeves. Strictly present exactly ONE single un-duplicated item. Maintain the exact original fabric, texture, color, and structural details from the source. High-end clean studio lighting, pristine and highly detailed, sharp edges without any bleeding.
```

默认 negative prompt：

```text
(human feature, skin, face, hand, arm, leg, model body:1.5), original background, environmental shadows, other garments, overlapping clothes, noise, artifacts, duplicate items, multiple instances, hallucinated patterns, missing parts.
```

### 4.2 LongCat-Image-Edit prompt

和 `Qwen-Edit` 共用同一套单品提取 prompt 与 negative prompt：

```text
A professional e-commerce product flat-lay photography of the isolated outerwear worn by the model in the source image. Top-down view, completely cut out and perfectly positioned on a pure solid white (#FFFFFF) background. Reconstruct the full shape of this outerwear, including the collar and sleeves. Strictly present exactly ONE single un-duplicated item. Maintain the exact original fabric, texture, color, and structural details from the source. High-end clean studio lighting, pristine and highly detailed, sharp edges without any bleeding.
```

### 4.3 FLUX Kontext prompt

偏短句式编辑指令，默认按单个单品生成，并把 prompt 压到很短：

```text
Extract only the outerwear as a flat lay on pure white. Show full collar and sleeves. Keep exact color, fabric, shape, and details. One item only.
```

## 5. Inference

`Qwen-Edit` 在本仓库里已经切到 `DiffSynth-Studio` backend。统一 CLI 仍然是 `scripts/infer.py`，但底层不再走 `diffusers`。

### 5.1 Qwen-Edit

```bash
python scripts/infer.py \
  --model qwen_edit \
  --input-image path/to/look.jpg \
  --output outputs/qwen/look_0001.png \
  --device cuda \
  --dtype bf16 \
  --steps 28 \
  --true-cfg-scale 4.0
```

如果当前环境没有把 `DiffSynth-Studio` 做成 editable install，也可以直接指向本地 checkout：

```bash
python scripts/infer.py \
  --model qwen_edit \
  --diffsynth-root external/DiffSynth-Studio \
  --input-image path/to/look.jpg \
  --output outputs/qwen/look_0001.png
```

如果显存比较紧，可以加：

```bash
python scripts/infer.py \
  --model qwen_edit \
  --input-image path/to/look.jpg \
  --output outputs/qwen/look_0001.png \
  --low-vram
```

### 5.2 LongCat-Image-Edit-Turbo

默认 `--model longcat` 直接走 `meituan-longcat/LongCat-Image-Edit-Turbo`，对应官方 Turbo 推荐参数：

```bash
python scripts/infer.py \
  --model longcat \
  --input-image path/to/look.jpg \
  --output outputs/longcat/look_0001.png \
  --device cuda \
  --dtype bf16 \
  --steps 8 \
  --guidance-scale 1.0
```

如果你加载的是 LongCat 官方 `edit_lora` 训练出的 LoRA，而没有显式指定底座，本仓库会默认切回 `meituan-longcat/LongCat-Image-Edit` 并使用标准 edit 参数：

```bash
python scripts/infer.py \
  --model longcat \
  --input-image path/to/look.jpg \
  --output outputs/longcat_lora/look_0001.png \
  --lora-path checkpoints/longcat_edit_lora_flatlay/checkpoints-1000
```

如果你明确要把 LoRA 套到 Turbo 上，手动传：

```bash
python scripts/infer.py \
  --model longcat \
  --model-name-or-path meituan-longcat/LongCat-Image-Edit-Turbo \
  --input-image path/to/look.jpg \
  --output outputs/longcat_lora_turbo/look_0001.png \
  --lora-path checkpoints/longcat_edit_lora_flatlay/checkpoints-1000
```

### 5.3 FLUX Kontext

```bash
python scripts/infer.py \
  --model flux_kontext \
  --input-image path/to/look.jpg \
  --output outputs/flux/look_0001.png \
  --device cuda \
  --dtype bf16 \
  --steps 28 \
  --guidance-scale 3.5
```

### 5.4 批量推理

直接使用原始 `data/` 目录做测试集推理：

```bash
python scripts/infer.py \
  --model flux_kontext \
  --data-root data \
  --split test \
  --output-dir output/flux_test
```

此时输出会按 outfit 分目录保存，例如：

```text
output/flux_test/
└── Male_1-300_b1/
    ├── 01_mid_layer_top_p1.png
    ├── 01_inner_top_p2.png
    ├── 02_inner_top_p3.png
    ├── 01_bottom_p4.png
    └── 01_shoes_p5.png
```

如果你已经准备好了 manifest，也可以继续直接传 `--manifest`：

```bash
python scripts/infer.py \
  --model flux_kontext \
  --manifest data/manifest/train_enriched.jsonl \
  --output-dir outputs/flux_batch
```

## 6. SFT

### 6.1 FLUX Kontext

这是当前最稳的 image-conditioned LoRA 路径，直接接官方 diffusers script：

```bash
python scripts/train_flux_kontext.py \
  --data-root data \
  --split train \
  --output-dir checkpoints/flux_kontext_flatlay \
  --accelerate-config configs/accelerate_single_gpu.yaml \
  --gradient-checkpointing \
  --cache-latents \
  --use-8bit-adam
```

### 6.2 LongCat-Image edit LoRA / SFT

`LongCat-Image` 官方仓库在 `train_examples/edit_lora` 和 `train_examples/edit_sft` 里已经给了参考。本仓库做了两件事：

1. 把统一 `manifest.jsonl` 自动导出成官方需要的 `img_path/ref_img_path/prompt/width/height` JSONL 文本
2. 用 `accelerate launch` 对接官方 `train_edit_lora.py` 或 `train_edit.py`

LoRA 示例：

```bash
python scripts/train_longcat_edit.py \
  --data-root data \
  --split train \
  --output-dir checkpoints/longcat_edit_lora_flatlay \
  --longcat-root external/LongCat-Image \
  --training-mode lora \
  --accelerate-config configs/accelerate_zero2_longcat.yaml
```

全量 SFT 示例：

```bash
python scripts/train_longcat_edit.py \
  --data-root data \
  --split train \
  --output-dir checkpoints/longcat_edit_sft_flatlay \
  --longcat-root external/LongCat-Image \
  --training-mode sft \
  --accelerate-config configs/accelerate_zero2_longcat.yaml
```

说明：

- 官方 `edit_lora` / `edit_sft` 样例默认底座是 `meituan-longcat/LongCat-Image-Edit`，所以训练脚本默认也用它，而不是 Turbo。
- 你也可以手动覆盖 `--pretrained-model-name-or-path` 指向本地权重目录或其他 LongCat edit checkpoint。
- 如果你修改了 `--gradient-accumulation-steps`，同时也要检查 [configs/accelerate_zero2_longcat.yaml](/Users/fengkaidong/Desktop/FashionData/Baselines/Task1-ImageEdit/configs/accelerate_zero2_longcat.yaml) 里的 `gradient_accumulation_steps` 是否一致。

### 6.3 Qwen-Edit

`Qwen-Edit` 已经切到 `DiffSynth-Studio` 原生训练路径。这里不再走 `diffusers` 兼容 LoRA，而是：

1. 把统一 `manifest.jsonl` 自动导出成 `DiffSynth` 需要的 metadata
2. 使用官方 `examples/qwen_image/model_training/train.py`
3. 训练完成后，用 `DiffSynth` 的 `QwenImagePipeline` 加载 LoRA 做编辑推理

```bash
python scripts/train_qwen_edit.py \
  --data-root data \
  --split train \
  --output-dir checkpoints/qwen_edit_lora_flatlay \
  --diffsynth-root external/DiffSynth-Studio \
  --accelerate-config configs/accelerate_zero2offload_qwen_diffsynth.yaml \
  --training-mode lora \
  --use-gradient-checkpointing \
  --find-unused-parameters
```

这个 launcher 会把 `external/DiffSynth-Studio` 自动加到训练进程的 `PYTHONPATH`，所以对 Qwen 路径来说，本地 checkout 是一等输入，不再依赖 `diffusers` 那套 launcher 假设。

如果你是单卡，推荐直接先用上面的配置；如果你是多卡，再按机器数量修改 [configs/accelerate_zero2offload_qwen_diffsynth.yaml](/Users/fengkaidong/Desktop/FashionData/Baselines/Task1-ImageEdit/configs/accelerate_zero2offload_qwen_diffsynth.yaml) 里的 `num_processes`。

训练完成后，在 Qwen-Edit 推理中加载 LoRA：

```bash
python scripts/infer.py \
  --model qwen_edit \
  --input-image path/to/look.jpg \
  --output outputs/qwen_lora/look_0001.png \
  --lora-path checkpoints/qwen_edit_lora_flatlay/epoch-4.safetensors
```

如果你要训练 `Qwen/Qwen-Image-Edit-2511`，加上：

```bash
python scripts/train_qwen_edit.py \
  --data-root data \
  --split train \
  --output-dir checkpoints/qwen_edit_2511_lora_flatlay \
  --pretrained-model-name-or-path Qwen/Qwen-Image-Edit-2511 \
  --zero-cond-t
```

## 7. 官方来源

- Qwen-Image-Edit model card: <https://huggingface.co/Qwen/Qwen-Image-Edit>
- LongCat-Image GitHub repo: <https://github.com/meituan-longcat/LongCat-Image>
- LongCat-Image-Edit-Turbo model card: <https://huggingface.co/meituan-longcat/LongCat-Image-Edit-Turbo>
- LongCat train examples README: <https://github.com/meituan-longcat/LongCat-Image/blob/main/train_examples/README.md>
- DiffSynth-Studio: <https://github.com/modelscope/DiffSynth-Studio>
- FLUX Kontext model card: <https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev>
- diffusers `Kontext` trainer: <https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/train_dreambooth_lora_flux_kontext.py>
- DiffSynth `Qwen-Image-Edit` LoRA example: <https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/qwen_image/model_training/lora/Qwen-Image-Edit.sh>

## 8. 已知限制

- `Qwen-Edit` 现在和另外三个 baseline 不同，训练/推理 backend 使用的是 `DiffSynth-Studio` 而不是 `diffusers`。
- `DiffSynth` 产出的 Qwen LoRA 不应默认当成 `diffusers` LoRA 直接加载，推理也应继续走 `DiffSynth`。
- `LongCat-Image` 官方公开训练样例默认针对 `LongCat-Image-Edit`，不是 `LongCat-Image-Edit-Turbo`；如果你要把 LoRA 套到 Turbo 上，需要自行验证兼容性。
- `FLUX.1-Kontext-dev` 和 `Qwen-Image-Edit` 都很吃显存，建议至少 48GB 级别显卡做高分辨率训练。
