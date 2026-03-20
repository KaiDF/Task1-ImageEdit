# Task1-ImageEdit

这个目录提供 4 个 image-edit baseline 的统一落地：

- `Qwen/Qwen-Image-Edit`
- `meituan-longcat/LongCat-Image-Edit-Turbo`
- `black-forest-labs/FLUX.1-Kontext-dev`
- `timbrooks/instruct-pix2pix`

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
- `scripts/train_instruct_pix2pix.py`: 官方 diffusers `InstructPix2Pix` 训练 launcher
- `scripts/train_qwen_edit.py`: `Qwen-Edit` 的 `DiffSynth-Studio` 原生训练 launcher
- `scripts/enrich_manifest.py`: 给 manifest 自动补齐 4 个模型对应 prompt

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
8. 安装 `dreambooth` 与 `instruct_pix2pix` 官方 examples 依赖

## 3. 数据格式

统一使用一个 `manifest.jsonl`。每一行一个样本，最少包含：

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
- `items`: 单品列表。四条模型都会用到
- `outfit_summary`: 可选，补充材质、层次、版型等信息
- `width` / `height`: 可选。`LongCat` 导出训练数据时会优先复用；如果不提供，就读取 `target_image` 的真实尺寸

示例见 [examples/train_manifest.example.jsonl](/Users/fengkaidong/Desktop/FashionData/Baselines/Task1-ImageEdit/examples/train_manifest.example.jsonl)。

如果你想自动补齐四套 prompt：

```bash
python scripts/enrich_manifest.py \
  --input examples/train_manifest.example.jsonl \
  --output data/manifest/train_enriched.jsonl
```

## 4. Prompt 设计

### 4.1 Qwen-Edit prompt

强调图像理解和商品图重构：

```text
From the provided outfit photo, extract the worn garments and convert the scene into a product-only image. Show all clothing items worn by the model as separate front-view flat-lay product shots on a pure white studio background. Remove the person completely. Keep the exact garment count, colors, prints, fabric texture, logos, trims, buttons, zippers, hems, sleeve lengths, silhouettes, and layering relationships. Make every garment fully visible, centered, neatly spaced, and retail-catalog clean. No body parts, no mannequin, no hanger, no shoes, no jewelry, no props, no text, no watermark.
```

默认 negative prompt：

```text
person, model, body, face, hands, mannequin, hanger, folded clothes, back view, side view, cluttered background, colored background, accessories, shoes, bags, jewelry, watermark, text, collage border
```

### 4.2 LongCat-Image-Edit prompt

适合 instruction-based editing，默认也会带 negative prompt：

```text
Edit this outfit photo into a clean retail product flat-lay image. Show all clothing items worn by the model as separate front-view flat-lay product shots on a pure white studio background. Remove the person completely. Keep the exact garment count, colors, prints, fabric texture, logos, trims, buttons, zippers, hems, sleeve lengths, silhouettes, and layering relationships. Make every garment fully visible, centered, neatly spaced, and retail-catalog clean. No body parts, no mannequin, no hanger, no shoes, no jewelry, no props, no text, no watermark.
```

### 4.3 FLUX Kontext prompt

偏短句式编辑指令：

```text
Remove the model and output only the garments being worn. Show all clothing items worn by the model as separate front-view flat-lay product shots on a pure white studio background. Keep the exact garment count, colors, prints, fabric texture, logos, trims, buttons, zippers, hems, sleeve lengths, silhouettes, and layering relationships. Make every garment fully visible, centered, neatly spaced, and retail-catalog clean. No person, no mannequin, no accessories, no props, no watermark.
```

### 4.4 InstructPix2Pix prompt

更直接的 imperative instruction：

```text
Turn this fashion photo into a clean product flat-lay image. Show all clothing items worn by the model as separate front-view flat-lay product shots on a pure white studio background. Remove the person and the original background. Keep the exact garment count, colors, prints, fabric texture, logos, trims, buttons, zippers, hems, sleeve lengths, silhouettes, and layering relationships.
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

### 5.4 InstructPix2Pix

```bash
python scripts/infer.py \
  --model instruct_pix2pix \
  --input-image path/to/look.jpg \
  --output outputs/pix2pix/look_0001.png \
  --device cuda \
  --dtype fp16 \
  --steps 30 \
  --guidance-scale 7.5 \
  --image-guidance-scale 1.5
```

### 5.5 批量推理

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
  --manifest data/manifest/train_enriched.jsonl \
  --output-dir checkpoints/flux_kontext_flatlay \
  --accelerate-config configs/accelerate_single_gpu.yaml \
  --gradient-checkpointing \
  --cache-latents \
  --use-8bit-adam
```

### 6.2 InstructPix2Pix

```bash
python scripts/train_instruct_pix2pix.py \
  --manifest data/manifest/train_enriched.jsonl \
  --output-dir checkpoints/instruct_pix2pix_flatlay \
  --accelerate-config configs/accelerate_single_gpu.yaml \
  --gradient-checkpointing \
  --enable-xformers-memory-efficient-attention
```

### 6.3 LongCat-Image edit LoRA / SFT

`LongCat-Image` 官方仓库在 `train_examples/edit_lora` 和 `train_examples/edit_sft` 里已经给了参考。本仓库做了两件事：

1. 把统一 `manifest.jsonl` 自动导出成官方需要的 `img_path/ref_img_path/prompt/width/height` JSONL 文本
2. 用 `accelerate launch` 对接官方 `train_edit_lora.py` 或 `train_edit.py`

LoRA 示例：

```bash
python scripts/train_longcat_edit.py \
  --manifest data/manifest/train_enriched.jsonl \
  --output-dir checkpoints/longcat_edit_lora_flatlay \
  --longcat-root external/LongCat-Image \
  --training-mode lora \
  --accelerate-config configs/accelerate_zero2_longcat.yaml
```

全量 SFT 示例：

```bash
python scripts/train_longcat_edit.py \
  --manifest data/manifest/train_enriched.jsonl \
  --output-dir checkpoints/longcat_edit_sft_flatlay \
  --longcat-root external/LongCat-Image \
  --training-mode sft \
  --accelerate-config configs/accelerate_zero2_longcat.yaml
```

说明：

- 官方 `edit_lora` / `edit_sft` 样例默认底座是 `meituan-longcat/LongCat-Image-Edit`，所以训练脚本默认也用它，而不是 Turbo。
- 你也可以手动覆盖 `--pretrained-model-name-or-path` 指向本地权重目录或其他 LongCat edit checkpoint。
- 如果你修改了 `--gradient-accumulation-steps`，同时也要检查 [configs/accelerate_zero2_longcat.yaml](/Users/fengkaidong/Desktop/FashionData/Baselines/Task1-ImageEdit/configs/accelerate_zero2_longcat.yaml) 里的 `gradient_accumulation_steps` 是否一致。

### 6.4 Qwen-Edit

`Qwen-Edit` 已经切到 `DiffSynth-Studio` 原生训练路径。这里不再走 `diffusers` 兼容 LoRA，而是：

1. 把统一 `manifest.jsonl` 自动导出成 `DiffSynth` 需要的 metadata
2. 使用官方 `examples/qwen_image/model_training/train.py`
3. 训练完成后，用 `DiffSynth` 的 `QwenImagePipeline` 加载 LoRA 做编辑推理

```bash
python scripts/train_qwen_edit.py \
  --manifest data/manifest/train_enriched.jsonl \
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
  --manifest data/manifest/train_enriched.jsonl \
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
- InstructPix2Pix diffusers docs: <https://huggingface.co/docs/diffusers/main/en/training/instructpix2pix>
- diffusers `Kontext` trainer: <https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/train_dreambooth_lora_flux_kontext.py>
- DiffSynth `Qwen-Image-Edit` LoRA example: <https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/qwen_image/model_training/lora/Qwen-Image-Edit.sh>

## 8. 已知限制

- `Qwen-Edit` 现在和另外三个 baseline 不同，训练/推理 backend 使用的是 `DiffSynth-Studio` 而不是 `diffusers`。
- `DiffSynth` 产出的 Qwen LoRA 不应默认当成 `diffusers` LoRA 直接加载，推理也应继续走 `DiffSynth`。
- `LongCat-Image` 官方公开训练样例默认针对 `LongCat-Image-Edit`，不是 `LongCat-Image-Edit-Turbo`；如果你要把 LoRA 套到 Turbo 上，需要自行验证兼容性。
- `FLUX.1-Kontext-dev` 和 `Qwen-Image-Edit` 都很吃显存，建议至少 48GB 级别显卡做高分辨率训练。
- `InstructPix2Pix` 对“多单品平铺拆解”这种结构性重排任务通常弱于 `Qwen-Edit` 和 `FLUX Kontext`，更适合作为轻量 baseline。
