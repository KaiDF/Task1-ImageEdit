from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


MODEL_ALIASES = {
    "qwen": "qwen_edit",
    "qwen-edit": "qwen_edit",
    "qwen_edit": "qwen_edit",
    "longcat": "longcat_edit_turbo",
    "longcat-edit": "longcat_edit_turbo",
    "longcat_edit": "longcat_edit_turbo",
    "longcat-edit-turbo": "longcat_edit_turbo",
    "longcat_edit_turbo": "longcat_edit_turbo",
    "longcat-image-edit": "longcat_edit_turbo",
    "longcat-image-edit-turbo": "longcat_edit_turbo",
    "flux": "flux_kontext",
    "flux-kontext": "flux_kontext",
    "flux.kontext": "flux_kontext",
    "flux_kontext": "flux_kontext",
    "pix2pix": "instruct_pix2pix",
    "instruct-pix2pix": "instruct_pix2pix",
    "instruct_pix2pix": "instruct_pix2pix",
}

DEFAULT_QWEN_NEGATIVE_PROMPT = (
    "person, model, body, face, hands, mannequin, hanger, folded clothes, back view, side view, "
    "cluttered background, colored background, accessories, shoes, bags, jewelry, watermark, text, collage border"
)


@dataclass(frozen=True)
class PromptBundle:
    qwen_edit_infer: str
    qwen_edit_negative: str
    longcat_edit_infer: str
    longcat_edit_negative: str
    flux_kontext_infer: str
    instruct_pix2pix_infer: str
    qwen_sft: str
    longcat_sft: str
    flux_sft: str
    instruct_pix2pix_sft: str


def canonical_model_name(name: str) -> str:
    key = name.strip().lower()
    if key not in MODEL_ALIASES:
        raise ValueError(f"Unsupported model: {name}")
    return MODEL_ALIASES[key]


def _normalize_items(items: Iterable[str] | None) -> list[str]:
    if items is None:
        return []
    normalized = []
    for item in items:
        value = str(item).strip()
        if value:
            normalized.append(value)
    return normalized


def _items_text(items: list[str]) -> str:
    if not items:
        return "all clothing items worn by the model"
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def build_prompt_bundle(
    items: Iterable[str] | None = None,
    outfit_summary: str | None = None,
    extra_constraints: str | None = None,
) -> PromptBundle:
    item_list = _normalize_items(items)
    item_text = _items_text(item_list)
    summary = outfit_summary.strip() if outfit_summary else ""
    constraints = extra_constraints.strip() if extra_constraints else ""

    context_suffix = ""
    if summary:
        context_suffix += f" Outfit summary: {summary}."
    if constraints:
        context_suffix += f" Additional constraints: {constraints}."

    flatlay_core = (
        f"Show {item_text} as separate front-view flat-lay product shots on a pure white studio background. "
        "Remove the person completely. Keep the exact garment count, colors, prints, fabric texture, logos, trims, "
        "buttons, zippers, hems, sleeve lengths, silhouettes, and layering relationships. "
        "Make every garment fully visible, centered, neatly spaced, and retail-catalog clean."
    )

    qwen_edit_infer = (
        "From the provided outfit photo, extract the worn garments and convert the scene into a product-only image. "
        + flatlay_core
        + " No body parts, no mannequin, no hanger, no shoes, no jewelry, no props, no text, no watermark."
        + context_suffix
    )

    longcat_edit_infer = (
        "Edit this outfit photo into a clean retail product flat-lay image. "
        + flatlay_core
        + " No body parts, no mannequin, no hanger, no shoes, no jewelry, no props, no text, no watermark."
        + context_suffix
    )

    flux_kontext_infer = (
        "Remove the model and output only the garments being worn. "
        + flatlay_core
        + " No person, no mannequin, no accessories, no props, no watermark."
        + context_suffix
    )

    instruct_pix2pix_infer = (
        "Turn this fashion photo into a clean product flat-lay image. "
        + flatlay_core
        + " Remove the person and the original background."
        + context_suffix
    )

    qwen_sft = (
        "Edit the input outfit photo into a clean catalog flat-lay image. "
        + flatlay_core
        + " No person, no mannequin, no hanger, no props, no watermark."
        + context_suffix
    )

    longcat_sft = (
        "Edit the input outfit photo into a clean catalog flat-lay image on a pure white studio background. "
        + flatlay_core
        + " No person, no mannequin, no hanger, no props, no watermark."
        + context_suffix
    )

    flux_sft = (
        "Edit the input outfit photo into a flat-lay catalog image. "
        + flatlay_core
        + context_suffix
    )

    instruct_pix2pix_sft = (
        "Convert the dressed-person image into a white-background flat-lay product image that shows "
        f"{item_text} separately from the front. Keep exact apparel details and remove the person."
        + context_suffix
    )

    return PromptBundle(
        qwen_edit_infer=qwen_edit_infer,
        qwen_edit_negative=DEFAULT_QWEN_NEGATIVE_PROMPT,
        longcat_edit_infer=longcat_edit_infer,
        longcat_edit_negative=DEFAULT_QWEN_NEGATIVE_PROMPT,
        flux_kontext_infer=flux_kontext_infer,
        instruct_pix2pix_infer=instruct_pix2pix_infer,
        qwen_sft=qwen_sft,
        longcat_sft=longcat_sft,
        flux_sft=flux_sft,
        instruct_pix2pix_sft=instruct_pix2pix_sft,
    )


def select_inference_prompt(
    model_name: str,
    items: Iterable[str] | None = None,
    outfit_summary: str | None = None,
    extra_constraints: str | None = None,
) -> tuple[str, str | None]:
    bundle = build_prompt_bundle(items=items, outfit_summary=outfit_summary, extra_constraints=extra_constraints)
    canonical = canonical_model_name(model_name)
    if canonical == "qwen_edit":
        return bundle.qwen_edit_infer, bundle.qwen_edit_negative
    if canonical == "longcat_edit_turbo":
        return bundle.longcat_edit_infer, bundle.longcat_edit_negative
    if canonical == "flux_kontext":
        return bundle.flux_kontext_infer, None
    return bundle.instruct_pix2pix_infer, None


def build_training_prompt(
    model_name: str,
    items: Iterable[str] | None = None,
    outfit_summary: str | None = None,
    extra_constraints: str | None = None,
) -> str:
    bundle = build_prompt_bundle(items=items, outfit_summary=outfit_summary, extra_constraints=extra_constraints)
    canonical = canonical_model_name(model_name)
    if canonical == "qwen_edit":
        return bundle.qwen_sft
    if canonical == "longcat_edit_turbo":
        return bundle.longcat_sft
    if canonical == "flux_kontext":
        return bundle.flux_sft
    return bundle.instruct_pix2pix_sft
