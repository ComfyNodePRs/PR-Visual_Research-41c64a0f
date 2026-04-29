# Eric Visual Research - Eric Reference Describer Node
# Copyright (c) 2026 Eric Hiss. All rights reserved.
# License: CC BY-NC 4.0 (non-commercial) / Commercial license — see LICENSE.txt
# Repository: https://github.com/EricRollei/Visual_Research
#
# Third-party acknowledgements:
#   Qwen3-VL-8B         Alibaba Cloud / Qwen Team  (Apache 2.0)
#                       https://github.com/QwenLM/Qwen2.5-VL
#   SGLang              LMSYS / SGLang Team         (Apache 2.0)
#                       https://github.com/sgl-project/sglang
#   PyTorch             Meta / PyTorch contributors  (BSD 3-Clause)
#   Pillow              Jeffrey A. Clark et al.      (HPND)
#   NumPy               NumPy Developers             (BSD 3-Clause)
"""
Eric Reference Describer Node

Converts reference images + a grounded prompt into a pure text prompt
by using a running VL model (Qwen3-VL-8B via SGLang) to describe each
image's visual characteristics, then synthesizing everything together.

PLATFORM AGNOSTIC - the combined_prompt output wires into any generation
node: Flux, SDXL, Qwen-Image, Hunyuan, etc.

Problem this solves:
  Edit-mode generation models (Qwen-Image-Edit, img2img) try to EDIT
  reference images rather than generate something new. Web thumbnail
  references contaminate the output with their pixel noise and artefacts.

Solution:
  Use the VL model to READ reference images and extract their visual
  characteristics as clean text. Feed that text to a pure text-to-image
  model instead. No pixel contamination, full generation quality.

Typical workflow:
  [EricGenSearcherNode]
    → grounded_prompt ─────────────────────────────────────────────────┐
    → ref_image_1..4  → [EricReferenceDescriber] → combined_prompt ───→ [any t2i node]

Author: Eric Hiss (GitHub: EricRollei)
"""

import base64
import io
import json
import urllib.error
import urllib.request
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image


# ---------------------------------------------------------------------------
#  Inline tensor → PIL (no external package dependencies)
# ---------------------------------------------------------------------------

def _tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert a ComfyUI float32 (H, W, C) tensor to a PIL RGB image."""
    arr = tensor.detach().cpu().numpy()
    arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


# ---------------------------------------------------------------------------
#  Focus prompts - what to ask the VL model about each reference image
# ---------------------------------------------------------------------------

_FOCUS_PROMPTS = {
    "auto": (
        "Examine this reference image carefully. Extract the key visual characteristics "
        "that would be most useful for recreating or depicting this scene/subject in a new "
        "AI-generated image. Focus on the most visually distinctive and important details: "
        "appearance, clothing, setting, lighting. Be precise and concise - no more than "
        "3-4 sentences. Prioritize specifics over generalities."
    ),
    "full_scene": (
        "Examine this reference image carefully. Provide a concise description of the "
        "complete visual scene covering: (1) subject appearance and clothing, "
        "(2) setting and environment, (3) lighting and color palette, "
        "(4) composition and camera perspective. "
        "Be precise and factual - no more than 4 sentences total. "
        "This description will be used to guide image generation."
    ),
    "subject_appearance": (
        "Examine this reference image carefully. Describe ONLY the visual characteristics "
        "of the main subject that would be needed to depict them accurately in a new "
        "generated image. Cover: face shape, skin tone, hair color/texture/style, eye color, "
        "build/physique, distinctive facial features. Be precise and concise - no more than "
        "3 sentences. Do not describe the background, setting, or clothing."
    ),
    "clothing_and_style": (
        "Examine this reference image carefully. Describe ONLY the clothing, accessories, "
        "and styling worn by the main subject. Cover: garment types, colors, textures, "
        "fit/silhouette, visible logos or details, footwear, jewelry. Be precise and concise "
        "- no more than 3 sentences. Do not describe the person's face or the background."
    ),
    "setting_and_environment": (
        "Examine this reference image carefully. Describe ONLY the setting, environment, "
        "and lighting. Cover: location type, architectural elements, time of day, light "
        "direction and quality, color palette, atmosphere/mood. Be precise and concise "
        "- no more than 3 sentences. Do not describe any people in the image."
    ),
}

_VL_SYSTEM = (
    "You are a precise visual analyst assisting with AI image generation. "
    "When asked to describe images, be factual, specific, and concise. "
    "Use clear visual language. Never use vague terms like 'beautiful' or 'stunning'. "
    "Describe exactly what you see in concrete visual terms."
)

_SYNTHESIS_PROMPT = (
    "You are writing the final image generation prompt for a high-quality AI image generator.\n\n"
    "Here is the base prompt:\n{grounded_prompt}\n\n"
    "Here are visual details extracted from reference images:\n{descriptions}\n\n"
    "Write a single flowing paragraph that combines the base prompt with the most "
    "important and relevant visual details from the references. "
    "The paragraph should read as a natural, detailed image generation prompt. "
    "Prioritize details that refine or add specificity to the base prompt. "
    "Do NOT include contradictory information. Do NOT use bullet points or headers. "
    "Output ONLY the final combined prompt paragraph, nothing else."
)

_APPEND_TEMPLATE = "{grounded_prompt}\n\nVisual reference details:\n{descriptions}"


# ---------------------------------------------------------------------------
#  API helpers - stdlib only, no requests dependency
# ---------------------------------------------------------------------------

def _pil_to_base64_jpeg(img: Image.Image, max_dim: int = 512) -> str:
    """Resize to max_dim on longest side and return base64 JPEG string."""
    w, h = img.size
    if max(w, h) > max_dim:
        if w >= h:
            nw, nh = max_dim, max(1, int(h * max_dim / w))
        else:
            nh, nw = max_dim, max(1, int(w * max_dim / h))
        img = img.resize((nw, nh), Image.LANCZOS)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _api_call(api_url: str, payload: dict, timeout: int = 90) -> dict:
    """Single OpenAI-compatible chat/completions call."""
    url = api_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url.rstrip("/v1").rstrip("/") + "/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        print(f"[EricRefDescriber] API error {e.code}: {e.read().decode()[:200]}")
        return {}
    except Exception as e:
        print(f"[EricRefDescriber] API failed: {e}")
        return {}


def _describe_image(img_b64: str, focus: str, api_url: str, model: str) -> str:
    """Ask the VL model to describe a single reference image."""
    data = _api_call(api_url, {
        "model":      model,
        "max_tokens": 256,
        "stream":     False,
        "messages": [
            {"role": "system", "content": _VL_SYSTEM},
            {"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                {"type": "text",
                 "text": _FOCUS_PROMPTS.get(focus, _FOCUS_PROMPTS["auto"])},
            ]},
        ],
    }, timeout=60)
    if data:
        return data.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
    return ""


def _synthesize(grounded_prompt: str, descriptions: str, api_url: str, model: str) -> str:
    """Ask VL model to synthesize descriptions into a final prompt paragraph."""
    data = _api_call(api_url, {
        "model":      model,
        "max_tokens": 512,
        "stream":     False,
        "messages": [{
            "role":    "user",
            "content": _SYNTHESIS_PROMPT.format(
                grounded_prompt=grounded_prompt,
                descriptions=descriptions,
            ),
        }],
    }, timeout=90)
    if data:
        return data.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
    return ""


def _detect_model(api_url: str) -> str:
    url = api_url.rstrip("/")
    if url.endswith("/chat/completions"):
        url = url.rsplit("/chat/completions", 1)[0]
    if not url.endswith("/v1"):
        url = url.rstrip("/") + "/v1"
    try:
        req = urllib.request.Request(url + "/models", method="GET")
        with urllib.request.urlopen(req, timeout=8) as r:
            models = json.loads(r.read()).get("data", [])
            if models:
                return models[0]["id"]
    except Exception:
        pass
    return "Gen-Searcher-8B"


# ---------------------------------------------------------------------------
#  ComfyUI Node
# ---------------------------------------------------------------------------

class EricReferenceDescriber:
    """
    Convert reference images + a grounded prompt into a pure text prompt.

    Uses a running VL model (via any OpenAI-compatible API - SGLang, vLLM,
    LM Studio, OpenAI, etc.) to extract visual characteristics from each
    reference image as text, then synthesizes a final combined prompt.

    PLATFORM AGNOSTIC - combined_prompt wires into any generation node.

    Recommended workflow:
      [EricGenSearcherNode]
        → grounded_prompt ──────────────────────────────────────────────┐
        → ref_image_1..4 → [EricReferenceDescriber] → combined_prompt ─→ [any t2i node]

    Why this helps:
      Edit-mode models try to EDIT reference images rather than generate
      something new, causing pixel contamination from web thumbnails.
      This node extracts the visual KNOWLEDGE as clean text, giving the
      generation model full information without pixel-level constraints.
    """

    CATEGORY     = "Eric/VisualResearch"
    FUNCTION     = "describe_and_combine"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("combined_prompt", "descriptions_log")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "grounded_prompt": ("STRING", {
                    "multiline": True,
                    "default":   "",
                    "tooltip":   "Base prompt - typically from EricGenSearcherNode.",
                }),
                "ref_image_1": ("IMAGE", {
                    "tooltip": "Primary reference image.",
                }),
                "vl_api_url": ("STRING", {
                    "default": "http://localhost:30000",
                    "tooltip": (
                        "OpenAI-compatible API URL of a VL model server.\n"
                        "Default: http://localhost:30000 (SGLang with Gen-Searcher-8B)\n"
                        "Also works with: LM Studio, vLLM, or any OpenAI-compatible endpoint\n"
                        "that supports vision/image inputs."
                    ),
                }),
            },
            "optional": {
                "ref_image_2": ("IMAGE", {"tooltip": "Optional 2nd reference."}),
                "ref_image_3": ("IMAGE", {"tooltip": "Optional 3rd reference."}),
                "ref_image_4": ("IMAGE", {"tooltip": "Optional 4th reference."}),
                "model_name": ("STRING", {
                    "default": "",
                    "tooltip": "Model name override. Leave blank to auto-detect.",
                }),
                "description_focus": (
                    ["auto", "full_scene", "subject_appearance",
                     "clothing_and_style", "setting_and_environment"],
                    {
                        "default": "auto",
                        "tooltip": (
                            "What aspect of each reference image to focus on:\n\n"
                            "auto           - model decides what's most important (recommended)\n"
                            "full_scene     - subject + clothing + setting + lighting\n"
                            "subject_appearance - face, hair, build only\n"
                            "clothing_and_style - garments and accessories only\n"
                            "setting_and_environment - location and lighting only"
                        ),
                    }
                ),
                "synthesis_mode": (
                    ["synthesize", "append"],
                    {
                        "default": "synthesize",
                        "tooltip": (
                            "synthesize (recommended):\n"
                            "  The VL model weaves descriptions into the grounded prompt\n"
                            "  as a single coherent paragraph. One extra API call.\n\n"
                            "append:\n"
                            "  Descriptions are appended below the grounded prompt.\n"
                            "  Faster, no extra API call, but less coherent."
                        ),
                    }
                ),
                "max_image_dim": ("INT", {
                    "default": 512, "min": 256, "max": 1024, "step": 128,
                    "tooltip": (
                        "Max image dimension when sending to the VL model.\n"
                        "512px is sufficient - VL models don't need full resolution\n"
                        "to understand content. Higher = slower, diminishing returns."
                    ),
                }),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")  # always re-run

    def describe_and_combine(
        self,
        grounded_prompt:   str,
        ref_image_1:       torch.Tensor,
        vl_api_url:        str = "http://localhost:30000",
        ref_image_2:       Optional[torch.Tensor] = None,
        ref_image_3:       Optional[torch.Tensor] = None,
        ref_image_4:       Optional[torch.Tensor] = None,
        model_name:        str = "",
        description_focus: str = "auto",
        synthesis_mode:    str = "synthesize",
        max_image_dim:     int = 512,
    ) -> Tuple[str, str]:

        model = model_name.strip() if model_name.strip() else _detect_model(vl_api_url)
        print(f"[EricRefDescriber] model={model}  url={vl_api_url}")
        print(f"[EricRefDescriber] focus={description_focus}  mode={synthesis_mode}")

        # Collect images
        raw_tensors = [ref_image_1, ref_image_2, ref_image_3, ref_image_4]
        pil_images: List[Image.Image] = []
        for t in raw_tensors:
            if t is None:
                break
            src = t[0] if t.dim() == 4 else t
            pil_images.append(_tensor_to_pil(src))

        print(f"[EricRefDescriber] {len(pil_images)} reference image(s) to describe")
        print(f"[EricRefDescriber] base prompt ({len(grounded_prompt.split())} words): "
              f"{grounded_prompt[:100]}...")

        # Describe each image
        desc_lines: List[str] = []
        for i, pil in enumerate(pil_images):
            print(f"[EricRefDescriber] describing ref {i+1} ({pil.size[0]}×{pil.size[1]})...")
            b64  = _pil_to_base64_jpeg(pil, max_image_dim)
            desc = _describe_image(b64, description_focus, vl_api_url, model)
            if desc:
                desc_lines.append(f"Reference {i+1}: {desc}")
                print(f"[EricRefDescriber]   → {desc[:100]}...")
            else:
                print(f"[EricRefDescriber]   → (no description returned)")

        if not desc_lines:
            print("[EricRefDescriber] WARNING: No descriptions - using grounded prompt as-is")
            return (grounded_prompt, "(no descriptions obtained)")

        descriptions_text = "\n".join(desc_lines)

        # Combine
        if synthesis_mode == "synthesize":
            print("[EricRefDescriber] Synthesizing final prompt...")
            combined = _synthesize(grounded_prompt, descriptions_text, vl_api_url, model)
            if not combined:
                print("[EricRefDescriber] Synthesis failed - falling back to append")
                combined = _APPEND_TEMPLATE.format(
                    grounded_prompt=grounded_prompt, descriptions=descriptions_text)
        else:
            combined = _APPEND_TEMPLATE.format(
                grounded_prompt=grounded_prompt, descriptions=descriptions_text)

        print(f"[EricRefDescriber] combined prompt ({len(combined.split())} words): "
              f"{combined[:120]}...")
        return (combined, descriptions_text)
