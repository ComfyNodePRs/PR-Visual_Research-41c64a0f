# Eric Visual Research - Eric Gen-Searcher Node
# Copyright (c) 2026 Eric Hiss. All rights reserved.
# License: CC BY-NC 4.0 (non-commercial) / Commercial license - see LICENSE.txt
# Repository: https://github.com/EricRollei/Visual_Research
#
# Third-party acknowledgements:
#   Gen-Searcher-8B     Fine-tuned Qwen3-VL-8B; served via SGLang
#   Qwen3-VL-8B         Alibaba Cloud / Qwen Team  (Apache 2.0)
#   SGLang              LMSYS / SGLang Team         (Apache 2.0)
#   Serper Search API   https://serper.dev
#   Jina AI Reader      https://jina.ai/reader/
#   gallery-dl          Mike Fährmann               (GPL-2.0, external binary)
#   PyTorch             Meta / PyTorch contributors  (BSD 3-Clause)
#   Pillow              Jeffrey A. Clark et al.      (HPND)
"""
Eric Gen-Searcher Node
Agentic web research for grounded image generation using Gen-Searcher-8B.

Platform-agnostic: outputs STRING (grounded prompt) and IMAGE (reference images).
Works with any downstream generation model - Flux, SDXL, Qwen-Image, etc.

Two-field mode (recommended):
  base_prompt  - creative/compositional direction ("dramatic low-angle portrait...")
  search_query - specific subject to research visually ("Zendaya Challengers outfit")

The agent uses search_query for targeted web/image searches, then writes a final
prompt that fulfills base_prompt enriched with the visual details it discovered.

Author: Eric Hiss (GitHub: EricRollei)
"""

import configparser
import glob
import io
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
#  Constants
# ---------------------------------------------------------------------------

_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_PATH  = _PACKAGE_ROOT / "api_keys.ini"
_REF_MAX_DIM  = 768
_CANDIDATE_MULTIPLIER = 3


def _find_gallery_dl() -> Tuple[str, str]:
    """Find gallery-dl executable and config from common install locations."""
    if _CONFIG_PATH.exists():
        cfg = configparser.ConfigParser()
        cfg.read(str(_CONFIG_PATH), encoding="utf-8")
        exe  = cfg.get("gallery_dl", "exe",    fallback="").strip()
        conf = cfg.get("gallery_dl", "config", fallback="").strip()
        if exe and os.path.exists(exe):
            return exe, conf

    candidates_exe = [
        r"A:\Comfy25\ComfyUI_windows_portable\python_embeded\Scripts\gallery-dl.exe",
        r"A:\Comfy_Dec\python_embeded\Scripts\gallery-dl.exe",
        os.path.join(os.environ.get("APPDATA", ""), "Python", "Scripts", "gallery-dl.exe"),
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Python",
                     "Python312", "Scripts", "gallery-dl.exe"),
        shutil.which("gallery-dl") or "",
    ]
    candidates_conf = [
        r"A:\Comfy25\ComfyUI_windows_portable\ComfyUI\custom_nodes\download_tools\configs\gallery-dl.conf",
        os.path.join(os.path.expanduser("~"), ".config", "gallery-dl", "config.json"),
        os.path.join(os.path.expanduser("~"), "gallery-dl.conf"),
    ]
    exe  = next((p for p in candidates_exe  if p and os.path.exists(p)), "")
    conf = next((p for p in candidates_conf if p and os.path.exists(p)), "")
    return exe, conf


_GALLERY_DL_EXE, _GALLERY_DL_CONF = _find_gallery_dl()

# ---------------------------------------------------------------------------
#  Domain classification
# ---------------------------------------------------------------------------

_BLOCKED_CDN_DOMAINS = {
    "lookaside.instagram.com", "lookaside.fbsbx.com", "lookaside.facebook.com",
    "scontent.fbcdn.net", "scontent.instagram.com",
    "external.fwfw1-1.fna.fbcdn.net", "external.fwfw1-2.fna.fbcdn.net",
    "t.co",
}
_GALLERY_DL_PAGE_DOMAINS = {
    "instagram.com", "www.instagram.com",
    "twitter.com", "www.twitter.com", "x.com", "www.x.com",
    "pinterest.com", "www.pinterest.com", "pin.it",
    "500px.com", "www.500px.com",
    "flickr.com", "www.flickr.com",
    "deviantart.com", "www.deviantart.com",
    "bsky.app", "bluesky.com",
    "reddit.com", "www.reddit.com", "old.reddit.com",
    "tiktok.com", "www.tiktok.com", "vm.tiktok.com",
    "facebook.com", "www.facebook.com", "fb.com",
    "tumblr.com", "www.tumblr.com",
}
_INSTAGRAM_DOMAINS = {"instagram.com", "www.instagram.com"}
_FACEBOOK_DOMAINS  = {
    "facebook.com", "www.facebook.com", "fb.com",
    "lookaside.fbsbx.com", "lookaside.facebook.com", "scontent.fbcdn.net",
}


def _domain_of(url: str) -> str:
    try:
        from urllib.parse import urlparse
        return urlparse(url).netloc.lower()
    except Exception:
        return ""


def _matches_domain_set(url: str, domain_set: set) -> bool:
    host = _domain_of(url)
    return any(host == d or host.endswith("." + d) for d in domain_set)


def _is_blocked_cdn(url: str) -> bool:
    return _matches_domain_set(url, _BLOCKED_CDN_DOMAINS)


def _is_gallery_dl_page(url: str) -> bool:
    return _matches_domain_set(url, _GALLERY_DL_PAGE_DOMAINS)


# ---------------------------------------------------------------------------
#  System prompt
# ---------------------------------------------------------------------------

_GEN_SEARCHER_SYSTEM = """You are Gen-Searcher, an expert AI assistant for knowledge-grounded image generation. Your task is to research visual references and write a final detailed image generation prompt.

You have access to three tools:
- search(query): Search the web for text information
- image_search(query): Search for reference images of a subject
- browse(url): Read the full content of a web page

## Input Formats

You may receive ONE of two formats:

FORMAT A - Single prompt (research AND generate from the same text):
  The user's full prompt. Extract searchable visual subjects and research them.

FORMAT B - Separated fields (best results):
  SEARCH QUERY: <specific subject/terms to research visually>
  BASE PROMPT: <the creative/compositional direction for the final image>

  When FORMAT B is used:
  - Use the SEARCH QUERY terms for ALL your web and image searches
  - The SEARCH QUERY is specific and visual - trust it for search terms
  - The BASE PROMPT describes the creative intent: lighting, mood, composition,
    style, camera angle, narrative context
  - Your final prompt must FULFILL the BASE PROMPT, ENRICHED with the
    accurate visual details you discovered by researching the SEARCH QUERY

## Research Strategy
- Aim for 3-6 searches - enough to be thorough, not exhaustive
- Prioritize visual details: colors, textures, shapes, proportions, distinctive features
- For FORMAT B: focus searches tightly on the SEARCH QUERY subject
- Stop when you have enough visual information to write a complete description

## CRITICAL - Final Output Format
When you have enough information, output ONLY a single paragraph of descriptive text.
- NO bullet points, NO lists, NO analysis, NO reasoning
- NO phrases like "I will...", "From my analysis...", "The user wants..."
- Just one flowing paragraph describing exactly what to generate
- Must be 150-300 words of vivid visual description
- Start directly with the subject, style, lighting, etc.
- For FORMAT B: weave BASE PROMPT's creative direction with the visual
  details you discovered through the SEARCH QUERY research

Example of correct output:
"A cinematic portrait of a young woman with long dark braided hair, wearing an oversized magenta Adidas hoodie with white logo detailing on the hood panels, standing on a red clay tennis court. The hoodie features drawstring closures and a relaxed athletic fit. She wears white tennis shorts and clean white sneakers. Soft afternoon light falls from the left, casting gentle shadows. The background shows blurred court lines and a net. Shot at eye level with a medium telephoto perspective, shallow depth of field. Photorealistic, high detail."

Do not explain your research. Do not list what you found. Just write the prompt."""


# ---------------------------------------------------------------------------
#  Analysis output detection + cleanup
# ---------------------------------------------------------------------------

_ANALYSIS_MARKERS = [
    "from my analysis", "from the search results", "i have gathered",
    "i will describe", "i will focus", "i will make", "i will create",
    "i will combine", "the user asks", "the user wants",
    "i have enough information", "based on the search",
    "based on the images", "based on the results", "let me ", "to summarize",
]


def _is_analysis_output(text: str) -> bool:
    lower = text.lower()
    if text.count("\n-") + text.count("\n*") + text.count("\n*") >= 3:
        return True
    return any(m in lower for m in _ANALYSIS_MARKERS)


def _cleanup_prompt(raw_output: str, api_url: str, model: str, messages: list) -> str:
    print("[EricGenSearcher] Analysis output detected - requesting clean prompt...")
    cleanup_messages = messages + [{
        "role": "user",
        "content": (
            "Your previous response contained analysis and bullet points. "
            "Now write ONLY the final image generation prompt - a single flowing paragraph "
            "of 150-300 words describing exactly what to generate. "
            "No bullets, no analysis, no 'I will...', no explanations. "
            "Start directly with the subject description."
        ),
    }]
    try:
        response = _chat_completion(api_url, cleanup_messages, None, model, max_tokens=1024)
        cleaned  = response["choices"][0]["message"].get("content", "").strip()
        cleaned  = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
        if cleaned and not _is_analysis_output(cleaned):
            print(f"[EricGenSearcher] Cleanup succeeded ({len(cleaned.split())} words)")
            return cleaned
    except Exception as e:
        print(f"[EricGenSearcher] Cleanup call failed: {e}")
    return raw_output


# ---------------------------------------------------------------------------
#  API key resolution - env vars > api_keys.ini
# ---------------------------------------------------------------------------

def _resolve_api_key(service: str) -> str:
    env_map = {
        "serper":   ["SERPER_API_KEY"],
        "jina":     ["JINA_API_KEY"],
        "deepseek": ["DEEPSEEK_API_KEY"],
        "openai":   ["OPENAI_API_KEY"],
    }
    for env_name in env_map.get(service, [f"{service.upper()}_API_KEY"]):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    if _CONFIG_PATH.exists():
        cfg = configparser.ConfigParser()
        cfg.read(str(_CONFIG_PATH), encoding="utf-8")
        if cfg.has_section("api_keys"):
            val = cfg.get("api_keys", service, fallback="").strip()
            if val:
                return val
    return ""


# ---------------------------------------------------------------------------
#  Tool implementations
# ---------------------------------------------------------------------------

def _serper_search(query: str, api_key: str, num_results: int = 5) -> str:
    if not api_key:
        return f"[search unavailable: no Serper API key]\nQuery: {query}"
    url  = "https://google.serper.dev/search"
    body = json.dumps({"q": query, "num": num_results}).encode()
    req  = urllib.request.Request(
        url, data=body,
        headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read())
    except Exception as e:
        return f"[search error: {e}]"
    parts = [
        f"**{i.get('title','')}**\n{i.get('snippet','')}\nURL: {i.get('link','')}"
        for i in data.get("organic", [])[:num_results]
    ]
    return "\n\n".join(parts) if parts else "[no search results]"


def _serper_image_search(query: str, api_key: str, num_results: int = 10) -> Tuple[str, List[Dict]]:
    if not api_key:
        return "[image_search unavailable: no Serper API key]", []
    url  = "https://google.serper.dev/images"
    body = json.dumps({"q": query, "num": num_results}).encode()
    req  = urllib.request.Request(
        url, data=body,
        headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read())
    except Exception as e:
        return f"[image_search error: {e}]", []
    images  = data.get("images", [])[:num_results]
    entries = [
        {"img": img.get("imageUrl", ""), "page": img.get("link", "")}
        for img in images if img.get("imageUrl")
    ]
    lines = [f"- {img.get('title','')}: {img.get('imageUrl','')}" for img in images]
    return f"Found {len(entries)} images for '{query}':\n" + "\n".join(lines), entries


def _jina_browse(url: str, api_key: str = "") -> str:
    jina_url = f"https://r.jina.ai/{url}"
    headers  = {"Accept": "text/plain"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(jina_url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            content = r.read().decode("utf-8", errors="replace")
        return content[:4000] + "\n[... truncated ...]" if len(content) > 4000 else content
    except Exception as e:
        return f"[browse error for {url}: {e}]"


# ---------------------------------------------------------------------------
#  Image download - direct + gallery-dl fallback
# ---------------------------------------------------------------------------

def _download_direct(url: str, timeout: int = 10) -> Optional[Image.Image]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return Image.open(io.BytesIO(r.read())).convert("RGB")
    except Exception as e:
        print(f"[EricGenSearcher] Direct download failed {url[:80]}: {e}")
        return None


def _download_with_gallery_dl(page_url: str, timeout: int = 45) -> Optional[Image.Image]:
    if not _GALLERY_DL_EXE or not os.path.exists(_GALLERY_DL_EXE):
        return None
    tmp_dir = tempfile.mkdtemp(prefix="gensearch_")
    try:
        cmd = [_GALLERY_DL_EXE, "--dest", tmp_dir, "--range", "1", "--no-skip", page_url]
        if _GALLERY_DL_CONF and os.path.exists(_GALLERY_DL_CONF):
            cmd = [_GALLERY_DL_EXE, "--config", _GALLERY_DL_CONF,
                   "--dest", tmp_dir, "--range", "1", "--no-skip", page_url]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        found = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.gif", "*.avif"):
            found.extend(glob.glob(os.path.join(tmp_dir, "**", ext), recursive=True))
        if found:
            found.sort(key=os.path.getmtime)
            img = Image.open(found[0]).convert("RGB")
            print(f"[EricGenSearcher] gallery-dl ✓ {os.path.basename(found[0])} "
                  f"({img.size[0]}×{img.size[1]})")
            return img
        stderr = result.stderr.strip()[:120] if result.stderr else ""
        print(f"[EricGenSearcher] gallery-dl: no images from {page_url[:60]}"
              f"{' - ' + stderr if stderr else ''}")
    except subprocess.TimeoutExpired:
        print(f"[EricGenSearcher] gallery-dl timeout ({timeout}s)")
    except Exception as e:
        print(f"[EricGenSearcher] gallery-dl exception: {e}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return None


def _download_smart(
    entry: Dict,
    use_instagram: bool = False,
    use_facebook:  bool = False,
) -> Optional[Image.Image]:
    img_url  = entry.get("img",  "")
    page_url = entry.get("page", "")
    check_url = page_url or img_url
    if check_url:
        if not use_instagram and _matches_domain_set(check_url, _INSTAGRAM_DOMAINS):
            print(f"[EricGenSearcher] Skipping Instagram (disabled)")
            return None
        if not use_facebook and _matches_domain_set(check_url, _FACEBOOK_DOMAINS):
            print(f"[EricGenSearcher] Skipping Facebook (disabled)")
            return None
    if img_url and not _is_blocked_cdn(img_url):
        img = _download_direct(img_url)
        if img:
            return img
    if page_url and _is_gallery_dl_page(page_url):
        img = _download_with_gallery_dl(page_url)
        if img:
            return img
    if img_url and _is_blocked_cdn(img_url):
        img = _download_direct(img_url)
        if img:
            return img
    return None


# ---------------------------------------------------------------------------
#  Low-level API call (stdlib only - no requests dependency)
# ---------------------------------------------------------------------------

def _chat_completion(
    api_url: str, messages: list, tools: Optional[list], model: str,
    api_key: str = "", timeout: int = 120, max_tokens: int = 2048,
) -> dict:
    url = api_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url.rstrip("/v1").rstrip("/") + "/v1/chat/completions"
    payload: dict = {"model": model, "messages": messages,
                     "max_tokens": max_tokens, "stream": False}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"API error {e.code}: {e.read().decode()[:400]}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Cannot connect to Gen-Searcher server at {api_url}.\n"
            f"Is SGLang running? See docs/SERVER_SETUP.md\n"
            f"Error: {e.reason}"
        ) from e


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
#  Inline tool call parser (fallback for Qwen3 <tool_call> format)
# ---------------------------------------------------------------------------

def _parse_inline_tool_calls(content: str) -> list:
    tool_calls = []
    for i, match in enumerate(re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", content, re.DOTALL)):
        try:
            data = json.loads(match.strip())
            name = data.get("name", "")
            if not name:
                continue
            tool_calls.append({
                "id": f"inline_{i}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(data.get("arguments", {}))},
            })
            print(f"[EricGenSearcher] Inline tool call: {name}({data.get('arguments',{})})")
        except json.JSONDecodeError:
            pass
    return tool_calls


# ---------------------------------------------------------------------------
#  Tool definitions
# ---------------------------------------------------------------------------

_TOOLS = [
    {"type": "function", "function": {
        "name": "search",
        "description": "Search the web for text information about a topic, person, place, object, or event.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    }},
    {"type": "function", "function": {
        "name": "image_search",
        "description": "Search for reference images. Returns image URLs showing what the subject looks like.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    }},
    {"type": "function", "function": {
        "name": "browse",
        "description": "Read the full content of a web page URL for detailed visual information.",
        "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]},
    }},
]


# ---------------------------------------------------------------------------
#  Execute a single tool call
# ---------------------------------------------------------------------------

def _execute_tool(fn_name, fn_args, serper_key, jina_key,
                  enable_browse, log_lines, image_entries, max_candidates) -> str:
    if fn_name == "search":
        q = fn_args.get("query", "")
        log_lines.append(f"[search] {q}")
        print(f"[EricGenSearcher] search: {q}")
        return _serper_search(q, serper_key)
    elif fn_name == "image_search":
        q = fn_args.get("query", "")
        log_lines.append(f"[image_search] {q}")
        print(f"[EricGenSearcher] image_search: {q}")
        summary, entries = _serper_image_search(q, serper_key)
        existing = {e["img"] for e in image_entries}
        for entry in entries:
            if len(image_entries) >= max_candidates:
                break
            if entry["img"] and entry["img"] not in existing:
                image_entries.append(entry)
                existing.add(entry["img"])
        return summary
    elif fn_name == "browse":
        url = fn_args.get("url", "")
        if enable_browse:
            log_lines.append(f"[browse] {url}")
            print(f"[EricGenSearcher] browse: {url}")
            return _jina_browse(url, jina_key)
        log_lines.append(f"[browse skipped] {url}")
        return "[browse disabled]"
    return f"[unknown tool: {fn_name}]"


# ---------------------------------------------------------------------------
#  Build user message - handles single-prompt and two-field formats
# ---------------------------------------------------------------------------

def _build_user_message(base_prompt: str, search_query: str) -> str:
    """Construct the user message for the agent.

    Two-field format (FORMAT B) when search_query is provided:
      Separates the visual search subject from the creative direction,
      giving the model clear guidance on what to search for vs what to
      generate. Produces better-targeted image searches and more accurate
      visual descriptions than prompting with a combined creative prompt.

    Single-prompt format (FORMAT A) when search_query is blank:
      Original behaviour - agent extracts its own search terms from the prompt.
    """
    sq = search_query.strip()
    bp = base_prompt.strip()

    if sq:
        return (
            f"SEARCH QUERY (use these specific terms for your web and image searches):\n"
            f"{sq}\n\n"
            f"BASE PROMPT (the creative/compositional direction for the final image):\n"
            f"{bp}\n\n"
            f"Research the SEARCH QUERY to discover accurate visual details and find "
            f"reference images. Then write a final image generation prompt that fulfills "
            f"the BASE PROMPT, enriched with the visual details you discovered."
        )
    else:
        return bp


# ---------------------------------------------------------------------------
#  Agent loop
# ---------------------------------------------------------------------------

def _run_agent_loop(
    base_prompt:    str,
    search_query:   str,
    api_url:        str,
    model:          str,
    serper_key:     str,
    jina_key:       str,
    max_hops:       int  = 8,
    enable_browse:  bool = True,
    max_ref_images: int  = 4,
) -> Tuple[str, List[Dict], str]:
    """Multi-hop research loop.

    Returns (grounded_prompt, image_entries, search_log).
    Uses search_query for targeted searches when provided.
    """
    max_candidates = max_ref_images * _CANDIDATE_MULTIPLIER

    user_message = _build_user_message(base_prompt, search_query)

    messages = [
        {"role": "system", "content": _GEN_SEARCHER_SYSTEM},
        {"role": "user",   "content": user_message},
    ]
    image_entries: List[Dict] = []
    log_lines:     List[str]  = []
    hops     = 0
    grounded = base_prompt  # safe fallback

    while hops < max_hops:
        response   = _chat_completion(api_url, messages, _TOOLS, model, max_tokens=2048)
        choice     = response["choices"][0]
        message    = choice["message"]
        content    = (message.get("content") or "").strip()
        tool_calls = message.get("tool_calls") or []
        if not tool_calls and content:
            tool_calls = _parse_inline_tool_calls(content)

        if not tool_calls:
            grounded = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
            grounded = re.sub(r"<tool_call>.*", "", grounded, flags=re.DOTALL).strip()
            if not grounded:
                grounded = base_prompt
            if _is_analysis_output(grounded):
                grounded = _cleanup_prompt(grounded, api_url, model, messages + [message])
            break

        messages.append(message)
        using_inline = (message.get("tool_calls") is None and bool(tool_calls))

        for tc in tool_calls:
            fn_name = tc["function"]["name"]
            try:
                fn_args = json.loads(tc["function"].get("arguments", "{}"))
            except json.JSONDecodeError:
                fn_args = {}
            result = _execute_tool(fn_name, fn_args, serper_key, jina_key,
                                   enable_browse, log_lines, image_entries, max_candidates)
            if using_inline:
                messages.append({"role": "user", "content": f"<tool_response>\n{result}\n</tool_response>"})
            else:
                messages.append({"role": "tool", "tool_call_id": tc.get("id", f"c{hops}"), "content": result})
        hops += 1

    else:
        print(f"[EricGenSearcher] max_hops={max_hops} reached, requesting final prompt")
        messages.append({
            "role": "user",
            "content": (
                "You have gathered enough information. Write ONLY the final image generation "
                "prompt now - a single paragraph of 150-300 words. No bullets, no analysis, "
                "no explanations. Start with the subject."
            ),
        })
        resp     = _chat_completion(api_url, messages, None, model, max_tokens=1024)
        content  = resp["choices"][0]["message"].get("content", "").strip()
        grounded = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip() or base_prompt
        if _is_analysis_output(grounded):
            grounded = _cleanup_prompt(grounded, api_url, model, messages)

    search_log = "\n".join(log_lines) if log_lines else "(no searches performed)"
    print(f"[EricGenSearcher] Done. {hops} hop(s), {len(image_entries)} candidates")
    print(f"[EricGenSearcher] Prompt ({len(grounded.split())} words): {grounded[:120]}...")
    return grounded, image_entries, search_log


# ---------------------------------------------------------------------------
#  Image helpers - aspect-ratio preserving, no external dependencies
# ---------------------------------------------------------------------------

def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    import numpy as np
    return torch.from_numpy(np.array(img).astype(np.float32) / 255.0)


def _resize_preserve_aspect(img: Image.Image, max_dim: int = _REF_MAX_DIM) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_dim:
        nw = max(32, (w // 32) * 32)
        nh = max(32, (h // 32) * 32)
        return img if (nw == w and nh == h) else img.resize((nw, nh), Image.LANCZOS)
    if w >= h:
        nw, nh = max_dim, max(32, int(h * max_dim / w))
    else:
        nh, nw = max_dim, max(32, int(w * max_dim / h))
    nw = max(32, (nw // 32) * 32)
    nh = max(32, (nh // 32) * 32)
    return img.resize((nw, nh), Image.LANCZOS)


def _pad_to_size(tensor: torch.Tensor, th: int, tw: int) -> torch.Tensor:
    h, w, c = tensor.shape
    if h == th and w == tw:
        return tensor
    padded = torch.zeros(th, tw, c, dtype=tensor.dtype)
    t, l = (th - h) // 2, (tw - w) // 2
    padded[t:t+h, l:l+w, :] = tensor
    return padded


def _build_reference_batch(tensors: List[torch.Tensor]) -> torch.Tensor:
    if not tensors:
        return torch.ones(1, _REF_MAX_DIM, _REF_MAX_DIM, 3) * 0.5
    mh = max(t.shape[1] for t in tensors)
    mw = max(t.shape[2] for t in tensors)
    return torch.cat([_pad_to_size(t[0], mh, mw).unsqueeze(0) for t in tensors], dim=0)


# ---------------------------------------------------------------------------
#  ComfyUI Node
# ---------------------------------------------------------------------------

class EricGenSearcherNode:
    """
    Agentic web research for grounded image generation.

    TWO-FIELD MODE (recommended):
      search_query - specific subject to research visually
                     e.g. "Zendaya Challengers movie tennis outfit"
      base_prompt  - creative/compositional direction
                     e.g. "dramatic low-angle portrait, golden hour, fashion photography"

      The agent searches for search_query to get accurate visual details,
      then writes a prompt that fulfills base_prompt enriched with those details.
      Better image searches + better final prompt than single-field mode.

    SINGLE-FIELD MODE (backward compatible):
      Leave search_query blank. The agent extracts its own search terms
      from base_prompt. Same as previous behaviour.

    PLATFORM AGNOSTIC - outputs wire into any generation node:
      grounded_prompt → any STRING prompt input (Flux, SDXL, Qwen-Image, etc.)
      ref_image_1..4  → any IMAGE input or Eric Reference Describer
      reference_images → batch IMAGE tensor
    """

    CATEGORY     = "Eric/VisualResearch"
    FUNCTION     = "research"
    RETURN_TYPES = ("STRING", "IMAGE", "STRING", "IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("grounded_prompt", "reference_images", "search_log",
                    "ref_image_1", "ref_image_2", "ref_image_3", "ref_image_4")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_prompt": ("STRING", {
                    "multiline": True,
                    "default":   "",
                    "tooltip":   (
                        "The creative/compositional direction for the final image.\n"
                        "Describe mood, lighting, style, camera angle, narrative.\n"
                        "Examples:\n"
                        "  'dramatic low-angle portrait, golden hour, shallow depth of field'\n"
                        "  'fashion editorial, studio lighting, minimalist background'\n\n"
                        "If search_query is blank, this is also used as the search prompt\n"
                        "(original single-field behaviour)."
                    ),
                }),
                "agent_api_url": ("STRING", {
                    "default": "http://localhost:30000",
                    "tooltip": (
                        "URL of the running SGLang server.\n"
                        "See docs/SERVER_SETUP.md for setup instructions."
                    ),
                }),
            },
            "optional": {
                "search_query": ("STRING", {
                    "multiline": False,
                    "default":   "",
                    "tooltip":   (
                        "Specific subject/terms to search for visually (recommended).\n"
                        "Keep this focused and visual - it drives the web and image searches.\n"
                        "Examples:\n"
                        "  'Zendaya Challengers movie tennis outfit'\n"
                        "  'Stephen Miller politician appearance'\n"
                        "  'Ferrari SF-23 F1 car cockpit interior'\n"
                        "  'Art Deco architecture New York Chrysler building'\n\n"
                        "Leave blank to use base_prompt for searches (original behaviour)."
                    ),
                }),
                "model_name": ("STRING", {
                    "default": "",
                    "tooltip": "Model name override. Leave blank to auto-detect.",
                }),
                "max_hops": ("INT", {
                    "default": 8, "min": 1, "max": 20, "step": 1,
                    "tooltip": "Maximum search iterations. 6-10 is typical.",
                }),
                "ref_image_count": ("INT", {
                    "default": 4, "min": 1, "max": 4, "step": 1,
                    "tooltip": "Number of reference images to download (1-4).",
                }),
                "enable_browse": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Allow reading full web pages via Jina. Disable for faster runs.",
                }),
                "fallback_on_error": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Return original prompt if server unreachable, rather than failing.",
                }),
                "use_instagram": ("BOOLEAN", {
                    "default": False,
                    "tooltip": (
                        "Allow gallery-dl to download from Instagram.\n"
                        "WARNING: Use only with a dedicated dummy account."
                    ),
                }),
                "use_facebook": ("BOOLEAN", {
                    "default": False,
                    "tooltip": (
                        "Allow gallery-dl to download from Facebook.\n"
                        "WARNING: Use only with a dedicated dummy account."
                    ),
                }),
            },
        }

    @classmethod
    def IS_CHANGED(cls, base_prompt, search_query="", **kwargs):
        return float("nan")  # always re-run

    def research(
        self,
        base_prompt:       str,
        agent_api_url:     str  = "http://localhost:30000",
        search_query:      str  = "",
        model_name:        str  = "",
        max_hops:          int  = 8,
        ref_image_count:   int  = 4,
        enable_browse:     bool = True,
        fallback_on_error: bool = True,
        use_instagram:     bool = False,
        use_facebook:      bool = False,
    ):
        serper_key = _resolve_api_key("serper")
        jina_key   = _resolve_api_key("jina")
        if not serper_key:
            print(f"[EricGenSearcher] WARNING: No Serper key found.\n"
                  f"  Add to {_CONFIG_PATH}:  serper = your-key\n"
                  f"  Or set env var SERPER_API_KEY")

        model = model_name.strip() if model_name.strip() else _detect_model(agent_api_url)

        # Log which mode we're using
        sq = search_query.strip()
        if sq:
            print(f"[EricGenSearcher] TWO-FIELD MODE")
            print(f"[EricGenSearcher] search_query: {sq[:100]}")
            print(f"[EricGenSearcher] base_prompt:  {base_prompt[:100]}{'...' if len(base_prompt) > 100 else ''}")
        else:
            print(f"[EricGenSearcher] SINGLE-FIELD MODE (no search_query)")
            print(f"[EricGenSearcher] base_prompt: {base_prompt[:100]}{'...' if len(base_prompt) > 100 else ''}")

        print(f"[EricGenSearcher] model={model}  url={agent_api_url}")

        if _GALLERY_DL_EXE:
            platforms = ["Pinterest/Flickr/500px/Reddit/Twitter"]
            if use_instagram: platforms.append("Instagram ⚠")
            if use_facebook:  platforms.append("Facebook ⚠")
            print(f"[EricGenSearcher] gallery-dl: {', '.join(platforms)}")

        placeholder = torch.ones(1, _REF_MAX_DIM, _REF_MAX_DIM, 3) * 0.5

        try:
            grounded, image_entries, search_log = _run_agent_loop(
                base_prompt    = base_prompt,
                search_query   = sq,
                api_url        = agent_api_url,
                model          = model,
                serper_key     = serper_key,
                jina_key       = jina_key,
                max_hops       = max_hops,
                enable_browse  = enable_browse,
                max_ref_images = ref_image_count,
            )
        except RuntimeError as e:
            if fallback_on_error:
                print(f"[EricGenSearcher] ERROR (fallback): {e}")
                return (base_prompt, placeholder, f"ERROR: {e}",
                        placeholder, placeholder, placeholder, placeholder)
            raise

        print(f"[EricGenSearcher] {len(image_entries)} candidates, need {ref_image_count}...")
        good_images: List[torch.Tensor] = []
        for entry in image_entries:
            if len(good_images) >= ref_image_count:
                break
            img = _download_smart(entry, use_instagram=use_instagram, use_facebook=use_facebook)
            if img is not None:
                img = _resize_preserve_aspect(img, _REF_MAX_DIM)
                ar  = img.size[0] / img.size[1]
                src = "gdl" if _is_blocked_cdn(entry.get("img", "")) else "direct"
                print(f"[EricGenSearcher]   ref {len(good_images)+1}: "
                      f"{img.size[0]}×{img.size[1]} AR={ar:.2f} [{src}]")
                good_images.append(_pil_to_tensor(img).unsqueeze(0))

        print(f"[EricGenSearcher] Downloaded {len(good_images)}/{ref_image_count}")
        fill       = good_images[-1] if good_images else placeholder
        individual = good_images[:]
        while len(individual) < 4:
            individual.append(fill.clone())

        ref_tensor = _build_reference_batch(individual[:ref_image_count])
        print(f"[EricGenSearcher] batch shape: {ref_tensor.shape}")

        return (grounded, ref_tensor, search_log,
                individual[0], individual[1], individual[2], individual[3])
