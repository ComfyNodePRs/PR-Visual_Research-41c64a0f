# Copyright (c) 2026 Eric Hiss. All rights reserved.
# Licensed under the terms in LICENSE.txt (CC BY-NC 4.0 / Commercial dual license).
# https://github.com/EricRollei/Eric_Visual_Research
"""
Eric Visual Research - ComfyUI Node Package

Agentic web research for image generation.
Searches the web, retrieves visual references, and writes detailed
grounded prompts. Works with any downstream model - Flux, SDXL,
Qwen-Image, or any other IMAGE/STRING consumer.

Nodes:
  Eric Gen-Searcher              - multi-hop web research agent
  Eric Reference Describer       - convert reference images to text via VL model

Requires:
  - SGLang server running Gen-Searcher-8B (see docs/SERVER_SETUP.md)
  - Serper API key (https://serper.dev - 2,500 free queries/month)
  - (Optional) Jina API key (https://jina.ai - free tier available)
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
