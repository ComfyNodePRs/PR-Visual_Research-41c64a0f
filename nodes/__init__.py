# Eric Visual Research - Node Registry
# Copyright (c) 2026 Eric Hiss. All rights reserved.
# License: CC BY-NC 4.0 (non-commercial) / Commercial license — see LICENSE.txt
# Repository: https://github.com/EricRollei/Visual_Research

from .eric_gen_searcher_node import EricGenSearcherNode
from .eric_reference_describer import EricReferenceDescriber

NODE_CLASS_MAPPINGS = {
    "Eric Gen-Searcher":         EricGenSearcherNode,
    "Eric Reference Describer":  EricReferenceDescriber,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Eric Gen-Searcher":         "Eric Gen-Searcher (Grounded Research)",
    "Eric Reference Describer":  "Eric Reference Describer (VL→Text)",
}
