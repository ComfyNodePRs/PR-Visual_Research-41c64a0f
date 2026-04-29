# Eric Visual Research - Node Package
# Copyright (c) 2026 Eric Hiss. All rights reserved.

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
