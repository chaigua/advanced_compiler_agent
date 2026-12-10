# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Stage 4 tuned `_make_small_batch_kernel` (drop-in re-export).

The fused small-batch stage (wrapper path: ``numel < _SMALL_NUMEL_THRESHOLD``
and ``num_experts <= _M1_MAX_EXPERTS``).  Stage A of the 950PR MoE landing plan
turned this slot into the single-block single-launch program for
``numel < 1024`` (any expert count the block can hold), which is the same
signature as the fused 32-lane stage it replaces.

The implementation is the single self-contained module next to this file; this
module exists only because the wrapper's switch block imports one factory per
module (Stage 3 package layout -- and imports the dispatch bound from here, so
the class gate and the factory cannot drift apart).
"""

from .moe_permute_align import _M1_MAX_EXPERTS, _make_small_batch_kernel

__all__ = ["_make_small_batch_kernel", "_M1_MAX_EXPERTS"]
