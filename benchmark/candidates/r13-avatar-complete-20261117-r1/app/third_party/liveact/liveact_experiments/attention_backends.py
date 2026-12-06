"""Architecture-aware attention backend selection for xFuser ring attention.

The pinned SageAttention build has a dedicated SM90 entry point, while its
public ``sageattn`` dispatcher selects the compatible kernel on SM80/86/89/120.
Keeping this decision in a pure-Python helper makes it testable without CUDA.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple


_SAGE_AUTO_CAPABILITIES = {
    (8, 0),
    (8, 6),
    (8, 9),
    (9, 0),
    (12, 0),
}


def _normalise_capability(capability: Optional[Sequence[int]]) -> Optional[Tuple[int, int]]:
    if capability is None or len(capability) < 2:
        return None
    return int(capability[0]), int(capability[1])


def select_xfuser_ring_attention_type(
    attn_types: Any,
    capability: Optional[Sequence[int]],
    *,
    sage_available: bool,
) -> Any:
    """Return an xFuser/yunchang ``AttnType`` compatible with the GPU.

    SM90 keeps LiveAct's original specialised FP8 kernel.  Other architectures
    supported by the pinned SageAttention dispatcher use ``SAGE_AUTO``; notably
    this maps SM120 to its SM120-compatible FP8 CUDA implementation.  If Sage is
    unavailable or the architecture is unknown, PyTorch Flash SDPA is used.  Its
    xFuser wrapper returns the LSE required to combine ring-attention blocks, so
    unlike the math-SDPA fallback it preserves the distributed softmax semantics.
    """

    resolved = _normalise_capability(capability)
    if sage_available and resolved == (9, 0) and hasattr(attn_types, "SAGE_FP8_SM90"):
        return attn_types.SAGE_FP8_SM90
    if (
        sage_available
        and resolved in _SAGE_AUTO_CAPABILITIES
        and hasattr(attn_types, "SAGE_AUTO")
    ):
        return attn_types.SAGE_AUTO
    if not hasattr(attn_types, "TORCH_FLASH"):
        raise RuntimeError("xFuser AttnType.TORCH_FLASH is required for the safe fallback")
    return attn_types.TORCH_FLASH


def attention_type_name(attn_type: Any) -> str:
    """Return a stable backend name for logs and provenance."""

    return str(getattr(attn_type, "value", getattr(attn_type, "name", attn_type)))
