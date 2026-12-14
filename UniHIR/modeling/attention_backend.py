"""Pure-PyTorch attention kernels used by UniHIR inference.

The packed adapter keeps the model's variable-length sequence semantics while
delegating each independent sample to PyTorch SDPA.  Fused backends (Flash /
Efficient / cuDNN) are preferred and MATH is only the fallback; override with
``UNIHIR_SDPA_BACKENDS=flash,math`` etc.  The chunked path is an exact
query-axis decomposition for memory-bounded long sequences.
"""

import os
from typing import List, Optional

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


_BACKEND_ENV = "UNIHIR_SDPA_BACKENDS"
_BACKEND_NAMES = {
    "flash": SDPBackend.FLASH_ATTENTION,
    "flash_attention": SDPBackend.FLASH_ATTENTION,
    "efficient": SDPBackend.EFFICIENT_ATTENTION,
    "efficient_attention": SDPBackend.EFFICIENT_ATTENTION,
    "cudnn": SDPBackend.CUDNN_ATTENTION,
    "cudnn_attention": SDPBackend.CUDNN_ATTENTION,
    "math": SDPBackend.MATH,
}
# Fused kernels first; MATH remains the compatibility fallback. PyTorch skips
# backends that do not support the operand shapes/mask at dispatch time.
_DEFAULT_BACKENDS = [
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.MATH,
]


def sdpa_backends() -> List[SDPBackend]:
    raw = os.environ.get(_BACKEND_ENV, "").strip()
    if not raw:
        return list(_DEFAULT_BACKENDS)
    backends = []
    for name in raw.split(","):
        key = name.strip().lower()
        if not key:
            continue
        if key not in _BACKEND_NAMES:
            raise ValueError(
                f"unknown SDPA backend {name!r} in {_BACKEND_ENV}; "
                f"expected one of {sorted(_BACKEND_NAMES)}"
            )
        backends.append(_BACKEND_NAMES[key])
    if SDPBackend.MATH not in backends:
        backends.append(SDPBackend.MATH)
    return backends


def _sdpa(q, k, v, *, attn_mask=None, is_causal=False, enable_gqa=False):
    with sdpa_kernel(backends=sdpa_backends()):
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=0.0,
            is_causal=is_causal, enable_gqa=enable_gqa,
        )


def _gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    if q.shape[1] == k.shape[1]:
        return k, v, False
    if q.shape[1] % k.shape[1] != 0:
        raise ValueError(f"Q heads ({q.shape[1]}) must be divisible by KV heads ({k.shape[1]})")
    return k, v, True


def _lower_right_mask(q_len: int, k_len: int, offset: int, device: torch.device):
    key_positions = torch.arange(k_len, device=device)
    query_positions = torch.arange(offset, offset + q_len, device=device)
    return key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)


def sdpa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    query_offset: Optional[int] = None,
    query_chunk: Optional[int] = None,
):
    """Attention for ``[batch, heads, query, dim]`` tensors.

    ``query_offset`` is the global position of the first query in K/V.  It is
    required for prefix-causal rectangles and prevents the usual upper-left
    mask error when decoding against a KV prefix.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("sdpa_attention expects [B, H, T, D] tensors")
    if k.shape[-2] != v.shape[-2] or k.shape[0] != q.shape[0] or v.shape[0] != q.shape[0]:
        raise ValueError("Q/K/V batch and K/V sequence dimensions do not match")

    k, v, enable_gqa = _gqa(q, k, v)
    q_len, k_len = q.shape[-2], k.shape[-2]
    if not causal:
        query_offset = 0
    elif query_offset is None:
        query_offset = k_len - q_len

    if query_chunk is None:
        query_chunk = int(os.environ.get("UNIHIR_SDPA_QUERY_CHUNK", "0")) or q_len

    # Masked causal-prefix chunks fall back to a backend that materializes
    # attention weights per chunk; cap the chunk so a long prompt against a
    # long KV prefix cannot allocate a multi-GiB [heads, q, k] tensor.
    if causal and q_len < k_len:
        causal_chunk = int(os.environ.get("UNIHIR_SDPA_CAUSAL_CHUNK", "512"))
        query_chunk = min(query_chunk, causal_chunk)

    # Single-token decode against a KV prefix: the query is the newest token,
    # so every cached key is visible and no mask / is_causal flag is needed.
    if causal and q_len == 1 and query_offset + 1 >= k_len:
        return _sdpa(q, k, v, enable_gqa=enable_gqa)

    if query_chunk >= q_len and not (causal and q_len < k_len):
        return _sdpa(q, k, v, is_causal=causal, enable_gqa=enable_gqa)

    output = torch.empty_like(q)
    for start in range(0, q_len, query_chunk):
        end = min(start + query_chunk, q_len)
        mask = None
        if causal:
            mask = _lower_right_mask(end - start, k_len, query_offset + start, q.device)
        output[..., start:end, :] = _sdpa(
            q[..., start:end, :], k, v, attn_mask=mask, enable_gqa=enable_gqa,
        )
    return output


def packed_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    query_lens: torch.Tensor,
    key_lens: torch.Tensor,
    *,
    causal: bool,
    query_offsets: Optional[torch.Tensor] = None,
):
    """Run independent variable-length samples and restore packed order."""
    if query_lens.numel() != key_lens.numel():
        raise ValueError("query_lens and key_lens must contain the same number of samples")
    if query_offsets is None:
        query_offsets = key_lens - query_lens
    if query_offsets.numel() != query_lens.numel():
        raise ValueError("query_offsets must contain one offset per sample")

    query_chunks = q.split(query_lens.tolist())
    key_chunks = k.split(key_lens.tolist())
    value_chunks = v.split(key_lens.tolist())
    outputs = []
    for query, key, value, offset in zip(
        query_chunks, key_chunks, value_chunks, query_offsets.tolist()
    ):
        outputs.append(sdpa_attention(
            query.transpose(0, 1).unsqueeze(0),
            key.transpose(0, 1).unsqueeze(0),
            value.transpose(0, 1).unsqueeze(0),
            causal=causal,
            query_offset=offset,
        ).squeeze(0).transpose(0, 1))
    return torch.cat(outputs, dim=0)
