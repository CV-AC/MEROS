"""MEROS: training-free, unbiased acceleration of global self-attention in pretrained vision transformers.

Each patch query attends exactly to its 16x16-patch window and to the global (CLS / register) tokens; the rest of the
image (the far field) is read through a fixed stratified sample -- center-reflected key pairs in every 4x4 cell, each key
kept with probability 1/r and weighted by r -- under one softmax. The sample is input-independent, so all queries of a
window share it and every window is one dense attention pass.

Quick start::

    import meros
    handle = meros.apply_meros(model, r=8)          # DINOv3, HF / timm ViTs, SAM, ViTMatte, VLMs; in place, no retraining
    y = model(x)                                    # x: [B, 3, H, W], H and W multiples of 16 * patch size

    out = meros.meros_attention(q, k, v, grid=(rows, cols), num_special=5, layer=0, r=8)   # functional operator
"""
from .graph import CUDAGraphRunner, capture
from .indices import index_sha256, make_indices, validate_indices, window_order
from .op import ALL_PATHS, FAST_PATHS, MerosOp, candidate_paths, chosen_paths, meros_attention, path_selection_report, reset
from .registry import adapters, apply_meros, find_adapter, register_adapter
from .patch import MerosHandle, apply_meros_vit, attention_modules, pad_to_multiple
from .reference import dense_fp64_reference, meros_attention_reference

__version__ = "1.0.0"

__all__ = [
    "apply_meros", "register_adapter", "adapters", "find_adapter",
    "apply_meros_vit", "MerosHandle", "pad_to_multiple", "attention_modules",
    "MerosOp", "meros_attention", "candidate_paths", "chosen_paths", "path_selection_report", "reset",
    "FAST_PATHS", "ALL_PATHS",
    "meros_attention_reference", "dense_fp64_reference",
    "make_indices", "validate_indices", "window_order", "index_sha256",
    "CUDAGraphRunner", "capture",
]
