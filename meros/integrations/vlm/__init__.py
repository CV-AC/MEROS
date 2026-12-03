"""MEROS inside the vision towers of high-resolution VLMs.

Only the vision encoder's global self-attention is replaced; the language model is untouched. Families (transformers
5.19) and the path each one uses:

* ``qwen3_vl``: Qwen3-VL-4B/8B. Vision forward with one merge->raster
  permutation per encoder call; optional CUDA graph of the block stack.
* ``glm4v``: GLM-4.6V-Flash. Registered attention function with a per-layer raster remap.
* ``kimi_vl``: Kimi-VL-A3B (remote code, load with :func:`load_kimi_vl`). Per-layer entries of the remote attention table.

Usage::

    from meros.integrations.vlm import apply_meros_vlm, build_inputs
    inputs, info = build_inputs(model, processor, image, prompt)          # pads / resizes to 16x16-patch tiles
    with apply_meros_vlm(model, r=8):                                     # or h = apply_meros_vlm(...); h.remove()
        out = model.generate(**inputs, max_new_tokens=64)

Constraints: image sides multiples of 16 * patch_size px (256 px for Qwen3-VL, 224 px otherwise; ``build_inputs`` pads
with the processor's mean colour), images only (no video), one image size per encoder call (Qwen3-VL also packs several
sizes). For large images build the index table once: ``python -m meros.integrations.vlm.index_table``.
"""
from __future__ import annotations

import importlib

from ._common import TESTED_TRANSFORMERS, VisionMerosHandle, prepare_image, target_size
from .glm4v import Glm4vHandle, apply_meros_glm4v
from .kimi_vl import KimiVLHandle, apply_meros_kimi_vl, load_kimi_vl
from .qwen3_vl import Qwen3VLHandle, apply_meros_qwen3_vl

_APPLY = {"qwen3_vl": apply_meros_qwen3_vl, "glm4v": apply_meros_glm4v, "kimi_vl": apply_meros_kimi_vl}


def __getattr__(name):
    if name == "index_table":        # imported lazily so that `python -m meros.integrations.vlm.index_table` runs cleanly
        return importlib.import_module(".index_table", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def family_of(model) -> str:
    """'qwen3_vl' | 'glm4v' | 'kimi_vl' from the model class (ForConditionalGeneration or base model)."""
    name = type(model).__name__
    if name.startswith("Qwen3VL"):
        return "qwen3_vl"
    if name.startswith("Glm4v") and not name.startswith("Glm4vMoe"):
        return "glm4v"
    if name.startswith("KimiVL"):
        return "kimi_vl"
    raise NotImplementedError(f"no MEROS VLM integration for {name}; supported: Qwen3-VL, GLM-4.6V (glm4v), Kimi-VL")


def apply_meros_vlm(model, r=8, seed: int = 17, **kwargs) -> VisionMerosHandle:
    """Dispatch on the model class. ``r``: 2 / 4 / 8 or {layer: r}; ``seed``: sampling seed.
    Keyword options: ``layers`` (subset of blocks), ``tune`` (per-shape launch-config sweep), ``graph`` (Qwen3-VL only:
    CUDA graph of the block stack), ``allow_untested_transformers``."""
    fam = family_of(model)
    if "graph" in kwargs and fam != "qwen3_vl":
        if kwargs.pop("graph"):
            raise ValueError(f"graph=True is only available for Qwen3-VL (the {fam} integration runs eager)")
    return _APPLY[fam](model, r=r, seed=seed, **kwargs)


def build_inputs(model, processor, image, prompt: str, mp=None, device="cuda"):
    """Family-specific processor inputs. ``mp``: "native" (pad to 16x16-patch tiles) or a number (resize to at most
    mp * 2^20 px); default "native", 4 for Kimi-VL. Returns (inputs, info)."""
    from . import glm4v, kimi_vl, qwen3_vl
    fam = family_of(model)
    mod = dict(qwen3_vl=qwen3_vl, glm4v=glm4v, kimi_vl=kimi_vl)[fam]
    if mp is None:
        mp = 4.0 if fam == "kimi_vl" else "native"
    return mod.build_inputs(processor, image, prompt, mp=mp, device=device)


__all__ = ["apply_meros_vlm", "apply_meros_qwen3_vl", "apply_meros_glm4v", "apply_meros_kimi_vl",
           "load_kimi_vl", "build_inputs", "family_of", "prepare_image", "target_size", "VisionMerosHandle",
           "Qwen3VLHandle", "Glm4vHandle", "KimiVLHandle", "TESTED_TRANSFORMERS"]
