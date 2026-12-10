"""One entry point for every supported model, and a registry to add new ones.

``meros.apply_meros(model, r)`` looks up the adapter for the model and applies it:

=================  ==========================================================================================
adapter            models
=================  ==========================================================================================
``vlm``            vision towers of Qwen3-VL, GLM-4.6V, Kimi-VL (``meros.integrations.vlm``)
``sam``            Segment Anything image encoder: official ``segment_anything`` and transformers ``SamModel``
``vitdet``         ViTMatte / ViTDet backbones in transformers (``meros.integrations.vitdet``)
``depth_pro_2``    Depth Pro 2 (``apple-aiml-research/ml-depth-pro-2``), cross-frame blocks included (``meros.integrations.depth_pro_2``)
``dinov2``         ViTs of the official DINOv2 code: DINOv2 (torch.hub), Depth Anything V2, MoGe-1/2/3 (``meros.integrations.dinov2``)
``dinov3``         official DINOv3 (``facebookresearch/dinov3``): fused RoPE + MEROS kernel
``vit``            any other ViT whose attention layers call ``scaled_dot_product_attention``: Hugging Face
                   (DINOv2, DINOv3, MAE, ViT, SigLIP / SigLIP 2, CLIP, Depth Anything, ...) and timm (DeiT III, EVA-02, ...)
=================  ==========================================================================================

New architectures are added with :func:`register_adapter`; see docs/TUTORIAL.md, "Adding a model".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from torch import nn


@dataclass(frozen=True)
class Adapter:
    """``matches(model) -> bool`` selects the adapter; ``apply(model, r, seed=..., **kwargs)`` patches the model in place
    and returns a handle with ``remove()`` (and context-manager support)."""
    name: str
    matches: Callable[[nn.Module], bool]
    apply: Callable[..., object]
    priority: int = 0
    description: str = ""


_REGISTRY: dict = {}


def register_adapter(name: str, matches: Callable[[nn.Module], bool], apply: Callable[..., object], *,
                     priority: int = 0, description: str = "", replace: bool = False) -> Adapter:
    """Register an integration. Adapters are tried in decreasing ``priority``; the generic ``vit`` adapter has
    priority 0, the built-in model-specific ones 20-30."""
    if name in _REGISTRY and not replace:
        raise ValueError(f"adapter {name!r} already registered (pass replace=True to override)")
    adapter = Adapter(name, matches, apply, priority, description)
    _REGISTRY[name] = adapter
    return adapter


def adapters() -> list:
    """Registered adapters, in the order they are tried."""
    return sorted(_REGISTRY.values(), key=lambda a: -a.priority)


def find_adapter(model: nn.Module) -> Adapter:
    for adapter in adapters():
        if adapter.matches(model):
            return adapter
    raise NotImplementedError(f"no MEROS adapter for {type(model).__name__}; see meros.adapters() and "
                              "meros.register_adapter")


def apply_meros(model: nn.Module, r: int = 8, *, seed: int = 17, adapter: Optional[str] = None, **kwargs):
    """Replace the global self-attention of ``model`` by MEROS, in place, without changing its weights.

    Args:
        model: a supported model (see the table in :mod:`meros.registry`).
        r: budget 2 / 4 / 8 (each far key sampled with probability 1/r and weighted by r); 1 keeps exact attention.
        seed: sampling seed.
        adapter: force an adapter by name instead of the automatic choice.
        **kwargs: adapter options, e.g. ``path`` (kernel path) or ``layers`` for ViTs, ``tune`` / ``graph`` for VLMs.

    Returns a handle; ``handle.remove()`` restores the original attention (also ``with meros.apply_meros(...):``).
    """
    if adapter is not None and adapter not in _REGISTRY:
        raise ValueError(f"unknown adapter {adapter!r}; registered: {[a.name for a in adapters()]}")
    chosen = _REGISTRY[adapter] if adapter is not None else find_adapter(model)
    return chosen.apply(model, r=r, seed=seed, **kwargs)


# ----------------------------------------------------------------------------------------------- built-in adapters
def _class_names(model) -> set:
    return {c.__name__ for c in type(model).__mro__}


def _is_vlm(model) -> bool:
    try:
        from .integrations.vlm import family_of
        family_of(model)
        return True
    except (ImportError, NotImplementedError):
        return False


def _is_sam(model) -> bool:
    if type(model).__module__.startswith("segment_anything") and bool(_class_names(model) & {"Sam", "ImageEncoderViT"}):
        return True
    try:
        from .integrations.sam_hf import is_hf_sam
    except ImportError:
        return False
    return is_hf_sam(model)


def _is_vitdet(model) -> bool:
    return bool(_class_names(model) & {"VitMatteForImageMatting", "VitDetBackbone", "VitDetModel"})


def _no_fast_path(kwargs, name):
    path = kwargs.pop("path", "auto")
    if path not in ("auto", "generic"):
        raise ValueError(f"the {name} integration always uses the generic kernel (relative-position bias, any head dim)")
    return kwargs


def _apply_vlm(model, r, seed, **kwargs):
    from .integrations.vlm import apply_meros_vlm
    return apply_meros_vlm(model, r=r, seed=seed, **_no_fast_path(kwargs, "VLM"))


def _apply_sam(model, r, seed, **kwargs):
    from .integrations.sam import apply_meros_sam
    return apply_meros_sam(model, r=r, seed=seed, **_no_fast_path(kwargs, "SAM"))


def _apply_vitdet(model, r, seed, **kwargs):
    from .integrations.vitdet import apply_meros_vitdet
    return apply_meros_vitdet(model, r=r, seed=seed, **_no_fast_path(kwargs, "ViTDet"))


def _apply_vit(model, r, seed, **kwargs):
    from .patch import apply_meros_vit
    return apply_meros_vit(model, r=r, seed=seed, **kwargs)


def _is_depth_pro_2(model) -> bool:
    from .integrations.depth_pro_2 import find_encoder
    return find_encoder(model) is not None


def _apply_depth_pro_2(model, r, seed, **kwargs):
    from .integrations.depth_pro_2 import apply_meros_depth_pro_2
    return apply_meros_depth_pro_2(model, r=r, seed=seed, **kwargs)


def _is_dinov2_family(model) -> bool:
    from .integrations.dinov2 import dinov2_backbones
    return bool(dinov2_backbones(model))


def _apply_dinov2(model, r, seed, **kwargs):
    from .integrations.dinov2 import apply_meros_dinov2
    return apply_meros_dinov2(model, r=r, seed=seed, **kwargs)


def _is_official_dinov3(model) -> bool:
    from .patch import _is_official_dinov3 as check
    return check(model)


def _is_vit(model) -> bool:
    from .patch import attention_modules
    return bool(attention_modules(model))


register_adapter("vlm", _is_vlm, _apply_vlm, priority=30, description="Qwen3-VL, GLM-4.6V, Kimi-VL vision towers")
register_adapter("sam", _is_sam, _apply_sam, priority=30,
                 description="Segment Anything image encoder (segment_anything, transformers SamModel)")
register_adapter("vitdet", _is_vitdet, _apply_vitdet, priority=30, description="ViTMatte / ViTDet backbones (transformers)")
register_adapter("depth_pro_2", _is_depth_pro_2, _apply_depth_pro_2, priority=30,
                 description="Depth Pro 2 (images and video streaming, cross-frame blocks included)")
register_adapter("dinov2", _is_dinov2_family, _apply_dinov2, priority=25,
                 description="official DINOv2 code: DINOv2 hub models, Depth Anything V2, MoGe-1/2/3")
register_adapter("dinov3", _is_official_dinov3, _apply_vit, priority=20, description="official DINOv3 (fused RoPE path)")
register_adapter("vit", _is_vit, _apply_vit, priority=0,
                 description="Hugging Face / timm ViTs whose attention calls scaled_dot_product_attention")

__all__ = ["apply_meros", "register_adapter", "adapters", "find_adapter", "Adapter"]
