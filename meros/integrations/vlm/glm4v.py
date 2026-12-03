"""MEROS in the GLM-4.6V vision tower (transformers ``glm4v``: GLM-4.6V-Flash).

Vision tower: 24 global blocks, 12 heads x 128, patch 14, 2x2 merge (Conv2d downsample) + merger; learned 24x24 position
table resampled per image + 2D RoPE. Tokens are in merge-block order. The blocks call transformers'
``ALL_ATTENTION_FUNCTIONS`` once per image segment, so MEROS is registered as an attention function: each replaced block
maps its segment to raster order, runs MEROS and maps the output back. Image sides must be multiples of 16 * 14 = 224 px;
one image size per encoder call.
"""
from __future__ import annotations

from ._common import AttnFunctionHandle, chat_text as _chat_text, check_transformers, find_visual, grid_inputs, \
    resolve_r_of_layer

PATCH = 14


class Glm4vHandle(AttnFunctionHandle):
    """Returned by :func:`apply_meros_glm4v`."""

    family = "glm4v"


def apply_meros_glm4v(model, r=8, seed: int = 17, *, layers=None, tune: bool = False,
                      allow_untested_transformers: bool = False) -> Glm4vHandle:
    """Replace the attention of every GLM-4V vision block (or ``layers``; ``r`` may be a {layer: r} dict) by MEROS."""
    check_transformers(allow_untested_transformers)
    v = find_visual(model, "downsample")
    rl = resolve_r_of_layer(len(v.blocks), r, layers)
    return Glm4vHandle(v, list(v.blocks), rl, seed=seed, merge=v.spatial_merge_size, heads=v.config.num_heads, tune=tune)


def build_inputs(processor, image, prompt: str, mp="native", device="cuda", **template_kwargs):
    """Processor inputs with sides multiples of 224 px (native: padded with the processor's mean colour). The GLM
    processor counts 2 temporal frames per image, hence pixel bounds of 2 * W * H. ``template_kwargs`` go to the
    processor's chat template."""
    return grid_inputs(processor, _chat_text(processor, prompt, **template_kwargs), image, mp, device, PATCH, area_scale=2,
                       min_area=112 * 112)
