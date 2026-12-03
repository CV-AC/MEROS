"""MEROS in the Kimi-VL vision tower (MoonViT-400M of moonshotai/Kimi-VL-A3B-Instruct, remote code).

MoonViT: 27 global blocks, 16 heads x 72, patch 14; learned 64x64 position table interpolated per image + 2D RoPE. The
model rejects images with >= 512 patches per side (7168 px). Tokens are in raster
order (row-major patchify; the 2x2 patch merger runs after the encoder), so MEROS runs on the sequence as is.

MEROS is installed as per-layer entries of the remote ``VL_VISION_ATTENTION_FUNCTIONS`` table (names unique per handle) and
each replaced block's ``attn_implementation`` is switched to its entry. Layers outside ``r_of_layer`` keep the model's own
attention. Image sides must be multiples of 224 px; one image per encoder call.

The remote code targets transformers 4.50; :func:`load_kimi_vl` loads it under transformers 5.19.
"""
from __future__ import annotations

import math
import sys

import torch

from ._common import ShapeCache, VisionMerosHandle, chat_text as _chat_text, check_transformers, prepare_image, \
    processor_fill, resolve_r_of_layer

PATCH = 14
MAX_SIDE_PATCHES = 511


class KimiVLHandle(VisionMerosHandle):
    """Returned by :func:`apply_meros_kimi_vl`."""

    family = "kimi_vl"

    def __init__(self, model, r_of_layer: dict, seed: int = 17, tune: bool = False, auto_grid: bool = True):
        super().__init__()
        vt = model.vision_tower
        self.mod = sys.modules[type(vt).__module__]
        self.blocks = list(vt.encoder.blocks)
        heads = self.blocks[0].num_heads
        self.cache = ShapeCache(heads, self.blocks[0].hidden_size_per_attention_head, 1, r_of_layer, seed,
                                next(vt.parameters()).device, tune=tune, with_perm=False)
        self.cur = None
        # names are unique per handle so that several handles (e.g. r = 2 / 4 / 8) can coexist on one model
        self.names = {i: f"meros_{id(self):x}_L{i}" for i in self.cache.r_of_layer}
        table = self.mod.VL_VISION_ATTENTION_FUNCTIONS
        for i, name in self.names.items():
            table[name] = self._fn(i)
        saved = [(b, b.attn_implementation) for b in self.blocks]
        for i, name in self.names.items():
            self.blocks[i].attn_implementation = name

        def restore():
            for b, impl in saved:
                b.attn_implementation = impl
            for name in self.names.values():
                table.pop(name, None)
        self._restore.append(restore)
        if auto_grid:
            h = vt.register_forward_pre_hook(self._pre_hook, with_kwargs=True)
            self._restore.append(h.remove)

    def _fn(self, layer):
        def attn(q, k, v, q_cu_seqlens=None, k_cu_seqlens=None):
            n, h, d = q.shape
            rows, cols = self.cur["grid"]
            if n != rows * cols or (q_cu_seqlens is not None and len(q_cu_seqlens) != 2):
                raise RuntimeError(f"MEROS Kimi-VL integration: unexpected call (len {n}, grid {rows}x{cols}, segments "
                                   f"{None if q_cu_seqlens is None else len(q_cu_seqlens) - 1}); one image per encoder call")
            qq, kk, vv = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))          # [1, H, L, D], raster order
            o = self.cur["ops"][layer](qq, kk, vv, scale=1.0 / math.sqrt(d))
            return o[0].transpose(0, 1).reshape(n, h * d)
        return attn

    def _pre_hook(self, module, args, kwargs):
        hws = kwargs.get("grid_hws")
        if hws is None and len(args) > 1:
            hws = args[1]
        if hws is None:
            return None
        g = hws.tolist()
        if len(g) != 1:
            raise RuntimeError(f"MEROS Kimi-VL integration: one image per encoder call, got grid_hws {g}")
        self.set_grid(int(g[0][0]), int(g[0][1]))
        return None

    def set_grid(self, rows: int, cols: int) -> None:
        self.cur = self.cache.get(rows, cols)


def apply_meros_kimi_vl(model, r=8, seed: int = 17, *, layers=None, tune: bool = False,
                        allow_untested_transformers: bool = False) -> KimiVLHandle:
    """Replace the attention of every MoonViT block (or ``layers``; ``r`` may be a {layer: r} dict) by MEROS."""
    check_transformers(allow_untested_transformers)
    blocks = model.vision_tower.encoder.blocks
    return KimiVLHandle(model, resolve_r_of_layer(len(blocks), r, layers), seed=seed, tune=tune)


# ------------------------------------------------------------------------------------------- transformers 5.x loader
def _compat():
    """Legacy cache API used by the remote code (patched on the transformers classes, process-wide)."""
    import transformers.utils.import_utils as iu
    if not hasattr(iu, "is_torch_fx_available"):
        iu.is_torch_fx_available = lambda: False
    from transformers.cache_utils import Cache, DynamicCache
    if not hasattr(Cache, "get_usable_length"):
        Cache.get_usable_length = lambda self, new_seq_length=None, layer_idx=0: self.get_seq_length(layer_idx)
    if not hasattr(Cache, "seen_tokens"):
        Cache.seen_tokens = property(lambda self: self.get_seq_length())
    if not hasattr(DynamicCache, "from_legacy_cache"):
        def _flc(cls, past=None):
            c = cls()
            for i, (k, v) in enumerate(past or ()):
                c.update(k, v, i)
            return c
        DynamicCache.from_legacy_cache = classmethod(_flc)
    if not hasattr(DynamicCache, "to_legacy_cache"):
        DynamicCache.to_legacy_cache = lambda self: self


# _lm_prepare, _vl_prepare and the rotary re-initialisation in load_kimi_vl are adapted from moonshotai/Kimi-VL-A3B-Instruct,
# modeling_kimi_vl.py (DeepseekV3ForCausalLM.prepare_inputs_for_generation, KimiVLForConditionalGeneration.
# prepare_inputs_for_generation, DeepseekV3RotaryEmbedding.__init__); Copyright 2025 The Moonshot AI Team, DeepSeek-AI,
# and HuggingFace Inc. team. Per that file's header, code derived from llava and DeepSeek-V3 is licensed under the Apache
# License 2.0 and the other parts under the MIT License.
def _lm_prepare(self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs):
    past = past_key_values.get_seq_length() if past_key_values is not None else 0
    if past > 0:
        input_ids = input_ids[:, past:]
    if attention_mask is None:      # transformers 5 drops all-ones masks; the remote eager attention requires one
        attention_mask = torch.ones(input_ids.shape[0], past + input_ids.shape[1], dtype=torch.long, device=input_ids.device)
    position_ids = kwargs.get("position_ids")
    if attention_mask is not None and position_ids is None:
        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 1)
    if position_ids is not None and position_ids.shape[-1] != input_ids.shape[1]:
        position_ids = position_ids[:, -input_ids.shape[1]:]          # transformers 5 passes full-length position_ids
    model_inputs = {"inputs_embeds": inputs_embeds} if (inputs_embeds is not None and past == 0) else {"input_ids": input_ids}
    model_inputs.update(position_ids=position_ids, past_key_values=past_key_values, use_cache=kwargs.get("use_cache"),
                        attention_mask=attention_mask)
    return model_inputs


def _vl_prepare(self, input_ids, past_key_values=None, inputs_embeds=None, pixel_values=None, attention_mask=None,
                image_grid_hws=None, image_grid_thw=None, **kwargs):
    kwargs.pop("cache_position", None)
    mi = _lm_prepare(self.language_model, input_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds,
                     attention_mask=attention_mask, **kwargs)
    if past_key_values is None or past_key_values.get_seq_length() == 0:
        mi["pixel_values"] = pixel_values
        mi["image_grid_hws"] = image_grid_hws
    return mi


def set_vision_attn(model, impl: str = "sdpa") -> str:
    """Exact vision attention of every MoonViT block ('sdpa', 'eager' or 'flash_attention_2'); returns the previous one."""
    blocks = list(model.vision_tower.encoder.blocks)
    prev = blocks[0].attn_implementation
    for b in blocks:
        b.attn_implementation = impl
    try:
        model.vision_tower.config._attn_implementation = impl
    except Exception:  # noqa: BLE001
        pass
    return prev


def load_kimi_vl(path: str = "moonshotai/Kimi-VL-A3B-Instruct", device="cuda", dtype=torch.bfloat16,
                 allow_untested_transformers: bool = False):
    """Load Kimi-VL (remote code written for transformers 4.50) under transformers 5.19. Returns (model, processor).

    Loader-only changes, the model's computation is unchanged: legacy ``Cache`` / ``DynamicCache`` methods and
    ``is_torch_fx_available`` are added to transformers, plain-RoPE ``rope_parameters`` are mapped back to
    ``rope_scaling=None``, ``tie_weights`` is a no-op (embeddings are not tied), ``prepare_inputs_for_generation`` uses the
    5.x cache API, and the LLM rotary ``inv_freq`` buffer is recomputed (5.x does not materialise this non-persistent
    buffer). The ``Cache`` patches apply process-wide: load other models in a separate process. The LLM uses eager
    attention, the vision tower the remote 'sdpa' path; the processor's ``in_token_limit`` is lifted so that pre-sized
    images pass unchanged. Requires ``tiktoken``.
    """
    check_transformers(allow_untested_transformers)
    _compat()
    from transformers import AutoConfig, AutoProcessor
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    tc = cfg.text_config
    rp = getattr(tc, "rope_parameters", None)
    if isinstance(rp, dict) and rp.get("rope_type", "default") == "default":
        if getattr(tc, "rope_theta", None) is None and rp.get("rope_theta") is not None:
            tc.rope_theta = rp["rope_theta"]
        tc.rope_parameters = None
    cls = get_class_from_dynamic_module("modeling_kimi_vl.KimiVLForConditionalGeneration", str(path))
    mod = sys.modules[cls.__module__]
    cls.tie_weights = lambda self, *a, **k: None
    c = getattr(mod, "DeepseekV3ForCausalLM", None)
    if c is not None and isinstance(getattr(c, "_tied_weights_keys", None), list):
        c._tied_weights_keys = None
    cls.prepare_inputs_for_generation = _vl_prepare
    mod.DeepseekV3ForCausalLM.prepare_inputs_for_generation = _lm_prepare
    model = cls.from_pretrained(path, config=cfg, dtype=dtype, attn_implementation="eager")
    model = model.to(device).eval()
    for m in model.modules():
        if type(m).__name__ == "DeepseekV3RotaryEmbedding":     # as DeepseekV3RotaryEmbedding.__init__
            m.inv_freq = 1.0 / (m.base ** (torch.arange(0, m.dim, 2, device=device).float() / m.dim))
            m._set_cos_sin_cache(seq_len=m.max_position_embeddings, device=device, dtype=torch.float32)
            m.max_seq_len_cached = None
        elif "RotaryEmbedding" in type(m).__name__ and type(m).__module__ == cls.__module__:
            raise NotImplementedError(f"rotary buffer re-init for {type(m).__name__}")
    set_vision_attn(model, "sdpa")
    proc = AutoProcessor.from_pretrained(path, trust_remote_code=True)
    proc.image_processor.in_token_limit = 10 ** 9
    return model, proc


def chat_text(processor, prompt: str) -> str:
    return _chat_text(processor, prompt, image_item={"type": "image", "image": "img"})


def build_inputs(processor, image, prompt: str, mp=4.0, device="cuda"):
    """Processor inputs with sides multiples of 224 px (default: at most 4 MP). MoonViT rejects >= 512 patches per side."""
    im, info = prepare_image(image, PATCH, mp, processor_fill(processor))
    tw, th = info["W"], info["H"]
    if tw // PATCH > MAX_SIDE_PATCHES or th // PATCH > MAX_SIDE_PATCHES:
        raise RuntimeError(f"MoonViT limit: {tw}x{th} px = {tw // PATCH}x{th // PATCH} patches (max {MAX_SIDE_PATCHES} per side)")
    processor.image_processor.in_token_limit = 10 ** 9
    inputs = processor(text=[chat_text(processor, prompt)], images=[im], return_tensors="pt").to(device)
    inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
    grid = inputs["image_grid_hws"][0].tolist()
    if grid != [th // PATCH, tw // PATCH]:
        raise RuntimeError(f"processor resized the image again: {grid} vs {(th // PATCH, tw // PATCH)}")
    return inputs, info
