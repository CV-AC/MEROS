"""Shared parts of the VLM vision-tower integrations: transformers version check, token-order permutations, per-shape
operator cache, launch-config tuning, the attention-function path (GLM-4.6V), image geometry and inputs.

Only the encoder's global self-attention is replaced. Patch embedding, position embeddings, MLPs, mergers / projectors and
the language model run the model's own modules. The operator is :class:`meros.kernels.generic.GenericMeros` (Triton, any
head dim).
"""
from __future__ import annotations

import math
import warnings

import torch
import torch.nn.functional as F

TESTED_TRANSFORMERS = "5.19"


def check_transformers(allow_untested: bool = False) -> None:
    """Raise on transformers versions other than 5.19.x (token order and the Qwen3-VL forward copy depend on it), or warn
    if ``allow_untested``."""
    import transformers
    v = transformers.__version__
    if v == TESTED_TRANSFORMERS or v.startswith(TESTED_TRANSFORMERS + "."):
        return
    msg = (f"meros.integrations.vlm was validated with transformers {TESTED_TRANSFORMERS}.x, found {v}. The vision-tower "
           f"forward / token order may differ; pass allow_untested_transformers=True to try anyway.")
    if not allow_untested:
        raise RuntimeError(msg)
    warnings.warn(msg)


def find_visual(model, marker: str):
    """The vision tower: ``model.model.visual``, ``model.visual``, or ``model`` itself if it has attribute ``marker``."""
    for path in (("model", "visual"), ("visual",)):
        obj = model
        try:
            for a in path:
                obj = getattr(obj, a)
        except AttributeError:
            continue
        return obj
    if hasattr(model, marker):
        return model
    raise ValueError(f"no vision tower found in {type(model).__name__} (expected model.model.visual)")


def resolve_r_of_layer(n_blocks: int, r, layers=None) -> dict:
    """{layer: r}. ``r``: int (applied to ``layers``, default every block) or a {layer: r} dict. Layers absent from the
    result keep exact attention."""
    if isinstance(r, dict):
        out = {int(k): int(v) for k, v in r.items()}
    else:
        out = {int(i): int(r) for i in (range(n_blocks) if layers is None else layers)}
    out = {k: v for k, v in out.items() if v != 1}             # r = 1: the block keeps exact attention
    for k, v in out.items():
        if not 0 <= k < n_blocks:
            raise ValueError(f"layer {k} out of range (encoder has {n_blocks} blocks)")
        if v not in (2, 4, 8):
            raise ValueError(f"MEROS budget r must be 1, 2, 4 or 8 (layer {k}: {v})")
    return out


def merge_order_perm(rows: int, cols: int, merge: int = 2, device="cpu") -> torch.Tensor:
    """perm[raster index] = sequence index in the merge-block order of Qwen-VL / GLM-4V (2x2 merge units in raster order,
    the 4 patches of a unit consecutive)."""
    r = torch.arange(rows, device=device)[:, None]
    c = torch.arange(cols, device=device)[None, :]
    seq = (((r // merge) * (cols // merge) + c // merge) * merge + r % merge) * merge + c % merge
    return seq.reshape(-1)


# ------------------------------------------------------------------------------------------------- launch-config tuning
def tune_launch_config(ops: dict, heads: int, head_dim: int, n_tokens: int, dtype=torch.bfloat16) -> dict | None:
    """Pick the fastest Triton launch config (BLOCK_M, num_warps, num_stages; BLOCK_N fixed) whose output is bit-identical
    to the default config on random q / k / v of this shape, and apply it to every op of the shape."""
    ops = list(ops.values())
    if not ops:
        return None
    op = ops[0]
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (torch.randn(1, heads, n_tokens, head_dim, device="cuda", dtype=dtype, generator=g) for _ in range(3))
    default = (op.block_m, op.num_warps, op.num_stages)
    ref = op(q, k, v)
    res = []
    for bm in (64, 128):
        for nw in (4, 8):
            for ns in (1, 2, 3, 4):
                op.block_m, op.num_warps, op.num_stages = bm, nw, ns
                try:
                    out = op(q, k, v)
                    same = torch.equal(out, ref)
                    for _ in range(2):
                        op(q, k, v)
                    torch.cuda.synchronize()
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record()
                    for _ in range(5):
                        op(q, k, v)
                    e.record()
                    torch.cuda.synchronize()
                    res.append(dict(block_m=bm, num_warps=nw, num_stages=ns, ms=s.elapsed_time(e) / 5, identical=same))
                except Exception as ex:  # noqa: BLE001  (a config may not compile or fit on this GPU)
                    res.append(dict(block_m=bm, num_warps=nw, num_stages=ns, error=repr(ex)[:120]))
    ok = [r for r in res if r.get("identical")]
    best = min(ok, key=lambda r: r["ms"]) if ok else dict(block_m=default[0], num_warps=default[1], num_stages=default[2])
    for o in ops:
        o.block_m, o.num_warps, o.num_stages = best["block_m"], best["num_warps"], best["num_stages"]
    del q, k, v, ref
    torch.cuda.empty_cache()
    return dict(chosen=best, default=dict(block_m=default[0], num_warps=default[1] or 4, num_stages=default[2]), sweep=res)


# ------------------------------------------------------------------------------------------------- per-shape state
class ShapeCache:
    """Per (rows, cols) patch grid: the MEROS op of every replaced layer and the raster <-> sequence permutation."""

    def __init__(self, heads: int, head_dim: int, merge: int, r_of_layer: dict, seed: int, device, tune: bool = False,
                 with_perm: bool = True):
        self.heads, self.head_dim, self.merge = heads, head_dim, merge
        self.r_of_layer, self.seed, self.device = dict(r_of_layer), seed, device
        self.tune, self.with_perm = tune, with_perm
        self.shapes: dict = {}

    def get(self, rows: int, cols: int) -> dict:
        key = (rows, cols)
        if key not in self.shapes:
            from . import index_table
            if rows % 16 or cols % 16:
                raise ValueError(f"patch grid {rows}x{cols} is not a multiple of the 16x16 MEROS tile: pad (or resize) the "
                                 f"image so that both sides are multiples of 16 * patch_size pixels")
            ops = index_table.build_ops((rows, cols), self.r_of_layer, self.heads, self.seed, self.device) \
                if self.r_of_layer else {}
            st = dict(grid=key, ops=ops, graph=None, tuning=None)
            if self.with_perm:
                st["perm"] = merge_order_perm(rows, cols, self.merge, self.device)
                st["inv"] = st["perm"].argsort()
            if self.tune and ops:
                st["tuning"] = tune_launch_config(ops, self.heads, self.head_dim, rows * cols)
            self.shapes[key] = st
        return self.shapes[key]


class VisionMerosHandle:
    """Base of the per-family handles. Active from construction; ``remove()`` (or leaving a ``with`` block) restores the
    model. ``set_grid(rows, cols)`` pre-builds a shape (otherwise built on first use)."""

    family = "?"

    def __init__(self):
        self._restore = []
        self.active = True

    def set_grid(self, rows: int, cols: int) -> None:
        raise NotImplementedError

    def tune(self, rows: int, cols: int) -> dict | None:
        """Run the launch-config sweep (:func:`tune_launch_config`) for one shape now."""
        st = self.cache.get(rows, cols)
        if st["tuning"] is None and st["ops"]:
            st["tuning"] = tune_launch_config(st["ops"], self.cache.heads, self.cache.head_dim, rows * cols)
        return st["tuning"]

    def remove(self) -> None:
        for fn in reversed(self._restore):
            fn()
        self._restore.clear()
        self.active = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()
        return False

    @property
    def r_of_layer(self) -> dict:
        return dict(self.cache.r_of_layer)


# --------------------------------------------------------------------------------------- attention-function path
ATTN_NAME = "meros_vlm"
_MODULES: dict = {}           # id(attention module) -> [(handle, layer), ...]; the most recent handle is used


def _meros_attention(module, query, key, value, attention_mask=None, scaling=None, dropout=0.0, is_causal=False, **kwargs):
    """transformers attention function; q, k, v: [1, H, L, D], one image segment in the tower's sequence order."""
    entries = _MODULES.get(id(module))
    if not entries:
        raise RuntimeError("meros_vlm attention called for a module that no active MEROS handle owns")
    handle, layer = entries[-1]
    st = handle.cur
    if st is None:
        raise RuntimeError("MEROS: no image grid set (call handle.set_grid(rows, cols) or keep auto_grid=True)")
    op = st["ops"].get(layer)
    if op is None:   # layer kept exact
        out = F.scaled_dot_product_attention(query, key, value, scale=scaling)
        return out.transpose(1, 2).contiguous(), None
    length = query.shape[2]
    perm, inv = st["perm"], st["inv"]
    if attention_mask is not None or length != perm.numel():
        raise RuntimeError(f"MEROS: unexpected attention call (length {length}, grid tokens {perm.numel()}, mask "
                           f"{attention_mask is not None}); one image size per encoder call is supported")
    q, k, v = query.index_select(2, perm), key.index_select(2, perm), value.index_select(2, perm)
    out = op(q, k, v, scale=scaling).index_select(2, inv)
    return out.transpose(1, 2).contiguous(), None


def _register_attention():
    from transformers import AttentionInterface
    AttentionInterface.register(ATTN_NAME, _meros_attention)


def _grid_from_call(args, kwargs, name: str):
    g = kwargs.get(name)
    if g is None and len(args) > 1:
        g = args[1]
    return g


class AttnFunctionHandle(VisionMerosHandle):
    """Towers whose blocks call transformers' ``ALL_ATTENTION_FUNCTIONS`` once per image segment (GLM-4.6V).
    Each replaced layer maps its segment to raster order (``perm``), runs MEROS and maps back (``inv``);
    other layers run SDPA on the segment as given."""

    def __init__(self, visual, blocks, r_of_layer: dict, seed: int = 17, merge: int = 2, heads: int | None = None,
                 head_dim: int | None = None, attn_attr: str = "attn", tune: bool = False, auto_grid: bool = True):
        super().__init__()
        _register_attention()
        self.visual = visual
        dev = next(visual.parameters()).device
        heads = heads or visual.config.num_heads
        head_dim = head_dim or visual.config.hidden_size // heads
        self.cache = ShapeCache(heads, head_dim, merge, r_of_layer, seed, dev, tune=tune)
        self.cur = None
        self.modules = [getattr(b, attn_attr) for b in blocks]
        for i, m in enumerate(self.modules):
            _MODULES.setdefault(id(m), []).append((self, i))
        prev = visual.config._attn_implementation
        visual.config._attn_implementation = ATTN_NAME
        self._restore.append(lambda: setattr(visual.config, "_attn_implementation", prev))
        self._restore.append(self._unregister)
        if auto_grid:
            h = visual.register_forward_pre_hook(self._pre_hook, with_kwargs=True)
            self._restore.append(h.remove)

    def _unregister(self):
        for m in self.modules:
            entries = [e for e in _MODULES.get(id(m), []) if e[0] is not self]
            if entries:
                _MODULES[id(m)] = entries
            else:
                _MODULES.pop(id(m), None)

    def _pre_hook(self, module, args, kwargs):
        grid = _grid_from_call(args, kwargs, "grid_thw")
        if grid is None:
            return None
        g = [tuple(int(x) for x in row) for row in grid.tolist()]
        if any(t != 1 for t, _, _ in g):
            raise RuntimeError(f"MEROS vision integration: images only (t = 1), got grid_thw {g}")
        if any(row != g[0] for row in g):
            raise RuntimeError(f"MEROS vision integration: one image size per encoder call, got {g}")
        self.set_grid(g[0][1], g[0][2])
        return None

    def set_grid(self, rows: int, cols: int) -> None:
        self.cur = self.cache.get(rows, cols)


# --------------------------------------------------------------------------------------------------- image geometry
def target_size(w: int, h: int, mp: float, factor: int) -> tuple[int, int]:
    """Largest (W, H) with W * H <= mp * 2^20, aspect kept, both multiples of ``factor``; no upscaling beyond rounding."""
    budget = mp * 2 ** 20
    s = min(1.0, math.sqrt(budget / (w * h)))
    tw = max(factor, round(w * s / factor) * factor)
    th = max(factor, round(h * s / factor) * factor)
    while tw * th > budget:
        if tw / (w * s) >= th / (h * s):
            tw -= factor
        else:
            th -= factor
    return tw, th


def prepare_image(img, patch: int, mp="native", fill=(128, 128, 128)):
    """``mp="native"``: original pixels, padded bottom / right to the next multiple of 16 * patch with ``fill`` (use the
    processor's mean colour, ~0 after normalisation). Numeric ``mp``: bicubic resize to at most ``mp`` * 2^20 px with both
    sides multiples of 16 * patch. Returns (PIL image, info dict)."""
    from PIL import Image
    w, h = img.size
    f = 16 * patch
    if mp == "native":
        tw, th = math.ceil(w / f) * f, math.ceil(h / f) * f
        im = img
        if (tw, th) != (w, h):
            im = Image.new("RGB", (tw, th), tuple(fill))
            im.paste(img, (0, 0))
        resized, pad_ratio = False, 1 - (w * h) / (tw * th)
    else:
        tw, th = target_size(w, h, float(mp), f)
        im = img.resize((tw, th), resample=3) if (tw, th) != (w, h) else img
        resized, pad_ratio = (tw, th) != (w, h), 0.0
    info = dict(orig_w=w, orig_h=h, W=tw, H=th, rows=th // patch, cols=tw // patch, pad_ratio=pad_ratio, resized=resized,
                enc_tokens=(th // patch) * (tw // patch))
    return im, info


def processor_fill(processor) -> tuple:
    mean = getattr(processor.image_processor, "image_mean", None) or [0.5, 0.5, 0.5]
    return tuple(int(round(m * 255)) for m in mean)


def chat_text(processor, prompt: str, image_item=None, **template_kwargs) -> str:
    """One user turn with one image followed by ``prompt``, rendered with the processor's chat template."""
    msgs = [{"role": "user", "content": [image_item or {"type": "image"}, {"type": "text", "text": prompt}]}]
    return processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **template_kwargs)


def grid_inputs(processor, text: str, image, mp, device, patch: int, area_scale: int = 1, min_area: int = 256 * 256):
    """Processor inputs for an image prepared with :func:`prepare_image`. The processor's resize is disabled by setting
    its pixel bounds to the prepared area (times ``area_scale``); the resulting grid is checked. Returns (inputs, info)."""
    im, info = prepare_image(image, patch, mp, processor_fill(processor))
    tw, th = info["W"], info["H"]
    area = area_scale * tw * th
    inputs = processor(text=[text], images=[im], return_tensors="pt",
                       size={"longest_edge": area, "shortest_edge": min(area, min_area)}).to(device)
    grid = inputs["image_grid_thw"][0].tolist()
    if grid != [1, th // patch, tw // patch]:
        raise RuntimeError(f"processor resized the image again: {grid} vs {(th // patch, tw // patch)}")
    return inputs, info
