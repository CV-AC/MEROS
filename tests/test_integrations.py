"""SAM and ViTDet integrations on small randomly initialised models (GPU: they use the generic Triton kernel).

With a one-window input (a 16 x 16 token grid) there is no far field, so MEROS must equal exact attention including the
relative-position bias; a larger input must run, stay finite and differ moderately; remove() restores the model.
"""
import pytest
import torch

import meros

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
transformers = pytest.importorskip("transformers")


def _check(model, forward, small, large, adapter):
    assert meros.find_adapter(model).name == adapter
    with torch.no_grad():
        ref_small, ref_large = forward(model, small).float(), forward(model, large).float()
        with meros.apply_meros(model, r=1):
            assert torch.equal(forward(model, large).float(), ref_large)
        handle = meros.apply_meros(model, r=4)
        out_small, out_large = forward(model, small).float(), forward(model, large).float()
        handle.remove()
        back = forward(model, large).float()
    assert ((out_small - ref_small).norm() / ref_small.norm()) < 1e-2
    assert torch.isfinite(out_large).all()
    assert 0 < ((out_large - ref_large).norm() / ref_large.norm()) < 0.5
    assert torch.equal(back, ref_large)


def test_vitdet_backbone():
    cfg = transformers.VitDetConfig(hidden_size=64, num_hidden_layers=4, num_attention_heads=4, mlp_ratio=2, patch_size=16,
                                    image_size=256, window_size=4, window_block_indices=[0, 2],
                                    use_relative_position_embeddings=True, out_features=["stage4"])
    torch.manual_seed(0)
    model = transformers.VitDetBackbone(cfg).cuda().eval()
    for name, p in model.named_parameters():           # non-zero relative-position tables
        if "rel_pos" in name:
            torch.nn.init.normal_(p, std=0.5)
    forward = lambda m, x: m(pixel_values=x).feature_maps[-1]
    _check(model, forward, torch.randn(1, 3, 256, 256, device="cuda"), torch.randn(1, 3, 256, 512, device="cuda"), "vitdet")


def test_hf_sam_vision_encoder():
    cfg = transformers.SamVisionConfig(hidden_size=64, num_hidden_layers=4, num_attention_heads=4, output_channels=32,
                                       image_size=256, patch_size=16, window_size=4, global_attn_indexes=[1, 3],
                                       mlp_dim=128)
    torch.manual_seed(0)
    model = transformers.SamVisionModel(cfg).cuda().eval()
    for mod in model.modules():                        # the default init gives near-zero activations
        if isinstance(mod, (torch.nn.Linear, torch.nn.Conv2d)):
            torch.nn.init.normal_(mod.weight, std=mod.weight[0].numel() ** -0.5)
    for layer in model.vision_encoder.layers:          # non-zero relative-position tables
        torch.nn.init.normal_(layer.attn.rel_pos_h, std=0.5)
        torch.nn.init.normal_(layer.attn.rel_pos_w, std=0.5)
    assert meros.find_adapter(model).name == "sam"
    forward = lambda m, x: m(pixel_values=x, output_hidden_states=True).hidden_states[-1]     # last block (global)
    from meros.integrations.sam import set_resolution
    small = torch.randn(1, 3, 256, 256, device="cuda")
    with torch.no_grad():
        ref_small = forward(model, small).float()
        with meros.apply_meros(model, r=4):
            out_small = forward(model, small).float()
    assert ((out_small - ref_small).norm() / ref_small.norm()) < 1e-2
    set_resolution(model, 512)
    large = torch.randn(1, 3, 512, 512, device="cuda")
    with torch.no_grad():
        ref_large = forward(model, large).float()
        handle = meros.apply_meros(model, r=4)
        out_large = forward(model, large).float()
        handle.remove()
        back = forward(model, large).float()
    assert torch.isfinite(out_large).all() and 0 < ((out_large - ref_large).norm() / ref_large.norm()) < 0.5
    assert torch.equal(back, ref_large)


def test_official_sam_image_encoder():
    pytest.importorskip("segment_anything")
    from segment_anything.modeling import ImageEncoderViT

    def encoder(size):
        torch.manual_seed(0)
        enc = ImageEncoderViT(img_size=size, patch_size=16, embed_dim=64, depth=4, num_heads=4, out_chans=32,
                              use_rel_pos=True, window_size=4, global_attn_indexes=(1, 3)).cuda().eval()
        for blk in enc.blocks:
            torch.nn.init.normal_(blk.attn.rel_pos_h, std=0.5)
            torch.nn.init.normal_(blk.attn.rel_pos_w, std=0.5)
        return enc

    forward = lambda m, x: m(x)
    small_enc, large_enc = encoder(256), encoder(512)
    assert meros.find_adapter(small_enc).name == "sam"
    small, large = torch.randn(1, 3, 256, 256, device="cuda"), torch.randn(1, 3, 512, 512, device="cuda")
    with torch.no_grad():
        ref_small = forward(small_enc, small).float()
        with meros.apply_meros(small_enc, r=4):
            out_small = forward(small_enc, small).float()
        ref_large = forward(large_enc, large).float()
        handle = meros.apply_meros(large_enc, r=4)
        out_large = forward(large_enc, large).float()
        handle.remove()
        back = forward(large_enc, large).float()
    assert ((out_small - ref_small).norm() / ref_small.norm()) < 1e-2
    assert torch.isfinite(out_large).all() and 0 < ((out_large - ref_large).norm() / ref_large.norm()) < 0.5
    assert torch.equal(back, ref_large)
