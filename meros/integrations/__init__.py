"""Model-specific MEROS integrations beyond plain ViT backbones (see ``meros.apply_meros`` for those).

* ``meros.integrations.vitdet``  ViTMatte / ViTDet backbones: global blocks with decomposed relative-position bias.
* ``meros.integrations.sam``     Segment Anything image encoder, official ``segment_anything`` and transformers ``SamModel``
                                 (global blocks, input size a multiple of 256 px).
* ``meros.integrations.vlm``     vision towers of high-resolution VLMs (Qwen3-VL, GLM-4.6V, Kimi-VL).
* ``meros.integrations.depth_pro_2``  Depth Pro 2 video depth: all encoder blocks, the cross-frame blocks of streaming included.
* ``meros.integrations.dinov2``  ViTs of the official DINOv2 code: DINOv2 (torch.hub), Depth Anything V2, MoGe-1/2/3.
"""
