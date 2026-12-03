"""MEROS kernels.

* ``sm100``          Blackwell (B300 / sm_103 validated): CuTe DSL tcgen05 kernel, joint pack + scatter.  Paths ``sm100_128``,
                     ``sm100_64`` (KV tile 128 / 64).
* ``tma_multislot``  Hopper and newer (sm_90+): Triton kernel with TMA descriptors, any r.
* ``tma_r8``         Hopper and newer (sm_90+): Triton kernel with TMA descriptors, r = 8 two-slot layout.
* ``generic``        any CUDA GPU Triton supports: any head dim, relative-position bias.
* ``special``        exact attention of the special (CLS / register) queries, run on a side stream.
* ``pack``           gathers the static far samples of K and V.
* ``rope``           fused DINOv3 rotary embedding of q and k.

Only the patch queries go through the MEROS kernels; the special queries always use exact attention.
"""
