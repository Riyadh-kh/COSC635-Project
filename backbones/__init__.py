"""Checkpoint-compatible FaceMoE; architecture values are not stock Swin-B."""

ARCHITECTURE = {
    "img_size": 120, "patch_size": 6, "in_chans": 3, "num_classes": 512,
    "embed_dim": 384, "depths": [2, 18, 2], "num_heads": [8, 16, 16],
    "window_size": 5, "use_moe": True, "num_experts": 3, "k": 2, "reso": 120,
    "mlp_ratio": 4.0, "qkv_bias": True, "qk_scale": None, "drop_rate": 0.0,
    "attn_drop_rate": 0.0, "drop_path_rate": 0.05, "ape": True,
    "patch_norm": True, "use_checkpoint": False, "fused_window_process": False,
}


def get_model():
    from .swin_moe import SwinTransformer
    return SwinTransformer(**ARCHITECTURE)
