"""Stage 2: train the last Swin stage, embedding head, and classifier."""

config = {
    "epochs": 20,
    "warmup_epochs": 2,
    "batch_size": 8,
    "classifier_lr": 1e-4,
    "backbone_lr": 1e-5,
    "weight_decay": 0.1,
    "cosface_scale": 64.0,
    "cosface_margin": 0.4,
}
