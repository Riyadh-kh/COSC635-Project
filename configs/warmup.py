"""Stage 1: train the classifier with the backbone frozen."""

config = {
    "epochs": 10,
    "warmup_epochs": 2,
    "batch_size": 16,
    "classifier_lr": 1e-3,
    "backbone_lr": 0.0,
    "weight_decay": 0.1,
    "cosface_scale": 64.0,
    "cosface_margin": 0.4,
}
