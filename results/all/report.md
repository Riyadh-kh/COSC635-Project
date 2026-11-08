# FaceMoE on SCface

TEST results

World 001–043 trains the model; Development 044–087 selects checkpoints; Test 088–130 supplies the final comparison.

Four-landmark similarity alignment, one Pillow warp to 120 × 120, RGB normalization to [-1,1]. Training uses horizontal flips; inference does not.

Exact input and checkpoint identities are recorded in [experiment.json](experiment.json).

## Recognition

Accuracies are percentages. Across-seed SD and changes are percentage points.

| Model | Seed | Distance | Probes | Rank-1 | Rank-5 |
| --- | --- | --- | --- | --- | --- |
| zero_shot | fixed | overall | 645 | 98.760 | 100.000 |
| zero_shot | fixed | 4.2 m | 215 | 96.279 | 100.000 |
| zero_shot | fixed | 2.6 m | 215 | 100.000 | 100.000 |
| zero_shot | fixed | 1.0 m | 215 | 100.000 | 100.000 |
| partial | 0 | overall | 645 | 99.380 | 100.000 |
| partial | 1 | overall | 645 | 99.225 | 100.000 |
| partial | 2 | overall | 645 | 99.845 | 100.000 |
| partial | mean ± sample SD | overall | 645 | 99.483 ± 0.323 | 100.000 ± 0.000 |
| partial | 0 | 4.2 m | 215 | 98.140 | 100.000 |
| partial | 1 | 4.2 m | 215 | 97.674 | 100.000 |
| partial | 2 | 4.2 m | 215 | 99.535 | 100.000 |
| partial | mean ± sample SD | 4.2 m | 215 | 98.450 ± 0.968 | 100.000 ± 0.000 |
| partial | 0 | 2.6 m | 215 | 100.000 | 100.000 |
| partial | 1 | 2.6 m | 215 | 100.000 | 100.000 |
| partial | 2 | 2.6 m | 215 | 100.000 | 100.000 |
| partial | mean ± sample SD | 2.6 m | 215 | 100.000 ± 0.000 | 100.000 ± 0.000 |
| partial | 0 | 1.0 m | 215 | 100.000 | 100.000 |
| partial | 1 | 1.0 m | 215 | 100.000 | 100.000 |
| partial | 2 | 1.0 m | 215 | 100.000 | 100.000 |
| partial | mean ± sample SD | 1.0 m | 215 | 100.000 ± 0.000 | 100.000 ± 0.000 |
| full | 0 | overall | 645 | 99.380 | 100.000 |
| full | 1 | overall | 645 | 99.380 | 100.000 |
| full | 2 | overall | 645 | 99.380 | 100.000 |
| full | mean ± sample SD | overall | 645 | 99.380 ± 0.000 | 100.000 ± 0.000 |
| full | 0 | 4.2 m | 215 | 98.140 | 100.000 |
| full | 1 | 4.2 m | 215 | 98.140 | 100.000 |
| full | 2 | 4.2 m | 215 | 98.140 | 100.000 |
| full | mean ± sample SD | 4.2 m | 215 | 98.140 ± 0.000 | 100.000 ± 0.000 |
| full | 0 | 2.6 m | 215 | 100.000 | 100.000 |
| full | 1 | 2.6 m | 215 | 100.000 | 100.000 |
| full | 2 | 2.6 m | 215 | 100.000 | 100.000 |
| full | mean ± sample SD | 2.6 m | 215 | 100.000 ± 0.000 | 100.000 ± 0.000 |
| full | 0 | 1.0 m | 215 | 100.000 | 100.000 |
| full | 1 | 1.0 m | 215 | 100.000 | 100.000 |
| full | 2 | 1.0 m | 215 | 100.000 | 100.000 |
| full | mean ± sample SD | 1.0 m | 215 | 100.000 ± 0.000 | 100.000 ± 0.000 |
| briar_zero_shot | fixed | overall | 645 | 97.054 | 99.070 |
| briar_zero_shot | fixed | 4.2 m | 215 | 91.628 | 97.209 |
| briar_zero_shot | fixed | 2.6 m | 215 | 99.535 | 100.000 |
| briar_zero_shot | fixed | 1.0 m | 215 | 100.000 | 100.000 |

Partial adaptation changes overall Rank-1 by +0.724 percentage points relative to the fixed TinyFace baseline.

## Development selection

| Model | Selected epoch | Dev Rank-1 |
| --- | --- | --- |
| zero_shot | — | 99.242 |
| partial_seed_0 | 2 | 99.848 |
| full_seed_0 | 3 | 99.697 |
| partial_seed_1 | 1 | 99.697 |
| full_seed_1 | 2 | 99.697 |
| partial_seed_2 | 14 | 99.848 |
| full_seed_2 | 3 | 99.848 |
| briar_zero_shot | — | 97.273 |

Selection uses overall Dev Rank-1, earliest exact tie. Stage 1 is a classifier handoff, not a standalone recognition model.

## Efficiency

| Model | Total parameters | Training backbone parameters | Effective active per token | Mean image union | Mean ms/image |
| --- | --- | --- | --- | --- | --- |
| zero_shot | 463981776 | 0 | 338850768 | 463981776 | 39.687 |
| partial_seed_0 | 463981776 | 414158112 | 338850768 | 463922745.6 | 41.384 |
| full_seed_0 | 463981776 | 463981776 | 338850768 | 463922745.6 | 66.719 |
| partial_seed_1 | 463981776 | 414158112 | 338850768 | 463981776 | 40.944 |
| full_seed_1 | 463981776 | 463981776 | 338850768 | 463981776 | 41.223 |
| partial_seed_2 | 463981776 | 414158112 | 338850768 | 463922745.6 | 43.189 |
| full_seed_2 | 463981776 | 463981776 | 338850768 | 463922745.6 | 40.695 |
| briar_zero_shot | 463981776 | 0 | 338850768 | 463981776 | 41.653 |

Latency is batch-1 FP32 device-resident forward plus embedding normalization, with CUDA synchronization. I/O, alignment, transfer, gallery search and routing hooks are excluded. Exact inputs and timing samples are saved.

## Failure cases

| Model | Rank-1 errors | 4.2 m | 2.6 m | 1.0 m |
| --- | --- | --- | --- | --- |
| zero_shot | 8 | 8 | 0 | 0 |
| partial_seed_0 | 4 | 4 | 0 | 0 |
| full_seed_0 | 4 | 4 | 0 | 0 |
| partial_seed_1 | 5 | 5 | 0 | 0 |
| full_seed_1 | 4 | 4 | 0 | 0 |
| partial_seed_2 | 1 | 1 | 0 | 0 |
| full_seed_2 | 4 | 4 | 0 | 0 |
| briar_zero_shot | 19 | 18 | 1 | 0 |

Each evaluation saves the first three errors per distance as labeled probe / true gallery / predicted gallery panels.

![zero_shot failure](test/zero_shot/failure_cases/091_cam2_1.png)

![partial_seed_0 failure](test/partial_seed_0/failure_cases/095_cam5_1.png)

![full_seed_0 failure](test/full_seed_0/failure_cases/095_cam5_1.png)

![partial_seed_1 failure](test/partial_seed_1/failure_cases/095_cam3_1.png)

![full_seed_1 failure](test/full_seed_1/failure_cases/095_cam5_1.png)

![partial_seed_2 failure](test/partial_seed_2/failure_cases/120_cam3_1.png)

![full_seed_2 failure](test/full_seed_2/failure_cases/095_cam5_1.png)

![briar_zero_shot failure](test/briar_zero_shot/failure_cases/088_cam5_1.png)

## Routing

| Model | Group | Router layers | Mean total variation from baseline |
| --- | --- | --- | --- |
| partial_seed_0 | gallery | 22 | 0.029767 |
| partial_seed_0 | distance_1 | 22 | 0.049158 |
| partial_seed_0 | distance_2 | 22 | 0.045530 |
| partial_seed_0 | distance_3 | 22 | 0.038459 |
| full_seed_0 | gallery | 22 | 0.027915 |
| full_seed_0 | distance_1 | 22 | 0.050338 |
| full_seed_0 | distance_2 | 22 | 0.047388 |
| full_seed_0 | distance_3 | 22 | 0.039592 |
| partial_seed_1 | gallery | 22 | 0.012714 |
| partial_seed_1 | distance_1 | 22 | 0.024240 |
| partial_seed_1 | distance_2 | 22 | 0.022719 |
| partial_seed_1 | distance_3 | 22 | 0.017041 |
| full_seed_1 | gallery | 22 | 0.019305 |
| full_seed_1 | distance_1 | 22 | 0.038581 |
| full_seed_1 | distance_2 | 22 | 0.034876 |
| full_seed_1 | distance_3 | 22 | 0.027366 |
| partial_seed_2 | gallery | 22 | 0.046138 |
| partial_seed_2 | distance_1 | 22 | 0.077551 |
| partial_seed_2 | distance_2 | 22 | 0.068085 |
| partial_seed_2 | distance_3 | 22 | 0.060153 |
| full_seed_2 | gallery | 22 | 0.026952 |
| full_seed_2 | distance_1 | 22 | 0.049787 |
| full_seed_2 | distance_2 | 22 | 0.045923 |
| full_seed_2 | distance_3 | 22 | 0.037608 |

Counts describe redistribution of selected token assignments. They do not establish expert semantics or a causal explanation for recognition gains. Spatial maps show selection probabilities at the last router of each stage.

![zero_shot gallery routing](plots/routing_test_zero_shot_gallery.svg)

![zero_shot distance_1 routing](plots/routing_test_zero_shot_distance_1.svg)

![zero_shot distance_2 routing](plots/routing_test_zero_shot_distance_2.svg)

![zero_shot distance_3 routing](plots/routing_test_zero_shot_distance_3.svg)

![partial_seed_0 gallery routing](plots/routing_test_partial_seed_0_gallery.svg)

![partial_seed_0 distance_1 routing](plots/routing_test_partial_seed_0_distance_1.svg)

![partial_seed_0 distance_2 routing](plots/routing_test_partial_seed_0_distance_2.svg)

![partial_seed_0 distance_3 routing](plots/routing_test_partial_seed_0_distance_3.svg)

![full_seed_0 gallery routing](plots/routing_test_full_seed_0_gallery.svg)

![full_seed_0 distance_1 routing](plots/routing_test_full_seed_0_distance_1.svg)

![full_seed_0 distance_2 routing](plots/routing_test_full_seed_0_distance_2.svg)

![full_seed_0 distance_3 routing](plots/routing_test_full_seed_0_distance_3.svg)

![partial_seed_1 gallery routing](plots/routing_test_partial_seed_1_gallery.svg)

![partial_seed_1 distance_1 routing](plots/routing_test_partial_seed_1_distance_1.svg)

![partial_seed_1 distance_2 routing](plots/routing_test_partial_seed_1_distance_2.svg)

![partial_seed_1 distance_3 routing](plots/routing_test_partial_seed_1_distance_3.svg)

![full_seed_1 gallery routing](plots/routing_test_full_seed_1_gallery.svg)

![full_seed_1 distance_1 routing](plots/routing_test_full_seed_1_distance_1.svg)

![full_seed_1 distance_2 routing](plots/routing_test_full_seed_1_distance_2.svg)

![full_seed_1 distance_3 routing](plots/routing_test_full_seed_1_distance_3.svg)

![partial_seed_2 gallery routing](plots/routing_test_partial_seed_2_gallery.svg)

![partial_seed_2 distance_1 routing](plots/routing_test_partial_seed_2_distance_1.svg)

![partial_seed_2 distance_2 routing](plots/routing_test_partial_seed_2_distance_2.svg)

![partial_seed_2 distance_3 routing](plots/routing_test_partial_seed_2_distance_3.svg)

![full_seed_2 gallery routing](plots/routing_test_full_seed_2_gallery.svg)

![full_seed_2 distance_1 routing](plots/routing_test_full_seed_2_distance_1.svg)

![full_seed_2 distance_2 routing](plots/routing_test_full_seed_2_distance_2.svg)

![full_seed_2 distance_3 routing](plots/routing_test_full_seed_2_distance_3.svg)

![briar_zero_shot gallery routing](plots/routing_test_briar_zero_shot_gallery.svg)

![briar_zero_shot distance_1 routing](plots/routing_test_briar_zero_shot_distance_1.svg)

![briar_zero_shot distance_2 routing](plots/routing_test_briar_zero_shot_distance_2.svg)

![briar_zero_shot distance_3 routing](plots/routing_test_briar_zero_shot_distance_3.svg)

## Training curves

World CosFace losses and Dev gallery-retrieval loss have different definitions and scales; compare their trends separately. Validation loss uses the recorded fixed temperature, without a CosFace margin. Rank-1 remains the selection metric.

![warmup: Training total loss](plots/warmup_loss.svg)

![warmup: Training CosFace loss](plots/warmup_identity_loss.svg)

![warmup: World classifier accuracy percent](plots/warmup_world_accuracy_percent.svg)

![warmup: Dev validation retrieval loss](plots/warmup_dev_retrieval_loss.svg)

![warmup: Dev validation Rank-1 percent](plots/warmup_dev_rank1_percent.svg)

![warmup: Dev validation Rank-5 percent](plots/warmup_dev_rank5_percent.svg)

![warmup: Learning rate at epoch end](plots/warmup_lr_last.svg)

![partial: Training total loss](plots/partial_loss.svg)

![partial: Training CosFace loss](plots/partial_identity_loss.svg)

![partial: Training router auxiliary loss](plots/partial_aux_loss.svg)

![partial: World classifier accuracy percent](plots/partial_world_accuracy_percent.svg)

![partial: Dev validation retrieval loss](plots/partial_dev_retrieval_loss.svg)

![partial: Dev validation Rank-1 percent](plots/partial_dev_rank1_percent.svg)

![partial: Dev validation Rank-5 percent](plots/partial_dev_rank5_percent.svg)

![partial: Learning rate at epoch end](plots/partial_lr_last.svg)

![full: Training total loss](plots/full_loss.svg)

![full: Training CosFace loss](plots/full_identity_loss.svg)

![full: Training router auxiliary loss](plots/full_aux_loss.svg)

![full: World classifier accuracy percent](plots/full_world_accuracy_percent.svg)

![full: Dev validation retrieval loss](plots/full_dev_retrieval_loss.svg)

![full: Dev validation Rank-1 percent](plots/full_dev_rank1_percent.svg)

![full: Dev validation Rank-5 percent](plots/full_dev_rank5_percent.svg)

![full: Learning rate at epoch end](plots/full_lr_last.svg)

## Configuration and environment

```json
{
  "seeds": [
    0,
    1,
    2
  ],
  "alignment": {
    "coordinate_origin": 0,
    "template_112": [
      [
        38.2946,
        51.6963
      ],
      [
        73.5318,
        51.5014
      ],
      [
        56.0252,
        71.7366
      ],
      [
        56.1396,
        92.2848
      ]
    ],
    "image_size": 120,
    "interpolation": "bilinear",
    "border": "black"
  },
  "training": {
    "optimizer": "AdamW",
    "weight_decay": 0.1,
    "betas": [
      0.9,
      0.999
    ],
    "eps": 1e-08,
    "poly_power": 1.0,
    "clip_grad_norm": 5.0,
    "cosface_scale": 64.0,
    "cosface_margin": 0.4,
    "horizontal_flip_probability": 0.5,
    "partial_scope": "all_moe",
    "freeze_batchnorm_statistics": true,
    "num_workers": 0,
    "drop_last": false,
    "adamw_foreach": false,
    "activation_checkpointing": true,
    "grad_scaler": {
      "init_scale": 65536.0,
      "growth_factor": 2.0,
      "backoff_factor": 0.5,
      "growth_interval": 2000
    }
  },
  "stages": {
    "warmup": {
      "epochs": 10,
      "warmup_epochs": 2,
      "batch_size": 16,
      "lr": 0.001,
      "amp": false,
      "aux_multiplier": 0.0
    },
    "partial": {
      "epochs": 15,
      "warmup_epochs": 1,
      "batch_size": 8,
      "lr": 1e-05,
      "amp": true,
      "aux_multiplier": 10.0
    },
    "full": {
      "epochs": 5,
      "warmup_epochs": 1,
      "batch_size": 8,
      "lr": 5e-06,
      "amp": true,
      "aux_multiplier": 10.0
    }
  },
  "evaluation": {
    "batch_size": 8,
    "precision": "fp32",
    "flip_test": false,
    "tie_rule": "ascending_subject_id"
  },
  "validation": {
    "retrieval_temperature": 0.1
  },
  "memory": {
    "headroom_gib": 0.5,
    "probe_batches": 2
  },
  "benchmark": {
    "warmup": 20,
    "iterations": 100,
    "subjects": [
      44,
      54,
      65,
      76,
      87
    ]
  },
  "selection": {
    "metric": "dev_overall_rank1",
    "ties": "earliest_epoch"
  },
  "execution": {
    "deterministic": true,
    "tf32": false
  }
}
```

```json
{
  "python": "3.12.13",
  "platform": "Linux-6.18.60-1-lts-x86_64-with-glibc2.44",
  "cpu": "11th Gen Intel(R) Core(TM) i9-11900K @ 3.50GHz",
  "cpu_count": 16,
  "ram_gib": 62.69,
  "torch": "2.7.1+cu128",
  "torchvision": "0.22.1+cu128",
  "numpy": "1.26.4",
  "pillow": "10.4.0",
  "cuda_build": "12.8",
  "torch_threads": 8,
  "torch_interop_threads": 8,
  "cuda_allocator_config": "default",
  "gpu": "NVIDIA GeForce RTX 3080 Ti",
  "gpu_memory_gib": 11.68,
  "compute_capability": [
    8,
    6
  ],
  "driver": "615.78.08"
}
```

## Limits

The default partial mask trains about 89.26% of backbone parameters. Frozen BatchNorm statistics and trainable normalization affine weights are separate choices. Seed SD describes optimization variation on the same subjects. SCface gains alone do not measure retained source-domain accuracy.

Earlier supplied repositories contain Test observations. A rerun does not make those identities unseen again; disclose their development history.
