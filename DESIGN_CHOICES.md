# Task requirements and design choices

## Task requirements

| Requirement | Implementation |
| --- | --- |
| Public TinyFace initialization | Load the pinned FaceMoE weights directly or wrap them under `state_dict_backbone`. WebFace4M pretraining is outside scope. |
| Subject-disjoint SCface protocol | Train on World, select on Development, and evaluate the fixed recipe on Test. Use one frontal gallery image per subject and the 15 visible-light probes from cameras 1–5. Only World uses ImageFolder. |
| Model and alignment | Use the checkpoint-compatible Swin FaceMoE, 120 × 120 landmark-aligned faces, 512-D embeddings, three experts and top-2 routing per token. |
| Stage 0 | L2-normalize embeddings and rank by cosine similarity without model updates. |
| Stage 1 | Freeze the backbone and train CosFace on World for 10 epochs, with two LR warm-up epochs, peak LR `1e-3` and batch 16. |
| Stage 2 | Train the final Swin stage, MoE experts and routers, normalization and embedding head for 15 epochs using AdamW, polynomial decay, AMP, one LR warm-up epoch, peak LR `1e-5` and batch 8. Select on Development. |
| Reporting | Compare zero-shot with partial across three seeds. Report Rank-1/5 overall and by distance, mean and sample SD, active parameters, latency and representative errors. Full tuning and BRIAR zero-shot are secondary. |

## Design choices

| Choice | Reason |
| --- | --- |
| IDs 001–043 / 044–087 / 088–130 | Reuse the World/Development/Test identity partitions in [Wallace et al. §4.2](https://publications.idiap.ch/attachments/reports/2011/Wallace_Idiap-RR-28-2011.pdf). |
| Four-point similarity transform, zero-based annotation coordinates | Fit eyes, nose and mouth center to an ArcFace-derived template scaled from 112 to 120. Use one bilinear warp with black fill. Review previews to check the coordinate interpretation. |
| `pixel / 127.5 - 1`, flips during training with probability 0.5 | Match the upstream loader. Evaluation is FP32 with no flips, TF32 disabled and stable ascending-ID tie handling. |
| Released FaceMoE implementation | Preserve checkpoint tensor shapes and raw selected routing weights. A stock Swin model has different tensor shapes. The archived [configuration](results/all/configuration.json) fixes the remaining parameters. |
| CosFace scale 64, margin 0.4 and router auxiliary weight 10 | Keep explicit loss settings in the experiment config. Warm-up uses only CosFace. Stage 2 keeps router and CosFace computations in FP32. |
| One warm-up per seed; optional full branch shares that seed's warm-up | Repeat the entire adaptation for seeds 0, 1 and 2. The full branch changes trainable scope and training duration. |
| Train normalization affine weights; freeze BatchNorm running statistics | Keep running estimates stable on small batches. The partial recipe trains 414.16M of 463.98M backbone parameters. |
| Highest Development Rank-1, earliest epoch on exact ties | Fix selection independently of Test. Development retrieval loss is a diagnostic. |
| Separate training processes and activation checkpointing | Release GPU state between jobs and reduce retained activations during fine-tuning. |
| Batch-1 device-resident FP32 timing | Time forward plus embedding normalization after 20 warm-ups over 100 timed runs. Exclude I/O, alignment, transfers, matching and routing hooks. Report effective active parameters per token separately from stored parameters and the per-image expert union. |
