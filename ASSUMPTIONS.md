# Experimental choices and assumptions

The assignment fixes the main protocol. The remaining choices below are
explicit defaults, not claims that they are optimal for SCface.

| Choice | Basis or reason |
| --- | --- |
| TinyFace initialization; no WebFace4M pretraining | Assignment scope. Pin the public weight revision and record its SHA-256 so initialization is identifiable. [1] |
| World 001–043, Dev 044–087, Test 088–130 | Wallace et al. §4.2 supplies these subject partitions. Its original verification partitions are reused for the assignment's identification task. [2] |
| One frontal gallery and cameras 1–5 at three distances | Assignment selection: 16 images/person, 2,080 total; only the 688 World images train. Dev/Test have separate galleries. |
| Zero-based annotation coordinates | Working interpretation, not a verified SCface standard. Check landmark/image pairing and World/Dev previews before training; inconsistent annotation frames fail. |
| Four-point similarity alignment without reflection | Eyes, nose and mouth center match the supplied annotations. Rotation, translation and uniform scale preserve facial geometry without shear. [3] |
| ArcFace-derived target, scaled 112→120 | Use the published canonical eye/nose positions and midpoint of its mouth corners. This is a declared four-point adaptation, not an unchanged five-point standard. [4] |
| One bilinear Pillow warp, black fill, RGB PNG | One sampling operation avoids repeated resizing; black padding is explicit. Correct pixel-center coordinates in the inverse map. No interpolation restores missing detail. [5] |
| RGB normalization `pixel/127.5 - 1`; training flips p=0.5 | Matches the released face-recognition loader convention. No inference flips keeps the primary protocol identical across checkpoints. [1] |
| Custom Swin FaceMoE, N=3, k=2, embedding=512 | Use checkpoint-compatible tensor names/shapes: patch 6, widths 384/768/1536, depths 2/18/2, heads 8/16/16, window 5. A stock Swin-B factory is not interchangeable. [1] |
| Preserve selected raw-logit expert weights | This is the inspected released computation. Softmax-normalizing those weights would change the initialized model. [1] |
| CosFace scale 64, margin 0.4 | Explicit baseline settings for normalized cosine-margin classification; not measured SCface optima. The classifier contains only World identities. [6] |
| Separate warm-up for each seed | Repeating the whole adaptation includes classifier initialization, sample order and flips. A shared warm-up conditions all repeats on one classifier and omits its variability. Assignment requires three adaptation seeds. |
| Same seed's warm-up for partial and optional full tuning | Paired initialization makes that comparison easier to interpret. Five full epochs versus fifteen partial epochs still confounds scope and training budget. |
| Broad partial mask: all experts/routers and normalization affine weights, final stage and head | Follows the assignment's separately named modules. It trains 414,158,112/463,981,776 backbone parameters (89.26%); it is not parameter-efficient adaptation. |
| Fixed BatchNorm running statistics; trainable affine weights | Small target batches can give unstable running estimates. Keeping source statistics is a conservative default; it does not freeze LayerNorm or BatchNorm affine parameters. |
| AdamW: decay 0.1, betas (0.9,0.999), epsilon 1e-8; no decay on biases/norm/positions | Explicit baseline optimizer choices. Decoupled decay follows AdamW; these hyperparameters are not asserted to be target-optimal. `foreach=false` avoids its extra tensor-list memory. [7,8] |
| Polynomial power 1, clipping norm 5; required LR/batch/epoch budgets | Power 1 gives an explicit linear post-warm-up decay. Clipping limits large gradient updates; task-specified budgets remain unchanged. |
| Router squared-logit coefficient 1e-3, balance coefficient 1e-2, outer multiplier 10 | Preserve the reference auxiliary objective; log identity and auxiliary losses separately because their scales differ. [1] |
| FP16 AMP with FP32 router, CosFace and inference | Reduce expensive activation precision while keeping routing/loss arithmetic and cross-model evaluation consistent. AMP leaves FP32 parameters and AdamW state resident. [8] |
| Non-reentrant block checkpointing, RNG preservation | Recompute activations instead of retaining them; support frozen inputs with trainable expert parameters. No parameter keys, batch sizes or trainable scope change. Inference bypasses checkpointing. [9] |
| Fresh process per GPU job | Process exit releases models, optimizer state and allocator caches between seeds/stages. It prevents cross-job retention but cannot fix a single job whose live peak exceeds VRAM. [8,10] |
| Preflight floor plus measured World probe; 0.5 GiB headroom | Floor = FP32 weights + gradients + two AdamW moments. Allocate all optimizer states before two backward batches; include an FP32 validation-size forward. Headroom is an engineering guard, not a proven minimum; routing-dependent later peaks can differ. |
| Dev retrieval loss at fixed temperature 0.1 | Cross entropy over correct gallery cosine logits supplies a smooth diagnostic for unseen identities. The World head has different classes. Temperature declares its scale; loss is not calibrated or used for selection, and is not numerically comparable to training CosFace loss. [11] |
| Stage 1 Dev metrics measured once and repeated | Its feature extractor and buffers are unchanged, so gallery/probe embeddings are unchanged. Preserve RNG around that pass. Imported verified warm-ups can reuse the measured identical zero-shot backbone. |
| Highest overall Dev Rank-1; earliest exact tie | Required subject-disjoint selection; a predetermined tie rule avoids extra tuning. Test never selects epochs or settings. |
| Normalized cosine ranking; exact ties by ascending identity | Same deterministic ranking for every model. Rank-1/Rank-5 are closed-set identification within the held-out gallery; there is no unknown-person threshold. |
| Three seeds; mean and sample SD (`ddof=1`) | Report optimization variability across independent adaptation runs. A fixed zero-shot baseline has no adaptation-seed SD. Three-seed SD is not uncertainty over new subjects. |
| Active per token distinguished from resident/image-active parameters | Shared parameters + 2/3 of expert banks gives 338,850,768 effective active parameters/token. All three banks stay resident; an image may use every expert across tokens. |
| Batch-1 FP32 device-resident latency | Fix five Dev subjects, 20 warm-ups and 100 timed forwards with synchronization. Exclude I/O, transfer, alignment, matching and routing hooks; save exact inputs and timings. |
| Recognized completed warm-ups may be imported; old adapted runs are rerun | Preserve training work only after checking data, initialization, labels, hyperparameters, seed and frozen tensors. Keep original provenance and do not mix Stage 2 implementations in one three-seed mean. |
| Target gains do not prove source-domain retention or restore a blind Test | A source evaluation would be needed to measure retained TinyFace accuracy. Disclose prior Test access; rerunning the same subjects does not make them unseen. |

Code is MIT with the original notice retained. Public weights are separately
labeled Apache-2.0; SCface retains its release/distribution terms. No data or
weights are bundled or relicensed. [1,12]

References:

1. [FaceMoE code](https://github.com/Kartik-3004/FaceMoE), attributed snapshot `f0972d487ed4fe20bce701840e4a3ee2da2f4c4e`; [weights](https://huggingface.co/kartiknarayan/FaceMoE), revision `17296be68de1cba76da667cb3a158494c780edb8`.
2. [Wallace et al. 2011, §4.2](https://publications.idiap.ch/attachments/reports/2011/Wallace_Idiap-RR-28-2011.pdf).
3. [Bob SCface annotations](https://pythonhosted.org/bob.db.scface/py_api.html).
4. [InsightFace canonical template](https://github.com/deepinsight/insightface/blob/master/python-package/insightface/utils/face_align.py).
5. [Pillow coordinate system](https://pillow.readthedocs.io/en/stable/handbook/concepts.html#coordinate-system).
6. [CosFace, CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Wang_CosFace_Large_Margin_CVPR_2018_paper.html).
7. [AdamW, ICLR 2019](https://arxiv.org/abs/1711.05101).
8. [PyTorch AdamW](https://docs.pytorch.org/docs/2.7/generated/torch.optim.AdamW.html), [AMP](https://docs.pytorch.org/docs/2.7/notes/amp_examples.html), [CUDA memory](https://docs.pytorch.org/docs/2.7/notes/cuda.html#memory-management).
9. [PyTorch activation checkpointing](https://docs.pytorch.org/docs/2.7/checkpoint.html).
10. [PyTorch reference-cycle diagnosis](https://pytorch.org/blog/understanding-gpu-memory-2/).
11. [CrossEntropyLoss definition](https://docs.pytorch.org/docs/2.7/generated/torch.nn.CrossEntropyLoss.html).
12. [SCface release](https://scface.org/).
