# Method and provenance

## What was combined

| Source | Retained | Changed |
| --- | --- | --- |
| A — COSC635 | Four script entry points, backbone reference, simple inference and optional Docker | Task-correct Stage 2 budget, AMP and broader mask; unused backbone families removed |
| B — clean package | Training/evaluation mechanics, subject checks, AMP routing, resume, routing diagnostics, timing and dependency resolution | Flattened into the requested scripts; stronger input identities; no Hatchling or package wrapper |
| C — staged code | Four-landmark similarity method, training flips, backbone fingerprint, per-class checks and trainable names | One Pillow warp to 120, shared paths/config, explicit source-template attribution and complete final suite |

`common.py` holds rules that must agree across all four scripts. The existing
checkpoint-compatible backbone remains in `backbones/swin_moe.py`. No WebFace4M
pretraining code, unrelated model families, patch scripts or legacy results
are included.

## Data and alignment

- World 001–043, Dev 044–087 and Test 088–130 follow Wallace et al., §4.2.
  That paper supplies partitions for verification; this assignment reuses
  them for Rank-1/Rank-5 identification. Each evaluation has its own gallery.
- Use all 16 selected World images per person: one frontal and 15 visible
  probes. Infrared and rotated mugshots are outside the requested selection.
- Cropped frontals use their cropped-image annotations. Available subset
  annotation files are checked against `all.txt`; inconsistent frames fail.
- Origin 0 is an explicit working interpretation inherited from the three
  archives. Their contents do not independently establish the annotation
  origin. Zero-based array indexing alone is not proof of annotation origin.
- Fit translation, rotation and uniform scale to four equally weighted
  landmarks, without reflection or shear. Image-left and image-right eyes
  are sorted by x; nose and mouth remain the other two correspondences.
- C's template is derived from InsightFace's five-point canonical template,
  replacing its two mouth corners with their midpoint and scaling 112 to 120.
  This is a four-point adaptation, not an unchanged five-point standard.
- The NumPy fit minimizes the same non-reflecting similarity objective as C's
  four-point `SimilarityTransform.estimate`. For centered source/target arrays
  u/v, a = sum(u·v)/sum(||u||²), b = sum(u_x v_y − u_y v_x)/sum(||u||²);
  the linear map is [[a,-b],[b,a]], with translation matching the centroids.
  Tests compare it with an independent eight-equation least-squares solve.
- Sampling uses one Pillow bilinear inverse warp with explicit pixel-center
  conversion, constant black fill and RGB PNG output. It avoids new OpenCV
  and scikit-image dependencies. It is not pixel-identical to C's two-step
  OpenCV sampling, so fresh recognition measurements are required.
- Preparation logs residuals and outside landmarks without dropping valid
  protocol samples. Predetermined QA previews cover only World/Dev.

## Model and adaptation

The supplied backbone is attributed to FaceMoE snapshot
`f0972d487ed4fe20bce701840e4a3ee2da2f4c4e`. Its custom 120-pixel architecture
has patch size 6, widths 384/768/1536, depths 2/18/2, attention heads 8/16/16,
window size 5 and a 512-dimensional embedding. It is not a stock Swin-B factory.
Absolute position embeddings, patch normalization, MLP ratio 4, qkv bias,
head dropout 0.25 and maximum DropPath 0.05 retain the supplied defaults.

Changes to the reference backbone are limited to:

1. B's local small helpers replace the timm dependency; unused factories and
   optional fused imports are omitted.
2. Router arithmetic stays FP32 under AMP; expert contributions are cast to
   the accumulation dtype. Tensor names/shapes and raw-logit mixing are kept.
3. The tiny DropPath schedule is constructed on CPU explicitly so meta-device
   checkpoint loading can avoid allocating a second random 1.86 GB backbone.
   State loading is strict and optimizers are created afterwards.
4. The formerly inactive `use_checkpoint` flag now invokes non-reentrant
   block activation checkpointing during gradient-enabled adaptation, with
   RNG preservation. It changes retained activations, not tensor keys or
   inference computation. Checkpointing defaults on for partial/full training.

The inspected source weights expert outputs with selected **raw logits**.
The paper describes softmax-normalized selected logits. The primary
reproduction preserves the source computation; it does not silently change
the released model to match that equation. Similarly, the implemented logit
regularizer is 1e-3 times mean squared logits, and the balance coefficient is
1e-2, summed across 22 blocks. Stage 2 uses the upstream outer multiplier 10.
Balanced top-2 routing can contribute about 4.4 to total loss before identity
loss; interpret the separately logged identity loss.

The default broad mask trains 414,158,112 of 463,981,776 backbone parameters
(89.26%). It updates all MoE modules and normalization affine weights plus the
final stage and embedding head. Earlier attention and nonlisted parameters
remain frozen. This follows the task's separately named module clauses; it
is not a claim of parameter-efficient adaptation. `partial_scope=final_stage`
is available only as a separately configured, narrower secondary experiment.

CosFace uses normalized features and weights, margin 0.4, scale 64 and a fresh
bias-free 512×43 head. These exact values are inherited defaults, not proven
SCface optima. Stage 1 freezes both backbone parameters and buffers; its final
fingerprint must match the initial state. Small handoff checkpoints reference
the unchanged source by relative path and hash. Adapted checkpoints contain
the complete backbone.

AdamW uses weight decay 0.1, betas (0.9,0.999), epsilon 1e-8 and no decay on
biases, norm affine and positional parameters. `foreach=false` avoids that
optimizer's extra tensor-list peak memory. BatchNorm statistics stay fixed
while Stage 2 affine parameters can train. These are explicit small-data
choices, not conclusions inferred from cross-archive accuracy differences.

Polynomial power 1 means linear decay after warm-up. For zero-based attempted
batch u, W warm-up attempts and T total attempts, LR factors are (u+1)/W in
warm-up and (T−1−u)/(T−W−1) afterwards. The first decay attempt uses peak LR and
the final attempt uses zero. Schedule progress includes AMP-skipped attempts;
both attempted and successful updates can be recovered from the logs.

## Evaluation and reproducibility

Each seed receives its own classifier warm-up. Complete adaptation repeats
classifier initialization, data order and flips, then partial training. The
full branch shares only the matching seed's warm-up. A shared warm-up across
all seeds would instead estimate variation conditional on one classifier.

The complete process verifies zero-shot Dev inference before adaptation,
runs each seed's Stage 1 and Stage 2, selects by overall Dev Rank-1 and saves
the earliest exact tie. Optional full fine-tuning branches from the same warmed
classifier. BRIAR remains zero-shot. The final suite starts only after every
selected model and benchmark is recorded; repeated final commands reuse
matching outputs instead of repeating Test inference.

FP32, no inference flips, normalized embeddings and cosine scores are shared
across models. Exact score ties use ascending gallery identity. Report the
three individual adaptation runs plus mean and sample SD (`ddof=1`); one run
has no estimable seed SD. Seed SD is not uncertainty over new subjects.

### Validation loss and curves

Development is the validation partition. Training records World CosFace loss
and classifier accuracy separately from Dev Rank-1/Rank-5 and gallery-retrieval
loss. The World classifier has 43 output identities; the 44 different Dev
identities cannot be assigned to those output classes for ordinary CosFace
validation. The held-out gallery provides the appropriate evaluation classes.

For normalized probe p, gallery embeddings g_j and correct gallery index y,
the diagnostic is the mean over probes of
`log(sum_j exp(cos(p,g_j)/T)) - cos(p,g_y)/T`, with fixed T = 0.1 by default.
The implementation uses a stable log-sum-exp calculation. This is standard
multiclass cross entropy applied to gallery cosine logits, without a CosFace
margin or learned World classifier. T is a declared diagnostic scale, not a
calibrated probability temperature or a claim of a SCface-optimal value.
It changes the loss scale, not cosine ranking. The ordinary cross-entropy
definition and class-index requirement are documented in
[PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/2.7/generated/torch.nn.CrossEntropyLoss.html).

Validation runs in FP32 evaluation mode without augmentation or gradients.
It does not enter the training objective, and Dev Rank-1 remains the sole
selection criterion. Every probe has equal weight; per-distance losses use
their own probe subsets. Losses depend on gallery size and temperature and
are not numerically comparable to World CosFace losses or to another gallery
configuration. Their plots therefore have separate axes/figures.

Stage 1 leaves embeddings unchanged. Its Dev metrics are measured once per
warm-up run and reused across epochs, while preserving Python, NumPy, Torch,
CUDA and loader RNG states around the extra pass. Stage 2/full validation
uses the existing per-epoch inference pass. `evaluate.py --curves` reads only
saved CSV rows, including legacy logs and unfinished runs; it does not read
Test data or require the completed experiment manifest. Missing older loss
measurements stay absent, and an incomplete final CSV line is ignored.

Total stored parameters, trainable parameters and active parameters are
different. Effective active per token is shared + 2/3 of expert banks:
338,850,768 parameters. Per-image unions can touch all experts. Benchmarking
uses the configured five Dev subjects, all their selected observations, a
fixed shuffled order, 20 warm-ups and 100 timed batch-1 forwards. It includes
embedding normalization and synchronized CUDA, excluding I/O, transfer,
alignment and matching. Routing hooks run outside timing. Raw timings and
exact timed paths are saved.

Data image hashes, manifest/alignment identity, code/dependency identity,
initialization hash, configuration and runtime prevent changed experiments
from being silently resumed or averaged. This is normal run metadata in
existing files, with no separate ledger or audit directory. Hardware metadata
records CPU, RAM, OS, GPU/VRAM, driver, CUDA build and library versions.

Earlier archives contain Test observations, and B explicitly acknowledges
earlier Test access. A fixed rerun does not restore an unseen Test split;
disclose this history. Target transfer does not establish retained TinyFace
accuracy without an additional source-domain evaluation. Full versus partial
budgets differ under the task, so that optional comparison is not a controlled
test of trainable scope alone.

### Memory investigation and cumulative update

The supplied B logs record the same 414,158,112 trainable backbone parameters,
batch 8 and AMP, using a GeForce RTX 3080 Ti and Torch 2.7.1+cu128. Its AdamW
does not explicitly disable foreach; the combined implementation already did.
C records the same mask/batch/AMP, `foreach=false`, an RTX 4070 Laptop GPU and
Torch 2.11.0+cu128; its backbone dependency is external and its stages are
separate programs. These records do not establish identical available VRAM,
allocator state, live peaks or execution conditions.

The reported failure follows seed 1's completed warm-up. In the complete
runner that is consistent with entry to partial adaptation after a previous
seed; without the original traceback it does not locate the failing operation.
The error reports 9.45 GiB allocated plus approximately 0.80 GiB reserved but
unused, with only 29.69 MiB device-free. Fragmentation is possible, but a tiny
failed allocation does not imply the remaining training peak needs only 20 MiB.

Current GPU jobs run in fresh processes. Activation checkpointing reduces
retained block activations, while a preflight checks the actual recipe before
warm-up. It uses the parameter-memory floor, initializes every trainable
AdamW state and then runs World backward batches with those states resident.
The probe also exercises an FP32 validation-size forward. It reports allocated,
reserved and available memory and stops on failure or inadequate headroom.
No numerical VRAM reduction is asserted without running this probe on hardware.
See README.md for the complete update/restart commands and ASSUMPTIONS.md for
the independent protocol choices. There is no separate update-step document.

## Licenses and sources

| Material | Source and terms |
| --- | --- |
| Backbone and adapted project code | MIT; original copyright notice is retained in `backbones/LICENSE` and the root license |
| TinyFace and BRIAR checkpoints | [Official FaceMoE model card](https://huggingface.co/kartiknarayan/FaceMoE), labeled Apache-2.0; separate from this code license |
| SCface images and annotations | [Official SCface release terms](https://scface.org/) and applicable distribution terms; no images are bundled or relicensed here |
| Installed dependencies and Docker base | Their own distributed licenses; not vendored into this source archive |

The weight revision is `17296be68de1cba76da667cb3a158494c780edb8`.
The TinyFace expected SHA-256 comes from A's documented checkpoint;
`download.json` records the actual downloaded file. Raw weights and trained
checkpoints are external because of their size, not missing source components.
The root MIT license covers source code. Include the upstream model card,
checkpoint license and training provenance with separately shared adapted
weights; this repository does not relicense SCface or its images.

References supporting the decisions:

- [FaceMoE paper](https://arxiv.org/pdf/2606.32040) and [official code](https://github.com/Kartik-3004/FaceMoE).
- [FaceMoE training](https://github.com/Kartik-3004/FaceMoE/blob/main/train_full.py): auxiliary multiplier and gradient clipping.
- [FaceMoE data loader](https://github.com/Kartik-3004/FaceMoE/blob/main/dataset.py): RGB normalization and horizontal flips.
- [Wallace et al. 2011, §4.2](https://publications.idiap.ch/attachments/reports/2011/Wallace_Idiap-RR-28-2011.pdf): subject ranges and observation protocol.
- [Bob SCface annotations](https://pythonhosted.org/bob.db.scface/py_api.html): eyes, nose and mouth center.
- [InsightFace template](https://github.com/deepinsight/insightface/blob/master/python-package/insightface/utils/face_align.py): canonical landmark geometry.
- [CosFace, CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Wang_CosFace_Large_Margin_CVPR_2018_paper.html): normalized cosine-margin classification.
- [AdamW, ICLR 2019](https://arxiv.org/abs/1711.05101): decoupled weight decay.
- [PyTorch AMP](https://docs.pytorch.org/docs/2.7/notes/amp_examples.html) and [reproducibility](https://docs.pytorch.org/docs/2.7/notes/randomness.html): scaling, clipping and determinism limits.
- [Pillow coordinates](https://pillow.readthedocs.io/en/stable/handbook/concepts.html#coordinate-system): sampling conventions.
- [PyTorch checkpoint loading](https://docs.pytorch.org/tutorials/recipes/recipes/module_load_state_dict_tips.html): meta loading and `assign=True`.
- [uv project packaging](https://docs.astral.sh/uv/concepts/projects/config/#project-packaging): a script project can disable packaging.

## Validation of this source release

The release was checked for Python syntax, uv lock consistency and CPU
requirements export. Twenty tests passed; six Torch-dependent tests were
skipped because PyTorch was unavailable. Executed tests cover the four-point fit against an
independent linear solver, pixel-center warping, all 2,080 synthetic protocol
observations, subject/role counts, annotation disagreement, changed inputs,
cache identity checks, rank ties, seed statistics, download resumption,
stable gallery-retrieval loss, probe-weighted validation losses, unfinished
legacy logs, memory-floor/capacity arithmetic, isolated-job commands, OOM
diagnostics and report/SVG generation. Synthetic tests are not recognition results.

The build workspace has Python 3.12.14, NumPy 2.3.5 and Pillow 13.0.0, but no
PyTorch or GPU. Package downloads were blocked. Therefore fresh installation
of the locked environment, Torch-specific tests, public-checkpoint inference,
AMP training, GPU latency and Docker execution were not validated here. The
conditional Torch tests are supplied; run the complete suite in the locked
CPU/CUDA environment before the actual experiments. This repository includes
no newly measured SCface performance claims.
