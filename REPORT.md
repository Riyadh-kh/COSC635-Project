# FaceMoE transfer from TinyFace to SCface

## Objective and method

We evaluated whether subject-disjoint SCface adaptation improves a FaceMoE checkpoint pretrained on TinyFace. We aligned 2,080 visible-light images from 130 SCface subjects to 120 × 120 using four landmarks. The World identities trained a CosFace head on the frozen backbone and then fine-tuned the specified modules. Development Rank-1 selected one checkpoint per seed. The fixed Test evaluation ranked gallery identities by cosine similarity of normalized 512-D embeddings.

## Held-out Test results

| Model | Overall Rank-1 | Overall Rank-5 | 4.2 m Rank-1 | 2.6 m Rank-1 | 1.0 m Rank-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TinyFace zero-shot | 98.760% | 100.000% | 96.279% | 100.000% | 100.000% |
| Partial, mean ± sample SD | 99.483% ± 0.323 pp | 100.000% ± 0.000 pp | 98.450% ± 0.968 pp | 100.000% ± 0.000 pp | 100.000% ± 0.000 pp |
| Full, optional | 99.380% ± 0.000 pp | 100.000% ± 0.000 pp | 98.140% ± 0.000 pp | 100.000% ± 0.000 pp | 100.000% ± 0.000 pp |
| BRIAR zero-shot, optional | 97.054% | 99.070% | 91.628% | 99.535% | 100.000% |

Partial adaptation improved mean Rank-1 by 0.724 percentage points overall and by 2.171 points at 4.2 m. The three partial seeds made 4, 5 and 1 Test Rank-1 errors, compared with 8 for TinyFace. All these errors came from the longest distance. The [full Test report](results/all/report.md) gives individual seeds, Rank-5 by distance, routing plots and timing samples. The [Development report](results/all/report_dev.md) gives the selection results.

## Efficiency and representative errors

Each model stores 463.98M backbone parameters. The timing report counts 338.85M effective active parameters per token. Zero-shot mean latency was 39.687 ms per image on the reference RTX 3080 Ti. Partial seeds measured 41.384, 40.944 and 43.189 ms. These are batch-1 FP32 forward and normalization times. The [benchmark records](results/all/benchmarks/) retain all timing samples.

| Model | Test probe | True → predicted subject | True → predicted cosine |
| --- | --- | --- | --- |
| TinyFace zero-shot | 091, camera 2, 4.2 m | 091 → 111 | 0.1209 → 0.1303 |
| Partial seed 2 | 120, camera 3, 4.2 m | 120 → 095 | 0.1412 → 0.2164 |

The complete failure indexes accompany the [Test results](results/all/test/). The reported gains describe SCface transfer. Retention on TinyFace was outside this experiment. The optional full run used five epochs versus fifteen for partial, so the comparison also varies training budget.

[Experiment manifest and provenance](results/all/experiment.json) · [Reproduce these measurements](REPRODUCIBILITY.md)

Credit to the University of Zagreb, Faculty of Electrical Engineering and Computing for SCface. See Grgic, Delac and Grgic, *SCface – surveillance cameras face database*, 2011. [SCface](https://www.scface.org/) · [FaceMoE paper](https://arxiv.org/abs/2606.32040) · [Upstream implementation](https://github.com/Kartik-3004/FaceMoE)
