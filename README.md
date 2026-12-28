# E000036 — Ternary quaternion layers on CIFAR-10: does the parameter saving of quaternion structure add to that of ternary weights without adding loss?

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000036 |
| Techniques | quaternion (Hamilton product) convolution and linear layers, absmean ternary weights (BitNet b1.58) with a straight-through estimator, parameter-matched real control (half width), equivalence testing (TOST, Holm), independent tuning draws per arm, same-length tuning |
| References | [1], [2], [3], [4] |
| Pros / cons | + Pre-registered thresholds and full protocol: four arms each tuned with 12 independent trials of 3 tuning seeds at the final length, 10 seeds per arm, TOST within 1.0 pp with Holm over two contrasts; Separates the cost of ternary weights (2.15 pp for the real half-width network, 0.63 pp for the quaternion network) from the cost of quaternion structure (1.35 pp in full precision, 0.17 pp in ternary), instead of reporting a single sum; Corrects the earlier matched-parameter equivalence of quaternion and real layers (E000009) with a stricter tuning protocol, with large effects (d of about 5) and tight intervals / − The pre-registered second equivalence (against the full-precision real half-width network) fails by about 1 pp, so the headline claim of additive savings is not supported; the first equivalence compares two ternary arms only; One small CNN, one dataset, 20 epochs, one quantizer (absmean, one scale per layer) with a full-precision first layer, classifier and batch norm; the selected learning rate of the real half-width arm is at the upper end of the common range, so its full-precision reference may be slightly under-tuned or over-favoured by the range; Parameter matching is on latent parameters (95 690 against 92 394); the arms differ in width, activations and compute, and the quaternion arms take about twice as long per run; the tuned learning rates and weight decays differ between arms, so differences mix the layer type with its configuration |
| Potential benefits | A measured price list for combining low-bit and hypercomplex layers on a small CNN: ternary weights cost about 2 pp in a real network and 0.6 pp in a quaternion one, and quaternion layers at matched parameters cost 1.4 pp in full precision but nothing in ternary, so the combined network is 2 pp below the full-precision real network with about 1.58 bits per weight |
| Processing time | 01:43:41 |
| Conclusion | H1 is not supported, against my expectation of about 30% only in its second half: on CIFAR-10 (20 epochs, 10 seeds, each arm tuned with 12 independent trials of 3 tuning seeds at the final length) the ternary quaternion network is equivalent within +-1.0 pp to the ternary real half-width network with the same latent parameters (C1: +0.17 pp [-0.16, +0.51], Holm p = 7e-5; 83.32 +- 0.39 against 83.14 +- 0.32), but it is 1.98 pp [-2.29, -1.67] below the full-precision real half-width network (C2 not shown, Holm p = 1; 85.30 +- 0.25), so the two savings do not add without a loss of about 2 pp. Exploratory: ternary weights cost 2.15 pp [1.88, 2.43] in the real half-width network and only 0.63 pp [0.31, 0.94] in the quaternion network, and in full precision the quaternion network is 1.35 pp [1.11, 1.60] below the real half-width network at matched parameters (83.94 against 85.30), so the equivalence found at matched parameters in E000009 (+0.07 pp, 15-epoch single-seed tuning, 30-epoch finals) is not replicated under this protocol. Limits: one small CNN, one dataset, 20 epochs, one absmean quantizer with one scale per layer, full-precision first and last layer; the selected learning rate of the real half-width network (0.0100) is at the top of the search range; parameter matching is on latent parameters and the quaternion networks take twice as long per run in eager PyTorch. |
| Concluded on | 2026-12-28 |
| Fields that may benefit | image classification, low-bit neural networks, hypercomplex networks |
| Relevance at conclusion | 2.18N 2.5 · E 2.5 · R 3 · T 1.25 · A 1 · C 2 |
| Relevance at last commit | 2.18N 2.5 · E 2.5 · R 3 · T 1.25 · A 1 · C 2 |
| DOI (Zenodo) | [10.5281/zenodo.25722012](https://doi.org/10.5281/zenodo.25722012) (all versions); v1.0.0: [10.5281/zenodo.25722013](https://doi.org/10.5281/zenodo.25722013) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000036](https://huggingface.co/datasets/Vigomba/experimentsAI-E000036) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-28 · ERS at conclusion: 2.18 · ERS at last commit: 2.18 · Total processing time: 01:43:40 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · Queue of 2026-12-23 (completing the count) · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000036` before the first run. `derived_from`: E000009.

## 1. Intention and hypothesis

E000009 found that quaternion layers are equivalent to real layers at matched parameters (+0.07 pp, TOST within 1 pp) and lose 3.8 pp at equal width; E000007 found absmean-ternary weights within about 1 pp of full precision. A quaternion layer stores a quarter of the weights of a real layer of the same width, and a ternary weight needs log2(3) = 1.58 bits instead of 16 or 32. If the two savings add, a ternary quaternion network would have about 4x fewer weights than the real network of the same width and 1.58 bits per weight. The queue entry's prediction (sum without sum of losses) is a sum-of-nulls prediction and I test it as an equivalence. The two searches of 2026-12-27 found ternary weights on real-valued networks [1], quaternion networks with fewer parameters [2] and pruned quaternion networks [3], but no network whose quaternion components are ternary.

- **Data:** CIFAR-10 (torchvision download, about 163 MB), standardisation, random crop (reflect-pad 4) and horizontal flip on GPU; tuning on the fixed 45k/5k split of E000009 (permutation seed 12345), final runs on the 50k training images and the 10k test set after the last epoch.
- **Arms (same CNN as E000009: conv 64-64-128-128 with batch norm and pooling, global average pool, head of two layers of width 256, classifier):** `real_half` (real layers at half width, 32-32-64-64, head 128; full precision), `quat` (quaternion layers at full width), `real_half_tern` and `quat_tern` (the same two with absmean-ternary weights, scale = mean absolute value per layer, straight-through estimator, in convs 2-4 and the two head layers; for the quaternion arm the four component tensors of a layer are ternarized jointly with one scale before the Hamilton block weight is built). The first convolution, the classifier and all batch-norm layers are full precision real in every arm. Latent parameter counts: quaternion arms 95 690, real half-width arms 92 394 (a 3.6% difference); parameter counts are printed by the smoke test and reported in the results.
- **Training:** AdamW, one-cycle (15% warm-up), batch 256, bf16, 20 epochs. **Tuning (equal budget per arm, same length as the final run):** 12 independent random-search trials per arm (own random stream; lr log-U[3e-4, 1e-2], weight decay log-U[1e-5, 0.1], head-initialization multiplier log-U[0.1, 3]), each with 3 tuning seeds (1000, 1001, 1002) on the 45k/5k split; score = mean validation accuracy. 4 x 12 x 3 = 144 tuning runs. **Final runs:** seeds 0 to 9, 40 runs; a diverged run is scored at chance and counted.
- **Confirmatory (TOST within +-1.0 pp, Holm over 2):** C1 quat_tern - real_half_tern; C2 quat_tern - real_half. **H1** = both equivalences shown. The margin of 1.0 pp is the queue review's.
- **Exploratory (uncorrected):** all other pairs (quat against real_half, the cost of ternary weights in each family), seconds per run, divergences, storage in bits (ternary weights at 1.58 bits).
- **Adaptation of the queue entry:** the queue entry asks for matched parameters and ternary levels; the matched control is the real half-width network (as in E000009) with the same ternary quantizer; tuning is lengthened from E000009's 15-epoch single-seed search to the full protocol (3 tuning seeds, same length as the final run, 20 epochs instead of 30 to keep the cost near 2 GPU hours); logged in the approval log.
- **Expectation written before the run:** ternary weights cost about 0.5 to 1.5 pp at these small widths (32 channels in the real half-width arm is narrow); the quaternion structure is equivalent to the real one (E000009); C1 is likely shown, C2 is the weak point because the ternary arms start about 1 pp below full precision. I put H1 at about 30%.
- **Disclosure:** the analysis was tested on synthetic data; before the pre-registration commit I ran a 1-epoch smoke test of the four arms with one fixed untuned configuration (validation accuracy 58 to 60%; its log is in `logs/runs.jsonl`; not used for any decision); no tuning or final run was made before the plan was pushed; I know the results of E000009 and E000007 (these are the parents).
- **Literature (two real searches, 2026-12-27):** [1], [2], [3]; no ternary quaternion network was found.

## 2. Methodology

### 2.1 Data
CIFAR-10, torchvision download (about 163 MB); the 45k/5k split for tuning is fixed.

### 2.2 Models and schedule
As described above (`src/model.py`, `src/main.py`). Quaternion layers are ordinary convolutions and linear maps with a Hamilton block weight built from the four component tensors on every forward pass (slower in eager PyTorch; no speed claim is made).

### 2.3 Reproduce
```bash
cd experiments/E000036-ternary-quaternion-cifar10
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.4 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). 40 final runs (10 seeds in each of 4 arms), 0 diverged; 144 tuning runs (4 arms x 12 trials x 3 tuning seeds, 20 epochs). Latent parameters: quaternion arms 95 690, real half-width arms 92 394 (swapped layers 89 088 in all four).

### 3.1 Test accuracy and the confirmatory contrasts

Test accuracy (%) after the last epoch, 10 seeds per arm

| Arm | Test acc. mean +- std | Params (total / swapped) | Diverged | s / run |
|---|---|---|---|---|
| real_half | 85.30 +- 0.25 | see §2.2 | 0 | 23 |
| quat | 83.94 +- 0.26 | see §2.2 | 0 | 48 |
| real_half_tern | 83.14 +- 0.32 | see §2.2 | 0 | 26 |
| quat_tern | 83.32 +- 0.39 | see §2.2 | 0 | 49 |

Confirmatory contrasts: TOST within +-1.0 pp, Holm over 2

| Contrast | Difference [95% CI] (pp) | 90% CI | TOST p | p (Holm) | Equivalent? |
|---|---|---|---|---|---|
| C1: quat_tern - real_half_tern | +0.17 [-0.16, +0.51] | [-0.10, +0.45] | 3.62e-05 | 7.24e-05 | yes |
| C2: quat_tern - real_half | -1.98 [-2.29, -1.67] | [-2.24, -1.72] | 1 | 1 | no |

H1 (C1 and C2 both equivalent): **not supported**

Exploratory (uncorrected): difference of means [95% CI] in pp, Welch

| Pair | Difference [95% CI] | d |
|---|---|---|
| real_half - quat | +1.35 [+1.11, +1.60] | +5.21 |
| real_half - real_half_tern | +2.15 [+1.88, +2.43] | +7.45 |
| real_half - quat_tern | +1.98 [+1.67, +2.29] | +6.00 |
| quat - real_half_tern | +0.80 [+0.52, +1.08] | +2.73 |
| quat - quat_tern | +0.63 [+0.31, +0.94] | +1.88 |
| real_half_tern - quat_tern | -0.17 [-0.51, +0.16] | -0.49 |

Tuning (mean validation accuracy of 3 tuning seeds): quat best 83.10, median 78.12; quat_tern best 82.94, median 76.93; real_half best 84.59, median 82.32; real_half_tern best 82.36, median 76.87


**Reading by the pre-registered rule:** C1 (ternary quaternion against ternary real) is **shown** (Holm p = 7e-5) and C2 (ternary quaternion against full-precision real, both at about 93 000 latent parameters) is **not shown**: the difference is -1.98 pp with a 90% interval of [-2.24, -1.72], entirely outside the 1.0 pp margin. **H1 is not supported** (my expectation was about 30%, with C2 as the weak point, as it turned out).

### 3.2 Exploratory comparisons (uncorrected)
- Cost of ternary weights: 2.15 pp [1.88, 2.43] in the real half-width network (85.30 to 83.14) and 0.63 pp [0.31, 0.94] in the quaternion network (83.94 to 83.32); my expectation was 0.5 to 1.5 pp.
- Cost of quaternion structure: 1.35 pp [1.11, 1.60] in full precision (85.30 to 83.94) and 0.17 pp (not distinguishable from zero) in ternary. E000009 (single tuning seed, 15-epoch tuning, 30-epoch finals) found +0.07 pp in full precision; it is not replicated here (20 epochs, three tuning seeds at the final length).
- Seconds per run: 23 (real half-width), 48 (quaternion), 26 (ternary real half-width), 49 (ternary quaternion); the quaternion arms are twice as slow in eager PyTorch.
- Tuning: validation accuracy of the best trial is 84.59, 83.10, 82.36 and 82.94 for real_half, quat, real_half_tern and quat_tern, with medians 82.3, 78.1, 76.9 and 76.9; the selected learning rates are 0.0100, 0.0063, 0.0080 and 0.0066, and the real half-width arm's is at the top of the range (0.01).

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 10 final seeds vary the initialization, the order of the training batches and the augmentation draws; the training set and the test set are fixed, and the tuning uses a fixed split of the training images, so the intervals do not cover other splits or datasets. The tuning seeds vary the same things on the 45k/5k split.
- **Tuning.** Each arm has its own 12 independent tuning draws with 3 tuning seeds at the same length as its final run; the selected learning rate and weight decay differ between arms and affect accuracy, so an arm difference mixes the layer type with its tuned configuration; the validation set has 5 000 images (noise of about 0.5 pp per run).
- **Parameter matching.** Matching is on latent parameters (95 690 against 92 394); the quaternion arm has 64 channels and the real arm 32, so activations and compute differ; the ternary counts of bits are the same only if all swapped weights are counted at 1.58 bits.
- **Scope.** One small CNN, one dataset, 20 epochs, absmean quantizer with one scale per layer (components of a quaternion layer share the scale), full-precision first and last layer and batch norm; no claim about other quantizers, larger networks or other datasets.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Results-time caveats.** (1) The selected learning rate of the real half-width arm (0.0100) is at the top of the search range (1e-2), so that arm may have been limited by the range. (2) The 20-epoch protocol differs from E000009's 15/30 epochs, which is one possible reason for the non-replication. (3) Latent-parameter matching ignores that the quaternion arms have twice the width and compute.

### 3.5 Findings registered
- **F-217 (positive):** the ternary quaternion network is equivalent within 1.0 pp to the ternary real half-width network (+0.17 pp [-0.16, +0.51]) but 1.98 pp below the full-precision real one; H1 not supported.
- **F-218 (negative, exploratory):** ternary weights cost 2.15 pp (real) and 0.63 pp (quaternion), quaternion structure 1.35 pp in full precision; the E000009 equivalence is not replicated.

## 4. Paper draft

**Abstract.** Quaternion layers store a quarter of the weights of real layers and ternary weights need 1.58 bits each, so combining them could add two savings. On CIFAR-10 we compared a real half-width CNN and a quaternion CNN with matched latent parameters (about 93 000), each in full precision and with absmean-ternary weights, with 12 independent tuning trials of 3 seeds per arm and 10 final seeds. The ternary quaternion network was equivalent within 1 pp to the ternary real network (+0.17 pp [-0.16, +0.51]) but 1.98 pp below the full-precision real network (83.3 against 85.3%). Ternary weights cost 2.15 pp in the real network and 0.63 pp in the quaternion network, and quaternion layers cost 1.35 pp in full precision, so the earlier equivalence of quaternion and real layers did not replicate under stricter tuning. Scope is one small CNN, one dataset and 20 epochs.

**Discussion.** Taken separately, both savings have a price here: ternary weights cost 2.15 pp in the narrow real network (32 channels) and 0.63 pp in the quaternion network, and quaternion structure costs 1.35 pp in full precision. The two prices do not add, because the ternary quaternion network lands at the level of the ternary real one (83.3 against 83.1), so the sum of the losses is about 2 pp, not 3.5 pp. The earlier E000009 equivalence of quaternion and real layers does not replicate with three tuning seeds at the final length, and the learning rate of the real arm is at the top of the search range, so the full-precision reference may be somewhat favoured. Quaternion layers share weights across four channel components, which acts as a regulariser that may be useful under quantization noise; this is a speculation, not tested.

**Conclusion.** On this small CNN the ternary quaternion network matches the ternary real network but not the full-precision real one of equal latent parameters (-1.98 pp); the two parameter savings do not come free.

## 5. Relevance score

Both dates: 2026-12-28. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: "known method on a new dataset" = 1 and "combination not found in a documented literature search" = 3; two known techniques combined in a way the searches did not find, so 2.5; E: "confirmed negative or equivalence result" = 3, here one equivalence shown and the headline contrast not shown with a non-replication of the parent, one small CNN, so 2.5; R: "one-command reproduction, pinned environment" = 3, no clean-clone run, so 3.0; A: "gain only in a narrow toy setting" = 1 and "10% gain on a standard benchmark" = 3; no gain, scored 1.0; C: "active topic" = 3, a niche combination, scored 2.0). Hand computation: 0.25·2.5 + 0.25·2.5 + 0.15·3.0 + 0.10·1.25 + 0.15·1.0 + 0.10·2.0 = 0.625 + 0.625 + 0.450 + 0.125 + 0.150 + 0.200 = 2.175. ERS = **2.18** (N 2.5, E 2.5, R 3.0, T 1.25, A 1.0, C 2.0; rounded half-up).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.5 | The two 2026-12-27 searches (snippet-level) found ternary weights on real-valued networks (arXiv:1612.01064), quaternion networks with fewer parameters (arXiv:1712.04604) and pruned quaternion networks (arXiv:2308.06780), but no network whose quaternion components are ternary; two known techniques combined in a way the searches did not find: 2.5. |
| E evidence | 2.5 | H1 is not confirmed (C1 shown, C2 not shown): ten seeds per arm and full tuning give tight intervals (about +-0.3 pp) with large effects (d of 2 to 7) for the exploratory contrasts, and C1 is a confirmed equivalence, but the headline contrast fails and the earlier E000009 equivalence is not replicated, on one small CNN and one dataset, so 2.5. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first tuning run (commit 865cda33); one-command script; CIFAR-10 downloads from the standard source; 01:43:40 of summed run time; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory experiment on a small CNN; no application. |
| A applicability | 1.0 | Practical gain is none: the ternary quaternion network is 2 pp below the full-precision real network of equal latent parameters and its only advantage is a storage saving (about 1.58 bits per quaternion weight) on a small CNN, with runs twice as slow in eager PyTorch: 1.0. |
| C timeliness | 2.0 | Hypercomplex networks and low-bit quantization are each active topics, but their combination is niche and the evidence here is a small-network side question: 2.0. |

Search queries: "ternary quaternion neural network weights {-1,0,1} quaternion convolution quantization CIFAR-10"; "quaternion neural networks parameter reduction 4x versus real-valued networks equal parameter budget comparison".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-28: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000030 | 1.5 | 4.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.40 |
| E000031 | 2.5 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 3.5 | 2.45 |
| E000032 | 2.5 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.35 |
| E000033 | 2.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 4.0 | 2.50 |
| E000035 | 2.5 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.40 |
| **E000036 (this)** | 2.5 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 2.0 | 2.18 |

- WARN: R: sentence identical to E000031: "no clean-clone run and no third-party reproduction...."  [+3 more previous experiments]

<!-- END:ers-validation -->

## 6. References
1. Trained Ternary Quantization (arXiv:1612.01064).
2. Deep Quaternion Networks (arXiv:1712.04604).
3. Neural Networks at a Fraction with Pruned Quaternions (arXiv:2308.06780).
4. E000009 (this repository), parent.
