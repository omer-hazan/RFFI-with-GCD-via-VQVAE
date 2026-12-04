# From Identification to Discovery: Holistic RF Fingerprinting via Learning-Aided Quantization

*Omer Hazan, Gil Paryanti, and Nir Shlezinger*

Reference implementation for open-world **Radio Frequency Fingerprint Identification
(RFFI)**. A learned vector-quantized latent representation supports closed-set identification,
open-set recognition (OSR), and novel class discovery (NCD), and registers newly discovered
devices by expanding the codebook, **without retraining the feature extractor**. Parts of this
work were presented at IEEE SPAWC 2026 as *RF Fingerprint Identification with Generalized Class
Discovery via Learning-Aided Vector Quantization*.

Evaluated on [WiSig](https://genesys-lab.org/wisig) (WiFi) and
[LoRa RFFI](https://ieee-dataport.org/open-access/lorarffidataset) (LoRa).

---

## Method

**Inference (Algorithm 1).** Every packet is mapped to a latent `z` by a CNN branch and a
hand-crafted-feature (HCF) branch, merged by a fusion layer. The HCFs are amplitude imbalance,
CFO and LO leakage.

1. **Open-set recognition.** DBSCAN is fitted on the enrolled latents, and the OSR score is the
   distance to the nearest core point (`osr_method="dbscan"`, `minDistToCore`). The threshold τ
   is calibrated on enrolled data only. An inverse-distance entropy score (`"entropy"`) is
   available as an alternative.
2. **Closed-set identification.** An accepted packet takes the label of its nearest codeword.
3. **OSR-weighted clustering (OSRWC).** Rejected packets keep their OSR score, which is turned
   into a replication weight: score quantile tiers map to a number of jittered copies. Strongly
   rejected packets therefore carry more mass into HDBSCAN. Labels are projected back to the
   original packets by majority vote. OSRWC is the information-sharing step between OSR and NCD
   (`use_osr_weighted_hdbscan=True`), and a single flag ablates it.
4. **Codebook augmentation.** LBG runs on every discovered cluster, and the resulting codewords
   join the codebook under a new device label. The OSR model is refit on the enlarged
   registered set.

**Training (Algorithm 2).**
- Representation pretraining has four stages: (1) contrastive learning, (2) classifier
  fitting, (3) LBG codebook initialization, (4) quantization-aware refinement.
- Enrollment comes next. The encoder is frozen, LBG runs on the enrolled devices' latents, the
  codebook and a temporary classifier are refined, and each codeword gets a device label.

---

## Layout

```
main_code/
  gcd_vqvae.py             enrollment + OSR + OSRWC/NCD + codebook augmentation (WiSig)
  gcd_vqvae_lora.py        the same pipeline for LoRa
  full_benchmark.py        runs every reported configuration (sweeps, AWGN, seeds)
  train_wisig_backbone.py  WiSig pretraining stages 1-3 (SupCon, classifier, LBG)
  WiSig_vqvae.py           WiSig pretraining stage 4 (quantization-aware refinement)
  train_lora_backbone.py   LoRa backbone training, all stages including enrollment
  models.py                model definitions used by the LoRa code
  data_utilities.py        WiSig compact-pickle loading and TX/RX split protocol
  dbscan_utils_wisig.py    DBSCAN / HDBSCAN tuning and fitting helpers
  snr_utils.py             spectral SNR estimation and AWGN injection
  dataset_preparation.py   LoRa HDF5 loading, spectrograms, AWGN
  hand_crafted_features.py LoRa hand-crafted RF features
weights/                   pretrained backbones used for the reported results
```

---

## Quickstart

```bash
pip install -r requirements.txt
```

**WiSig.** Download WiSig and place the compact pickles under `data/wifi_dataset/` (or set
`RFFI_WISIG_DATA`).

```bash
cd main_code
python gcd_vqvae.py
```

This loads the shipped backbone from `weights/` and runs enrollment, OSR, OSRWC/NCD and codebook
augmentation. It writes `metrics.json`, `ncd_summary.json` and the codebooks to
`osr_outputs_wisig/<run>/`.

**LoRa.** Place the LoRa dataset under `data/LoRa_RFFI_dataset/dataset/` (`Test/` for the
pipeline, `Train/` for training), or set `RFFI_LORA_DATA`, then run:

```bash
cd main_code
python gcd_vqvae_lora.py
```

Both commands run the `CONFIG` defaults. `full_benchmark.py` applies the exact settings behind the
reported numbers; see [Reproducing the paper results](#reproducing-the-paper-results).

### Paths

| Variable | Default | Meaning |
|---|---|---|
| `RFFI_WISIG_DATA` | `data/wifi_dataset` | WiSig compact pickles |
| `RFFI_WEIGHTS_DIR` | `weights` | WiSig backbone checkpoints, read and written |
| `RFFI_LORA_DATA` | `data/LoRa_RFFI_dataset/dataset/Test` | LoRa test HDF5 files |
| `RFFI_LORA_PRETRAINED` | `weights/lora_vqvae_hcf_stage5.pth` | LoRa backbone (shipped) |
| `RFFI_LORA_TRAIN_FILE` | `<RFFI_LORA_DATA>/../Train/dataset_training_aug.h5` | LoRa training file |
| `RFFI_LORA_TRAIN_OUT` | `lora_training` | `train_lora_backbone.py` checkpoints |
| `RFFI_WISIG_TRAIN_OUT` | `wisig_training` | `train_wisig_backbone.py` checkpoints, read by `WiSig_vqvae.py` |
| `RFFI_BENCH_RESULTS` | `benchmark_results` | `full_benchmark.py` outputs |

---

## Training the backbones

The shipped checkpoints let the pipelines run out of the box. The scripts below retrain them.

### WiSig

```bash
cd main_code
python train_wisig_backbone.py   # stages 1-3 -> wisig_training/
python WiSig_vqvae.py            # stage 4, warm-started from stage 3 -> weights/
```

| Stage | Script | Trained | Settings |
|---|---|---|---|
| 1 SupCon | `train_wisig_backbone.py --stage supcon` | encoder, HCF branch, projection head | τ=0.2, cosine; 2 views with amplitude scaling, phase rotation, circular shift, AWGN 15–45 dB; Adam 1e-3, wd 3e-4, batch 16; early stop on val loss |
| 2 classifier | `--stage classifier` | classifier (encoder and HCF branch frozen) | Adam 1e-3, batch 32; early stop on val loss |
| 3 codebook | `--stage codebook` | LBG, K=256, on the unit-norm latents of train+val | split ε=1e-2 |
| 4 VQ refinement | `WiSig_vqvae.py` | encoder, HCF branch, codebook, classifier | CE + codebook + commitment loss; Adam 5e-4, wd 1e-6, batch 32 |

Data: the first 50 ManyTx transmitters, receiver 0, all capture days, with an 80/10/10 split.
Enrollment is part of `gcd_vqvae.py`.

### LoRa

```bash
cd main_code
python train_lora_backbone.py    # all stages -> lora_training/lora_backbone_enrolled.pth
RFFI_LORA_PRETRAINED=../lora_training/lora_backbone_enrolled.pth python gcd_vqvae_lora.py
```

| # | `--stage` | Paper | Trained | Settings |
|---|---|---|---|---|
| 1 | `pretrain` | - | encoder, HCF branch, classifier (CE, from scratch) | CyclicLR triangular2 5e-5→1e-3, step 15 epochs |
| 2 | `triplet` | Stage 1 | encoder, HCF branch (triplet loss, warm start from 1) | margin 1, batch 128, Adam 2e-4 |
| 3 | `classifier` | Stage 2 | HCF branch, classifier (encoder frozen) | as stage 1 |
| 4 | `codebook` | Stage 3 | LBG, P=128, on the fused latents | clean packets |
| 5 | `vq` | Stage 4 | encoder, classifier, codebook (HCF branch frozen) | triangular2 2e-7→1e-4, step 15 |
| 6 | `enroll` | enrollment | LBG enrollment codebook + new 10-way classifier, encoder and HCF frozen | devices 30–39, packets 0–99; triangular2 1e-5→2e-4, step 10 |

Stages 1–5 use devices 0–29 (packets 0–999, 90/10 split, AWGN 20–80 dB, batch 32).

On LoRa, Stage 1 uses CE pretraining followed by a triplet loss rather than SupCon. The LR
schedules, freezing and data were recovered from the runs that produced the shipped checkpoint.
A few settings were not recorded and are best-known values:
- the triplet-stage hyperparameters;
- the weight decay (0);
- the seed;
- the batch size of stages 1 and 3.

The shipped chain also continued from an intermediate stage-1 checkpoint rather than the
best-validation epoch, so a full retrain can differ slightly. Re-running stage 6 alone from the
original stage-5 checkpoint reproduces the reported LoRa results: OSR AUC 0.9946 with the same
TP/FP/TN/FN, and 81.4 % new-device accuracy (81.8 % shipped).

---

## Reproducing the paper results

`main_code/full_benchmark.py` runs each configuration of the method as a subprocess and
applies the overrides used for the reported results. The `CONFIG` defaults alone do not
reproduce them: for example, WiSig runs use 7 rogue devices and an HDBSCAN inflation of 1.3,
and LoRa runs use an inflation of 1.5.

| Arm | Datasets | OSR score | OSRWC | Overrides beyond the `CONFIG` defaults |
|---|---|---|---|---|
| `ours_info_sharing` | LoRa, WiSig | DBSCAN | on | inflation 1.5 + `inflate_min_samples` (LoRa), 1.3 (WiSig); tiers `[20,50,80]` / `[1,3,5,10]` |
| `ours_no_info_sharing` | LoRa, WiSig | entropy | off | `dbscan_mode="entropy"` |
| `ours_dbscan_no_sharing` | LoRa, WiSig | DBSCAN | off | 2×2 cross arm (the OSRWC ablation) |
| `ours_entropy_sharing` | LoRa | entropy | on | 2×2 cross arm; tiers and inflation as `ours_info_sharing` |
| `ours_info_sharing_tuned` | LoRa | DBSCAN | on | 8 tiers `[20,40,60,70,80,90,95]` / `[1,5,9,14,18,23,27,32]`, no inflation |

Device layout:
- **LoRa:** 30 backbone devices, 10 enrolled (30–39) and 5 rogue (40–44).
- **WiSig:** 50 backbone transmitters, 10 enrolled and 7 rogue.

```bash
cd main_code
python full_benchmark.py                 # every arm: full point + rogue sweep + enrollment sweep
BENCH_AWGN=1  python full_benchmark.py   # WiSig AWGN sweep: 8 SNRs x 5 noise repeats
BENCH_SEEDS=1 python full_benchmark.py   # WiSig seed sweep: 5 seeds

# a single run, e.g. the WiSig full point with OSRWC
BENCH_ONLY_ALGO=ours_info_sharing BENCH_ONLY_DATASET=WiSig BENCH_ONLY_TAG=ours_info_sharing_full \
    python full_benchmark.py
```

| Variable | Effect |
|---|---|
| `BENCH_ONLY_ALGO` / `BENCH_ONLY_DATASET` / `BENCH_ONLY_TAG` | Restrict the plan to one arm, dataset or run tag. |
| `BENCH_SNR` / `BENCH_REPEAT` | With `BENCH_AWGN=1`: a single SNR level or noise repeat. |
| `BENCH_SEED` | With `BENCH_SEEDS=1`: a single seed. |
| `BENCH_FORCE=1` | Re-run experiments whose results already exist (they are skipped by default). |

Each run writes its output directory and log to `benchmark_results/`. The collected metrics
go to `benchmark_master.csv`, `benchmark_report.md` and `run_manifest.jsonl`. On one RTX 6000
Ada a run takes about 1 minute (WiSig) to 3 minutes (LoRa).

---

## Configuration

Both pipelines are driven by a `CONFIG` dict at the top of the file. The settings that
matter most:

| Key | Default | Effect |
|---|---|---|
| `use_osr_weighted_hdbscan` | `True` | **OSRWC.** `False` disables it — the ablation control. |
| `osr_method` | `"dbscan"` | OSR score: `minDistToCore` vs `"entropy"`. |
| `osr_tier_pcts` / `osr_tier_copies` | `[20,50,80]` / `[1,3,5,10]` | OSRWC score-quantile tiers and replication weights; mean factor ≈ 4.6×. |
| `osr_hdbscan_inflation_factor` | `1.0` (WiSig), `4.6` (LoRa) | Scales `min_cluster_size` to compensate for replication. Reported results use 1.3 (WiSig) and 1.5 (LoRa); see above. |
| `ncd_clustering_method` | `"hdbscan"` | `"dbscan"` also supported. |
| `enroll_codebook_size` | `32` | Codewords before augmentation. |
| `enrollment_tx` | `10` | Enrolled devices. |
| `tx_rog` | `3` (WiSig), `5` (LoRa) | Rogue devices held out for discovery. Reported WiSig results use 7. |
| `encoder_type` | `"2d"` | `"1d"` is ~5.3× cheaper; see the complexity analysis. |
| `use_hcf` | `True` | Fuse hand-crafted features with the latent. |

---

## Weights

`weights/` contains the exact backbones used for every reported result:

| File | Description |
|---|---|
| `wisig_vq_enc2d_ntx0050_acc_0.968.pt` | 2-D VQ-VAE encoder, 50 WiSig transmitters, 96.8 % closed-set |
| `wisig_vq_enc2d_ntx0050_trained_tx_ids_acc_0.968.npy` | the 50 global TX ids it was trained on |
| `wisig_vq_enc2d_ntx0050_trained_tx_names.txt` | the same, as WiSig TX names |
| `lora_vqvae_hcf_stage5.pth` | LoRa backbone after enrollment (encoder, HCF branch, codebook, classifier); the output of `train_lora_backbone.py` stage 6 |

The TX id file matters for reproduction: enrollment and rogue splits are drawn from the
complement of these 50, so using a different backbone changes which devices are "unseen".

---

## Notes

- **Determinism.** The WiSig pipeline is deterministic given `split_seed`; repeated runs on
  an identical config reproduce every metric exactly. Note that a few configurations are
  bimodal across seeds, so single-run numbers should be read with that in mind.
- **RNG stream.** The original runs also called a t-SNE plotting step, not included here, which
  consumed the global NumPy RNG before codebook augmentation. Without it, LBG's empty-cluster
  re-draws can pick different samples, so a few augmented codewords may differ from the
  original runs. The metrics of the runs checked against the originals reproduce exactly.
- **`hdbscan`** is a required dependency and is separate from scikit-learn's
  implementation; the tuning helpers rely on its `prediction_data` support.
- Comparison baselines (Shen et al., ART, GCD, OpenGCD, OpenNCD) are not included in this
  repository.

---

## Credits

- **VQ training scheme.** The LBG-initialized codebook, the codebook and commitment losses, and
  stage-wise training build on the DL-aided task-based vector quantization of M. Malka,
  S. Ginzach, N. Shlezinger, *Learning Multi-Rate Vector Quantization for Remote Deep
  Inference*. They also build on E. Fishel, M. Malka, S. Ginzach, N. Shlezinger, *Remote
  Inference over Dynamic Links via Adaptive Rate Deep Task-Oriented Vector Quantization*, IEEE
  Trans. Signal Process., vol. 73, 2025. `train_lora_backbone.py` is adapted from their training
  code.
- **LoRa dataset and code.** The dataset, the loader, the channel-independent spectrogram,
  AWGN augmentation and the triplet network (`dataset_preparation.py`, stage 2 of
  `train_lora_backbone.py`) come from G. Shen, J. Zhang, A. Marshall, L. Peng, X. Wang, *Radio
  Frequency Fingerprint Identification for LoRa Using Deep Learning*, IEEE JSAC, 2021. They also
  come from G. Shen, J. Zhang, A. Marshall, J. R. Cavallaro, *Towards Scalable and
  Channel-Robust Radio Frequency Fingerprint Identification for LoRa*, IEEE TIFS, 2022.
- **WiSig dataset and utilities.** `data_utilities.py` comes from S. Hanna, S. Karunaratne,
  D. Cabric, *WiSig: A Large-Scale WiFi Signal Dataset for Receiver and Channel Agnostic RF
  Fingerprinting*, IEEE Access, 2022.
- **SupCon.** P. Khosla et al., *Supervised Contrastive Learning*, NeurIPS 2020.

## Citation

```bibtex
@inproceedings{hazan2026rffi,
  author    = {Omer Hazan and Gil Paryanti and Nir Shlezinger},
  title     = {{RF} Fingerprint Identification with Generalized Class Discovery via
               Learning-Aided Vector Quantization},
  booktitle = {Proc. IEEE International Workshop on Signal Processing and AI for
               Wireless Communications (SPAWC)},
  year      = {2026}
}
```

The extended version is *From Identification to Discovery: Holistic RF Fingerprinting via
Learning-Aided Quantization*, by O. Hazan, G. Paryanti, and N. Shlezinger.
