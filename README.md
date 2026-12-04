# RFFI with Generalized Class Discovery via Learning-Aided Vector Quantization

*Omer Hazan and Nir Shlezinger*

Reference implementation for open-world **Radio Frequency Fingerprint Identification
(RFFI)**: a VQ-VAE codebook model that performs open-set recognition (OSR), novel class
discovery (NCD), and incremental enrollment of newly discovered devices — **without
retraining the classifier**.

Evaluated on [WiSig](https://genesys-lab.org/wisig) (WiFi) and
[LoRa RFFI](https://ieee-dataport.org/open-access/lorarffidataset) (LoRa).

---

## Method

Three stages run on top of a frozen VQ-VAE encoder.

1. **Open-set recognition.** Each frame is encoded to a unit-norm latent and matched to its
   nearest codeword. An OSR score separates enrolled devices from unknown ones — either
   DBSCAN `minDistToCore` (`osr_method="dbscan"`) or an inverse-distance entropy score
   (`osr_method="entropy"`).
2. **Novel class discovery.** Frames flagged as unknown are clustered with HDBSCAN, whose
   `(min_cluster_size, min_samples)` are tuned on the *known* set only, never on the rogue
   pool.
3. **Codebook augmentation.** Each discovered cluster contributes new codewords. The
   codebook grows from `P` to `P'`; classification remains a nearest-codeword lookup, so a
   newly discovered device costs `K_c·d` MACs per inference and **no retraining**.

**Information sharing** (`use_osr_weighted_hdbscan=True`) is the coupling between stages 1
and 2: OSR scores are turned into replication weights so that confidently-unknown frames
carry more mass into clustering. It is the main contribution and can be ablated with a
single flag.

---

## Layout

```
main_code/
  WiSig_vqvae.py           Stage 1 — pretrain the VQ-VAE backbone (WiSig)
  gcd_vqvae.py             Stage 2 — OSR + NCD + codebook augmentation (WiSig)
  gcd_vqvae_lora.py        the same pipeline for LoRa
  full_benchmark.py        runs every reported configuration (sweeps, AWGN, seeds)
  models.py                model definitions used by the LoRa pipeline
  data_utilities.py        WiSig compact-pickle loading and TX/RX split protocol
  dbscan_utils_wisig.py    DBSCAN / HDBSCAN tuning and fitting helpers
  snr_utils.py             spectral SNR estimation and AWGN injection
  dataset_preparation.py   LoRa HDF5 loading, spectrograms, AWGN
  hand_crafted_features.py LoRa hand-crafted RF features
weights/                   pretrained backbone used for the reported results
```

---

## Quickstart (WiSig)

```bash
pip install -r requirements.txt
```

Download WiSig and place the compact pickles under `data/wifi_dataset/`, or point
`RFFI_WISIG_DATA` elsewhere.

```bash
cd main_code
python gcd_vqvae.py
```

This loads the shipped backbone from `weights/` and runs OSR → NCD → augmentation, writing
`metrics.json`, `ncd_summary.json` and the codebooks to `osr_outputs_wisig/<run>/`.

This runs the `CONFIG` defaults. The exact settings behind the reported numbers are applied
by `full_benchmark.py`; see [Reproducing the paper results](#reproducing-the-paper-results).

### Training the backbone yourself

The shipped checkpoint is provided so the pipeline runs out of the box, but it is fully
reproducible:

```bash
cd main_code
python WiSig_vqvae.py
```

This trains the 50-transmitter backbone from scratch and writes it to `weights/`, where
`gcd_vqvae.py` looks for it. Point `pretrained_path` at the file it produces
(`wisig_vq_enc2d_ntx0050.pt`).

### LoRa

Place the LoRa dataset under `data/LoRa_RFFI_dataset/dataset/Test/` (or set
`RFFI_LORA_DATA`), then:

```bash
cd main_code
python gcd_vqvae_lora.py
```

The LoRa backbone ships in `weights/` too, so this runs once the dataset is in place.

### Paths

| Variable | Default | Meaning |
|---|---|---|
| `RFFI_WISIG_DATA` | `data/wifi_dataset` | WiSig compact pickles |
| `RFFI_WEIGHTS_DIR` | `weights` | backbone checkpoints, read and written |
| `RFFI_LORA_DATA` | `data/LoRa_RFFI_dataset/dataset/Test` | LoRa HDF5 files |
| `RFFI_LORA_PRETRAINED` | `weights/lora_vqvae_hcf_stage5.pth` | LoRa backbone (shipped) |
| `RFFI_BENCH_RESULTS` | `benchmark_results` | `full_benchmark.py` outputs |

---

## Reproducing the paper results

`main_code/full_benchmark.py` runs each configuration of the method as a subprocess and
applies the overrides used for the reported results. The `CONFIG` defaults alone do not
reproduce them: for example, WiSig runs use 7 rogue devices and an HDBSCAN inflation of 1.3,
and LoRa runs use an inflation of 1.5.

| Arm | Datasets | OSR score | Information sharing | Overrides beyond the `CONFIG` defaults |
|---|---|---|---|---|
| `ours_info_sharing` | LoRa, WiSig | DBSCAN | on | inflation 1.5 + `inflate_min_samples` (LoRa), 1.3 (WiSig); tiers `[20,50,80]` / `[1,3,5,10]` |
| `ours_no_info_sharing` | LoRa, WiSig | entropy | off | `dbscan_mode="entropy"` |
| `ours_dbscan_no_sharing` | LoRa, WiSig | DBSCAN | off | 2×2 cross arm |
| `ours_entropy_sharing` | LoRa | entropy | on | 2×2 cross arm; tiers and inflation as `ours_info_sharing` |
| `ours_info_sharing_tuned` | LoRa | DBSCAN | on | 8 tiers `[20,40,60,70,80,90,95]` / `[1,5,9,14,18,23,27,32]`, no inflation |

Device layout: LoRa has 30 backbone devices, 10 enrolled (30–39) and 5 rogue (40–44).
WiSig has 50 backbone transmitters, 10 enrolled and 7 rogue.

```bash
cd main_code
python full_benchmark.py                 # every arm: full point + rogue sweep + enrollment sweep
BENCH_AWGN=1  python full_benchmark.py   # WiSig AWGN sweep: 8 SNRs x 5 noise repeats
BENCH_SEEDS=1 python full_benchmark.py   # WiSig seed sweep: 5 seeds

# a single run, e.g. the WiSig full point with information sharing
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
| `use_osr_weighted_hdbscan` | `True` | **Information sharing.** `False` disables it — the ablation control. |
| `osr_method` | `"dbscan"` | OSR score: `minDistToCore` vs `"entropy"`. |
| `osr_tier_pcts` / `osr_tier_copies` | `[20,50,80]` / `[1,3,5,10]` | Replication schedule for information sharing; mean factor ≈ 4.6×. |
| `osr_hdbscan_inflation_factor` | `1.0` (WiSig), `4.6` (LoRa) | Scales `min_cluster_size` to compensate for replication. Reported results use 1.3 (WiSig) and 1.5 (LoRa); see above. |
| `ncd_clustering_method` | `"hdbscan"` | `"dbscan"` also supported. |
| `enroll_codebook_size` | `32` | Codewords before augmentation. |
| `enrollment_tx` | `10` | Enrolled devices. |
| `tx_rog` | `3` (WiSig), `5` (LoRa) | Rogue devices held out for discovery. Reported WiSig results use 7. |
| `encoder_type` | `"2d"` | `"1d"` is ~5.3× cheaper; see the complexity analysis. |
| `use_hcf` | `True` | Fuse hand-crafted features with the latent. |

---

## Weights

`weights/` contains the exact backbone used for every reported result:

| File | Description |
|---|---|
| `wisig_vq_enc2d_ntx0050_acc_0.968.pt` | 2-D VQ-VAE encoder, 50 WiSig transmitters, 96.8 % closed-set |
| `wisig_vq_enc2d_ntx0050_trained_tx_ids_acc_0.968.npy` | the 50 global TX ids it was trained on |
| `wisig_vq_enc2d_ntx0050_trained_tx_names.txt` | the same, as WiSig TX names |
| `lora_vqvae_hcf_stage5.pth` | VQ-VAE backbone for the LoRa pipeline (encoder, HCF branch, quantizer, classifier) |

The TX id file matters for reproduction: enrollment and rogue splits are drawn from the
complement of these 50, so using a different backbone changes which devices are "unseen".

---

## Notes

- **Determinism.** The WiSig pipeline is deterministic given `split_seed`; repeated runs on
  an identical config reproduce every metric exactly. Note that a few configurations are
  bimodal across seeds, so single-run numbers should be read with that in mind.
- **Plotting and the RNG stream.** The original runs also called a t-SNE plotting module (not
  included), which consumes the global NumPy RNG before codebook augmentation. Without it,
  LBG's empty-cluster re-draws can pick different samples, so a few augmented codewords may
  differ from the original runs. The metrics of the runs checked against the originals
  reproduce exactly.
- **`hdbscan`** is a required dependency and is separate from scikit-learn's
  implementation; the tuning helpers rely on its `prediction_data` support.
- Comparison baselines (ART 2024, Liverpool KNN+Triplet, and the GCD / OpenGCD / OpenNCD
  ports) are not included in this repository.
