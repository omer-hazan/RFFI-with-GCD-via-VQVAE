#!/usr/bin/env python
# coding: utf-8

import os
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter, OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import re

# ---- WiSig utilities (from UCLA repo / your current code) ----
from data_utilities import (
    load_compact_pkl_dataset,
    merge_compact_dataset,
    prepare_dataset,
)
def print_class_counts(y, name: str):
    y = np.asarray(y).ravel()
    c = Counter(y.tolist())
    total = len(y)
    print(f"\n[{name}] total samples = {total}, num_classes = {len(c)}")
    for k in sorted(c.keys()):
        print(f"  class {k:>3}: {c[k]:>6}  ({100.0*c[k]/total:6.2f}%)")

# ----------------------- CONFIG ----------------------- #
# Repo-relative paths; override via env vars. WEIGHTS_DIR is shared with gcd_vqvae.py.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS_DIR = os.environ.get("RFFI_WEIGHTS_DIR", os.path.join(_REPO_ROOT, "weights"))
DATASET_DIR = os.environ.get("RFFI_WISIG_DATA", os.path.join(_REPO_ROOT, "data", "wifi_dataset"))

CONFIG = {
    # dataset
    "dataset_name": "ManyTx",
    "dataset_path": DATASET_DIR,
    "equalized": 1,

    # day selection
    "date_mode": "all",     # "all" or "single_day"
    "train_day": "2021_03_01",

    # RX selection
    "rx_mode": "single",              # "all" or "single"
    "rx_index": 0,

    # training scenario
    "ntx_list": [50],
    "val_frac": 0.1,
    "test_frac": 0.1,

    # model
    "num_embeddings": 128,
    "hcf_dim": 30,
    "use_hcf": True,

    # --- NEW: encoder type ---
    # "1d" -> Conv1d encoder on input (B,2,256)
    # "2d" -> Conv2d encoder on input (B,1,256,2) (same style as your contrastive RAW-IQ backbone)
    "encoder_type": "2d",  # or "2d"

    # quantizer toggles
    "use_quantizer": True,
    "use_shared_projection": False,  # requires use_quantizer=True
    "commitment_loss_weight": 0.1,
    "codebook_size": 256,

    # optimization
    "batch_size": 32,
    "lr": 5e-4,
    "weight_decay": 1e-6,
    "epochs": 1000,
    "use_early_stopping": True,
    "patience": 7,

    # io
    "weights_dir": WEIGHTS_DIR,

    # Warm start off by default: this script is the from-scratch backbone trainer.
    "load_pretrained": False,
    "pretrained_path": os.path.join(WEIGHTS_DIR, "backbone_warm_start.pth"),
    "load_encoder": True,
    "load_quantizer": True,      # only if use_quantizer=True in this run
    "load_classifier": True,
    "freeze_encoder": False,
    "freeze_quantizer": False,
    "freeze_classifier": False,
    "load_strict": True,

    # if True and weights exist -> load and skip training
    "load_if_exists": False,
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
os.makedirs(CONFIG["weights_dir"], exist_ok=True)


# ----------------------- HELPERS (WiSig config) ----------------------- #
def save_trained_txs(weights_dir: str, base_name: str, tx_train_list, tx_to_int: dict):
    tx_ids = [int(tx_to_int[tx]) for tx in tx_train_list]
    meta = {
        "tx_names": list(tx_train_list),
        "tx_ids": tx_ids,
    }

    json_path = os.path.join(weights_dir, f"{base_name}_trained_txs.json")
    npy_path  = os.path.join(weights_dir, f"{base_name}_trained_txs.npy")

    with open(json_path, "w", encoding="utf-8") as f:
        import json
        json.dump(meta, f, indent=2)

    np.save(npy_path, np.array(tx_ids, dtype=np.int64))

    print(f"[SAVED] trained TX ids -> {json_path}")
    print(f"[SAVED] trained TX ids -> {npy_path}")
    return meta  # useful if you also want to embed in checkpoint

def select_capture_days_for_config(capture_date_list, cfg):
    if cfg["date_mode"] == "single_day":
        day = cfg["train_day"]
        if day is None:
            raise ValueError("CONFIG['train_day'] must be set when date_mode == 'single_day'")
        print(f"Using SINGLE DAY: [{day}]")
        return [day]
    else:
        unique_days = sorted(set(capture_date_list))
        print("Using ALL DAYS:", unique_days)
        return unique_days


def select_rx_for_config(rx_list, cfg):
    if cfg["rx_mode"] == "single":
        idx = cfg["rx_index"]
        if not (0 <= idx < len(rx_list)):
            raise ValueError(f"rx_index {idx} out of range for {len(rx_list)} RXs")
        rx_selected = [rx_list[idx]]
        print(f"Using SINGLE RX: {rx_selected[0]}")
        return rx_selected
    else:
        rx_selected = list(rx_list)
        print(f"Using ALL RXs: {rx_selected}")
        return rx_selected


# ----------------------- HCF from IQ (3 features) ----------------------- #
def compute_hcf_3_from_iq(sig_256x2: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    I = sig_256x2[:, 0].astype(np.float64)
    Q = sig_256x2[:, 1].astype(np.float64)

    pI = np.var(I)
    pQ = np.var(Q)
    iq_imb = (pI - pQ) / (pI + pQ + eps)

    x = I + 1j * Q
    dphi = np.angle(x[1:] * np.conj(x[:-1]) + 0j)
    cfo_proxy = np.mean(dphi)

    lo_proxy = np.abs(np.mean(x))
    return np.array([iq_imb, cfo_proxy, lo_proxy], dtype=np.float32)


# ----------------------- Dataset Wrapper ----------------------- #
class WiSigIQHCFDataset(Dataset):
    """
    Always stores signals as (256,2) float32.
    Returns x in the format required by encoder_type:
      - encoder_type="1d": x -> (2,256)
      - encoder_type="2d": x -> (1,256,2)
    """
    def __init__(self, signals: np.ndarray, labels: np.ndarray, use_hcf: bool, encoder_type: str):
        self.use_hcf = use_hcf
        self.encoder_type = encoder_type.lower()
        if self.encoder_type not in ("1d", "2d"):
            raise ValueError("encoder_type must be '1d' or '2d'")

        self.signals = signals.astype(np.float32)  # (N,256,2)
        self.labels = labels.astype(np.int64)

        if self.use_hcf:
            feats = [compute_hcf_3_from_iq(s) for s in self.signals]
            self.hcf = np.stack(feats, axis=0).astype(np.float32)
        else:
            self.hcf = None

    def __len__(self):
        return self.signals.shape[0]

    def __getitem__(self, idx):
        s = self.signals[idx]  # (256,2)
        if self.encoder_type == "1d":
            x = torch.from_numpy(s).float().permute(1, 0).contiguous()  # (2,256)
        else:
            x = torch.from_numpy(s).float().unsqueeze(0)  # (1,256,2)

        y = torch.tensor(self.labels[idx], dtype=torch.long)

        if self.use_hcf:
            h = torch.from_numpy(self.hcf[idx]).float()  # (3,)
            return x, h, y
        else:
            return x, y


# ----------------------- Encoder Blocks (1D) ----------------------- #
class ResBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=5, stride=1, first_layer=False):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)

        self.downsample = None
        if first_layer or (in_ch != out_ch) or (stride != 1):
            self.downsample = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride),
                nn.BatchNorm1d(out_ch)
            )

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class IQFeatureExtractor1D(nn.Module):
    """
    Input:  (B,2,256)
    Output: (B,num_embeddings) normalized
    """
    def __init__(self, num_embeddings: int, dropout_p: float = 0.35):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )

        self.rb1 = ResBlock1D(32, 32)
        self.rb2 = ResBlock1D(32, 32)
        self.rb3 = ResBlock1D(32, 64, stride=2, first_layer=True)
        self.rb4 = ResBlock1D(64, 64)
        self.rb5 = ResBlock1D(64, 128, stride=2, first_layer=True)
        self.rb6 = ResBlock1D(128, 128)

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(p=dropout_p)
        self.fc = nn.Linear(128, num_embeddings)

    def forward(self, x):
        x = self.stem(x)
        x = self.rb1(x)
        x = self.rb2(x)
        x = self.rb3(x)
        x = self.rb4(x)
        x = self.rb5(x)
        x = self.rb6(x)
        x = self.pool(x).squeeze(-1)
        x = self.fc(x)
        x = self.dropout(x)
        return F.normalize(x, p=2, dim=1)


# ----------------------- Encoder Blocks (2D) ----------------------- #
class ResBlock2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, first_layer: bool = False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=kernel_size // 2)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, stride=1, padding=kernel_size // 2)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.downsample = None
        if first_layer or in_channels != out_channels or stride != 1:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class IQFeatureExtractor2D(nn.Module):
    """
    Input:  (B,1,256,2)
    Output: (B,num_embeddings) normalized
    Note: pools only along height/time to keep width intact.
    """
    def __init__(self, num_embeddings: int, dropout_p: float = 0.35):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=7, stride=2, padding=3)

        self.rb1 = ResBlock2D(32, 32)
        self.rb2 = ResBlock2D(32, 32)

        self.rb3 = ResBlock2D(32, 64, first_layer=True)
        self.rb4 = ResBlock2D(64, 64)

        self.rb5 = ResBlock2D(64, 128, first_layer=True)
        self.rb6 = ResBlock2D(128, 128)

        self.avg_pool = nn.AvgPool2d(kernel_size=(2, 1), stride=(2, 1))
        self.dropout = nn.Dropout(p=dropout_p)

        with torch.no_grad():
            dummy = torch.zeros(1, 1, 256, 2)
            d = self._forward_conv(dummy)
            flat_dim = d.view(1, -1).shape[1]

        self.fc = nn.Linear(flat_dim, num_embeddings)

    def _forward_conv(self, x):
        x = F.relu(self.conv1(x))
        x = self.rb1(x)
        x = self.rb2(x)
        x = self.rb3(x)
        x = self.rb4(x)
        x = self.rb5(x)
        x = self.rb6(x)
        x = self.avg_pool(x)
        return x

    def forward(self, x):
        x = self._forward_conv(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        x = self.dropout(x)
        return F.normalize(x, p=2, dim=1)


# ----------------------- Quantizer ----------------------- #
class FixedRateVectorQuantizer(nn.Module):
    def __init__(self, num_embeddings: int, codebook_size: int, commitment_loss_weight=0.1):
        super().__init__()
        self.d = num_embeddings
        self.p = codebook_size
        self.commitment_loss_weight = commitment_loss_weight
        self.codebook = nn.Embedding(self.p, self.d)
        self.codebook.weight.data.uniform_(-1 / self.p, 1 / self.p)

    def forward(self, input_data, projection=None):
        cb = self.codebook.weight
        if projection is not None:
            cb = projection(cb)

        distances = (torch.sum(input_data ** 2, dim=1, keepdim=True)
                     + torch.sum(cb ** 2, dim=1)
                     - 2 * torch.matmul(input_data, cb.t()))

        encoding_indices = torch.argmin(distances, dim=1)
        encodings = F.one_hot(encoding_indices, num_classes=self.p).float()
        quantized = torch.matmul(encodings, cb)

        codebook_loss = F.mse_loss(quantized.detach(), input_data)
        commitment_loss = self.commitment_loss_weight * F.mse_loss(quantized, input_data.detach())

        quantized = input_data + (quantized - input_data).detach()
        return quantized, commitment_loss, codebook_loss, encoding_indices


# ----------------------- VQVAE-style HCF model for IQ (supports 1D or 2D encoder) ----------------------- #
class VQVAE_IQ_HCF(nn.Module):
    """
    forward returns:
      - logits, quant_loss_or_None, code_indices_or_None
      - if return_latents=True also returns the pre-quant fused latent (combined)
    """
    def __init__(
        self,
        num_embeddings: int,
        hcf_dim: int,
        codebook_size: int,
        num_classes: int,
        use_quantizer: bool,
        encoder_type: str = "1d",
        commitment_loss_weight: float = 0.1,
        use_shared_projection: bool = False,
    ):
        super().__init__()
        self.use_quantizer = use_quantizer
        self.use_shared_projection = use_shared_projection
        if use_shared_projection and not use_quantizer:
            raise ValueError("use_shared_projection requires use_quantizer=True")
        self.encoder_type = encoder_type.lower()
        if self.encoder_type not in ("1d", "2d"):
            raise ValueError("encoder_type must be '1d' or '2d'")

        # Encoder choice
        if self.encoder_type == "1d":
            self.encoder = IQFeatureExtractor1D(num_embeddings=num_embeddings)
        else:
            self.encoder = IQFeatureExtractor2D(num_embeddings=num_embeddings)

        # HCF branch: 3 -> hcf_dim
        self.extra_fc = nn.Sequential(nn.Linear(3, hcf_dim), nn.ReLU())

        # Fuse: (num_embeddings+hcf_dim) -> num_embeddings
        self.concat_fc = nn.Sequential(nn.Linear(num_embeddings + hcf_dim, num_embeddings), nn.ReLU())

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(num_embeddings, num_embeddings // 2),
            nn.ReLU(),
            nn.Linear(num_embeddings // 2, num_embeddings // 4),
            nn.ReLU(),
            nn.Linear(num_embeddings // 4, num_classes),
        )

        self.quantizer = None
        if self.use_quantizer:
            self.quantizer = FixedRateVectorQuantizer(
                num_embeddings=num_embeddings,
                codebook_size=codebook_size,
                commitment_loss_weight=commitment_loss_weight,
            )

        # Shared projection: linear layer (no activation) applied to encoder
        # output and to quantizer codebook entries with the same weights
        self.shared_projection = None
        if self.use_shared_projection:
            self.shared_projection = nn.Linear(num_embeddings, num_embeddings, bias=False)

    def forward(self, x_iq, extra_features, return_latents=False):
        # x_iq shape depends on encoder_type:
        # 1d: (B,2,256)
        # 2d: (B,1,256,2)
        z_e = self.encoder(x_iq)                 # (B,num_embeddings)
        if self.shared_projection is not None:
            z_e = self.shared_projection(z_e)
        h = self.extra_fc(extra_features)        # (B,hcf_dim)

        combined = torch.cat([z_e, h], dim=1)
        combined = self.concat_fc(combined)
        combined = F.normalize(combined, p=2, dim=1)

        if self.use_quantizer:
            z_q, commit_loss, codebook_loss, code_idx = self.quantizer(combined, projection=self.shared_projection)
            qloss = commit_loss + codebook_loss
            logits = self.classifier(z_q)
            if return_latents:
                return logits, qloss, code_idx, combined
            return logits, qloss, code_idx

        logits = self.classifier(combined)
        if return_latents:
            return logits, None, None, combined
        return logits, None, None


# ----------------------- NEW: partial loader & freezer ----------------------- #

def _is_state_dict(d):
    return (
        isinstance(d, dict)
        and len(d) > 0
        and all(isinstance(k, str) for k in d.keys())
        and all(torch.is_tensor(v) for v in d.values())
    )

def _strip_wrappers(obj):
    # If someone saved a Module directly
    if isinstance(obj, nn.Module):
        obj = obj.state_dict()

    # Unwrap common containers (repeat a few times for nesting)
    for _ in range(5):
        if not isinstance(obj, dict):
            break

        # {"state_dict": <dict/OrderedDict/Module>}
        if "state_dict" in obj:
            v = obj["state_dict"]
            obj = v.state_dict() if isinstance(v, nn.Module) else v
            continue

        # {"backbone": <dict/OrderedDict/Module>, ...}
        if "backbone" in obj:
            v = obj["backbone"]
            obj = v.state_dict() if isinstance(v, nn.Module) else v
            continue

        break

    # If still not a real state_dict: try to find one inside any value
    if isinstance(obj, dict) and not _is_state_dict(obj):
        for v in obj.values():
            if isinstance(v, nn.Module):
                v = v.state_dict()
            if _is_state_dict(v):
                obj = v
                break

    # Strip prefixes only if ALL keys share them
    if _is_state_dict(obj):
        if all(k.startswith("module.") for k in obj.keys()):
            obj = {k[len("module."):]: v for k, v in obj.items()}
        if all(k.startswith("model.") for k in obj.keys()):
            obj = {k[len("model."):]: v for k, v in obj.items()}

    return obj


def extract_after_token(sd: dict, token: str) -> dict:
    """
    Collect params whose key contains `token` and strip everything up to token (inclusive).
    Example: "encoder.backbone.extra_fc.0.weight" with token="extra_fc." -> "0.weight"
    """
    out = {}
    for k, v in sd.items():
        if token in k:
            out[k.split(token, 1)[1]] = v
    return out


def build_encoder_sd_from_ckpt(sd: dict) -> dict:
    enc_sd = {}

    # Case A: full model save (LinearClassifier) -> encoder.backbone.encoder.*
    tokens = [
        "encoder.backbone.encoder.",
        "backbone.encoder.",
    ]

    for k, v in sd.items():
        for token in tokens:
            if token in k:
                kk = k.split(token, 1)[1]
                kk = re.sub(r"^resblock(\d+)\.", lambda m: f"rb{m.group(1)}.", kk)
                enc_sd[kk] = v
                break

    # Case B: backbone-only save where keys are encoder.*
    if len(enc_sd) == 0:
        for k, v in sd.items():
            if k.startswith("encoder."):
                kk = k[len("encoder."):]
                kk = re.sub(r"^resblock(\d+)\.", lambda m: f"rb{m.group(1)}.", kk)
                enc_sd[kk] = v

    # Case C: pure FeatureExtractor save (your current case): conv1.*, resblock1.*, ...
    # We should map directly into model.encoder which expects conv1.*, rb1.*, rb2.*, ...
    if len(enc_sd) == 0:
        # detect by presence of conv1 and resblock1 keys
        if any(k.startswith("conv1.") for k in sd.keys()) and any(k.startswith("resblock1.") for k in sd.keys()):
            for k, v in sd.items():
                kk = re.sub(r"^resblock(\d+)\.", lambda m: f"rb{m.group(1)}.", k)
                enc_sd[kk] = v

    return enc_sd





def load_components_separately(model: VQVAE_IQ_HCF, ckpt_path: str, cfg: dict, device: torch.device):
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    raw = torch.load(ckpt_path, map_location=device)

# ---------------------------------------------------------
# NEW: handle your per-component save format:
# {"encoder":..., "extra_fc":..., "concat_fc":..., "quantizer":..., "classifier":..., "meta":...}
# ---------------------------------------------------------
    if isinstance(raw, dict) and ("encoder" in raw) and isinstance(raw["encoder"], (dict, OrderedDict)):
        strict = bool(cfg.get("load_strict", False))
    
        # encoder: rename resblock{i}. -> rb{i}. to match IQFeatureExtractor2D naming
        enc_sd = {}
        for k, v in raw["encoder"].items():
            kk = re.sub(r"^resblock(\d+)\.", lambda m: f"rb{m.group(1)}.", k)
            enc_sd[kk] = v
    
        if cfg.get("load_encoder", True):
            miss, unexp = model.encoder.load_state_dict(enc_sd, strict=strict)
            print(f"[LOAD] encoder (component-ckpt) strict={strict} missing={len(miss)} unexpected={len(unexp)}")
    
            miss, unexp = model.extra_fc.load_state_dict(raw["extra_fc"], strict=strict)
            print(f"[LOAD] extra_fc (component-ckpt) strict={strict} missing={len(miss)} unexpected={len(unexp)}")
    
            miss, unexp = model.concat_fc.load_state_dict(raw["concat_fc"], strict=strict)
            print(f"[LOAD] concat_fc (component-ckpt) strict={strict} missing={len(miss)} unexpected={len(unexp)}")
    
        if cfg.get("load_classifier", True):
            miss, unexp = model.classifier.load_state_dict(raw["classifier"], strict=strict)
            print(f"[LOAD] classifier (component-ckpt) strict={strict} missing={len(miss)} unexpected={len(unexp)}")
    
        if cfg.get("load_quantizer", True):
            if model.quantizer is None:
                print("[LOAD] quantizer requested but model.use_quantizer=False -> skipping.")
            else:
                qsd = raw.get("quantizer", None)
                if qsd is None:
                    raise RuntimeError("Checkpoint quantizer is None but current run expects a quantizer.")
                miss, unexp = model.quantizer.load_state_dict(qsd, strict=strict)
                print(f"[LOAD] quantizer (component-ckpt) strict={strict} missing={len(miss)} unexpected={len(unexp)}")
    
        print("[PRETRAIN] loaded from component checkpoint format.")
        return

    sd = _strip_wrappers(raw)
    print("[DEBUG] sd keys head:", list(sd.keys())[:20])

    if not isinstance(sd, dict):
        raise RuntimeError(f"Bad checkpoint format. type={type(sd)}")

    strict = bool(cfg.get("load_strict", False))

    # helper: take prefix from CURRENT sd (IMPORTANT: do not reload ckpt again!)
    def take_prefix(prefix: str):
        out = {}
        for k, v in sd.items():
            if k.startswith(prefix):
                out[k[len(prefix):]] = v
        return out

    # ---------------------------
    # Build component state dicts
    # ---------------------------

    # ---- encoder ----
    enc_sd = build_encoder_sd_from_ckpt(sd)

    # HARD sanity checks to catch your bug immediately:
    assert len(enc_sd) > 0, "enc_sd is empty. Your checkpoint key prefix is different."
    assert not any(k.startswith("backbone.") for k in enc_sd.keys()), "BUG: backbone.* keys still in enc_sd"
    assert not any(k.startswith("encoder.") for k in enc_sd.keys()), "BUG: encoder.* keys still in enc_sd"

    print("[DEBUG] encoder keys example:", list(enc_sd.keys())[:8])

    # ---- extra_fc / concat_fc ----
    # ---- extra_fc / concat_fc (robust: works for encoder.backbone.extra_fc.* etc.) ----
    extra_sd  = extract_after_token(sd, "extra_fc.")
    concat_sd = extract_after_token(sd, "concat_fc.")
    
    # ---- quantizer ----
    qnt_sd = extract_after_token(sd, "quantizer.")
    
    # ---- classifier ----
    # You might have saved it as "classifier.*" OR as "fc.*" (linear head)
    cls_sd = extract_after_token(sd, "classifier.")

    # ---------------------------
    # Load components ONCE
    # ---------------------------
    if cfg.get("load_encoder", True):
        miss, unexp = model.encoder.load_state_dict(enc_sd, strict=strict)
        print(f"[LOAD] encoder strict={strict} missing={len(miss)} unexpected={len(unexp)}")

        miss, unexp = model.extra_fc.load_state_dict(extra_sd, strict=strict)
        print(f"[LOAD] extra_fc strict={strict} missing={len(miss)} unexpected={len(unexp)}")

        miss, unexp = model.concat_fc.load_state_dict(concat_sd, strict=strict)
        print(f"[LOAD] concat_fc strict={strict} missing={len(miss)} unexpected={len(unexp)}")

    if cfg.get("load_classifier", True):
        if len(cls_sd) == 0:
            print("[LOAD] classifier: no classifier.* keys in checkpoint (skipping).")
        else:
            miss, unexp = model.classifier.load_state_dict(cls_sd, strict=strict)
            print(f"[LOAD] classifier strict={strict} missing={len(miss)} unexpected={len(unexp)}")

    if cfg.get("load_quantizer", True):
        if model.quantizer is None:
            print("[LOAD] quantizer requested but model.use_quantizer=False -> skipping.")
        else:
            if len(qnt_sd) == 0:
                print("[LOAD] quantizer: no quantizer keys in checkpoint (skipping).")
            else:
                miss, unexp = model.quantizer.load_state_dict(qnt_sd, strict=strict)
                print(f"[LOAD] quantizer strict={strict} missing={len(miss)} unexpected={len(unexp)}")



def freeze_components(model: VQVAE_IQ_HCF, cfg: dict):
    def _freeze(module: nn.Module, do_freeze: bool, name: str):
        if module is None:
            return
        for p in module.parameters():
            p.requires_grad = (not do_freeze)
        print(f"[FREEZE] {name}: {'frozen' if do_freeze else 'trainable'}")

    _freeze(model.encoder, bool(cfg.get("freeze_encoder", False)), "encoder")
    _freeze(model.extra_fc, bool(cfg.get("freeze_encoder", False)), "extra_fc (tied to encoder)")
    _freeze(model.concat_fc, bool(cfg.get("freeze_encoder", False)), "concat_fc (tied to encoder)")
    _freeze(model.classifier, bool(cfg.get("freeze_classifier", False)), "classifier")
    _freeze(model.quantizer, bool(cfg.get("freeze_quantizer", False)), "quantizer")


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------- Train / Eval ----------------------- #
def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cls_weights: np.ndarray,
    epochs: int,
    patience: int,
    lr: float,
    weight_decay: float,
    save_path: str,
    use_early_stopping: bool = True,
):
    class_weights_tensor = torch.tensor(cls_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)

    best_val_loss = float("inf")
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        correct = 0
        total = 0

        for x, h, y in train_loader:
            x = x.to(device)
            h = h.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits, qloss, _ = model(x, h, return_latents=False)

            loss = criterion(logits, y)
            if qloss is not None:
                loss = loss + qloss

            loss.backward()
            optimizer.step()

            running += loss.item() * x.size(0)
            correct += (torch.argmax(logits, dim=1) == y).sum().item()
            total += y.size(0)

        train_loss = running / max(1, total)
        train_acc = correct / max(1, total)

        model.eval()
        v_running = 0.0
        v_correct = 0
        v_total = 0

        with torch.no_grad():
            for x, h, y in val_loader:
                x = x.to(device)
                h = h.to(device)
                y = y.to(device)

                logits, qloss, _ = model(x, h, return_latents=False)
                loss = criterion(logits, y)
                if qloss is not None:
                    loss = loss + qloss

                v_running += loss.item() * x.size(0)
                v_correct += (torch.argmax(logits, dim=1) == y).sum().item()
                v_total += y.size(0)

        val_loss = v_running / max(1, v_total)
        val_acc = v_correct / max(1, v_total)

        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"trainable_params={count_trainable_params(model)}"
        )

        improved = val_loss < best_val_loss - 1e-6
        if improved:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(model.state_dict(), save_path)
            print(f"  -> saved best to {save_path}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if use_early_stopping and epochs_no_improve >= patience:
            print(f"  -> early stopping (no improvement for {patience} epochs)")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model


def eval_model(model: nn.Module, test_loader: DataLoader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, h, y in test_loader:
            x = x.to(device)
            h = h.to(device)
            y = y.to(device)
            logits, _, _ = model(x, h, return_latents=False)
            pred = torch.argmax(logits, dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / max(1, total)


# ----------------------- MAIN ----------------------- #
def main():
    cfg = CONFIG

    compact_dataset = load_compact_pkl_dataset(cfg["dataset_path"], cfg["dataset_name"])
    tx_list = compact_dataset["tx_list"]
    tx_to_int = {tx: i for i, tx in enumerate(tx_list)}  # <-- ADD THIS
    rx_list = compact_dataset["rx_list"]
    capture_date_list = compact_dataset["capture_date_list"]

    print("Total TX:", len(tx_list), "Total RX:", len(rx_list))
    print("Unique capture dates and counts:")
    print(Counter(capture_date_list))

    rx_list_for_cfg = select_rx_for_config(rx_list, cfg)
    capture_days_for_cfg = select_capture_days_for_config(capture_date_list, cfg)

    results = []

    for ntx_i in cfg["ntx_list"]:
        print("\n==============================")
        print("ntx_i:", ntx_i)

        if ntx_i > len(tx_list):
            print(f"Skipping ntx={ntx_i}: only {len(tx_list)} TXs total.")
            continue
        tag = "vq" if cfg["use_quantizer"] else "noq"
        tag += "_enc2d" if cfg["encoder_type"].lower() == "2d" else "_enc1d"
        weight_path = os.path.join(cfg["weights_dir"], f"wisig_{tag}_ntx{ntx_i:04d}.pt")
        tx_train_list = list(tx_list)[:ntx_i]
        # Save the GLOBAL TX ids the run trained on
        trained_tx_ids = np.array([tx_to_int[tx] for tx in tx_train_list], dtype=np.int64)
        
        # Save next to the weights (same prefix)
        tx_ids_path = weight_path.replace(".pt", "_trained_tx_ids.npy")
        np.save(tx_ids_path, trained_tx_ids)
        
        # (optional) also save names for readability
        tx_names_path = weight_path.replace(".pt", "_trained_tx_names.txt")
        with open(tx_names_path, "w", encoding="utf-8") as f:
            for tx in tx_train_list:
                f.write(f"{tx}\n")
        
        print("[SAVED] trained TX ids:", tx_ids_path)
        print("[SAVED] trained TX names:", tx_names_path)
        print("trained_tx_ids:", trained_tx_ids.tolist())



        dataset = merge_compact_dataset(
            compact_dataset,
            capture_days_for_cfg,
            tx_train_list,
            rx_list_for_cfg,
            equalized=cfg["equalized"],
        )

        train_augset, val_augset, test_augset = prepare_dataset(
            dataset,
            tx_train_list,
            val_frac=cfg["val_frac"],
            test_frac=cfg["test_frac"],
        )

        sig_train, y_train, _, cls_weights = train_augset
        sig_val, y_val, _, _ = val_augset
        sig_test, y_test, _, _ = test_augset

        print_class_counts(y_train, f"TRAIN (ntx={ntx_i})")
        print_class_counts(y_val,   f"VAL   (ntx={ntx_i})")
        print_class_counts(y_test,  f"TEST  (ntx={ntx_i})")


        train_ds = WiSigIQHCFDataset(sig_train, y_train, use_hcf=cfg["use_hcf"], encoder_type=cfg["encoder_type"])
        val_ds   = WiSigIQHCFDataset(sig_val,   y_val,   use_hcf=cfg["use_hcf"], encoder_type=cfg["encoder_type"])
        test_ds  = WiSigIQHCFDataset(sig_test,  y_test,  use_hcf=cfg["use_hcf"], encoder_type=cfg["encoder_type"])

        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=False)
        val_loader   = DataLoader(val_ds,   batch_size=cfg["batch_size"], shuffle=False, drop_last=False)
        test_loader  = DataLoader(test_ds,  batch_size=128, shuffle=False, drop_last=False)

        model = VQVAE_IQ_HCF(
            num_embeddings=cfg["num_embeddings"],
            hcf_dim=cfg["hcf_dim"],
            codebook_size=cfg["codebook_size"],
            num_classes=ntx_i,
            use_quantizer=cfg["use_quantizer"],
            encoder_type=cfg["encoder_type"],
            commitment_loss_weight=cfg["commitment_loss_weight"],
            use_shared_projection=cfg["use_shared_projection"],
        ).to(device)

        # Load logic
        if cfg.get("load_pretrained", False):
            print("[PRETRAIN] Loading components from:", cfg["pretrained_path"])
            load_components_separately(model, cfg["pretrained_path"], cfg, device)
        elif cfg["load_if_exists"] and os.path.isfile(weight_path):
            print("Loading existing weights (skipping training):", weight_path)
            model.load_state_dict(torch.load(weight_path, map_location=device), strict=True)

        # Freeze per component (after loading)
        freeze_components(model, cfg)
        print("[INFO] trainable params:", count_trainable_params(model))

        # Train unless we explicitly skipped due to load_if_exists
        if cfg["load_if_exists"] and os.path.isfile(weight_path) and (not cfg.get("load_pretrained", False)):
            pass
        else:
            print("Training model.")
            model = train_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                cls_weights=cls_weights,
                epochs=cfg["epochs"],
                patience=cfg["patience"],
                lr=cfg["lr"],
                weight_decay=cfg["weight_decay"],
                save_path=weight_path,
                use_early_stopping=cfg["use_early_stopping"],
            )

        test_acc = eval_model(model, test_loader)
        print(f"[{tag} ntx={ntx_i}] Test accuracy: {test_acc:.4f}")
        results.append(test_acc)

        del model
        torch.cuda.empty_cache()

    plt.figure()
    plt.plot(cfg["ntx_list"], results, marker="o")
    plt.plot(cfg["ntx_list"], 1 / np.array(cfg["ntx_list"]), "--")
    plt.xlabel("Number of Tx")
    plt.ylabel("Accuracy")
    plt.legend(["Result", "Random"])
    plt.grid(True)
    plt.show()

    print("ntx_list:", cfg["ntx_list"])
    print("results :", results)


if __name__ == "__main__":
    main()
