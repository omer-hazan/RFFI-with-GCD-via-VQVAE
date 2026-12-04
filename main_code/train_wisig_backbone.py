"""
Pretrain the WiSig backbone: stages 1-3 of the paper's Algorithm 2.

  #  --stage      paper    trained                                          output (OUT_DIR)
  1  supcon       Stage 1  encoder + HCF branch + projection head (SupCon)  stage1_supcon.pth
  2  classifier   Stage 2  classifier head; encoder + HCF branch frozen     stage2_classifier.pth
  3  codebook     Stage 3  LBG codebook (K=256) on the fused latents        wisig_backbone_quantK256.pth

Stage 4, quantization-aware refinement, is WiSig_vqvae.py. It warm-starts from the stage-3 file
(its `pretrained_path`) and writes the backbone that gcd_vqvae.py loads.
weights/wisig_vq_enc2d_ntx0050_acc_0.968.pt is the shipped output of this chain.

Data: WiSig ManyTx, the first 50 transmitters, receiver 0, all capture days, equalized; 80/10/10
train/val/test split from data_utilities.prepare_dataset, which is fixed-seed. Stage 3 builds the
codebook from train+val.

Usage:
    python train_wisig_backbone.py                    # stages 1-3
    python train_wisig_backbone.py --stage codebook   # one stage; earlier checkpoints must exist
    python WiSig_vqvae.py                             # stage 4

Credits: WiSig data utilities follow the WiSig release of S. Hanna, S. Karunaratne, D. Cabric,
"WiSig: A Large-Scale WiFi Signal Dataset for Receiver and Channel Agnostic RF Fingerprinting",
IEEE Access, 2022. The supervised contrastive loss is that of P. Khosla et al., "Supervised
Contrastive Learning", NeurIPS 2020.
"""

import argparse
import math
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from data_utilities import load_compact_pkl_dataset, merge_compact_dataset, prepare_dataset
from WiSig_vqvae import ResBlock2D

# ----------------------------------------------------------------------------- paths
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.environ.get("RFFI_WISIG_DATA", os.path.join(REPO_ROOT, "data", "wifi_dataset"))
OUT_DIR = os.environ.get("RFFI_WISIG_TRAIN_OUT", os.path.join(REPO_ROOT, "wisig_training"))

CKPT = {
    "supcon": "stage1_supcon.pth",
    "classifier": "stage2_classifier.pth",
    "codebook": "wisig_backbone_quantK256.pth",
}

# ----------------------------------------------------------------------------- setup
DATASET_NAME = "ManyTx"
NTX = 50
RX_INDEX = 0
EQUALIZED = 1
VAL_FRAC = 0.1
TEST_FRAC = 0.1
EMBEDDING_DIM = 128
HCF_DIM = 30

STAGES = {
    "supcon": dict(epochs=1000, patience=15, min_delta=1e-7, batch_size=16, lr=1e-3,
                   weight_decay=3e-4, temperature=0.2, proj_dim=128,
                   amp_scale=(0.8, 1.2), time_shift_max=12, snr_db=(15.0, 45.0)),
    "classifier": dict(epochs=500, patience=15, min_delta=1e-7, batch_size=32, lr=1e-3,
                       weight_decay=0.0),
    "codebook": dict(K=256, split_eps=1e-2, max_iter=50, tol=1e-5, max_samples=20000),
}
STAGE_ORDER = ["supcon", "classifier", "codebook"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ckpt_path(key):
    return os.path.join(OUT_DIR, CKPT[key])


# ----------------------------------------------------------------------------- data
def hcf_from_iq(sig):
    """Hand-crafted features of one (256, 2) IQ frame: [amplitude imbalance, CFO, LO leakage]."""
    i_, q_ = sig[:, 0].astype(np.float64), sig[:, 1].astype(np.float64)
    std_i, std_q = np.std(i_) + 1e-12, np.std(q_) + 1e-12
    amp_imbalance = (std_i - std_q) / (std_i + std_q)
    x = i_ + 1j * q_
    cfo = np.mean(np.diff(np.unwrap(np.angle(x))))                  # mean phase increment
    rms = np.sqrt(np.mean(i_ * i_ + q_ * q_)) + 1e-12
    lo_leakage = np.abs(np.mean(x)) / rms                             # DC magnitude / RMS
    return np.array([amp_imbalance, cfo, lo_leakage], dtype=np.float32)


class WiSigFrames(Dataset):
    def __init__(self, sig, y):
        self.sig = sig.astype(np.float32)
        self.y = y.astype(np.int64)
        self.hcf = np.stack([hcf_from_iq(s) for s in self.sig]).astype(np.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return (torch.from_numpy(self.sig[i]).unsqueeze(0),           # (1, 256, 2)
                torch.from_numpy(self.hcf[i]),
                torch.tensor(self.y[i]))


def load_wisig_splits():
    compact = load_compact_pkl_dataset(DATASET_DIR, DATASET_NAME)
    tx_sel = list(compact["tx_list"])[:NTX]
    rx_sel = [compact["rx_list"][RX_INDEX]]
    days = sorted(set(compact["capture_date_list"]))
    dataset = merge_compact_dataset(compact, days, tx_sel, rx_sel, equalized=EQUALIZED)
    train, val, test = prepare_dataset(dataset, tx_sel, val_frac=VAL_FRAC, test_frac=TEST_FRAC)
    return {name: (split[0], split[1]) for name, split in (("train", train), ("val", val), ("test", test))}


# ----------------------------------------------------------------------------- models
class RawIQEncoder(nn.Module):
    """2-D CNN on raw IQ (1, 256, 2); same layers as WiSig_vqvae.IQFeatureExtractor2D.

    In stages 1-3 the encoder output is neither dropped out nor normalized; the fused latent is
    normalized instead (see Backbone).
    """

    def __init__(self, embedding_dim=EMBEDDING_DIM):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=7, stride=2, padding=3)
        self.resblock1 = ResBlock2D(32, 32)
        self.resblock2 = ResBlock2D(32, 32)
        self.resblock3 = ResBlock2D(32, 64, first_layer=True)
        self.resblock4 = ResBlock2D(64, 64)
        self.resblock5 = ResBlock2D(64, 128, first_layer=True)
        self.resblock6 = ResBlock2D(128, 128)
        self.avg_pool = nn.AvgPool2d(kernel_size=(2, 1), stride=(2, 1))
        with torch.no_grad():
            flat_dim = self._conv(torch.zeros(1, 1, 256, 2)).numel()
        self.fc = nn.Linear(flat_dim, embedding_dim)

    def _conv(self, x):
        x = F.relu(self.conv1(x))
        for block in (self.resblock1, self.resblock2, self.resblock3,
                      self.resblock4, self.resblock5, self.resblock6):
            x = block(x)
        return self.avg_pool(x)

    def forward(self, x):
        return self.fc(torch.flatten(self._conv(x), 1))


class Backbone(nn.Module):
    """Encoder + HCF branch + fusion layer -> unit-norm latent z."""

    def __init__(self):
        super().__init__()
        self.encoder = RawIQEncoder()
        self.extra_fc = nn.Sequential(nn.Linear(3, HCF_DIM), nn.ReLU(inplace=True))
        self.concat_fc = nn.Sequential(nn.Linear(EMBEDDING_DIM + HCF_DIM, EMBEDDING_DIM), nn.ReLU(inplace=True))

    def forward(self, x, hcf):
        z = self.concat_fc(torch.cat([self.encoder(x), self.extra_fc(hcf)], dim=1))
        return F.normalize(z, dim=1)


class SupConModel(nn.Module):
    """Backbone + temporary projection head p_xi (discarded after stage 1)."""

    def __init__(self, proj_dim=STAGES["supcon"]["proj_dim"]):
        super().__init__()
        self.backbone = Backbone()
        self.proj = nn.Sequential(nn.Linear(EMBEDDING_DIM, proj_dim), nn.ReLU(inplace=True),
                                  nn.Linear(proj_dim, proj_dim))

    def forward(self, x, hcf):
        return F.normalize(self.proj(self.backbone(x, hcf)), dim=1)


class LatentClassifier(nn.Module):
    """Auxiliary classifier g_phi on the latent of a (frozen) SupConModel."""

    def __init__(self, num_classes):
        super().__init__()
        self.encoder = SupConModel()
        self.classifier = nn.Sequential(
            nn.Linear(EMBEDDING_DIM, EMBEDDING_DIM // 2), nn.ReLU(),
            nn.Linear(EMBEDDING_DIM // 2, EMBEDDING_DIM // 4), nn.ReLU(),
            nn.Linear(EMBEDDING_DIM // 4, num_classes))

    def forward(self, x, hcf):
        return self.classifier(self.encoder.backbone(x, hcf))


# ----------------------------------------------------------------------------- stage 1: SupCon
def augment(x, cfg):
    """One RF-domain view of a (B, 1, 256, 2) batch: amplitude scaling, phase rotation,
    circular time shift, AWGN."""
    b = x.shape[0]
    lo, hi = cfg["amp_scale"]
    x = x * (lo + (hi - lo) * torch.rand(b, 1, 1, 1, device=x.device))

    theta = 2 * math.pi * torch.rand(b, 1, 1, 1, device=x.device)
    i_, q_ = x[..., 0:1], x[..., 1:2]
    x = torch.cat([i_ * torch.cos(theta) - q_ * torch.sin(theta),
                   i_ * torch.sin(theta) + q_ * torch.cos(theta)], dim=-1)

    m = cfg["time_shift_max"]
    shifts = torch.randint(-m, m + 1, (b,))
    x = torch.cat([torch.roll(x[k:k + 1], int(shifts[k]), dims=2) for k in range(b)])

    lo, hi = cfg["snr_db"]
    snr = 10.0 ** ((lo + (hi - lo) * torch.rand(b, 1, 1, 1, device=x.device)) / 10.0)
    power = torch.mean(x ** 2, dim=(1, 2, 3), keepdim=True) + 1e-12
    return x + torch.randn_like(x) * torch.sqrt(power / snr)


def supcon_loss(features, labels, temperature):
    """Supervised contrastive loss (Khosla et al.) with cosine similarity.

    features: (B, V, D) L2-normalized views, labels: (B,)."""
    b, v, d = features.shape
    z = features.reshape(b * v, d)
    lab = labels.view(-1, 1).repeat_interleave(v, dim=0)
    n = z.shape[0]
    logits = (z @ z.t()) / temperature
    not_self = ~torch.eye(n, dtype=torch.bool, device=z.device)
    positives = (lab == lab.t()) & not_self
    logits = logits.masked_fill(~not_self, -1e9)
    logits = logits - logits.max(dim=1, keepdim=True)[0].detach()
    log_prob = logits - torch.log((torch.exp(logits) * not_self).sum(dim=1, keepdim=True) + 1e-12)
    n_pos = positives.sum(dim=1)
    valid = n_pos > 0
    if not valid.any():
        return torch.zeros((), device=z.device)
    return -((log_prob * positives).sum(dim=1)[valid] / n_pos[valid]).mean()


def train_with_early_stopping(model, run_epoch, cfg, save_path):
    """Keep the epoch with the lowest validation loss; stop after `patience` epochs without gain."""
    best, best_sd, bad = float("inf"), None, 0
    for epoch in range(1, cfg["epochs"] + 1):
        tr, va = run_epoch(True), run_epoch(False)
        if va < best - cfg["min_delta"]:
            best, bad = va, 0
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        print(f"[Epoch {epoch:03d}/{cfg['epochs']}] train {tr:.6f} | val {va:.6f} | best val {best:.6f}")
        if bad >= cfg["patience"]:
            print(f"Early stopping at epoch {epoch}.")
            break
    model.load_state_dict(best_sd if best_sd is not None else model.state_dict())
    torch.save(model.state_dict(), save_path)
    print(f"saved -> {save_path}")


def stage_supcon():
    cfg = STAGES["supcon"]
    splits = load_wisig_splits()
    loaders = {name: DataLoader(WiSigFrames(*splits[name]), batch_size=cfg["batch_size"],
                                shuffle=(name == "train"), drop_last=(name == "train"))
               for name in ("train", "val")}
    model = SupConModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    def run_epoch(train):
        model.train(train)
        total, seen = 0.0, 0
        with torch.set_grad_enabled(train):
            for x, h, y in loaders["train" if train else "val"]:
                x, h, y = x.to(device), h.to(device), y.to(device)
                views = torch.stack([model(augment(x, cfg), h), model(augment(x, cfg), h)], dim=1)
                loss = supcon_loss(views, y, cfg["temperature"])
                if train:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                total += loss.item() * len(y)
                seen += len(y)
        return total / max(seen, 1)

    train_with_early_stopping(model, run_epoch, cfg, ckpt_path("supcon"))


# ----------------------------------------------------------------------------- stage 2: classifier
def stage_classifier():
    cfg = STAGES["classifier"]
    splits = load_wisig_splits()
    num_classes = len(np.unique(splits["train"][1]))
    loaders = {name: DataLoader(WiSigFrames(*splits[name]), batch_size=cfg["batch_size"],
                                shuffle=(name == "train"), drop_last=(name == "train"))
               for name in ("train", "val")}

    model = LatentClassifier(num_classes).to(device)
    model.encoder.load_state_dict(torch.load(ckpt_path("supcon"), map_location=device), strict=True)
    # Freeze theta (requires_grad only: BatchNorm running statistics still adapt in train mode,
    # as in the run that produced the shipped backbone).
    for p in model.encoder.parameters():
        p.requires_grad = False
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    criterion = nn.CrossEntropyLoss()

    def run_epoch(train):
        model.train(train)
        total, seen, correct = 0.0, 0, 0
        with torch.set_grad_enabled(train):
            for x, h, y in loaders["train" if train else "val"]:
                x, h, y = x.to(device), h.to(device), y.to(device)
                logits = model(x, h)
                loss = criterion(logits, y)
                if train:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                total += loss.item() * len(y)
                seen += len(y)
                correct += (logits.argmax(1) == y).sum().item()
        if not train:
            print(f"    val acc {correct / max(seen, 1):.4f}")
        return total / max(seen, 1)

    train_with_early_stopping(model, run_epoch, cfg, ckpt_path("classifier"))


# ----------------------------------------------------------------------------- stage 3: codebook
def _assign(x, c):
    d2 = np.sum(x * x, axis=1, keepdims=True) + np.sum(c * c, axis=1)[None, :] - 2.0 * (x @ c.T)
    labels = np.argmin(d2, axis=1)
    return labels, d2[np.arange(len(x)), labels]


def _refine(x, c, max_iter, tol, seed):
    rng = np.random.default_rng(seed)
    c = c.copy()
    prev = np.inf
    for _ in range(max_iter):
        labels, mind2 = _assign(x, c)
        dist = float(np.mean(mind2))
        if prev < np.inf and (prev - dist) / (abs(prev) + 1e-12) < tol:
            break
        prev = dist
        for k in range(len(c)):
            members = np.flatnonzero(labels == k)
            c[k] = x[rng.integers(0, len(x))] if members.size == 0 else x[members].mean(axis=0)
    return c.astype(np.float32)


def lbg(x, K, seed, split_eps=1e-2, max_iter=50, tol=1e-5):
    """Linde-Buzo-Gray: start from the mean, split every codeword by (1 +/- eps), refine with
    k-means steps (empty cells re-drawn from the data), repeat until K codewords."""
    c = x.mean(axis=0, keepdims=True).astype(np.float32)
    while len(c) < K:
        c = _refine(x, np.concatenate([c * (1.0 + split_eps), c * (1.0 - split_eps)]), max_iter, tol, seed)
    if len(c) > K:
        c = _refine(x, c[:K].copy(), max_iter, tol, seed)
    return c


@torch.no_grad()
def stage_codebook(seed):
    cfg = STAGES["codebook"]
    splits = load_wisig_splits()
    num_classes = len(np.unique(splits["train"][1]))
    model = LatentClassifier(num_classes).to(device)
    model.load_state_dict(torch.load(ckpt_path("classifier"), map_location=device), strict=True)
    model.eval()

    def latents(sig, y):
        loader = DataLoader(WiSigFrames(sig, y), batch_size=256, shuffle=False)
        return torch.cat([model.encoder.backbone(x.to(device), h.to(device)) for x, h, _ in loader])

    sig_ext = np.concatenate([splits["train"][0], splits["val"][0]])
    y_ext = np.concatenate([splits["train"][1], splits["val"][1]])
    z = latents(sig_ext, y_ext).cpu().numpy().astype(np.float32)
    if cfg["max_samples"] is not None and len(z) > cfg["max_samples"]:
        z = z[np.random.default_rng(seed).choice(len(z), size=cfg["max_samples"], replace=False)]
    codebook = torch.from_numpy(lbg(z, cfg["K"], seed, cfg["split_eps"], cfg["max_iter"], cfg["tol"]))
    print(f"LBG codebook {tuple(codebook.shape)} from {len(z)} latents")

    # Sanity check on the validation split: closed-set accuracy without / with quantization.
    zv = latents(*splits["val"])
    yv = torch.as_tensor(splits["val"][1], device=device)
    cb = codebook.to(device)
    zq = F.normalize(cb[torch.cdist(zv, cb).argmin(dim=1)], dim=1)
    print(f"val acc: continuous {(model.classifier(zv).argmax(1) == yv).float().mean():.4f} | "
          f"quantized {(model.classifier(zq).argmax(1) == yv).float().mean():.4f}")

    backbone = model.encoder.backbone
    torch.save({
        "encoder": backbone.encoder.state_dict(),
        "extra_fc": backbone.extra_fc.state_dict(),
        "concat_fc": backbone.concat_fc.state_dict(),
        "quantizer": {"codebook.weight": codebook},
        "classifier": model.classifier.state_dict(),
        "meta": {"K": cfg["K"], "embedding_dim": EMBEDDING_DIM, "use_hcf": True, "normalize_embeddings": True},
    }, ckpt_path("codebook"))
    print(f"saved -> {ckpt_path('codebook')}  (WiSig_vqvae.py warm-starts from this file)")


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stage", choices=STAGE_ORDER + ["all"], default="all")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--epochs", type=int, default=None,
                        help="override the epoch cap of stages 1-2 (e.g. for a quick check)")
    args = parser.parse_args()
    if args.epochs is not None:
        for name in ("supcon", "classifier"):
            STAGES[name]["epochs"] = args.epochs

    os.makedirs(OUT_DIR, exist_ok=True)
    for name in (STAGE_ORDER if args.stage == "all" else [args.stage]):
        print(f"\n===== stage {STAGE_ORDER.index(name) + 1}: {name} =====")
        set_seed(args.seed)
        if name == "supcon":
            stage_supcon()
        elif name == "classifier":
            stage_classifier()
        else:
            stage_codebook(args.seed)


if __name__ == "__main__":
    main()
