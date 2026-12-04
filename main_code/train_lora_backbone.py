"""
Train the LoRa VQ-VAE backbone from scratch, in six stages.

This is the training part of the paper's Algorithm 2 for the LoRa dataset. Each stage reads the
previous stage's checkpoint from OUT_DIR and writes its own. The last stage writes the backbone
that gcd_vqvae_lora.py loads; weights/lora_vqvae_hcf_stage5.pth is the shipped output of this chain.

  #  --stage      paper              trained                               frozen
  1  pretrain     -                  encoder, HCF branch, classifier (CE)   -
  2  triplet      Stage 1            encoder, HCF branch (triplet loss)     -
  3  classifier   Stage 2            HCF branch, classifier (CE)            encoder
  4  codebook     Stage 3            LBG codebook, P=128, on fused latents  everything
  5  vq           Stage 4            encoder, classifier, codebook          HCF branch
                                     (CE + codebook + commitment loss)
  6  enroll       Alg. 2, steps 6-8  enrollment codebook (LBG) + a new      encoder, HCF branch
                                     10-way classifier, devices 30-39

Stages 1-5 use the 30 backbone devices (Train/dataset_training_aug.h5, devices 0-29, packets
0-999). Stage 6 uses the enrolled devices (Test/dataset_residential.h5, devices 30-39, packets
0-99), which are the same packets gcd_vqvae_lora.py enrolls with.

Usage:
    python train_lora_backbone.py                    # all six stages
    python train_lora_backbone.py --stage vq         # one stage; earlier checkpoints must exist
    RFFI_LORA_PRETRAINED=../lora_training/lora_backbone_enrolled.pth python gcd_vqvae_lora.py

Credits
-------
The VQ training scheme follows, and this script is adapted from the training code of:
  M. Malka, S. Ginzach, N. Shlezinger, "Learning Multi-Rate Vector Quantization for Remote Deep
  Inference", and
  E. Fishel, M. Malka, S. Ginzach, N. Shlezinger, "Remote Inference over Dynamic Links via
  Adaptive Rate Deep Task-Oriented Vector Quantization", IEEE Trans. Signal Process., vol. 73,
  pp. 3557-3571, 2025.
The scheme covers the LBG-initialized codebook, the codebook and commitment losses with a
straight-through estimator, and stage-wise training.
The LoRa dataset loader, the channel-independent spectrogram, AWGN augmentation and the triplet
network/sampler follow the LoRa RFFI code of G. Shen, J. Zhang, A. Marshall, J. R. Cavallaro,
"Towards Scalable and Channel-Robust Radio Frequency Fingerprint Identification for LoRa", IEEE
Trans. Inf. Forensics Security, 2022.
"""

import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CyclicLR, ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset, random_split

from dataset_preparation import LoadDataset, awgn, ChannelIndSpectrogram
from hand_crafted_features import compute_rf_features
from models import ResBlock, VQVAE_s_no_q_hcf, VQVAE_s_hcf

# ----------------------------------------------------------------------------- paths
# Repo-relative; override with env vars (see README).
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LORA_DATA_DIR = os.path.normpath(os.environ.get(
    "RFFI_LORA_DATA",
    os.path.join(REPO_ROOT, "data", "LoRa_RFFI_dataset", "dataset", "Test")))
LORA_TRAIN_FILE = os.environ.get(
    "RFFI_LORA_TRAIN_FILE",
    os.path.join(os.path.dirname(LORA_DATA_DIR), "Train", "dataset_training_aug.h5"))
LORA_ENROLL_FILE = os.path.join(LORA_DATA_DIR, "dataset_residential.h5")
OUT_DIR = os.environ.get("RFFI_LORA_TRAIN_OUT", os.path.join(REPO_ROOT, "lora_training"))

CKPT = {
    "pretrain":   "stage1_pretrain.pth",
    "triplet":    "stage2_triplet.pth",
    "classifier": "stage3_classifier.pth",
    "codebook":   "stage4_codebook.pth",
    "vq":         "stage5_vq.pth",
    "enroll_cb":  "stage6_enroll_codebook.pth",
    "enroll":     "lora_backbone_enrolled.pth",
}

# ----------------------------------------------------------------------------- setup
INPUT_SHAPE = (1, 102, 62)     # channel-independent spectrogram
NUM_EMBEDDINGS = 128           # latent / codeword dimension d
HCF_DIM = 30                   # hidden width of the hand-crafted-feature branch
CODEBOOK_SIZE = 128            # P

BACKBONE_DEVS = range(0, 30)
BACKBONE_PKTS = range(0, 1000)
ENROLL_DEVS = range(30, 40)
ENROLL_PKTS = range(0, 100)
TRAIN_SNR_DB = range(20, 80)   # AWGN augmentation for stages 1, 2, 3 and 5
BATCH_SIZE = 32
VAL_FRACTION = 0.1

# Per-stage optimisation settings, recovered from the runs that produced the shipped backbone.
# The CE stages use Adam + CyclicLR(triangular2), stepped once per epoch, and keep the epoch with
# the best validation accuracy.
STAGES = {
    "pretrain":   dict(epochs=350, base_lr=5e-5, max_lr=1e-3, step_size_up=15),
    "triplet":    dict(epochs=500, lr=2e-4, margin=1.0, batch_size=128),
    "classifier": dict(epochs=350, base_lr=5e-5, max_lr=1e-3, step_size_up=15),
    "codebook":   dict(lbg_epsilon=0.01, lbg_max_iter=100),
    "vq":         dict(epochs=350, base_lr=2e-7, max_lr=1e-4, step_size_up=15),
    "enroll":     dict(epochs=350, base_lr=1e-5, max_lr=2e-4, step_size_up=10,
                       lbg_epsilon=0.01, lbg_max_iter=100),
}
STAGE_ORDER = ["pretrain", "triplet", "classifier", "codebook", "vq", "enroll"]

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
def load_lora(file_path, dev_range, pkt_range, snr_range=None):
    """Return (spectrograms [N,1,102,62], HCF [N,3], labels [N]) for the given devices/packets.

    Labels are shifted to start at 0. With snr_range, AWGN is added before both the spectrogram
    and the hand-crafted features are computed.
    """
    data, label = LoadDataset().load_iq_samples(file_path, dev_range, pkt_range)
    order = np.random.permutation(len(label))
    data, label = data[order], np.asarray(label).reshape(-1)[order] - dev_range[0]

    if snr_range is not None:
        data = awgn(data, snr_range)

    spec = ChannelIndSpectrogram().channel_ind_spectrogram(data)
    spec = torch.tensor(spec, dtype=torch.float32).permute(0, 3, 1, 2)

    hcf = []
    for sig in data:
        amp_imbalance, _phase_imbalance, cfo, lo_leakage = compute_rf_features(sig)
        hcf.append([amp_imbalance, cfo, lo_leakage])
    hcf = torch.tensor(np.array(hcf), dtype=torch.float32)

    return spec, hcf, torch.tensor(label, dtype=torch.long)


def split_loaders(spec, hcf, label, batch_size=BATCH_SIZE):
    dataset = TensorDataset(spec, hcf, label)
    n_train = int((1 - VAL_FRACTION) * len(dataset))
    train_set, val_set = random_split(dataset, [n_train, len(dataset) - n_train])
    return (DataLoader(train_set, batch_size=batch_size, shuffle=True),
            DataLoader(val_set, batch_size=batch_size, shuffle=False))


# ----------------------------------------------------------------------------- models
class FusedClassifier(VQVAE_s_no_q_hcf):
    """Encoder + HCF branch + classifier, no quantizer (stages 1 and 3).

    Unlike VQVAE_s_no_q_hcf, the fused latent is NOT L2-normalized. That is how the stage-1 and
    stage-3 checkpoints were trained. VQVAE_s_hcf, the stage-5 model, does not normalize it
    either, so the stage-4 codebook is built in the same space the quantizer works in.
    """

    def latent(self, inputs, extra_features):
        z_e = self.encoder(inputs)
        return self.concat_fc(torch.cat([z_e, self.extra_fc(extra_features)], dim=1))

    def forward(self, inputs, extra_features, *, return_latents=False):
        z = self.latent(inputs, extra_features)
        logits = self.classifier(z)
        return (logits, None, None, z) if return_latents else (logits, None, None)


class TripletEmbedding(nn.Module):
    """Same layers as models.FeatureExtractor + the HCF branch; outputs an L2-normalized embedding."""

    def __init__(self, in_channels=INPUT_SHAPE[0], num_embeddings=NUM_EMBEDDINGS, hcf_n=HCF_DIM):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=7, stride=2, padding=3)
        self.resblock1 = ResBlock(32, 32, 3)
        self.resblock2 = ResBlock(32, 32, 3)
        self.resblock3 = ResBlock(32, 64, 3, first_layer=True)
        self.resblock4 = ResBlock(64, 64, 3)
        self.pool = nn.AvgPool2d(2)
        self.fc = nn.Linear(24000, num_embeddings)
        self.extra_fc = nn.Sequential(nn.Linear(3, hcf_n), nn.ReLU())
        self.concat_fc = nn.Sequential(nn.Linear(num_embeddings + hcf_n, num_embeddings), nn.ReLU())

    def forward(self, x, extra):
        x = F.relu(self.conv1(x))
        x = self.resblock4(self.resblock3(self.resblock2(self.resblock1(x))))
        x = F.normalize(self.fc(torch.flatten(self.pool(x), 1)), p=2, dim=1)
        z = self.concat_fc(torch.cat([x, self.extra_fc(extra)], dim=1))
        return F.normalize(z, p=2, dim=1)


class TripletNetHCF(nn.Module):
    def __init__(self, margin):
        super().__init__()
        self.margin = margin
        self.embedding_net = TripletEmbedding()

    def forward(self, anchor, extra_a, positive, extra_p, negative, extra_n):
        a = self.embedding_net(anchor, extra_a)
        p = self.embedding_net(positive, extra_p)
        n = self.embedding_net(negative, extra_n)
        pos_dist = torch.sum((a - p) ** 2, dim=1)
        neg_dist = torch.sum((a - n) ** 2, dim=1)
        return torch.clamp(pos_dist - neg_dist + self.margin, min=0.0).mean()


def triplet_batch(spec, hcf, label, by_class, classes, batch_size):
    """Random triplets: anchor class uniform, negative class uniform over the other classes."""
    k = len(classes)
    a_cls = np.random.randint(k, size=batch_size)
    n_cls = (a_cls + np.random.randint(1, k, size=batch_size)) % k

    def draw(cls_idx):
        return np.array([by_class[classes[c]][np.random.randint(len(by_class[classes[c]]))]
                         for c in cls_idx])

    a, p, n = draw(a_cls), draw(a_cls), draw(n_cls)
    return [spec[a], hcf[a], spec[p], hcf[p], spec[n], hcf[n]]


# ----------------------------------------------------------------------------- checkpoint plumbing
def _sub(sd, prefix):
    return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}


def load_parts(model, sd, parts):
    for part in parts:
        getattr(model, part).load_state_dict(_sub(sd, part + "."), strict=True)


def load_from_triplet(model, triplet_sd):
    """Map TripletNetHCF.embedding_net.* onto model.encoder / extra_fc / concat_fc."""
    emb = _sub(triplet_sd, "embedding_net.")
    model.extra_fc.load_state_dict(_sub(emb, "extra_fc."), strict=True)
    model.concat_fc.load_state_dict(_sub(emb, "concat_fc."), strict=True)
    model.encoder.load_state_dict(
        {k: v for k, v in emb.items() if not k.startswith(("extra_fc.", "concat_fc."))}, strict=True)


def freeze(*modules):
    # requires_grad only: BatchNorm running statistics still adapt in train mode, as in the
    # runs that produced the shipped backbone.
    for m in modules:
        for p in m.parameters():
            p.requires_grad = False


def build_vq_model(num_classes):
    return VQVAE_s_hcf(INPUT_SHAPE, num_embeddings=NUM_EMBEDDINGS, hcf_n=HCF_DIM,
                       codebook_size=CODEBOOK_SIZE, num_classes=num_classes).to(device)


# ----------------------------------------------------------------------------- training loops
def train_ce(model, train_loader, val_loader, epochs, base_lr, max_lr, step_size_up, save_path):
    """Cross-entropy (+ VQ loss when the model has a quantizer); keeps the best-val-accuracy epoch."""
    # weight_decay was not recorded for these runs; 0 as in the earlier public release.
    optimizer = torch.optim.Adam(model.parameters(), lr=base_lr, weight_decay=0.0)
    scheduler = CyclicLR(optimizer, base_lr=base_lr, max_lr=max_lr, step_size_up=step_size_up,
                         mode="triangular2", cycle_momentum=False)
    criterion = nn.CrossEntropyLoss()
    best_acc, best_loss = -1.0, float("inf")

    def run(loader, train):
        model.train(train)
        total_loss, correct, seen = 0.0, 0, 0
        with torch.set_grad_enabled(train):
            for x, h, y in loader:
                x, h, y = x.to(device), h.to(device), y.to(device)
                out = model(x, h)
                logits, vq_loss = out[0], out[1]
                loss = criterion(logits, y) + (vq_loss if vq_loss is not None else 0.0)
                if train:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                total_loss += loss.item()
                correct += (logits.argmax(1) == y).sum().item()
                seen += y.numel()
        return total_loss / max(1, len(loader)), 100.0 * correct / max(1, seen)

    for epoch in range(epochs):
        lr = scheduler.get_last_lr()[0]
        tr_loss, tr_acc = run(train_loader, True)
        va_loss, va_acc = run(val_loader, False)
        print(f"Epoch [{epoch + 1}/{epochs}] lr {lr:.2e} | train loss {tr_loss:.4f} acc {tr_acc:.2f}% "
              f"| val loss {va_loss:.4f} acc {va_acc:.2f}%")
        if va_acc > best_acc or (va_acc == best_acc and va_loss < best_loss):
            best_acc, best_loss = va_acc, va_loss
            torch.save(model.state_dict(), save_path)
            print(f"  saved best (val acc {va_acc:.2f}%) -> {save_path}")
        scheduler.step()
    return best_acc


@torch.no_grad()
def fused_latents(model, spec, hcf, batch_size=256):
    model.eval()
    out = []
    for i in range(0, len(spec), batch_size):
        x, h = spec[i:i + batch_size].to(device), hcf[i:i + batch_size].to(device)
        out.append(model(x, h, return_latents=True)[3])
    return torch.cat(out)


@torch.no_grad()
def lbg(data, codebook_size, epsilon=0.01, max_iter=100):
    """Linde-Buzo-Gray: split every centroid, refine with k-means, repeat up to codebook_size.

    Empty cells become zero vectors and the result is ordered by cell population.
    """
    codebook = data.mean(dim=0, keepdim=True)
    counts = torch.full((1,), float(len(data)), device=data.device)
    while codebook.size(0) < codebook_size:
        perturb = epsilon * torch.randn_like(codebook)
        codebook = torch.cat([codebook + perturb, codebook - perturb], dim=0)
        for _ in range(max_iter):
            assign = torch.cdist(data, codebook).argmin(dim=1)
            counts = torch.bincount(assign, minlength=codebook.size(0)).to(data.dtype)
            sums = torch.zeros_like(codebook).index_add_(0, assign, data)
            new_codebook = sums / counts.clamp(min=1).unsqueeze(1)
            if torch.norm(new_codebook - codebook) < 1e-6:
                break
            codebook = new_codebook
    order = torch.argsort(counts, descending=True)
    return codebook[order[:codebook_size]]


# ----------------------------------------------------------------------------- stages
def stage_pretrain():
    cfg = STAGES["pretrain"]
    spec, hcf, y = load_lora(LORA_TRAIN_FILE, BACKBONE_DEVS, BACKBONE_PKTS, TRAIN_SNR_DB)
    train_loader, val_loader = split_loaders(spec, hcf, y)
    model = FusedClassifier(INPUT_SHAPE, NUM_EMBEDDINGS, HCF_DIM, CODEBOOK_SIZE,
                            len(BACKBONE_DEVS)).to(device)
    train_ce(model, train_loader, val_loader, cfg["epochs"], cfg["base_lr"], cfg["max_lr"],
             cfg["step_size_up"], ckpt_path("pretrain"))


def stage_triplet():
    cfg = STAGES["triplet"]
    spec, hcf, y = load_lora(LORA_TRAIN_FILE, BACKBONE_DEVS, BACKBONE_PKTS, TRAIN_SNR_DB)

    net = TripletNetHCF(cfg["margin"]).to(device)
    pre = torch.load(ckpt_path("pretrain"), map_location=device)
    emb_sd = {k[len("encoder."):]: v for k, v in pre.items() if k.startswith("encoder.")}
    emb_sd.update({k: v for k, v in pre.items() if k.startswith(("extra_fc.", "concat_fc."))})
    net.embedding_net.load_state_dict(emb_sd, strict=True)

    n_val = int(VAL_FRACTION * len(y))
    perm = np.random.permutation(len(y))
    splits = {}
    for name, idx in (("val", perm[:n_val]), ("train", perm[n_val:])):
        lab = y[idx].numpy()
        classes = np.unique(lab)
        splits[name] = (spec[idx], hcf[idx], lab, {c: np.flatnonzero(lab == c) for c in classes}, classes)

    bs = cfg["batch_size"]
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.2, patience=10)
    best = float("inf")

    def run(name, train):
        s, h, lab, by_class, classes = splits[name]
        steps = max(1, len(lab) // bs)
        net.train(train)
        total = 0.0
        with torch.set_grad_enabled(train):
            for _ in range(steps):
                batch = [t.to(device) for t in triplet_batch(s, h, lab, by_class, classes, bs)]
                loss = net(*batch)
                if train:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                total += loss.item()
        return total / steps

    for epoch in range(cfg["epochs"]):
        tr, va = run("train", True), run("val", False)
        print(f"Epoch [{epoch + 1}/{cfg['epochs']}] lr {optimizer.param_groups[0]['lr']:.2e} "
              f"| train triplet {tr:.4f} | val triplet {va:.4f}")
        if va < best:
            best = va
            torch.save(net.state_dict(), ckpt_path("triplet"))
            print(f"  saved best (val triplet {va:.4f}) -> {ckpt_path('triplet')}")
        scheduler.step(va)


def stage_classifier():
    cfg = STAGES["classifier"]
    spec, hcf, y = load_lora(LORA_TRAIN_FILE, BACKBONE_DEVS, BACKBONE_PKTS, TRAIN_SNR_DB)
    train_loader, val_loader = split_loaders(spec, hcf, y)
    model = FusedClassifier(INPUT_SHAPE, NUM_EMBEDDINGS, HCF_DIM, CODEBOOK_SIZE,
                            len(BACKBONE_DEVS)).to(device)
    load_from_triplet(model, torch.load(ckpt_path("triplet"), map_location=device))
    load_parts(model, torch.load(ckpt_path("pretrain"), map_location=device), ["classifier"])
    freeze(model.encoder)
    train_ce(model, train_loader, val_loader, cfg["epochs"], cfg["base_lr"], cfg["max_lr"],
             cfg["step_size_up"], ckpt_path("classifier"))


def stage_codebook():
    cfg = STAGES["codebook"]
    spec, hcf, _ = load_lora(LORA_TRAIN_FILE, BACKBONE_DEVS, BACKBONE_PKTS)   # clean packets
    model = FusedClassifier(INPUT_SHAPE, NUM_EMBEDDINGS, HCF_DIM, CODEBOOK_SIZE,
                            len(BACKBONE_DEVS)).to(device)
    model.load_state_dict(torch.load(ckpt_path("classifier"), map_location=device))
    codebook = lbg(fused_latents(model, spec, hcf), CODEBOOK_SIZE, cfg["lbg_epsilon"], cfg["lbg_max_iter"])
    torch.save(codebook.cpu(), ckpt_path("codebook"))
    print(f"LBG codebook {tuple(codebook.shape)} -> {ckpt_path('codebook')}")


def stage_vq():
    cfg = STAGES["vq"]
    spec, hcf, y = load_lora(LORA_TRAIN_FILE, BACKBONE_DEVS, BACKBONE_PKTS, TRAIN_SNR_DB)
    train_loader, val_loader = split_loaders(spec, hcf, y)
    model = build_vq_model(len(BACKBONE_DEVS))
    load_parts(model, torch.load(ckpt_path("classifier"), map_location=device),
               ["encoder", "extra_fc", "concat_fc", "classifier"])
    model.quantizer.codebook.weight.data.copy_(torch.load(ckpt_path("codebook"), map_location=device))
    freeze(model.extra_fc, model.concat_fc)
    train_ce(model, train_loader, val_loader, cfg["epochs"], cfg["base_lr"], cfg["max_lr"],
             cfg["step_size_up"], ckpt_path("vq"))


def stage_enroll():
    cfg = STAGES["enroll"]
    spec, hcf, y = load_lora(LORA_ENROLL_FILE, ENROLL_DEVS, ENROLL_PKTS)       # clean packets
    vq_sd = torch.load(ckpt_path("vq"), map_location=device)

    # Enrollment codebook: LBG on the backbone's fused latents of the enrolled devices.
    backbone = build_vq_model(len(BACKBONE_DEVS))
    backbone.load_state_dict(vq_sd)
    codebook = lbg(fused_latents(backbone, spec, hcf), CODEBOOK_SIZE, cfg["lbg_epsilon"], cfg["lbg_max_iter"])
    torch.save(codebook.cpu(), ckpt_path("enroll_cb"))
    del backbone

    # New 10-way head on the frozen encoder + HCF branch; codebook and classifier are trained.
    model = build_vq_model(len(ENROLL_DEVS))
    load_parts(model, vq_sd, ["encoder", "extra_fc", "concat_fc"])
    model.quantizer.codebook.weight.data.copy_(codebook)
    freeze(model.encoder, model.extra_fc, model.concat_fc)
    train_loader, val_loader = split_loaders(spec, hcf, y)
    train_ce(model, train_loader, val_loader, cfg["epochs"], cfg["base_lr"], cfg["max_lr"],
             cfg["step_size_up"], ckpt_path("enroll"))


STAGE_FN = {
    "pretrain": stage_pretrain,
    "triplet": stage_triplet,
    "classifier": stage_classifier,
    "codebook": stage_codebook,
    "vq": stage_vq,
    "enroll": stage_enroll,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stage", choices=STAGE_ORDER + ["all"], default="all")
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--epochs", type=int, default=None,
                        help="override the epoch count of every training stage (e.g. for a quick check)")
    args = parser.parse_args()

    if args.epochs is not None:
        for cfg in STAGES.values():
            if "epochs" in cfg:
                cfg["epochs"] = args.epochs

    os.makedirs(OUT_DIR, exist_ok=True)
    for name in (STAGE_ORDER if args.stage == "all" else [args.stage]):
        print(f"\n===== stage {STAGE_ORDER.index(name) + 1}: {name} =====")
        set_seed(args.seed)
        STAGE_FN[name]()
    print(f"\nDone. Final backbone: {ckpt_path('enroll')}")


if __name__ == "__main__":
    main()
