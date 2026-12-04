import torch
import torch.nn as nn
import torch.nn.functional as F
# from torchvision import datasets
import numpy as np
import time
import os
from datetime import datetime

from torch.utils.data import DataLoader, TensorDataset, random_split
import matplotlib.pyplot as plt
import math
from dataset_preparation import LoadDataset, awgn, ChannelIndSpectrogram

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


################################################################################
#                          Residual + Feature Extractors                       #
################################################################################

class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, first_layer=False):
        super(ResBlock, self).__init__()

        self.first_layer = first_layer
        self.stride = stride

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=kernel_size // 2)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, stride=1, padding=kernel_size // 2)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if self.first_layer or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.downsample = None

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class FeatureExtractor(nn.Module):
    """
    Smaller feature extractor (used in VQVAE_s or VQVAE_s_hcf).
    """
    def __init__(self, input_shape, num_embeddings):
        super(FeatureExtractor, self).__init__()

        self.conv1 = nn.Conv2d(input_shape[0], 32, kernel_size=7, stride=2, padding=3)
        self.resblock1 = ResBlock(32, 32)
        self.resblock2 = ResBlock(32, 32)
        self.resblock3 = ResBlock(32, 64, first_layer=True)
        self.resblock4 = ResBlock(64, 64)
        self.avg_pool = nn.AvgPool2d(kernel_size=2)
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(p=0.35)
        # The 24000 in fc might need adjusting if your input dims change
        self.fc = nn.Linear(24000, num_embeddings)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.resblock1(x)
        x = self.resblock2(x)
        x = self.resblock3(x)
        x = self.resblock4(x)
        x = self.avg_pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        x = self.dropout(x)
        x = F.normalize(x, p=2, dim=1)  # L2 normalization
        return x


class FeatureExtractor18(nn.Module):
    """
    Larger feature extractor (used in VQVAE, VQVAE_no_q).
    """
    def __init__(self, input_shape, num_embeddings=512):
        super(FeatureExtractor18, self).__init__()

        self.conv1 = nn.Conv2d(input_shape[0], 32, kernel_size=7, stride=2, padding=3)
        self.resblock1 = ResBlock(32, 32)
        self.resblock2 = ResBlock(32, 64)
        self.resblock3 = ResBlock(64, 64, first_layer=True)
        self.resblock4 = ResBlock(64, 128)
        self.resblock5 = ResBlock(128, 128, first_layer=True)
        self.resblock6 = ResBlock(128, 256)
        self.resblock7 = ResBlock(256, 256, first_layer=True)
        self.resblock8 = ResBlock(256, 256)
        self.avg_pool = nn.AvgPool2d(kernel_size=2)
        self.flatten = nn.Flatten()
        # The 96000 in fc might need adjusting if your input dims change
        self.fc = nn.Linear(96000, num_embeddings)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.resblock1(x)
        x = self.resblock2(x)
        x = self.resblock3(x)
        x = self.resblock4(x)
        x = self.resblock5(x)
        x = self.resblock6(x)
        x = self.resblock7(x)
        x = self.resblock8(x)
        x = self.avg_pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        x = F.normalize(x, p=2, dim=1)  # L2 normalization
        return x


class ManyTxNet(nn.Module):
    """
    PyTorch version of the Keras network:

    Input: (256, 2) -> reshape to (1, 256, 2)
    Conv2D / MaxPool2D with 'same' padding approximated in PyTorch.
    Dense(100) -> Dense(80) -> Dense(ntx_i)
    """

    def __init__(self, num_classes):
        super(ManyTxNet, self).__init__()

        # channels_first: (N, C, H, W)
        self.features = nn.Sequential(
            # x: (N,1,256,2)
            nn.Conv2d(1, 8, kernel_size=(3, 2), padding=(1, 1)),  # 'same'
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),  # (128,2)

            nn.Conv2d(8, 16, kernel_size=(3, 2), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),  # (64,2)

            nn.Conv2d(16, 16, kernel_size=(3, 2), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),  # (32,1)

            nn.Conv2d(16, 32, kernel_size=(3, 1), padding=(1, 0)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),  # (16,1)

            nn.Conv2d(32, 16, kernel_size=(3, 1), padding=(1, 0)),
            nn.ReLU(inplace=True),
        )

        # Compute flatten size with a dummy forward
        with torch.no_grad():
            dummy = torch.zeros(1, 1, 256, 2)
            dummy_out = self.features(dummy)
            flatten_dim = dummy_out.view(1, -1).size(1)

        self.classifier = nn.Sequential(
            nn.Linear(flatten_dim, 100),
            nn.ReLU(inplace=True),
            nn.Linear(100, 80),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(80, num_classes)
        )

    def forward(self, x):
        # x: (N,1,256,2)
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        # Note: no softmax here; CrossEntropyLoss expects logits.
        return x


class MambaFeatureExtractor(nn.Module):
    """
    Mamba-based feature extractor.

    Input:
        x: (B, 1, 256, 2)  or  (B, 256, 2)

    Output:
        features: (B, d_model)
    """
    def __init__(self, d_model=64, n_layers=3):
        super().__init__()
        self.d_model = d_model

        # Project 2D (I/Q) to d_model
        self.input_proj = nn.Linear(2, d_model)

        # Stack of Mamba layers (sequence model)
        self.layers = nn.ModuleList([
            Mamba(d_model) for _ in range(n_layers)
        ])

        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: (B,1,256,2) -> (B,256,2)
        if x.dim() == 4:
            # (B, 1, 256, 2)
            x = x.squeeze(1)   # -> (B, 256, 2)

        # (B, 256, 2) -> (B, 256, d_model)
        x = self.input_proj(x)

        # Pass through Mamba layers (each expects (B, L, d_model))
        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)

        # Global average pooling over time dimension (L=256)
        x = x.mean(dim=1)      # (B, d_model)

        return x
################################################################################
#                          Fixed-Rate Vector Quantizer                         #
################################################################################

class FixedRateVectorQuantizer(nn.Module):
    def __init__(self, num_embeddings: int, codebook_size: int, commitment_loss_weight=0.1):
        """
        Args:
            num_embeddings (int): Dimension of each embedding vector (z_e).
            codebook_size (int): Number of vectors in the codebook (p).
        """
        super(FixedRateVectorQuantizer, self).__init__()
        self.d = num_embeddings            # Dimension of each latent vector
        self.p = codebook_size            # Number of codebook entries
        self.commitment_loss_weight = commitment_loss_weight

        # Initialize the codebook
        self.codebook = nn.Embedding(self.p, self.d)
        self.codebook.weight.data.uniform_(-1 / self.p, 1 / self.p)

    def forward(self, input_data):
        """
        Returns: (quantized, commitment_loss, codebook_loss, encoding_indices)
        """
        # Calculate distances between input vectors and codebook vectors
        # input_data: shape [B, d]
        # codebook.weight: shape [p, d]

        # (B, 1) + (p,) - 2*(B, d)*(d, p) => (B, p)
        distances = (torch.sum(input_data ** 2, dim=1, keepdim=True)
                     + torch.sum(self.codebook.weight ** 2, dim=1)
                     - 2 * torch.matmul(input_data, self.codebook.weight.t()))

        # Encoding: find index of closest codebook vector for each input
        encoding_indices = torch.argmin(distances, dim=1)  # shape: [B]
        encodings = F.one_hot(encoding_indices, num_classes=self.p).float()  # [B, p]

        # Quantize
        quantized = torch.matmul(encodings, self.codebook.weight)  # [B, d]

        # Codebook loss and commitment loss
        codebook_loss = F.mse_loss(quantized.detach(), input_data)
        commitment_loss = self.commitment_loss_weight * F.mse_loss(quantized, input_data.detach())

        # Straight-through estimator
        quantized = input_data + (quantized - input_data).detach()

        return quantized, commitment_loss, codebook_loss, encoding_indices


class FixedRateVectorQuantizer_cosine(nn.Module):
    def __init__(self, num_embeddings: int, codebook_size: int, commitment_loss_weight=0.1):
        """
        Args:
            num_embeddings (int): Dimension of each embedding vector (z_e).
            codebook_size (int): Number of vectors in the codebook (p).
        """
        super(FixedRateVectorQuantizer_cosine, self).__init__()
        self.d = num_embeddings            # Dimension of each latent vector
        self.p = codebook_size            # Number of codebook entries
        self.commitment_loss_weight = commitment_loss_weight

        # Initialize the codebook
        self.codebook = nn.Embedding(self.p, self.d)
        self.codebook.weight.data.uniform_(-1 / self.p, 1 / self.p)

    def forward(self, input_data):
        """
        input_data: [B, d]
        Returns: (quantized, commitment_loss, codebook_loss, encoding_indices)
        """

        # -------------------------------------------------
        # 1) COSINE-BASED NEAREST-CODEWORD SELECTION
        # -------------------------------------------------
        # Normalize input and codebook only for similarity computation
        norm_input    = F.normalize(input_data, p=2, dim=1)            # [B, d]
        norm_codebook = F.normalize(self.codebook.weight, p=2, dim=1) # [p, d]

        # Cosine similarities: (B, d) x (d, p) -> (B, p)
        similarities = torch.matmul(norm_input, norm_codebook.t())    # [B, p]

        # Pick codeword with MAX cosine similarity
        encoding_indices = torch.argmax(similarities, dim=1)          # [B]
        encodings = F.one_hot(encoding_indices, num_classes=self.p).float()  # [B, p]

        # -------------------------------------------------
        # 2) QUANTIZATION
        # -------------------------------------------------
        # Use actual codebook weights (can be normalized if you want everything on unit sphere)
        quantized = torch.matmul(encodings, self.codebook.weight)     # [B, d]

        # -------------------------------------------------
        # 3) COSINE-BASED LOSSES
        #    We want to MAXIMIZE cosine similarity,
        #    so loss = (1 - cos_sim), then mean over batch.
        # -------------------------------------------------

        # Codebook loss: encourages input_data to be close (in cosine sense) to quantized
        # (grad will flow to input_data and/or quantized depending on detach pattern)
        cos_codebook = F.cosine_similarity(quantized.detach(), input_data, dim=1)  # [B]
        codebook_loss = (1.0 - cos_codebook).mean()

        # Commitment loss: encourages quantized (codebook vectors) to commit to input_data direction
        cos_commit = F.cosine_similarity(quantized, input_data.detach(), dim=1)    # [B]
        commitment_loss = self.commitment_loss_weight * (1.0 - cos_commit).mean()

        # -------------------------------------------------
        # 4) STRAIGHT-THROUGH ESTIMATOR
        # -------------------------------------------------
        quantized = input_data + (quantized - input_data).detach()

        return quantized, commitment_loss, codebook_loss, encoding_indices


class FixedRateVectorQuantizer_reg(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        codebook_size: int,
        commitment_loss_weight=0.1,
        entropy_weight: float = 0.0,      # lambda for per-sample entropy
        usage_weight: float = 0.0,        # lambda for anti-collapse (batch marginal entropy)
        eps: float = 1e-8,
    ):
        super(FixedRateVectorQuantizer_reg, self).__init__()
        self.d = num_embeddings
        self.p = codebook_size
        self.commitment_loss_weight = commitment_loss_weight

        self.entropy_weight = entropy_weight
        self.usage_weight = usage_weight
        self.eps = eps

        self.codebook = nn.Embedding(self.p, self.d)
        self.codebook.weight.data.uniform_(-1 / self.p, 1 / self.p)

    def forward(self, input_data):
        """
        Returns:
          quantized, commitment_loss, codebook_loss, encoding_indices, reg_loss
        """
        # L2 distances: [B, p]
        distances = (
            torch.sum(input_data ** 2, dim=1, keepdim=True)
            + torch.sum(self.codebook.weight ** 2, dim=1)
            - 2 * torch.matmul(input_data, self.codebook.weight.t())
        )

        # Hard assignment
        encoding_indices = torch.argmin(distances, dim=1)  # [B]
        encodings = F.one_hot(encoding_indices, num_classes=self.p).float()  # [B, p]
        quantized = torch.matmul(encodings, self.codebook.weight)  # [B, d]

        # VQ losses (as you already had)
        codebook_loss = F.mse_loss(quantized.detach(), input_data)
        commitment_loss = self.commitment_loss_weight * F.mse_loss(quantized, input_data.detach())

        # --------- NEW: entropy regularization ----------
        # soft assignment via inverse distance
        inv = 1.0 / (distances + self.eps)              # [B, p]
        probs = inv / (inv.sum(dim=1, keepdim=True) + self.eps)  # [B, p]

        # per-sample entropy: mean_i H(p_i)
        entropy = -(probs * (probs + self.eps).log()).sum(dim=1).mean()

        # anti-collapse: encourage batch-average usage to be spread
        # (we want HIGH entropy of mean probs, so we minimize negative entropy)
        batch_probs = probs.mean(dim=0)  # [p]
        usage_entropy = -(batch_probs * (batch_probs + self.eps).log()).sum()
        usage_loss = -usage_entropy

        reg_loss = self.entropy_weight * entropy + self.usage_weight * usage_loss
        # -----------------------------------------------

        # Straight-through estimator
        quantized = input_data + (quantized - input_data).detach()

        return quantized, commitment_loss, codebook_loss, encoding_indices, reg_loss


################################################################################
#                  VQVAE / VQVAE_s + (optional) HCF + no-q variants            #
################################################################################

class VQVAE(nn.Module):
    """
    Uses the larger FeatureExtractor18 + quantizer + classifier.
    """
    def __init__(self, input_shape, num_embeddings, codebook_size, num_classes, commitment_loss_weight=0.1):
        super(VQVAE, self).__init__()
        self.encoder = FeatureExtractor18(input_shape)
        self.quantizer = FixedRateVectorQuantizer(num_embeddings=512, 
                                                  codebook_size=codebook_size,
                                                  commitment_loss_weight=commitment_loss_weight)
        self.classifier = nn.Sequential(
            nn.Linear(512, 512//2),
            nn.ReLU(),
            nn.Linear(512//2, 512//4),
            nn.ReLU(),
            nn.Linear(512//4, num_classes)
        )

    def get_accuracy(self, gt, preds):
        pred_vals = torch.argmax(preds, dim=1)
        batch_correct = (pred_vals == gt).sum().item()
        return batch_correct

    def forward(self, inputs):
        # Encode
        z_e = self.encoder(inputs)  # shape [B, 512]

        # Vector-Quantize
        z_q, commit_loss, codebook_loss, code_indices = self.quantizer(z_e)

        # Classify
        class_logits = self.classifier(z_q)

        # Combine losses
        quantization_loss = commit_loss + codebook_loss

        return class_logits, quantization_loss, code_indices


class VQVAE_s(nn.Module):
    """
    Uses the smaller FeatureExtractor + quantizer + classifier.
    """
    def __init__(self, input_shape, num_embeddings, codebook_size, num_classes, commitment_loss_weight=0.1):
        super(VQVAE_s, self).__init__()

        self.encoder = FeatureExtractor(input_shape, num_embeddings)
        self.quantizer = FixedRateVectorQuantizer(num_embeddings=num_embeddings,
                                                  codebook_size=codebook_size,
                                                  commitment_loss_weight=commitment_loss_weight)
        self.classifier = nn.Sequential(
            nn.Linear(num_embeddings, num_embeddings//2),
            nn.ReLU(),
            nn.Linear(num_embeddings//2, num_embeddings//4),
            nn.ReLU(),
            nn.Linear(num_embeddings//4, num_classes)
        )

    def get_accuracy(self, gt, preds):
        pred_vals = torch.argmax(preds, dim=1)
        batch_correct = (pred_vals == gt).sum().item()
        return batch_correct

    def forward(self, inputs):
        z_e = self.encoder(inputs)
        z_q, commit_loss, codebook_loss, code_indices = self.quantizer(z_e)
        class_logits = self.classifier(z_q)

        quantization_loss = commit_loss + codebook_loss
        return class_logits, quantization_loss, code_indices


class VQVAE_no_q(nn.Module):
    """
    Uses the larger FeatureExtractor18, but NO quantizer. Just pass z_e directly.
    """
    def __init__(self, input_shape, num_embeddings, codebook_size, num_classes, commitment_loss_weight=0.1):
        super(VQVAE_no_q, self).__init__()

        self.encoder = FeatureExtractor18(input_shape)
        # no quantizer
        self.classifier = nn.Sequential(
            nn.Linear(num_embeddings, num_embeddings//2),
            nn.ReLU(),
            nn.Linear(num_embeddings//2, num_embeddings//4),
            nn.ReLU(),
            nn.Linear(num_embeddings//4, num_classes)
        )

    def get_accuracy(self, gt, preds):
        pred_vals = torch.argmax(preds, dim=1)
        batch_correct = (pred_vals == gt).sum().item()
        return batch_correct

    def forward(self, inputs):
        z_e = self.encoder(inputs)
        class_logits = self.classifier(z_e)
        # quant_loss is None
        return class_logits, None, None


class VQVAE_s_no_q(nn.Module):
    """
    Uses the smaller FeatureExtractor, but NO quantizer.
    """
    def __init__(self, input_shape, num_embeddings, codebook_size, num_classes, commitment_loss_weight=0.1):
        super(VQVAE_s_no_q, self).__init__()

        self.encoder = FeatureExtractor(input_shape, num_embeddings)
        # no quantizer
        self.classifier = nn.Sequential(
            nn.Linear(num_embeddings, num_embeddings//2),
            nn.ReLU(),
            nn.Linear(num_embeddings//2, num_embeddings//4),
            nn.ReLU(),
            nn.Linear(num_embeddings//4, num_classes)
        )

    def get_accuracy(self, gt, preds):
        pred_vals = torch.argmax(preds, dim=1)
        batch_correct = (pred_vals == gt).sum().item()
        return batch_correct

    def forward(self, inputs):
        z_e = self.encoder(inputs)
        class_logits = self.classifier(z_e)
        return class_logits, None, None


################################################################################
#                  HCF (hand-crafted features) variants                        #
################################################################################

class VQVAE_s_no_q_hcf(nn.Module):
    """
    VQ‑VAE_s without a quantiser, but with the HCF branch.
    When `return_latents=True` the forward pass also returns the
    latent representation used by the classifier.
    """
    def __init__(self,
                 input_shape,
                 num_embeddings,
                 hcf_n,
                 codebook_size,          # kept for API symmetry; not used here
                 num_classes,
                 commitment_loss_weight=0.1):
        super().__init__()

        # Main encoder that produces z_e
        self.encoder = FeatureExtractor(input_shape, num_embeddings)

        # Three handcrafted‑feature inputs → hidden dim hcf_n
        self.extra_fc = nn.Sequential(
            nn.Linear(3, hcf_n),
            nn.ReLU()
        )

        # Concatenate z_e and HCF branch, then reduce back to num_embeddings
        self.concat_fc = nn.Sequential(
            nn.Linear(num_embeddings + hcf_n, num_embeddings),
            nn.ReLU()
        )

        # Simple MLP classifier
        self.classifier = nn.Sequential(
            nn.Linear(num_embeddings, num_embeddings // 2),
            nn.ReLU(),
            nn.Linear(num_embeddings // 2, num_embeddings // 4),
            nn.ReLU(),
            nn.Linear(num_embeddings // 4, num_classes)
        )

    # convenience helper (unchanged)
    def get_accuracy(self, gt, preds):
        pred_vals = torch.argmax(preds, dim=1)
        return (pred_vals == gt).sum().item()

    # -------------  Forward pass  -------------
    def forward(self, inputs, extra_features, *, return_latents: bool = False):
        """
        Parameters
        ----------
        inputs : Tensor
            Main input tensor (e.g. spectrogram / IQ features) – shape [B, …].
        extra_features : Tensor
            Hand‑crafted feature tensor – expected shape [B, 3].
        return_latents : bool, optional (default False)
            If True, also return the latent vector fed to the classifier.

        Returns
        -------
        tuple
            • class_logits  : Tensor, shape [B, num_classes]  
            • quant_loss    : None                            (no quantiser)  
            • code_indices  : None                            (no quantiser)  
            • combined      : Tensor, shape [B, num_embeddings] (only if
              return_latents=True)
        """
        # Encoder branch
        z_e = self.encoder(inputs)                 # [B, num_embeddings]

        # Hand‑crafted‑feature branch
        extra_out = self.extra_fc(extra_features)  # [B, hcf_n]

        # Merge & fuse
        combined = torch.cat([z_e, extra_out], dim=1)  # [B, num_emb + hcf_n]
        combined = self.concat_fc(combined)            # [B, num_embeddings]
        combined = F.normalize(combined, p=2, dim=1)

        # Classification head
        class_logits = self.classifier(combined)

        if return_latents:
            return class_logits, None, None, combined
        else:
            return class_logits, None, None


# class VQVAE_s_hcf(nn.Module):
#     """
#     VQVAE_s with HCF. Includes a quantizer and extra feature branch.
#     """
#     def __init__(self, input_shape, num_embeddings, hcf_n, codebook_size, num_classes, commitment_loss_weight=0.01):
#         super(VQVAE_s_hcf, self).__init__()

#         self.encoder = FeatureExtractor(input_shape, num_embeddings)

#         self.extra_fc = nn.Sequential(
#             nn.Linear(3, hcf_n),
#             nn.ReLU()
#         )
#         self.concat_fc = nn.Sequential(
#             nn.Linear(num_embeddings + hcf_n, num_embeddings),
#             nn.ReLU()
#         )

#         self.classifier = nn.Sequential(
#             nn.Linear(num_embeddings, num_embeddings//2),
#             nn.ReLU(),
#             nn.Linear(num_embeddings//2, num_embeddings//4),
#             nn.ReLU(),
#             nn.Linear(num_embeddings//4, num_classes)
#         )

#         self.quantizer = FixedRateVectorQuantizer(num_embeddings=num_embeddings,
#                                                   codebook_size=codebook_size,
#                                                   commitment_loss_weight=commitment_loss_weight)

#     def get_accuracy(self, gt, preds):
#         pred_vals = torch.argmax(preds, dim=1)
#         batch_correct = (pred_vals == gt).sum().item()
#         return batch_correct

#     def forward(self, inputs, extra_features):
#         # Encode + HCF
#         z_e = self.encoder(inputs)              # shape: [B, num_embeddings]
#         extra_out = self.extra_fc(extra_features)  # shape: [B, hcf_n]
#         combined = torch.cat([z_e, extra_out], dim=1)  # shape: [B, num_embeddings + hcf_n]
#         combined = self.concat_fc(combined)     # shape: [B, num_embeddings]

#         # Quantize
#         z_q, commit_loss, codebook_loss, code_indices = self.quantizer(combined)

#         # Classify
#         class_logits = self.classifier(z_q)

#         # Combine losses
#         quantization_loss = commit_loss + codebook_loss

#         return class_logits, quantization_loss, code_indices

import torch
import torch.nn as nn
import torch.nn.functional as F

# Assumed to exist in your codebase:
# - FeatureExtractor
# - FixedRateVectorQuantizer
# - FixedRateVectorQuantizer_cosine
# - FixedRateVectorQuantizer_reg   (your renamed version)


class VQVAE_s_hcf(nn.Module):
    """
    VQVAE_s with HCF.

    Quantizer options:
      - is_cosine=False:
          use_regularization=False  -> FixedRateVectorQuantizer
          use_regularization=True   -> FixedRateVectorQuantizer_reg
      - is_cosine=True:
          use_regularization=False  -> FixedRateVectorQuantizer_cosine
          use_regularization=True   -> NOT SUPPORTED (no _cosine_reg implemented)
    """
    def __init__(
        self,
        input_shape,
        num_embeddings,
        hcf_n,
        codebook_size,
        num_classes,
        is_cosine: bool = False,
        use_regularization: bool = False,
        commitment_loss_weight: float = 0.1,
        # only used when use_regularization=True (L2 regularized quantizer)
        entropy_weight: float = 0.0,
        usage_weight: float = 0.0,
        eps: float = 1e-8,
    ):
        super(VQVAE_s_hcf, self).__init__()

        self.is_cosine = is_cosine
        self.use_regularization = use_regularization

        self.encoder = FeatureExtractor(input_shape, num_embeddings)

        self.extra_fc = nn.Sequential(
            nn.Linear(3, hcf_n),
            nn.ReLU()
        )
        self.concat_fc = nn.Sequential(
            nn.Linear(num_embeddings + hcf_n, num_embeddings),
            nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.Linear(num_embeddings, num_embeddings // 2),
            nn.ReLU(),
            nn.Linear(num_embeddings // 2, num_embeddings // 4),
            nn.ReLU(),
            nn.Linear(num_embeddings // 4, num_classes)
        )

        # ------------------- Quantizer selection -------------------
        if self.is_cosine:
            if self.use_regularization:
                raise ValueError(
                    "use_regularization=True is not supported when is_cosine=True "
                    "because FixedRateVectorQuantizer_cosine_reg does not exist."
                )
            self.quantizer = FixedRateVectorQuantizer_cosine(
                num_embeddings=num_embeddings,
                codebook_size=codebook_size,
                commitment_loss_weight=commitment_loss_weight,
            )
        else:
            if self.use_regularization:
                self.quantizer = FixedRateVectorQuantizer_reg(
                    num_embeddings=num_embeddings,
                    codebook_size=codebook_size,
                    commitment_loss_weight=commitment_loss_weight,
                    entropy_weight=entropy_weight,
                    usage_weight=usage_weight,
                    eps=eps,
                )
            else:
                self.quantizer = FixedRateVectorQuantizer(
                    num_embeddings=num_embeddings,
                    codebook_size=codebook_size,
                    commitment_loss_weight=commitment_loss_weight,
                )
        # ----------------------------------------------------------

    def get_accuracy(self, gt, preds):
        pred_vals = torch.argmax(preds, dim=1)
        return (pred_vals == gt).sum().item()

    def forward(self, inputs, extra_features, return_latents=False):
        # Encode + HCF
        z_e = self.encoder(inputs)                    # [B, num_embeddings]
        extra_out = self.extra_fc(extra_features)     # [B, hcf_n]
        combined = torch.cat([z_e, extra_out], dim=1) # [B, num_embeddings+hcf_n]
        combined = self.concat_fc(combined)           # [B, num_embeddings]
        # combined = F.normalize(combined, p=2, dim=1)

        # Quantize
        q_out = self.quantizer(combined)

        # Handle both quantizer output formats:
        # - non-reg: (z_q, commit_loss, codebook_loss, code_indices)
        # - reg:     (z_q, commit_loss, codebook_loss, code_indices, reg_loss)
        if len(q_out) == 4:
            z_q, commit_loss, codebook_loss, code_indices = q_out
            reg_loss = None
        elif len(q_out) == 5:
            z_q, commit_loss, codebook_loss, code_indices, reg_loss = q_out
        else:
            raise RuntimeError(f"Unexpected quantizer output length: {len(q_out)}")

        # Classify
        class_logits = self.classifier(z_q)

        # Loss
        quantization_loss = commit_loss + codebook_loss
        if reg_loss is not None:
            quantization_loss = quantization_loss + reg_loss

        if return_latents:
            # keep the same training-loop convention you already use (you called it z_e there)
            return class_logits, quantization_loss, code_indices, combined
        else:
            return class_logits, quantization_loss, code_indices


class VQVAE_no_q_hcf(nn.Module):
    """
    VQ‑VAE_s without a quantiser, but with the HCF branch.
    When `return_latents=True` the forward pass also returns the
    latent representation used by the classifier.
    """
    def __init__(self,
                 input_shape,
                 num_embeddings,
                 hcf_n,
                 codebook_size,          # kept for API symmetry; not used here
                 num_classes,
                 commitment_loss_weight=0.1):
        super().__init__()

        # Main encoder that produces z_e
        self.encoder = FeatureExtractor18(input_shape, num_embeddings)

        # Three handcrafted‑feature inputs → hidden dim hcf_n
        self.extra_fc = nn.Sequential(
            nn.Linear(3, hcf_n),
            nn.ReLU()
        )

        # Concatenate z_e and HCF branch, then reduce back to num_embeddings
        self.concat_fc = nn.Sequential(
            nn.Linear(num_embeddings + hcf_n, num_embeddings),
            nn.ReLU()
        )

        # Simple MLP classifier
        self.classifier = nn.Sequential(
            nn.Linear(num_embeddings, num_embeddings // 2),
            nn.ReLU(),
            nn.Linear(num_embeddings // 2, num_embeddings // 4),
            nn.ReLU(),
            nn.Linear(num_embeddings // 4, num_classes)
        )

    # convenience helper (unchanged)
    def get_accuracy(self, gt, preds):
        pred_vals = torch.argmax(preds, dim=1)
        return (pred_vals == gt).sum().item()

    # -------------  Forward pass  -------------
    def forward(self, inputs, extra_features, *, return_latents: bool = False):
        """
        Parameters
        ----------
        inputs : Tensor
            Main input tensor (e.g. spectrogram / IQ features) – shape [B, …].
        extra_features : Tensor
            Hand‑crafted feature tensor – expected shape [B, 3].
        return_latents : bool, optional (default False)
            If True, also return the latent vector fed to the classifier.

        Returns
        -------
        tuple
            • class_logits  : Tensor, shape [B, num_classes]  
            • quant_loss    : None                            (no quantiser)  
            • code_indices  : None                            (no quantiser)  
            • combined      : Tensor, shape [B, num_embeddings] (only if
              return_latents=True)
        """
        # Encoder branch
        z_e = self.encoder(inputs)                 # [B, num_embeddings]

        # Hand‑crafted‑feature branch
        extra_out = self.extra_fc(extra_features)  # [B, hcf_n]

        # Merge & fuse
        combined = torch.cat([z_e, extra_out], dim=1)  # [B, num_emb + hcf_n]
        combined = self.concat_fc(combined)            # [B, num_embeddings]
        combined = F.normalize(combined, p=2, dim=1)

        # Classification head
        class_logits = self.classifier(combined)

        if return_latents:
            return class_logits, None, None, combined
        else:
            return class_logits, None, None