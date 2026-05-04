"""
self_supervised.py  —  Module 4
=================================
Self-supervised pre-training on the author collaboration graph to
learn rich author representations even when labeled (proposal, team) pairs
are scarce.

Two SSL objectives:
  1. Masked Node Prediction (MNP): mask author embeddings, reconstruct them.
  2. Contrastive Learning (SimCLR-style): two augmented views of the graph
     should yield similar embeddings for the same node.

Both objectives help the author encoder generalise to unseen authors.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple


# ── Graph Augmentation ─────────────────────────────────────────────────────────

def drop_edges(edge_index: torch.Tensor, drop_rate: float = 0.2) -> torch.Tensor:
    """Randomly drop edges from the graph."""
    n_edges = edge_index.shape[1]
    keep_mask = torch.rand(n_edges) > drop_rate
    return edge_index[:, keep_mask]


def mask_features(features: torch.Tensor, mask_rate: float = 0.2) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Randomly mask node features.
    Returns (masked_features, mask) where mask[i]=True means node i was masked.
    """
    mask = torch.rand(features.shape[0]) < mask_rate
    masked = features.clone()
    masked[mask] = 0.0  # zero out masked nodes
    return masked, mask


# ── Simple Graph Convolutional Layer ──────────────────────────────────────────

class GCNLayer(nn.Module):
    """
    Single GCN layer:
      H' = σ(A_hat @ H @ W)
    where A_hat = D^{-1/2} (A + I) D^{-1/2}
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_dim)

    def forward(
        self,
        x: torch.Tensor,         # [N, in_dim]
        adj_norm: torch.Tensor,  # [N, N] sparse-friendly normalized adj
    ) -> torch.Tensor:
        h = self.dropout(x)
        h = adj_norm @ h          # neighbourhood aggregation
        h = self.linear(h)
        h = self.norm(h)
        return F.gelu(h)


class GCNEncoder(nn.Module):
    """
    Multi-layer GCN encoder for author representations.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        self.layers = nn.ModuleList([
            GCNLayer(dims[i], dims[i + 1], dropout)
            for i in range(num_layers)
        ])
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, adj_norm)
        return x  # [N, out_dim]


# ── Masked Node Prediction ─────────────────────────────────────────────────────

class MaskedNodePrediction(nn.Module):
    """
    Pretext task: predict the original features of masked nodes.
    Loss: MSE between predicted and original features at masked positions.
    """

    def __init__(self, encoder: GCNEncoder, feat_dim: int, mask_rate: float = 0.2):
        super().__init__()
        self.encoder = encoder
        self.decoder = nn.Sequential(
            nn.Linear(encoder.out_dim, encoder.out_dim),
            nn.GELU(),
            nn.Linear(encoder.out_dim, feat_dim),
        )
        self.mask_rate = mask_rate

    def forward(
        self,
        features: torch.Tensor,   # [N, feat_dim]
        adj_norm: torch.Tensor,   # [N, N]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            loss      : scalar MSE loss
            embeddings: clean embeddings of all nodes [N, out_dim]
        """
        masked_features, mask = mask_features(features, self.mask_rate)
        emb = self.encoder(masked_features, adj_norm)  # [N, out_dim]
        pred = self.decoder(emb)                        # [N, feat_dim]
        # Only compute loss on masked nodes
        if mask.sum() == 0:
            loss = torch.tensor(0.0, requires_grad=True)
        else:
            loss = F.mse_loss(pred[mask], features[mask])
        return loss, emb


# ── Contrastive Learning (SimCLR-style on graphs) ─────────────────────────────

class ProjectionHead(nn.Module):
    """Small MLP projection head for contrastive learning."""

    def __init__(self, in_dim: int, proj_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.BatchNorm1d(in_dim),
            nn.ReLU(),
            nn.Linear(in_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GraphContrastiveLearning(nn.Module):
    """
    SimCLR-style contrastive learning on collaboration graphs.

    Two augmented views of the graph:
      View 1: drop edges (drop_rate=0.2) + mask features (0.1)
      View 2: drop edges (drop_rate=0.3) + mask features (0.2)

    InfoNCE loss pulls embeddings of the same node close across views.
    """

    def __init__(
        self,
        encoder: GCNEncoder,
        proj_dim: int = 64,
        temperature: float = 0.1,
    ):
        super().__init__()
        self.encoder = encoder
        self.proj_head = ProjectionHead(encoder.out_dim, proj_dim)
        self.temperature = temperature

    def _augment(
        self,
        features: torch.Tensor,
        adj_norm: torch.Tensor,
        feat_mask_rate: float,
    ) -> torch.Tensor:
        masked_feat, _ = mask_features(features, feat_mask_rate)
        emb = self.encoder(masked_feat, adj_norm)
        z = self.proj_head(emb)
        return F.normalize(z, dim=-1)

    def forward(
        self,
        features: torch.Tensor,   # [N, feat_dim]
        adj_norm: torch.Tensor,   # [N, N]
    ) -> torch.Tensor:
        """Returns InfoNCE loss."""
        z1 = self._augment(features, adj_norm, feat_mask_rate=0.1)  # [N, proj_dim]
        z2 = self._augment(features, adj_norm, feat_mask_rate=0.2)  # [N, proj_dim]

        N = z1.shape[0]
        # Similarity matrix
        sim = torch.matmul(z1, z2.T) / self.temperature  # [N, N]
        labels = torch.arange(N, device=z1.device)
        loss = F.cross_entropy(sim, labels)
        return loss

    def get_embeddings(self, features: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        """Return clean encoder output (no projection head)."""
        self.encoder.eval()
        with torch.no_grad():
            return self.encoder(features, adj_norm)


# ── Combined SSL Objective ─────────────────────────────────────────────────────

class CombinedSSL(nn.Module):
    """
    Combines MNP + GraphCL into a single pre-training objective.
    L_ssl = lambda_mnp * L_mnp + lambda_cl * L_cl
    """

    def __init__(
        self,
        encoder: GCNEncoder,
        feat_dim: int,
        proj_dim: int = 64,
        mask_rate: float = 0.2,
        temperature: float = 0.1,
        lambda_mnp: float = 0.5,
        lambda_cl: float = 0.5,
    ):
        super().__init__()
        self.mnp = MaskedNodePrediction(encoder, feat_dim, mask_rate)
        self.gcl = GraphContrastiveLearning(encoder, proj_dim, temperature)
        self.lambda_mnp = lambda_mnp
        self.lambda_cl = lambda_cl

    def forward(
        self,
        features: torch.Tensor,
        adj_norm: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            total_loss : scalar
            embeddings : [N, out_dim] — from MNP encoder pass
        """
        l_mnp, embeddings = self.mnp(features, adj_norm)
        l_cl = self.gcl(features, adj_norm)
        total = self.lambda_mnp * l_mnp + self.lambda_cl * l_cl
        return total, embeddings


def pretrain_ssl(
    author_features: torch.Tensor,     # [N, feat_dim]
    adj_norm: torch.Tensor,            # [N, N]
    cfg,
    device: str = "cpu",
) -> GCNEncoder:
    """
    Pre-trains a GCN encoder using combined SSL objectives.

    Args:
        author_features : raw author feature matrix (skill vectors)
        adj_norm        : normalised adjacency matrix
        cfg             : config object
        device          : torch device

    Returns:
        Pretrained GCNEncoder (to be used for author embedding initialisation)
    """
    N, feat_dim = author_features.shape
    ssl_cfg = cfg.ssl
    rec_cfg = cfg.recommendation

    author_features = author_features.to(device)
    adj_norm = adj_norm.to(device)

    encoder = GCNEncoder(
        in_dim=feat_dim,
        hidden_dim=rec_cfg.hidden_dims[0] if isinstance(rec_cfg.hidden_dims, list) else 256,
        out_dim=rec_cfg.embedding_dim,
        num_layers=2,
        dropout=rec_cfg.dropout,
    ).to(device)

    ssl_model = CombinedSSL(
        encoder=encoder,
        feat_dim=feat_dim,
        proj_dim=ssl_cfg.proj_dim,
        mask_rate=ssl_cfg.mask_ratio,
        temperature=ssl_cfg.temperature,
        lambda_mnp=ssl_cfg.ssl_weight,
        lambda_cl=1.0 - ssl_cfg.ssl_weight,
    ).to(device)

    optimizer = torch.optim.Adam(ssl_model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

    print(f"[SSL] Pre-training GCN encoder ({N} authors, {feat_dim} features)...")
    for epoch in range(50):
        ssl_model.train()
        loss, _ = ssl_model(author_features, adj_norm)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ssl_model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if (epoch + 1) % 10 == 0:
            print(f"  SSL Epoch {epoch+1:3d}/50 | Loss: {loss.item():.4f}")

    print("[SSL] Pre-training complete.")
    return encoder
