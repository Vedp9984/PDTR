"""
team_synergy.py  —  Module 3
==============================
Models team synergy by treating team recommendation as bundle recommendation.

A team is a "bundle" of authors. The system learns:
  1. Individual author quality scores (w.r.t. a proposal)
  2. Pairwise synergy between team members
  3. Aggregate team-level score via attention pooling

Architecture:
  TeamSynergyModel
    ├─ author_proj     : Linear → project raw author features → hidden_dim
    ├─ proposal_proj   : Linear → project proposal embedding → hidden_dim
    ├─ cross_attention : cross-attend team over proposal
    ├─ synergy_net     : pairwise interaction MLP
    └─ scorer          : MLP → scalar team score

Reference: Bundle recommendation models (DAM, BundleNet)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


class AuthorEncoder(nn.Module):
    """
    Encodes raw author features (KG embedding + skill vector) into
    a unified hidden representation.
    """

    def __init__(self, author_feat_dim: int, hidden_dim: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(author_feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, team_size, author_feat_dim]
        Returns:
            [B, team_size, hidden_dim]
        """
        return self.net(x)


class CrossAttention(nn.Module):
    """
    Multi-head cross-attention: team members (queries) attend over
    the proposal embedding (key/value).
    """

    def __init__(self, hidden_dim: int, num_heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        team_emb: torch.Tensor,   # [B, team_size, H]
        proposal_emb: torch.Tensor,  # [B, H]
    ) -> torch.Tensor:
        # Expand proposal as single-token sequence
        prop = proposal_emb.unsqueeze(1)  # [B, 1, H]
        attended, _ = self.attn(team_emb, prop, prop)  # [B, team_size, H]
        return self.norm(team_emb + attended)


class SynergyNet(nn.Module):
    """
    Computes pairwise synergy scores between all team members,
    then pools to a single synergy vector.
    """

    def __init__(self, hidden_dim: int, dropout: float = 0.3):
        super().__init__()
        self.pair_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
        )
        self.pool_proj = nn.Linear(hidden_dim // 2, hidden_dim)

    def forward(self, team_emb: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            team_emb: [B, T, H]
            mask     : [B, T] — True where padding (author_id == -1)
        Returns:
            synergy: [B, H]
        """
        B, T, H = team_emb.shape
        pair_scores = []
        for i in range(T):
            for j in range(i + 1, T):
                pair = torch.cat([team_emb[:, i, :], team_emb[:, j, :]], dim=-1)  # [B, 2H]
                pair_scores.append(self.pair_mlp(pair))  # [B, H/2]

        if not pair_scores:
            # Only one member — no pairs
            return self.pool_proj(torch.zeros(B, H // 2, device=team_emb.device))

        synergy = torch.stack(pair_scores, dim=1).mean(dim=1)  # [B, H/2]
        return self.pool_proj(synergy)  # [B, H]


class AttentionPooling(nn.Module):
    """
    Attention-weighted pooling over team members.
    Produces a single team embedding from individual member embeddings.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn_weights = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        team_emb: torch.Tensor,     # [B, T, H]
        mask: Optional[torch.Tensor] = None,  # [B, T] True=valid
    ) -> torch.Tensor:
        scores = self.attn_weights(team_emb).squeeze(-1)  # [B, T]
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)  # [B, T]
        # Handle all-padding edge case
        weights = torch.nan_to_num(weights, nan=0.0)
        pooled = (weights.unsqueeze(-1) * team_emb).sum(dim=1)  # [B, H]
        return pooled


class TeamSynergyModel(nn.Module):
    """
    Full team synergy model.

    Input:
        proposal_emb   : [B, proposal_dim]
        team_features  : [B, team_size, author_feat_dim]
        team_mask      : [B, team_size] — 1 for valid, 0 for padding

    Output:
        team_score     : [B] — scalar compatibility score
    """

    def __init__(
        self,
        proposal_dim: int,
        author_feat_dim: int,
        hidden_dim: int = 256,
        output_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.3,
        aggregation: str = "attention",
    ):
        super().__init__()
        self.aggregation = aggregation

        # Project proposal to hidden_dim
        self.proposal_proj = nn.Sequential(
            nn.Linear(proposal_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # Encode individual authors
        self.author_encoder = AuthorEncoder(author_feat_dim, hidden_dim, dropout)

        # Cross-attention: team ← proposal context
        self.cross_attention = CrossAttention(hidden_dim, num_heads=4)

        # Self-attention layers within team
        self.self_attn_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_dim, nhead=4, dim_feedforward=hidden_dim * 2,
                dropout=dropout, batch_first=True, norm_first=True,
            )
            for _ in range(num_layers - 1)
        ])

        # Pairwise synergy
        self.synergy_net = SynergyNet(hidden_dim, dropout)

        # Pooling
        if aggregation == "attention":
            self.pool = AttentionPooling(hidden_dim)
        else:
            self.pool = None  # will use mean or max manually

        # Final scoring MLP
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),  # [pooled, synergy, proposal]
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Linear(output_dim, 1),
        )

    def forward(
        self,
        proposal_emb: torch.Tensor,   # [B, proposal_dim]
        team_features: torch.Tensor,  # [B, T, author_feat_dim]
        team_mask: torch.Tensor,      # [B, T]  bool, True=valid
    ) -> torch.Tensor:

        B, T, _ = team_features.shape

        # Encode
        prop = self.proposal_proj(proposal_emb)          # [B, H]
        team = self.author_encoder(team_features)         # [B, T, H]

        # Cross-attention: team attends to proposal
        team = self.cross_attention(team, prop)           # [B, T, H]

        # Self-attention within team
        src_key_padding = ~team_mask  # True = ignore (padding positions)
        for layer in self.self_attn_layers:
            team = layer(team, src_key_padding_mask=src_key_padding)

        # Pooling
        if self.aggregation == "attention":
            pooled = self.pool(team, mask=team_mask)      # [B, H]
        elif self.aggregation == "max":
            team_masked = team.masked_fill(~team_mask.unsqueeze(-1), float("-inf"))
            pooled = team_masked.max(dim=1).values
        else:  # mean
            team_sum = (team * team_mask.unsqueeze(-1).float()).sum(dim=1)
            pooled = team_sum / team_mask.float().sum(dim=1, keepdim=True).clamp(min=1)

        # Synergy
        synergy = self.synergy_net(team, mask=team_mask)  # [B, H]

        # Combine: [pooled ‖ synergy ‖ proposal]
        combined = torch.cat([pooled, synergy, prop], dim=-1)  # [B, 3H]
        score = self.scorer(combined).squeeze(-1)               # [B]
        return score


class BPRLoss(nn.Module):
    """Bayesian Personalised Ranking loss for pairwise ranking."""

    def forward(self, pos_score: torch.Tensor, neg_score: torch.Tensor) -> torch.Tensor:
        return -F.logsigmoid(pos_score - neg_score).mean()


class MarginLoss(nn.Module):
    """Margin ranking loss."""

    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(self, pos_score: torch.Tensor, neg_score: torch.Tensor) -> torch.Tensor:
        return F.relu(self.margin - pos_score + neg_score).mean()
