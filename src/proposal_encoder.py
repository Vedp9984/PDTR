"""
proposal_encoder.py  —  Module 1
Uses a simple but reliable offline text encoder:
  HashingVectorizer (fixed-dim, no fitting needed) + MLP projection
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Union
import hashlib


class HashingTextEncoder:
    """
    Fixed-dimension text encoder using feature hashing — no fitting needed.
    dim is always exactly n_features regardless of vocab size.
    """
    def __init__(self, n_features: int = 512):
        from sklearn.feature_extraction.text import HashingVectorizer
        from sklearn.preprocessing import normalize
        self.n_features = n_features
        self.vec = HashingVectorizer(
            n_features=n_features, ngram_range=(1, 2),
            norm="l2", alternate_sign=False, lowercase=True,
        )

    def encode(self, texts: List[str]) -> np.ndarray:
        X = self.vec.transform(texts)
        return X.toarray().astype(np.float32)

    def get_sentence_embedding_dimension(self) -> int:
        return self.n_features


class ProposalEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        embedding_dim: int = 128,
        freeze_bert: bool = False,
        max_length: int = 256,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.backbone = HashingTextEncoder(n_features=512)
        self.backbone_dim = 512
        print("[ProposalEncoder] Using HashingVectorizer encoder (offline, no fitting required).")

        self.proj = nn.Sequential(
            nn.Linear(self.backbone_dim, embedding_dim * 2),
            nn.LayerNorm(embedding_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

    def forward(self, texts: List[str], device: str = "cpu") -> torch.Tensor:
        emb_np = self.backbone.encode(texts)
        backbone_emb = torch.tensor(emb_np, dtype=torch.float32)
        backbone_emb = backbone_emb.to(next(self.proj.parameters()).device)
        return self.proj(backbone_emb)

    def encode_batch(self, texts: List[str], device: str = "cpu") -> torch.Tensor:
        return self.forward(texts, device)

    @torch.no_grad()
    def encode_inference(self, texts: Union[str, List[str]], device: str = "cpu") -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        self.eval()
        return self.forward(texts, device).cpu().numpy()


class SkillAwareProposalEncoder(nn.Module):
    """Fuses text embedding with skill vector."""

    def __init__(self, text_encoder: ProposalEncoder, num_skills: int, embedding_dim: int = 128):
        super().__init__()
        self.text_encoder = text_encoder
        in_dim = text_encoder.embedding_dim + num_skills
        self.fusion = nn.Sequential(
            nn.Linear(in_dim, embedding_dim * 2),
            nn.LayerNorm(embedding_dim * 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

    def forward(self, texts: List[str], skill_vectors: torch.Tensor, device: str = "cpu") -> torch.Tensor:
        text_emb = self.text_encoder(texts, device)
        skill_vectors = skill_vectors.to(text_emb.device)
        fused = torch.cat([text_emb, skill_vectors], dim=-1)
        return self.fusion(fused)
