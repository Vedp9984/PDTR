"""
knowledge_graph.py  —  Module 2
=================================
Builds a heterogeneous Knowledge Graph connecting:
  Author ──has──> Skill
  Author ──wrote──> Paper
  Paper  ──requires──> Skill
  Author ──collaborated_with──> Author

And learns embeddings via TransE / Node2Vec-style random walks.

Exports:
  KnowledgeGraph           – graph builder
  TransEEmbedding          – TransE triple scoring
  Node2VecWalker           – random walk generator
  KGEmbeddingModel         – full embedding model
"""

import os
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
from typing import List, Tuple, Dict, Optional


# ── Entity Types ───────────────────────────────────────────────────────────────

AUTHOR_PREFIX = "A"
SKILL_PREFIX  = "S"
PAPER_PREFIX  = "P"

RELATION_HAS_SKILL       = 0
RELATION_WROTE_PAPER     = 1
RELATION_REQUIRES_SKILL  = 2
RELATION_COLLABORATED    = 3


# ── Knowledge Graph Builder ────────────────────────────────────────────────────

class KnowledgeGraph:
    """
    Constructs the heterogeneous KG from processed DataFrames.

    Node IDs are assigned globally:
      [0, N_authors)           → author nodes
      [N_authors, N_authors+N_skills) → skill nodes
      [N_authors+N_skills, ...)       → paper nodes
    """

    def __init__(
        self,
        authors_df: pd.DataFrame,
        skills_df: pd.DataFrame,
        papers_df: pd.DataFrame,
        authorships_df: pd.DataFrame,
    ):
        self.authors_df = authors_df
        self.skills_df = skills_df
        self.papers_df = papers_df
        self.authorships_df = authorships_df

        self.n_authors = len(authors_df)
        self.n_skills  = len(skills_df)
        self.n_papers  = len(papers_df)
        self.n_entities = self.n_authors + self.n_skills + self.n_papers
        self.n_relations = 4

        self.skill_name_to_local = {
            row["skill_name"]: int(row["skill_id"]) for _, row in skills_df.iterrows()
        }

        self.triples: List[Tuple[int, int, int]] = []  # (head, relation, tail)
        self.adj: Dict[int, List[int]] = defaultdict(list)  # for random walks

        self._build_triples()

    # ── ID helpers ─────────────────────────────────────────────────────────────
    def author_node(self, aid: int) -> int:
        return int(aid)

    def skill_node(self, sid: int) -> int:
        return self.n_authors + int(sid)

    def paper_node(self, pid: int) -> int:
        return self.n_authors + self.n_skills + int(pid)

    # ── Build triples ──────────────────────────────────────────────────────────
    def _build_triples(self):
        self.triples = []

        # Author → Skill  (has_skill)
        for _, row in self.authors_df.iterrows():
            aid = self.author_node(row["author_id"])
            try:
                skills = json.loads(row["primary_skills"])
            except Exception:
                skills = []
            for s in skills:
                if s in self.skill_name_to_local:
                    sid = self.skill_node(self.skill_name_to_local[s])
                    self.triples.append((aid, RELATION_HAS_SKILL, sid))
                    self.adj[aid].append(sid)
                    self.adj[sid].append(aid)

        # Author → Paper  (wrote)
        paper_author_map = defaultdict(list)
        for _, row in self.authorships_df.iterrows():
            pid_node = self.paper_node(int(row["paper_id"]))
            aid_node = self.author_node(int(row["author_id"]))
            self.triples.append((aid_node, RELATION_WROTE_PAPER, pid_node))
            self.adj[aid_node].append(pid_node)
            self.adj[pid_node].append(aid_node)
            paper_author_map[int(row["paper_id"])].append(int(row["author_id"]))

        # Paper → Skill  (requires)
        for _, row in self.papers_df.iterrows():
            pid_node = self.paper_node(int(row["paper_id"]))
            try:
                skills = json.loads(row["skills"])
            except Exception:
                skills = []
            for s in skills:
                if s in self.skill_name_to_local:
                    sid = self.skill_node(self.skill_name_to_local[s])
                    self.triples.append((pid_node, RELATION_REQUIRES_SKILL, sid))
                    self.adj[pid_node].append(sid)
                    self.adj[sid].append(pid_node)

        # Author ↔ Author  (collaborated)
        for pid, authors in paper_author_map.items():
            for i in range(len(authors)):
                for j in range(i + 1, len(authors)):
                    a1 = self.author_node(authors[i])
                    a2 = self.author_node(authors[j])
                    self.triples.append((a1, RELATION_COLLABORATED, a2))
                    self.triples.append((a2, RELATION_COLLABORATED, a1))
                    self.adj[a1].append(a2)
                    self.adj[a2].append(a1)

        print(f"[KG] Entities: {self.n_entities} | Triples: {len(self.triples)}")

    def get_triples_tensor(self) -> torch.Tensor:
        """Returns LongTensor of shape [num_triples, 3]."""
        return torch.tensor(self.triples, dtype=torch.long)

    def sample_negatives(self, triples: torch.Tensor, n_neg: int = 5) -> torch.Tensor:
        """
        Corrupt either head or tail randomly to generate negative triples.
        Returns: [num_triples * n_neg, 3]
        """
        neg_list = []
        for _ in range(n_neg):
            corrupted = triples.clone()
            mask = torch.rand(len(triples)) > 0.5  # corrupt head or tail
            rand_entities = torch.randint(0, self.n_entities, (len(triples),))
            corrupted[mask, 0] = rand_entities[mask]   # corrupt head
            corrupted[~mask, 2] = rand_entities[~mask]  # corrupt tail
            neg_list.append(corrupted)
        return torch.cat(neg_list, dim=0)


# ── Node2Vec Random Walker ─────────────────────────────────────────────────────

class Node2VecWalker:
    """
    Generates biased random walks (Node2Vec) on the KG adjacency graph.
    p = return parameter, q = in-out parameter
    """

    def __init__(self, adj: Dict[int, List[int]], p: float = 1.0, q: float = 0.5):
        self.adj = adj
        self.p = p
        self.q = q

    def _get_alias_probs(self, prev: int, curr: int) -> Tuple[List[int], List[float]]:
        neighbors = self.adj.get(curr, [])
        weights = []
        for nbr in neighbors:
            if nbr == prev:
                weights.append(1.0 / self.p)
            elif nbr in self.adj.get(prev, []):
                weights.append(1.0)
            else:
                weights.append(1.0 / self.q)
        total = sum(weights) or 1.0
        probs = [w / total for w in weights]
        return neighbors, probs

    def walk(self, start: int, length: int = 20) -> List[int]:
        path = [start]
        if not self.adj.get(start):
            return path
        prev = start
        curr = random.choice(self.adj[start])
        path.append(curr)
        for _ in range(length - 2):
            nbrs, probs = self._get_alias_probs(prev, curr)
            if not nbrs:
                break
            nxt = np.random.choice(nbrs, p=probs)
            path.append(nxt)
            prev, curr = curr, nxt
        return path

    def generate_walks(self, nodes: List[int], num_walks: int = 10, length: int = 20) -> List[List[int]]:
        all_walks = []
        for _ in range(num_walks):
            random.shuffle(nodes)
            for node in nodes:
                all_walks.append(self.walk(node, length))
        return all_walks


# ── TransE Embedding Model ─────────────────────────────────────────────────────

class TransEEmbedding(nn.Module):
    """
    TransE: h + r ≈ t  for valid triples.
    Score: -||h + r - t||_2
    """

    def __init__(self, n_entities: int, n_relations: int, embedding_dim: int = 128):
        super().__init__()
        self.entity_emb = nn.Embedding(n_entities, embedding_dim)
        self.relation_emb = nn.Embedding(n_relations, embedding_dim)
        nn.init.uniform_(self.entity_emb.weight, -0.1, 0.1)
        nn.init.uniform_(self.relation_emb.weight, -0.1, 0.1)
        self.embedding_dim = embedding_dim

    def score(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """L2-distance score (lower = more valid triple)."""
        h_emb = F.normalize(self.entity_emb(h), dim=-1)
        r_emb = self.relation_emb(r)
        t_emb = F.normalize(self.entity_emb(t), dim=-1)
        return -torch.norm(h_emb + r_emb - t_emb, p=2, dim=-1)

    def forward(self, pos_triples: torch.Tensor, neg_triples: torch.Tensor) -> torch.Tensor:
        """
        Margin ranking loss:
          L = max(0, margin + score(neg) - score(pos))
        neg_triples may be n_neg * len(pos_triples) rows.
        """
        n_pos = pos_triples.shape[0]
        n_neg = neg_triples.shape[0]
        n_neg_per_pos = n_neg // n_pos

        pos_score = self.score(pos_triples[:, 0], pos_triples[:, 1], pos_triples[:, 2])
        # Repeat each positive score to match negatives
        pos_score_rep = pos_score.repeat_interleave(n_neg_per_pos)
        neg_score = self.score(neg_triples[:, 0], neg_triples[:, 1], neg_triples[:, 2])
        loss = F.relu(1.0 - pos_score_rep + neg_score).mean()
        return loss

    def get_author_embeddings(self) -> torch.Tensor:
        """Returns embeddings for author nodes (first n_authors rows)."""
        return self.entity_emb.weight  # caller slices as needed


# ── Full KG Embedding Model ────────────────────────────────────────────────────

class KGEmbeddingModel(nn.Module):
    """
    Wrapper that combines TransE training and provides clean author embeddings
    after projection to shared embedding_dim.
    """

    def __init__(
        self,
        n_entities: int,
        n_relations: int,
        kg_dim: int = 128,
        out_dim: int = 128,
    ):
        super().__init__()
        self.transe = TransEEmbedding(n_entities, n_relations, kg_dim)
        self.proj = nn.Sequential(
            nn.Linear(kg_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(),
        )
        self.n_entities = n_entities
        self.out_dim = out_dim

    def forward(self, pos_triples: torch.Tensor, neg_triples: torch.Tensor) -> torch.Tensor:
        return self.transe(pos_triples, neg_triples)

    def get_author_embeddings(self, n_authors: int) -> torch.Tensor:
        raw = self.transe.entity_emb.weight[:n_authors]
        return self.proj(raw)  # [n_authors, out_dim]

    def get_skill_embeddings(self, n_authors: int, n_skills: int) -> torch.Tensor:
        raw = self.transe.entity_emb.weight[n_authors: n_authors + n_skills]
        return self.proj(raw)  # [n_skills, out_dim]


def train_kg_embeddings(
    kg: KnowledgeGraph,
    cfg,
    device: str = "cpu",
) -> KGEmbeddingModel:
    """
    Trains TransE KG embeddings.
    Returns the trained KGEmbeddingModel.
    """
    kg_cfg = cfg.knowledge_graph
    model = KGEmbeddingModel(
        n_entities=kg.n_entities,
        n_relations=kg.n_relations,
        kg_dim=kg_cfg.embedding_dim,
        out_dim=cfg.recommendation.embedding_dim,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=kg_cfg.lr)
    all_triples = kg.get_triples_tensor()
    batch_size = 512
    num_epochs = kg_cfg.num_epochs
    n_neg = kg_cfg.num_neg_samples

    print(f"[KG] Training TransE: {kg.n_entities} entities, {len(all_triples)} triples")
    for epoch in range(num_epochs):
        model.train()
        idx = torch.randperm(len(all_triples))
        all_triples = all_triples[idx]
        total_loss = 0.0
        batches = 0
        for i in range(0, len(all_triples), batch_size):
            batch = all_triples[i:i + batch_size].to(device)
            neg_batch = kg.sample_negatives(batch, n_neg=n_neg).to(device)
            loss = model(batch, neg_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            batches += 1
        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch+1:3d}/{num_epochs} | Loss: {total_loss/max(batches,1):.4f}")

    return model
