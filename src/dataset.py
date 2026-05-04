"""
dataset.py
==========
PyTorch Dataset classes for Proposal-Driven Team Recommendation.

Exports:
  TeamRecDataset       – main dataset for (proposal, team) pairs
  TrainValTestSplit    – splits dataset into train/val/test
  CollaborationGraph   – builds author collaboration graph from co-authorships
"""

import os
import json
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Dict, Optional


# ── Data loading helpers ───────────────────────────────────────────────────────

def load_processed_data(processed_dir: str) -> Dict[str, pd.DataFrame]:
    """Load all CSV files from the processed data directory."""
    files = ["authors", "papers", "authorships", "skills", "proposals"]
    data = {}
    for name in files:
        path = os.path.join(processed_dir, f"{name}.csv")
        if os.path.exists(path):
            data[name] = pd.read_csv(path)
        else:
            raise FileNotFoundError(
                f"Missing processed file: {path}. "
                "Run `python data/generate_synthetic.py` first."
            )
    return data


def build_author_skill_matrix(authors_df: pd.DataFrame, skills_df: pd.DataFrame) -> np.ndarray:
    """
    Returns a binary matrix of shape (num_authors, num_skills).
    Entry [i, j] = 1 if author i has skill j.
    """
    n_authors = len(authors_df)
    n_skills = len(skills_df)
    skill_to_idx = {row["skill_name"]: idx for idx, row in skills_df.iterrows()}

    matrix = np.zeros((n_authors, n_skills), dtype=np.float32)
    for _, row in authors_df.iterrows():
        aid = row["author_id"]
        try:
            skills = json.loads(row["primary_skills"])
        except Exception:
            skills = []
        for s in skills:
            if s in skill_to_idx:
                matrix[aid, skill_to_idx[s]] = 1.0
    return matrix


def build_skill_vector(required_skills: List[str], skills_df: pd.DataFrame) -> np.ndarray:
    """One-hot vector of required skills for a proposal."""
    skill_to_idx = {row["skill_name"]: idx for idx, row in skills_df.iterrows()}
    vec = np.zeros(len(skills_df), dtype=np.float32)
    for s in required_skills:
        if s in skill_to_idx:
            vec[skill_to_idx[s]] = 1.0
    return vec


# ── Collaboration Graph ────────────────────────────────────────────────────────

class CollaborationGraph:
    """
    Builds an undirected weighted co-authorship graph.
    Nodes: authors
    Edges: (a, b) with weight = number of joint papers
    """

    def __init__(self, authorships_df: pd.DataFrame, num_authors: int):
        self.num_authors = num_authors
        self.adj_matrix = np.zeros((num_authors, num_authors), dtype=np.float32)
        self.edge_list: List[Tuple[int, int]] = []
        self._build(authorships_df)

    def _build(self, authorships_df: pd.DataFrame):
        paper_groups = authorships_df.groupby("paper_id")["author_id"].apply(list)
        for paper_id, authors in paper_groups.items():
            authors = [a for a in authors if a < self.num_authors]
            for i in range(len(authors)):
                for j in range(i + 1, len(authors)):
                    a, b = authors[i], authors[j]
                    self.adj_matrix[a, b] += 1
                    self.adj_matrix[b, a] += 1

        # Build edge list (unique undirected edges)
        seen = set()
        for i in range(self.num_authors):
            for j in range(i + 1, self.num_authors):
                if self.adj_matrix[i, j] > 0:
                    seen.add((i, j))
                    self.edge_list.append((i, j))

    def get_degree(self) -> np.ndarray:
        return (self.adj_matrix > 0).sum(axis=1).astype(np.float32)

    def get_normalized_adj(self) -> np.ndarray:
        """Symmetric normalized adjacency: D^{-1/2} A D^{-1/2}"""
        deg = self.get_degree()
        d_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
        A = self.adj_matrix.copy()
        A = d_inv_sqrt[:, None] * A * d_inv_sqrt[None, :]
        return A

    def to_torch_edge_index(self) -> torch.Tensor:
        """Returns edge_index tensor of shape [2, num_edges]."""
        src = [e[0] for e in self.edge_list]
        dst = [e[1] for e in self.edge_list]
        # Add reverse edges for undirected graph
        edge_index = torch.tensor([src + dst, dst + src], dtype=torch.long)
        return edge_index


# ── Main Dataset ──────────────────────────────────────────────────────────────

class TeamRecDataset(Dataset):
    """
    Dataset for (proposal_text, required_skills, ground_truth_team) triples.

    Each item yields:
      proposal_text   : str
      skill_vector    : FloatTensor [num_skills]
      pos_team        : LongTensor  [team_size] — ground truth team
      neg_team        : LongTensor  [team_size] — negative sample team
      author_skills   : FloatTensor [num_authors, num_skills]
    """

    def __init__(
        self,
        proposals_df: pd.DataFrame,
        authors_df: pd.DataFrame,
        skills_df: pd.DataFrame,
        author_skill_matrix: np.ndarray,
        max_team_size: int = 6,
        neg_sample_strategy: str = "random",  # random | hard
    ):
        self.proposals = proposals_df.reset_index(drop=True)
        self.authors_df = authors_df
        self.skills_df = skills_df
        self.author_skill_matrix = torch.tensor(author_skill_matrix)
        self.num_authors = len(authors_df)
        self.max_team_size = max_team_size
        self.neg_sample_strategy = neg_sample_strategy
        self.skill_to_idx = {row["skill_name"]: idx for idx, row in skills_df.iterrows()}

    def __len__(self) -> int:
        return len(self.proposals)

    def __getitem__(self, idx: int) -> Dict:
        row = self.proposals.iloc[idx]
        proposal_text = str(row["title"]) + ". " + str(row["description"])
        required_skills = json.loads(row["required_skills"])
        pos_team = json.loads(row["ground_truth_team"])

        # Skill vector
        skill_vec = build_skill_vector(required_skills, self.skills_df)

        # Pad/truncate positive team
        pos_team_padded = self._pad_team(pos_team)

        # Sample negative team
        neg_team = self._sample_negative(pos_team, required_skills)
        neg_team_padded = self._pad_team(neg_team)

        return {
            "proposal_text": proposal_text,
            "skill_vector": torch.tensor(skill_vec),
            "pos_team": torch.tensor(pos_team_padded, dtype=torch.long),
            "neg_team": torch.tensor(neg_team_padded, dtype=torch.long),
            "proposal_id": int(row["proposal_id"]),
        }

    def _pad_team(self, team: List[int]) -> List[int]:
        team = [t for t in team if t < self.num_authors]
        if len(team) >= self.max_team_size:
            return team[:self.max_team_size]
        return team + [-1] * (self.max_team_size - len(team))

    def _sample_negative(self, pos_team: List[int], required_skills: List[str]) -> List[int]:
        pos_set = set(pos_team)
        all_authors = list(range(self.num_authors))

        if self.neg_sample_strategy == "hard":
            # Sample authors who have some required skills but aren't in the team
            req_indices = [self.skill_to_idx[s] for s in required_skills if s in self.skill_to_idx]
            if req_indices:
                skill_sums = self.author_skill_matrix[:, req_indices].sum(dim=1).numpy()
                probs = skill_sums / (skill_sums.sum() + 1e-8)
                candidates = np.random.choice(
                    self.num_authors,
                    size=min(len(pos_team) * 3, self.num_authors),
                    replace=False,
                    p=probs,
                )
                neg_candidates = [c for c in candidates if c not in pos_set]
                if len(neg_candidates) >= len(pos_team):
                    return random.sample(neg_candidates, len(pos_team))

        # Fallback: random negative
        neg_pool = [a for a in all_authors if a not in pos_set]
        size = min(len(pos_team), len(neg_pool))
        return random.sample(neg_pool, size) if size > 0 else [0]


# ── Train/Val/Test Split ───────────────────────────────────────────────────────

class TrainValTestSplit:
    def __init__(
        self,
        dataset: TeamRecDataset,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        seed: int = 42,
    ):
        n = len(dataset)
        indices = list(range(n))
        random.seed(seed)
        random.shuffle(indices)

        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        self.train_idx = indices[:n_train]
        self.val_idx = indices[n_train:n_train + n_val]
        self.test_idx = indices[n_train + n_val:]

    def get_subsets(self, dataset: TeamRecDataset):
        from torch.utils.data import Subset
        return (
            Subset(dataset, self.train_idx),
            Subset(dataset, self.val_idx),
            Subset(dataset, self.test_idx),
        )


def get_dataloaders(
    processed_dir: str,
    cfg,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
    """
    Convenience function: loads data, builds datasets and dataloaders.
    Returns (train_loader, val_loader, test_loader, data_dict)
    """
    data = load_processed_data(processed_dir)
    author_skill_matrix = build_author_skill_matrix(data["authors"], data["skills"])
    collab_graph = CollaborationGraph(data["authorships"], len(data["authors"]))

    dataset = TeamRecDataset(
        proposals_df=data["proposals"],
        authors_df=data["authors"],
        skills_df=data["skills"],
        author_skill_matrix=author_skill_matrix,
        max_team_size=cfg.data.max_team_size,
        neg_sample_strategy="hard",
    )

    splitter = TrainValTestSplit(
        dataset,
        train_ratio=cfg.data.train_ratio,
        val_ratio=cfg.data.val_ratio,
        seed=cfg.data.seed,
    )
    train_set, val_set, test_set = splitter.get_subsets(dataset)

    def collate_fn(batch):
        texts = [b["proposal_text"] for b in batch]
        skill_vecs = torch.stack([b["skill_vector"] for b in batch])
        pos_teams = torch.stack([b["pos_team"] for b in batch])
        neg_teams = torch.stack([b["neg_team"] for b in batch])
        pids = torch.tensor([b["proposal_id"] for b in batch])
        return {
            "proposal_text": texts,
            "skill_vector": skill_vecs,
            "pos_team": pos_teams,
            "neg_team": neg_teams,
            "proposal_id": pids,
        }

    bs = cfg.recommendation.batch_size
    train_loader = DataLoader(train_set, batch_size=bs, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=bs, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_set, batch_size=bs, shuffle=False, collate_fn=collate_fn)

    data["author_skill_matrix"] = author_skill_matrix
    data["collab_graph"] = collab_graph
    return train_loader, val_loader, test_loader, data
