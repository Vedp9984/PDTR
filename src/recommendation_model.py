"""
recommendation_model.py
========================
Full end-to-end Proposal-Driven Team Recommendation model.

Pipeline:
  Proposal text + required skills
        │
        ▼ Module 1: ProposalEncoder (BERT + projection)
  proposal_embedding  [B, D]
        │
        ├──────────────────────────────────────────┐
        ▼                                          │
  candidate authors ranked by KG skill match      │
  (Module 2: KG embeddings + cosine similarity)   │
        │                                          │
        ▼ Module 3: TeamSynergyModel               │
  team_score  [B]                                 │
        │          ◄────────────────── SSL-pretrained author embs (Module 4)
        ▼
  Recommended team (top-k selection)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Tuple, Optional
import json

from src.proposal_encoder import SkillAwareProposalEncoder, ProposalEncoder
from src.team_synergy import TeamSynergyModel, BPRLoss, MarginLoss
from src.knowledge_graph import KGEmbeddingModel
from src.self_supervised import GCNEncoder


class TeamRecommender(nn.Module):
    """
    End-to-end model combining all 4 modules.

    Forward pass computes a score for a (proposal, candidate_team) pair.
    At inference, we enumerate/sample candidate teams and pick the best.
    """

    def __init__(
        self,
        num_authors: int,
        num_skills: int,
        proposal_encoder: SkillAwareProposalEncoder,
        kg_model: Optional[KGEmbeddingModel],
        ssl_encoder: Optional[GCNEncoder],
        cfg,
    ):
        super().__init__()
        self.num_authors = num_authors
        self.num_skills = num_skills
        self.cfg = cfg

        # Module 1
        self.proposal_encoder = proposal_encoder
        proposal_dim = proposal_encoder.text_encoder.embedding_dim

        # Determine author feature dimension
        kg_dim = cfg.recommendation.embedding_dim
        skill_dim = num_skills
        # author_feat = [kg_emb ‖ ssl_emb ‖ skill_vec] 
        # we may not have all of them — handle gracefully
        self.use_kg = kg_model is not None
        self.use_ssl = ssl_encoder is not None
        author_feat_dim = skill_dim  # always have skills
        if self.use_kg:
            author_feat_dim += kg_dim
        if self.use_ssl:
            author_feat_dim += cfg.recommendation.embedding_dim

        # Module 3
        self.synergy_model = TeamSynergyModel(
            proposal_dim=proposal_dim,
            author_feat_dim=author_feat_dim,
            hidden_dim=cfg.team_synergy.hidden_dim,
            output_dim=cfg.team_synergy.output_dim,
            num_layers=cfg.team_synergy.num_layers,
            dropout=cfg.team_synergy.dropout,
            aggregation=cfg.team_synergy.aggregation,
        )

        # Learned author embeddings (fine-tuned from KG / SSL initialisation)
        self.author_emb = nn.Embedding(num_authors + 1, cfg.recommendation.embedding_dim,
                                       padding_idx=num_authors)

        # Buffers for KG / SSL embeddings (not trained here, used as features)
        if self.use_kg:
            self.register_buffer("kg_author_emb", torch.zeros(num_authors, kg_dim))
        if self.use_ssl:
            self.register_buffer("ssl_author_emb", torch.zeros(num_authors, cfg.recommendation.embedding_dim))

        self.skill_dim = skill_dim
        self.author_feat_dim = author_feat_dim

    def set_kg_embeddings(self, kg_emb: torch.Tensor):
        """Load pre-trained KG embeddings into buffer."""
        if self.use_kg:
            self.kg_author_emb.copy_(kg_emb[:self.num_authors])

    def set_ssl_embeddings(self, ssl_emb: torch.Tensor):
        """Load SSL-pretrained embeddings into buffer."""
        if self.use_ssl:
            self.ssl_author_emb.copy_(ssl_emb[:self.num_authors])

    def get_author_features(
        self,
        team_ids: torch.Tensor,       # [B, T] — -1 = padding
        author_skill_matrix: torch.Tensor,  # [num_authors, num_skills]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build author feature matrix for a batch of teams.
        Returns:
            team_features: [B, T, author_feat_dim]
            team_mask    : [B, T] bool — True = valid member
        """
        B, T = team_ids.shape
        device = team_ids.device

        team_mask = (team_ids >= 0) & (team_ids < self.num_authors)  # [B, T]
        safe_ids = team_ids.clamp(min=0, max=self.num_authors - 1)    # [B, T]

        feat_parts = []

        # Skill features (always present)
        skill_feats = author_skill_matrix[safe_ids]  # [B, T, num_skills]
        feat_parts.append(skill_feats.to(device))

        # KG embeddings
        if self.use_kg:
            kg_feats = self.kg_author_emb[safe_ids]  # [B, T, kg_dim]
            feat_parts.append(kg_feats)

        # SSL embeddings
        if self.use_ssl:
            ssl_feats = self.ssl_author_emb[safe_ids]  # [B, T, ssl_dim]
            feat_parts.append(ssl_feats)

        team_features = torch.cat(feat_parts, dim=-1)  # [B, T, author_feat_dim]

        # Zero out padding positions
        team_features = team_features * team_mask.unsqueeze(-1).float()
        return team_features, team_mask

    def forward(
        self,
        proposal_texts: List[str],
        skill_vectors: torch.Tensor,       # [B, num_skills]
        team_ids: torch.Tensor,            # [B, T]
        author_skill_matrix: torch.Tensor, # [num_authors, num_skills]
        device: str = "cpu",
    ) -> torch.Tensor:
        """
        Returns team compatibility score [B].
        """
        # Module 1: encode proposals
        proposal_emb = self.proposal_encoder(proposal_texts, skill_vectors, device)  # [B, D]

        # Author features
        team_features, team_mask = self.get_author_features(
            team_ids.to(device),
            author_skill_matrix.to(device),
        )

        # Module 3: team synergy score
        score = self.synergy_model(proposal_emb, team_features, team_mask)  # [B]
        return score

    @torch.no_grad()
    def recommend(
        self,
        proposal_text: str,
        required_skills: List[str],
        skill_vector: torch.Tensor,         # [num_skills]
        author_skill_matrix: torch.Tensor,  # [num_authors, num_skills]
        skills_df,
        top_k: int = 5,
        candidate_pool_size: int = 50,
        device: str = "cpu",
    ) -> List[int]:
        """
        Given a proposal, recommend the best team of top_k authors.

        Strategy:
          1. Pre-filter: rank all authors by skill overlap with required_skills.
          2. Take top candidate_pool_size authors as candidates.
          3. Score all C(pool, k) teams is too expensive → greedy beam search.
          4. Return best team (list of author_ids).
        """
        self.eval()
        skill_to_idx = {row["skill_name"]: i for i, (_, row) in enumerate(skills_df.iterrows())}
        req_indices = [skill_to_idx[s] for s in required_skills if s in skill_to_idx]

        # Step 1: skill-based pre-filter
        if req_indices:
            skill_scores = author_skill_matrix[:, req_indices].sum(dim=1).numpy()
        else:
            skill_scores = np.ones(self.num_authors)

        candidate_ids = np.argsort(-skill_scores)[:candidate_pool_size].tolist()

        # Step 2: Greedy beam search to assemble team
        team = []
        remaining = list(candidate_ids)

        for _ in range(top_k):
            best_score = float("-inf")
            best_author = None

            for cand in remaining:
                trial_team = team + [cand]
                # Pad to max_team_size
                padded = trial_team + [-1] * (top_k - len(trial_team))
                team_tensor = torch.tensor([padded], dtype=torch.long)

                score = self.forward(
                    [proposal_text],
                    skill_vector.unsqueeze(0),
                    team_tensor,
                    author_skill_matrix,
                    device,
                )
                if score.item() > best_score:
                    best_score = score.item()
                    best_author = cand

            if best_author is None:
                break
            team.append(best_author)
            remaining.remove(best_author)

        return team


class TeamRecTrainer:
    """
    Training loop for the TeamRecommender model.
    Handles:
      - BPR / Margin ranking loss on (pos_team, neg_team) pairs
      - Learning rate scheduling
      - Checkpoint saving
      - Validation metric tracking
    """

    def __init__(
        self,
        model: TeamRecommender,
        author_skill_matrix: torch.Tensor,
        cfg,
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.author_skill_matrix = author_skill_matrix.to(device)
        self.cfg = cfg
        self.device = device

        self.optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=float(cfg.recommendation.lr),
            weight_decay=float(cfg.recommendation.weight_decay),
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=cfg.recommendation.num_epochs,
            eta_min=1e-6,
        )
        self.criterion = BPRLoss()

        self.best_val_loss = float("inf")
        self.patience_counter = 0
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []

    def train_epoch(self, dataloader) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in dataloader:
            texts = batch["proposal_text"]
            skill_vecs = batch["skill_vector"].to(self.device)
            pos_teams = batch["pos_team"].to(self.device)
            neg_teams = batch["neg_team"].to(self.device)

            pos_score = self.model(
                texts, skill_vecs, pos_teams, self.author_skill_matrix, self.device
            )
            neg_score = self.model(
                texts, skill_vecs, neg_teams, self.author_skill_matrix, self.device
            )

            loss = self.criterion(pos_score, neg_score)
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        self.scheduler.step()
        avg = total_loss / max(n_batches, 1)
        self.train_losses.append(avg)
        return avg

    @torch.no_grad()
    def validate(self, dataloader) -> float:
        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        for batch in dataloader:
            texts = batch["proposal_text"]
            skill_vecs = batch["skill_vector"].to(self.device)
            pos_teams = batch["pos_team"].to(self.device)
            neg_teams = batch["neg_team"].to(self.device)

            pos_score = self.model(
                texts, skill_vecs, pos_teams, self.author_skill_matrix, self.device
            )
            neg_score = self.model(
                texts, skill_vecs, neg_teams, self.author_skill_matrix, self.device
            )
            loss = self.criterion(pos_score, neg_score)
            total_loss += loss.item()
            n_batches += 1

        avg = total_loss / max(n_batches, 1)
        self.val_losses.append(avg)
        return avg

    def fit(self, train_loader, val_loader, num_epochs: Optional[int] = None) -> Dict:
        import os
        num_epochs = num_epochs or self.cfg.recommendation.num_epochs
        patience = self.cfg.recommendation.patience
        ckpt_dir = self.cfg.training.checkpoint_dir
        os.makedirs(ckpt_dir, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"  Training TeamRecommender for {num_epochs} epochs")
        print(f"{'='*60}")

        for epoch in range(1, num_epochs + 1):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)

            lr = self.optimizer.param_groups[0]["lr"]
            if epoch % self.cfg.training.log_every == 0 or epoch == 1:
                print(f"  Epoch {epoch:3d}/{num_epochs} | "
                      f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | LR: {lr:.2e}")

            # Early stopping & checkpointing
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                torch.save(self.model.state_dict(),
                           os.path.join(ckpt_dir, "best_model.pt"))
            else:
                self.patience_counter += 1
                if self.patience_counter >= patience:
                    print(f"  Early stopping at epoch {epoch}.")
                    break

            if epoch % self.cfg.training.save_every == 0:
                torch.save(self.model.state_dict(),
                           os.path.join(ckpt_dir, f"model_epoch_{epoch}.pt"))

        print(f"\n  Best val loss: {self.best_val_loss:.4f}")
        return {"train_losses": self.train_losses, "val_losses": self.val_losses}
