"""
train.py
========
Main training script for Proposal-Driven Team Recommendation.

Pipeline:
  1. Generate / load dataset
  2. Build Knowledge Graph  →  train TransE embeddings  (Module 2)
  3. Pre-train GCN encoder via SSL                      (Module 4)
  4. Build full TeamRecommender model                   (Modules 1 + 3)
  5. Fine-tune end-to-end on (proposal, team) pairs
  6. Save checkpoints + training curves

Usage:
  python train.py                          # full run
  python train.py --config config.yaml
  python train.py --skip-data              # skip data generation (use existing)
  python train.py --skip-kg               # skip KG training
  python train.py --skip-ssl              # skip SSL pre-training
  python train.py --epochs 30             # override epoch count
"""

import os
import sys
import argparse
import json
import torch
import numpy as np

# ── Ensure project root is in path ────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from src.config import get_config
from src.utils import set_seed, get_device, save_json, count_parameters
from src.utils import plot_training_curves, plot_kg_stats


def parse_args():
    p = argparse.ArgumentParser(description="Train Team Recommender")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--skip-data", action="store_true", help="Skip dataset generation")
    p.add_argument("--skip-kg", action="store_true", help="Skip KG embedding training")
    p.add_argument("--skip-ssl", action="store_true", help="Skip SSL pre-training")
    p.add_argument("--epochs", type=int, default=None, help="Override num_epochs")
    p.add_argument("--device", default=None, help="Override device (cpu/cuda/mps)")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = get_config(args.config)
    set_seed(cfg.data.seed)

    device = args.device or get_device(cfg)
    print(f"\n{'='*60}")
    print(f"  Proposal-Driven Team Recommendation  —  Training")
    print(f"  Device: {device}")
    print(f"{'='*60}\n")

    # ── Step 1: Data ──────────────────────────────────────────────────────────
    if not args.skip_data:
        print("[1/5] Generating synthetic dataset...")
        from data.generate_synthetic import generate
        generate(args.config)
    else:
        print("[1/5] Skipping data generation (using existing).")

    # Load data
    from src.dataset import load_processed_data, build_author_skill_matrix, \
        CollaborationGraph, get_dataloaders

    data = load_processed_data(cfg.data.processed_dir)
    authors_df   = data["authors"]
    papers_df    = data["papers"]
    skills_df    = data["skills"]
    authorships_df = data["authorships"]
    proposals_df = data["proposals"]

    print(f"  Authors: {len(authors_df)} | Papers: {len(papers_df)} | "
          f"Skills: {len(skills_df)} | Proposals: {len(proposals_df)}")

    # Build author skill matrix
    asm = build_author_skill_matrix(authors_df, skills_df)
    asm_tensor = torch.tensor(asm)  # [N_auth, N_skills]

    # Collaboration graph
    collab_graph = CollaborationGraph(authorships_df, len(authors_df))
    adj_norm = torch.tensor(collab_graph.get_normalized_adj())  # [N, N]

    # Plot dataset stats
    from src.utils import plot_kg_stats
    plot_kg_stats(authors_df, authorships_df, skills_df)

    # DataLoaders
    train_loader, val_loader, test_loader, _ = get_dataloaders(
        cfg.data.processed_dir, cfg
    )
    print(f"  Train batches: {len(train_loader)} | Val: {len(val_loader)} | Test: {len(test_loader)}")

    # ── Step 2: KG Embeddings ─────────────────────────────────────────────────
    from src.knowledge_graph import KnowledgeGraph, train_kg_embeddings

    kg = KnowledgeGraph(authors_df, skills_df, papers_df, authorships_df)
    kg_model = None
    kg_author_emb = None

    if not args.skip_kg:
        print("\n[2/5] Training Knowledge Graph embeddings (TransE)...")
        kg_model = train_kg_embeddings(kg, cfg, device=device)
        with torch.no_grad():
            kg_author_emb = kg_model.get_author_embeddings(len(authors_df)).cpu()
        torch.save(kg_author_emb, os.path.join(cfg.training.checkpoint_dir, "kg_author_emb.pt"))
        print(f"  KG embeddings: {kg_author_emb.shape}")
    else:
        print("[2/5] Skipping KG training.")
        ckpt_path = os.path.join(cfg.training.checkpoint_dir, "kg_author_emb.pt")
        if os.path.exists(ckpt_path):
            kg_author_emb = torch.load(ckpt_path, map_location="cpu")
            print(f"  Loaded KG embeddings from {ckpt_path}")

    # ── Step 3: SSL Pre-training ──────────────────────────────────────────────
    from src.self_supervised import pretrain_ssl, GCNEncoder

    ssl_encoder = None
    ssl_author_emb = None

    if not args.skip_ssl:
        print("\n[3/5] SSL pre-training on collaboration graph...")
        author_features = asm_tensor.clone()  # [N, num_skills] as initial features
        ssl_encoder = pretrain_ssl(
            author_features=author_features,
            adj_norm=adj_norm,
            cfg=cfg,
            device=device,
        )
        with torch.no_grad():
            ssl_encoder.eval()
            author_features_dev = author_features.to(device)
            adj_norm_dev = adj_norm.to(device)
            ssl_author_emb = ssl_encoder(author_features_dev, adj_norm_dev).cpu()
        torch.save(ssl_author_emb, os.path.join(cfg.training.checkpoint_dir, "ssl_author_emb.pt"))
        print(f"  SSL embeddings: {ssl_author_emb.shape}")
    else:
        print("[3/5] Skipping SSL pre-training.")
        ckpt_path = os.path.join(cfg.training.checkpoint_dir, "ssl_author_emb.pt")
        if os.path.exists(ckpt_path):
            ssl_author_emb = torch.load(ckpt_path, map_location="cpu")

    # ── Step 4: Build Full Model ──────────────────────────────────────────────
    print("\n[4/5] Building TeamRecommender model...")
    from src.proposal_encoder import ProposalEncoder, SkillAwareProposalEncoder
    from src.recommendation_model import TeamRecommender, TeamRecTrainer

    text_encoder = ProposalEncoder(
        model_name=cfg.proposal_encoder.model_name,
        embedding_dim=cfg.recommendation.embedding_dim,
        freeze_bert=cfg.proposal_encoder.freeze_bert,
        max_length=cfg.proposal_encoder.max_length,
    )
    proposal_encoder = SkillAwareProposalEncoder(
        text_encoder=text_encoder,
        num_skills=len(skills_df),
        embedding_dim=cfg.recommendation.embedding_dim,
    )

    model = TeamRecommender(
        num_authors=len(authors_df),
        num_skills=len(skills_df),
        proposal_encoder=proposal_encoder,
        kg_model=kg_model,
        ssl_encoder=ssl_encoder,
        cfg=cfg,
    )

    # Inject pre-trained embeddings
    if kg_author_emb is not None:
        model.set_kg_embeddings(kg_author_emb)
        print("  [✓] Loaded KG embeddings into model")
    if ssl_author_emb is not None:
        model.set_ssl_embeddings(ssl_author_emb)
        print("  [✓] Loaded SSL embeddings into model")

    n_params = count_parameters(model)
    print(f"  Trainable parameters: {n_params:,}")

    # ── Step 5: Train ─────────────────────────────────────────────────────────
    print("\n[5/5] Fine-tuning end-to-end recommendation model...")
    trainer = TeamRecTrainer(
        model=model,
        author_skill_matrix=asm_tensor,
        cfg=cfg,
        device=device,
    )

    num_epochs = args.epochs or cfg.recommendation.num_epochs
    history = trainer.fit(train_loader, val_loader, num_epochs=num_epochs)

    # Save history
    os.makedirs(cfg.training.results_dir, exist_ok=True)
    save_json(history, os.path.join(cfg.training.results_dir, "training_history.json"))
    plot_training_curves(
        history["train_losses"],
        history["val_losses"],
        save_path=os.path.join(cfg.training.results_dir, "training_curves.png"),
    )

    print("\n[✓] Training complete!")
    print(f"  Best model saved to: {cfg.training.checkpoint_dir}/best_model.pt")
    print(f"  Run `python evaluate.py` to evaluate on the test set.")


if __name__ == "__main__":
    main()
