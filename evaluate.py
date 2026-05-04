"""
evaluate.py
===========
Evaluates the trained TeamRecommender and baselines on the test set.

Produces:
  results/test_metrics.json       — all metrics for main model
  results/comparison_table.png    — model vs baselines comparison
  results/metrics_bar.png         — bar chart of main model metrics

Usage:
  python evaluate.py
  python evaluate.py --config config.yaml --checkpoint checkpoints/best_model.pt
"""

import os
import sys
import argparse
import json
import torch
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from src.config import get_config
from src.utils import set_seed, get_device, save_json
from src.utils import plot_metrics_bar, plot_comparison_table


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--device", default=None)
    return p.parse_args()


def load_model(cfg, checkpoint_path: str, authors_df, skills_df, device):
    from src.proposal_encoder import ProposalEncoder, SkillAwareProposalEncoder
    from src.recommendation_model import TeamRecommender

    text_encoder = ProposalEncoder(
        model_name=cfg.proposal_encoder.model_name,
        embedding_dim=cfg.recommendation.embedding_dim,
        freeze_bert=True,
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
        kg_model=None,
        ssl_encoder=None,
        cfg=cfg,
    )

    # Load KG / SSL embeddings if available
    kg_path = os.path.join(cfg.training.checkpoint_dir, "kg_author_emb.pt")
    if os.path.exists(kg_path):
        kg_emb = torch.load(kg_path, map_location="cpu")
        model.set_kg_embeddings(kg_emb)

    ssl_path = os.path.join(cfg.training.checkpoint_dir, "ssl_author_emb.pt")
    if os.path.exists(ssl_path):
        ssl_emb = torch.load(ssl_path, map_location="cpu")
        model.set_ssl_embeddings(ssl_emb)

    # Load model weights
    if checkpoint_path and os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
        print(f"[✓] Loaded model weights from {checkpoint_path}")
    else:
        print("[!] No checkpoint found — using random weights (for demonstration).")

    model.to(device)
    return model


def main():
    args = parse_args()
    cfg = get_config(args.config)
    set_seed(cfg.data.seed)
    device = args.device or get_device(cfg)

    print(f"\n{'='*60}")
    print(f"  Proposal-Driven Team Recommendation  —  Evaluation")
    print(f"{'='*60}\n")

    # Load data
    from src.dataset import load_processed_data, build_author_skill_matrix, \
        CollaborationGraph, get_dataloaders

    data = load_processed_data(cfg.data.processed_dir)
    authors_df = data["authors"]
    papers_df = data["papers"]
    skills_df = data["skills"]
    authorships_df = data["authorships"]
    proposals_df = data["proposals"]

    asm = build_author_skill_matrix(authors_df, skills_df)
    asm_tensor = torch.tensor(asm)

    _, _, test_loader, _ = get_dataloaders(cfg.data.processed_dir, cfg)

    # Load model
    ckpt = args.checkpoint or os.path.join(cfg.training.checkpoint_dir, "best_model.pt")
    model = load_model(cfg, ckpt, authors_df, skills_df, device)

    # Evaluate main model
    print("[1/4] Evaluating TeamRecommender...")
    from src.evaluate import evaluate_model, print_metrics
    metrics = evaluate_model(
        model=model,
        dataloader=test_loader,
        proposals_df=proposals_df,
        authors_df=authors_df,
        skills_df=skills_df,
        author_skill_matrix=asm_tensor,
        cfg=cfg,
        device=device,
    )
    print_metrics(metrics, "TeamRecommender Results")

    # Evaluate baselines
    from src.evaluate import (
        RandomBaseline, SkillMatchBaseline, PopularityBaseline,
        evaluate_baseline, compare_models
    )

    print("[2/4] Evaluating baselines...")
    random_bl = RandomBaseline(len(authors_df), seed=cfg.data.seed)
    skill_bl = SkillMatchBaseline(authors_df, skills_df)
    pop_bl = PopularityBaseline(authors_df)

    random_metrics = evaluate_baseline(random_bl, proposals_df, authors_df, cfg, "Random")
    skill_metrics  = evaluate_baseline(skill_bl,  proposals_df, authors_df, cfg, "SkillMatch")
    pop_metrics    = evaluate_baseline(pop_bl,    proposals_df, authors_df, cfg, "Popularity")

    print_metrics(random_metrics, "Random Baseline")
    print_metrics(skill_metrics,  "SkillMatch Baseline")
    print_metrics(pop_metrics,    "Popularity Baseline")

    # Comparison table
    print("[3/4] Building comparison table...")
    all_results = {
        "TeamRecommender (Ours)": metrics,
        "SkillMatch Baseline": skill_metrics,
        "Popularity Baseline": pop_metrics,
        "Random Baseline": random_metrics,
    }
    comparison_df = compare_models(all_results, k=cfg.recommendation.top_k)
    print("\n", comparison_df.to_string())

    os.makedirs(cfg.training.results_dir, exist_ok=True)
    comparison_df.to_csv(
        os.path.join(cfg.training.results_dir, "model_comparison.csv")
    )

    # Plots
    print("[4/4] Saving plots...")
    plot_metrics_bar(
        metrics,
        title="TeamRecommender — Test Set Metrics",
        save_path=os.path.join(cfg.training.results_dir, "metrics_bar.png"),
    )
    plot_comparison_table(
        comparison_df,
        save_path=os.path.join(cfg.training.results_dir, "comparison_table.png"),
    )
    save_json(metrics, os.path.join(cfg.training.results_dir, "test_metrics.json"))
    save_json(
        {k: {m: float(v) for m, v in vals.items()} for k, vals in all_results.items()},
        os.path.join(cfg.training.results_dir, "all_results.json"),
    )

    print(f"\n[✓] Evaluation complete. Results saved to {cfg.training.results_dir}/")


if __name__ == "__main__":
    main()
