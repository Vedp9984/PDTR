"""
utils.py — Utility helpers
"""

import os
import json
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
from typing import Dict, List, Any
import pandas as pd


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(cfg=None) -> str:
    if cfg is not None:
        requested = cfg.training.device
        if requested == "cuda" and torch.cuda.is_available():
            return "cuda"
        if requested == "mps" and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def save_json(obj: Any, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path: str) -> Any:
    with open(path) as f:
        return json.load(f)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    save_path: str = "results/training_curves.png",
):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(train_losses, label="Train Loss", color="#2563EB")
    ax.plot(val_losses, label="Val Loss", color="#DC2626", linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BPR Loss")
    ax.set_title("Training and Validation Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved training curves → {save_path}")


def plot_metrics_bar(
    metrics: Dict[str, float],
    title: str = "Evaluation Metrics",
    save_path: str = "results/metrics_bar.png",
    keys_to_plot: List[str] = None,
):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    if keys_to_plot is None:
        keys_to_plot = [k for k in metrics if "@" in k or k in ("mrr", "skill_coverage")]

    labels = keys_to_plot
    values = [metrics.get(k, 0.0) for k in keys_to_plot]

    fig, ax = plt.subplots(figsize=(10, 4))
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(labels)))
    bars = ax.bar(labels, values, color=colors, edgecolor="white", linewidth=1.2)
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=13)
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=30)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved metrics bar chart → {save_path}")


def plot_comparison_table(
    comparison_df: pd.DataFrame,
    save_path: str = "results/comparison_table.png",
):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, max(3, len(comparison_df) * 0.8 + 1)))
    ax.axis("off")
    table = ax.table(
        cellText=comparison_df.values,
        colLabels=comparison_df.columns,
        rowLabels=comparison_df.index,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    # Colour header
    for j in range(len(comparison_df.columns)):
        table[(0, j)].set_facecolor("#2563EB")
        table[(0, j)].set_text_props(color="white")
    plt.title("Model Comparison", pad=15, fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved comparison table → {save_path}")


def plot_kg_stats(
    authors_df: pd.DataFrame,
    authorships_df: pd.DataFrame,
    skills_df: pd.DataFrame,
    save_path: str = "results/kg_stats.png",
):
    """Plots dataset statistics."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Paper count distribution
    paper_counts = authors_df["num_papers"].values
    axes[0].hist(paper_counts, bins=20, color="#2563EB", edgecolor="white")
    axes[0].set_title("Author Paper Count Distribution")
    axes[0].set_xlabel("Papers")
    axes[0].set_ylabel("Authors")

    # Skill distribution
    domain_counts = skills_df["domain"].value_counts()
    axes[1].barh(domain_counts.index, domain_counts.values, color="#059669")
    axes[1].set_title("Skills per Domain")
    axes[1].set_xlabel("Count")

    # Team size distribution
    team_sizes = authorships_df.groupby("paper_id")["author_id"].count()
    axes[2].hist(team_sizes.values, bins=10, color="#DC2626", edgecolor="white")
    axes[2].set_title("Team Size Distribution")
    axes[2].set_xlabel("Authors per Paper")
    axes[2].set_ylabel("Papers")

    plt.suptitle("Dataset Statistics", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved dataset stats → {save_path}")
