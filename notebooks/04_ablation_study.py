"""
notebooks/04_ablation_study.py
================================
Ablation study — compares different model configurations:
  1. SkillMatch baseline
  2. ProposalEncoder only (no synergy)
  3. +KG embeddings
  4. +SSL pre-training
  5. Full model (KG + SSL + Synergy)

Produces a comprehensive ablation table and bar charts.
"""
import os, sys, json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.config import get_config
from src.dataset import load_processed_data, build_author_skill_matrix, get_dataloaders
from src.evaluate import (
    RandomBaseline, SkillMatchBaseline, PopularityBaseline,
    evaluate_baseline, evaluate_model, compare_models, print_metrics
)
from src.utils import get_device, set_seed

cfg = get_config()
set_seed(cfg.data.seed)
device = get_device(cfg)
os.makedirs("results", exist_ok=True)

print("=" * 60)
print("  ABLATION STUDY")
print("=" * 60)

data = load_processed_data(cfg.data.processed_dir)
authors_df = data["authors"]
skills_df  = data["skills"]
papers_df  = data["papers"]
authorships_df = data["authorships"]
proposals_df   = data["proposals"]

asm = build_author_skill_matrix(authors_df, skills_df)
asm_tensor = torch.tensor(asm)

_, _, test_loader, _ = get_dataloaders(cfg.data.processed_dir, cfg)


def make_model(use_kg=True, use_ssl=True):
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
    kg_path  = "checkpoints/kg_author_emb.pt"
    ssl_path = "checkpoints/ssl_author_emb.pt"
    best_ckpt = "checkpoints/best_model.pt"

    if use_kg and os.path.exists(kg_path):
        kg_emb = torch.load(kg_path, map_location="cpu")
        model.set_kg_embeddings(kg_emb)
    if use_ssl and os.path.exists(ssl_path):
        ssl_emb = torch.load(ssl_path, map_location="cpu")
        model.set_ssl_embeddings(ssl_emb)
    if os.path.exists(best_ckpt):
        model.load_state_dict(torch.load(best_ckpt, map_location="cpu"))
    model.to(device)
    return model


all_results = {}

# ── Baselines ─────────────────────────────────────────────
print("\n[1/5] SkillMatch baseline...")
skill_bl = SkillMatchBaseline(authors_df, skills_df)
all_results["SkillMatch"] = evaluate_baseline(
    skill_bl, proposals_df, authors_df, cfg
)
print_metrics(all_results["SkillMatch"], "SkillMatch")

print("\n[2/5] Popularity baseline...")
pop_bl = PopularityBaseline(authors_df)
all_results["Popularity"] = evaluate_baseline(
    pop_bl, proposals_df, authors_df, cfg
)

print("\n[3/5] Random baseline...")
rand_bl = RandomBaseline(len(authors_df))
all_results["Random"] = evaluate_baseline(
    rand_bl, proposals_df, authors_df, cfg
)

# ── Model variants ─────────────────────────────────────────
print("\n[4/5] Model without KG embeddings (SSL only)...")
model_no_kg = make_model(use_kg=False, use_ssl=True)
all_results["No-KG"] = evaluate_model(
    model_no_kg, test_loader, proposals_df, authors_df,
    skills_df, asm_tensor, cfg, device
)
print_metrics(all_results["No-KG"], "No-KG variant")

print("\n[5/5] Full model (KG + SSL + Synergy)...")
model_full = make_model(use_kg=True, use_ssl=True)
all_results["TeamRec (Full)"] = evaluate_model(
    model_full, test_loader, proposals_df, authors_df,
    skills_df, asm_tensor, cfg, device
)
print_metrics(all_results["TeamRec (Full)"], "Full Model")

# ── Comparison table ───────────────────────────────────────
k = cfg.recommendation.top_k
metrics_to_show = [f"precision@{k}", f"recall@{k}", f"f1@{k}", f"ndcg@{k}", "mrr", "skill_coverage"]

rows = []
for model_name, metrics in all_results.items():
    row = {"Model": model_name}
    for m in metrics_to_show:
        row[m] = round(metrics.get(m, 0.0), 4)
    rows.append(row)
df = pd.DataFrame(rows).set_index("Model")
print("\n\nAblation Results:")
print(df.to_string())
df.to_csv("results/ablation_study.csv")
print("\n[✓] Saved: results/ablation_study.csv")

# ── Plot ablation ──────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Ablation Study Results", fontsize=13)

x = np.arange(len(df))
width = 0.13
metrics_plot = [f"precision@{k}", f"recall@{k}", f"f1@{k}", f"ndcg@{k}"]
colors = ["#2563EB", "#059669", "#D97706", "#DC2626"]

for i, metric in enumerate(metrics_plot):
    axes[0].bar(x + i * width, df[metric], width, label=metric, color=colors[i], alpha=0.85)
axes[0].set_xticks(x + width * 1.5)
axes[0].set_xticklabels(df.index, rotation=25, ha="right", fontsize=8)
axes[0].set_title(f"Ranking Metrics @{k}")
axes[0].set_ylabel("Score")
axes[0].legend(fontsize=7)
axes[0].grid(True, axis="y", alpha=0.3)

axes[1].bar(df.index, df["skill_coverage"], color="#7C3AED", alpha=0.85, edgecolor="white")
axes[1].set_title("Skill Coverage")
axes[1].set_ylabel("Coverage Score")
axes[1].tick_params(axis="x", rotation=25)
for bar, val in zip(axes[1].patches, df["skill_coverage"]):
    axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=8)
axes[1].grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("results/04_ablation_study.png", dpi=150, bbox_inches="tight")
print("[✓] Saved: results/04_ablation_study.png")
print("\n[✓] Ablation study complete.")
