"""
notebooks/01_data_exploration.py
=================================
Dataset exploration and visualisation.
Run as: python notebooks/01_data_exploration.py
"""

import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.config import get_config
from src.dataset import load_processed_data, build_author_skill_matrix, CollaborationGraph

cfg = get_config()
os.makedirs("results", exist_ok=True)

print("=" * 55)
print("  DATA EXPLORATION")
print("=" * 55)

data = load_processed_data(cfg.data.processed_dir)
authors_df     = data["authors"]
papers_df      = data["papers"]
skills_df      = data["skills"]
authorships_df = data["authorships"]
proposals_df   = data["proposals"]

# ── Basic stats ────────────────────────────────────────────
print(f"\nDataset Summary")
print(f"  Authors    : {len(authors_df)}")
print(f"  Papers     : {len(papers_df)}")
print(f"  Skills     : {len(skills_df)}")
print(f"  Authorships: {len(authorships_df)}")
print(f"  Proposals  : {len(proposals_df)}")

# ── Author skill distribution ──────────────────────────────
author_skill_counts = authors_df["primary_skills"].apply(
    lambda x: len(json.loads(x)) if isinstance(x, str) else 0
)
print(f"\nAuthor Skills per Author:")
print(f"  Mean  : {author_skill_counts.mean():.2f}")
print(f"  Median: {author_skill_counts.median():.0f}")
print(f"  Max   : {author_skill_counts.max()}")

# ── Team size distribution ─────────────────────────────────
team_sizes = authorships_df.groupby("paper_id")["author_id"].count()
print(f"\nTeam Sizes:")
print(f"  Mean  : {team_sizes.mean():.2f}")
print(f"  Min   : {team_sizes.min()}")
print(f"  Max   : {team_sizes.max()}")

# ── Skill domain breakdown ─────────────────────────────────
domain_counts = skills_df["domain"].value_counts()
print(f"\nSkills by Domain:")
for domain, cnt in domain_counts.items():
    print(f"  {domain:<35s}: {cnt}")

# ── Collaboration graph stats ──────────────────────────────
collab = CollaborationGraph(authorships_df, len(authors_df))
degrees = collab.get_degree()
print(f"\nCollaboration Graph:")
print(f"  Nodes     : {collab.num_authors}")
print(f"  Edges     : {len(collab.edge_list)}")
print(f"  Avg degree: {degrees.mean():.2f}")
print(f"  Max degree: {degrees.max():.0f}")

# ── Build author-skill matrix ──────────────────────────────
asm = build_author_skill_matrix(authors_df, skills_df)
print(f"\nAuthor-Skill Matrix: {asm.shape}")
print(f"  Sparsity: {(asm == 0).mean():.2%}")

# ── Plots ──────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle("Dataset Exploration", fontsize=15, y=1.01)

# 1. Author paper count
axes[0, 0].hist(authors_df["num_papers"], bins=25, color="#2563EB", edgecolor="white")
axes[0, 0].set_title("Author Paper Counts")
axes[0, 0].set_xlabel("Papers"); axes[0, 0].set_ylabel("Authors")

# 2. Team size
axes[0, 1].hist(team_sizes.values, bins=10, color="#059669", edgecolor="white")
axes[0, 1].set_title("Team Size Distribution")
axes[0, 1].set_xlabel("Authors per Paper")

# 3. Author skill count
axes[0, 2].hist(author_skill_counts, bins=8, color="#D97706", edgecolor="white")
axes[0, 2].set_title("Skills per Author")
axes[0, 2].set_xlabel("Number of Skills")

# 4. Domain skill breakdown
axes[1, 0].barh(domain_counts.index, domain_counts.values, color="#7C3AED")
axes[1, 0].set_title("Skills per Domain")
axes[1, 0].set_xlabel("Count")

# 5. Collaboration degree distribution
axes[1, 1].hist(degrees, bins=25, color="#DC2626", edgecolor="white")
axes[1, 1].set_title("Author Collaboration Degree")
axes[1, 1].set_xlabel("Degree"); axes[1, 1].set_ylabel("Authors")

# 6. Author-skill matrix heatmap (sample)
sample_asm = asm[:40, :30]
axes[1, 2].imshow(sample_asm, aspect="auto", cmap="Blues")
axes[1, 2].set_title("Author-Skill Matrix (sample 40×30)")
axes[1, 2].set_xlabel("Skills"); axes[1, 2].set_ylabel("Authors")

plt.tight_layout()
plt.savefig("results/01_data_exploration.png", dpi=150, bbox_inches="tight")
print("\n[✓] Saved: results/01_data_exploration.png")

# ── Proposal stats ─────────────────────────────────────────
req_skill_counts = proposals_df["required_skills"].apply(
    lambda x: len(json.loads(x)) if isinstance(x, str) else 0
)
gt_team_sizes = proposals_df["ground_truth_team"].apply(
    lambda x: len(json.loads(x)) if isinstance(x, str) else 0
)
print(f"\nProposal Stats:")
print(f"  Avg required skills : {req_skill_counts.mean():.2f}")
print(f"  Avg ground-truth team: {gt_team_sizes.mean():.2f}")
print(f"\n[✓] Data exploration complete.")
