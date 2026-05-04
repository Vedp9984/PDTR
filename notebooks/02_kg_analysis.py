"""
notebooks/02_kg_analysis.py
============================
Analyses the Knowledge Graph structure and embedding quality.
"""
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.config import get_config
from src.dataset import load_processed_data, build_author_skill_matrix
from src.knowledge_graph import KnowledgeGraph, RELATION_HAS_SKILL, RELATION_COLLABORATED

cfg = get_config()
os.makedirs("results", exist_ok=True)

print("=" * 55)
print("  KNOWLEDGE GRAPH ANALYSIS")
print("=" * 55)

data = load_processed_data(cfg.data.processed_dir)
authors_df, skills_df, papers_df, authorships_df = (
    data["authors"], data["skills"], data["papers"], data["authorships"]
)

kg = KnowledgeGraph(authors_df, skills_df, papers_df, authorships_df)

# ── Triple stats ────────────────────────────────────────────
triples = kg.triples
rel_counter = Counter(r for _, r, _ in triples)
rel_names = {
    0: "Author→Skill (has)",
    1: "Author→Paper (wrote)",
    2: "Paper→Skill (requires)",
    3: "Author↔Author (collab)",
}
print(f"\nKnowledge Graph Statistics:")
print(f"  Total entities : {kg.n_entities}")
print(f"  Authors        : {kg.n_authors}")
print(f"  Skills         : {kg.n_skills}")
print(f"  Papers         : {kg.n_papers}")
print(f"  Total triples  : {len(triples)}")
print(f"\nTriples by Relation:")
for rel_id, count in sorted(rel_counter.items()):
    print(f"  {rel_names.get(rel_id, f'Rel {rel_id}'):<35s}: {count:,}")

# ── Node degree in KG ──────────────────────────────────────
node_degrees = {n: len(nbrs) for n, nbrs in kg.adj.items()}
author_degrees = [node_degrees.get(kg.author_node(i), 0) for i in range(kg.n_authors)]
skill_degrees  = [node_degrees.get(kg.skill_node(i), 0)  for i in range(kg.n_skills)]

print(f"\nKG Node Degrees:")
print(f"  Author nodes — mean: {np.mean(author_degrees):.1f}, max: {max(author_degrees)}")
print(f"  Skill  nodes — mean: {np.mean(skill_degrees):.1f}, max: {max(skill_degrees)}")

# ── Top connected skills ───────────────────────────────────
skill_degree_map = {
    skills_df.iloc[i]["skill_name"]: node_degrees.get(kg.skill_node(i), 0)
    for i in range(kg.n_skills)
}
top_skills = sorted(skill_degree_map.items(), key=lambda x: -x[1])[:15]
print(f"\nTop 15 Skills by KG Degree:")
for name, deg in top_skills:
    print(f"  {name:<40s}: {deg}")

# ── Plots ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Knowledge Graph Analysis", fontsize=14)

# Triple distribution
labels = [rel_names[k] for k in sorted(rel_counter.keys())]
vals   = [rel_counter[k] for k in sorted(rel_counter.keys())]
axes[0].barh(labels, vals, color=["#2563EB","#059669","#D97706","#DC2626"])
axes[0].set_title("Triples by Relation Type")
axes[0].set_xlabel("Count")

# Author KG degree distribution
axes[1].hist(author_degrees, bins=25, color="#7C3AED", edgecolor="white")
axes[1].set_title("Author KG Degree Distribution")
axes[1].set_xlabel("KG Degree")
axes[1].set_ylabel("Authors")

# Top skills
names = [s[0][:20] for s in top_skills[:10]]
degs  = [s[1] for s in top_skills[:10]]
axes[2].barh(names[::-1], degs[::-1], color="#2563EB")
axes[2].set_title("Top 10 Skills by Connectivity")
axes[2].set_xlabel("KG Degree")

plt.tight_layout()
plt.savefig("results/02_kg_analysis.png", dpi=150, bbox_inches="tight")
print("\n[✓] Saved: results/02_kg_analysis.png")

# ── Check for KG embeddings ────────────────────────────────
kg_emb_path = "checkpoints/kg_author_emb.pt"
if os.path.exists(kg_emb_path):
    import torch
    kg_emb = torch.load(kg_emb_path, map_location="cpu").numpy()
    print(f"\nKG Author Embeddings: {kg_emb.shape}")
    print(f"  Mean L2 norm: {np.linalg.norm(kg_emb, axis=1).mean():.4f}")

    # Cosine similarity of first 5 authors
    from sklearn.metrics.pairwise import cosine_similarity
    sample = kg_emb[:5]
    sim_matrix = cosine_similarity(sample)
    print("\nCosine Similarity (first 5 authors):")
    print(np.round(sim_matrix, 3))

    # Plot embedding norms
    norms = np.linalg.norm(kg_emb, axis=1)
    fig2, ax = plt.subplots(figsize=(7, 4))
    ax.hist(norms, bins=25, color="#2563EB", edgecolor="white")
    ax.set_title("KG Author Embedding L2-Norm Distribution")
    ax.set_xlabel("L2 Norm"); ax.set_ylabel("Authors")
    plt.tight_layout()
    plt.savefig("results/02_kg_embedding_norms.png", dpi=150, bbox_inches="tight")
    print("[✓] Saved: results/02_kg_embedding_norms.png")
else:
    print("\n[!] KG embeddings not found — run train.py first.")

print("\n[✓] KG analysis complete.")
