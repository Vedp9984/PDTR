"""
notebooks/03_embedding_visualisation.py
========================================
Visualises KG and SSL embeddings with t-SNE.
"""
import os, sys, json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.config import get_config
from src.dataset import load_processed_data, build_author_skill_matrix

cfg = get_config()
os.makedirs("results", exist_ok=True)

data = load_processed_data(cfg.data.processed_dir)
authors_df = data["authors"]
skills_df  = data["skills"]
asm = build_author_skill_matrix(authors_df, skills_df)

def run_tsne(embeddings, n_components=2, perplexity=30):
    from sklearn.manifold import TSNE
    tsne = TSNE(n_components=n_components, perplexity=perplexity,
                random_state=42, verbose=0)
    return tsne.fit_transform(embeddings)

def get_author_domains(authors_df, skills_df):
    """Assign each author their primary skill domain."""
    skill_to_domain = {
        row["skill_name"]: row["domain"] for _, row in skills_df.iterrows()
    }
    domains = []
    for _, row in authors_df.iterrows():
        try:
            skills = json.loads(row["primary_skills"])
        except Exception:
            skills = []
        if skills and skills[0] in skill_to_domain:
            domains.append(skill_to_domain[skills[0]])
        else:
            domains.append("Unknown")
    return domains

print("=" * 55)
print("  EMBEDDING VISUALISATION (t-SNE)")
print("=" * 55)

domains = get_author_domains(authors_df, skills_df)
unique_domains = sorted(set(domains))
domain_to_idx = {d: i for i, d in enumerate(unique_domains)}
colours = plt.cm.tab10(np.linspace(0, 1, len(unique_domains)))
domain_colours = [colours[domain_to_idx[d]] for d in domains]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("t-SNE Visualisation of Author Embeddings", fontsize=14)

# ── 1. Skill-vector baseline (raw BoW skills) ──────────────
print("\n[1/3] t-SNE on raw skill vectors...")
tsne_skill = run_tsne(asm)
ax = axes[0]
for i, domain in enumerate(unique_domains):
    mask = np.array([d == domain for d in domains])
    ax.scatter(tsne_skill[mask, 0], tsne_skill[mask, 1],
               c=[colours[i]], label=domain, s=8, alpha=0.7)
ax.set_title("Raw Skill Vectors")
ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
ax.legend(fontsize=5, ncol=2)

# ── 2. KG embeddings ───────────────────────────────────────
kg_path = "checkpoints/kg_author_emb.pt"
if os.path.exists(kg_path):
    print("[2/3] t-SNE on KG embeddings...")
    kg_emb = torch.load(kg_path, map_location="cpu").numpy()
    tsne_kg = run_tsne(kg_emb)
    ax = axes[1]
    for i, domain in enumerate(unique_domains):
        mask = np.array([d == domain for d in domains])
        ax.scatter(tsne_kg[mask, 0], tsne_kg[mask, 1],
                   c=[colours[i]], label=domain, s=8, alpha=0.7)
    ax.set_title("KG (TransE) Embeddings")
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
else:
    axes[1].set_title("KG Embeddings (not found)")
    axes[1].text(0.5, 0.5, "Run train.py first", ha="center", va="center",
                 transform=axes[1].transAxes, fontsize=11)

# ── 3. SSL embeddings ──────────────────────────────────────
ssl_path = "checkpoints/ssl_author_emb.pt"
if os.path.exists(ssl_path):
    print("[3/3] t-SNE on SSL embeddings...")
    ssl_emb = torch.load(ssl_path, map_location="cpu").numpy()
    tsne_ssl = run_tsne(ssl_emb)
    ax = axes[2]
    for i, domain in enumerate(unique_domains):
        mask = np.array([d == domain for d in domains])
        ax.scatter(tsne_ssl[mask, 0], tsne_ssl[mask, 1],
                   c=[colours[i]], label=domain, s=8, alpha=0.7)
    ax.set_title("SSL (GCN) Embeddings")
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
else:
    axes[2].set_title("SSL Embeddings (not found)")
    axes[2].text(0.5, 0.5, "Run train.py first", ha="center", va="center",
                 transform=axes[2].transAxes, fontsize=11)

plt.tight_layout()
plt.savefig("results/03_embedding_tsne.png", dpi=150, bbox_inches="tight")
print("\n[✓] Saved: results/03_embedding_tsne.png")
print("[✓] Embedding visualisation complete.")
