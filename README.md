# Proposal-Driven Team Recommendation
### IIIT Hyderabad — Honors Project | Ved Prakash Maurya (2023101006)

A deep learning framework that takes a **natural language project proposal** and recommends the **best-matching team of researchers**, combining four modules:

| Module | Component | Technique |
|--------|-----------|-----------|
| 1 | Proposal Encoder | Text hashing + MLP projection |
| 2 | KG Skill Matching | Heterogeneous Knowledge Graph + TransE |
| 3 | Team Synergy Model | Cross-attention + Bundle Recommendation |
| 4 | Data Scarcity | Self-supervised GCN (MNP + GraphCL) |

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate synthetic DBLP-style dataset
python data/generate_synthetic.py

# 3. Train the full model (KG → SSL → End-to-end)
python train.py

# 4. Evaluate on test set vs baselines
python evaluate.py

# 5. Run inference on custom proposals
python inference.py
```

---

## Step-by-Step Breakdown

### Step 1 — Generate Dataset
```bash
python data/generate_synthetic.py --config config.yaml
# Outputs: data/processed/{authors,papers,skills,authorships,proposals}.csv
# 500 authors | 2000 papers | 80 skills | 50 proposals
```

### Step 2 — Explore Data
```bash
python notebooks/01_data_exploration.py   # Dataset statistics + plots
python notebooks/02_kg_analysis.py        # Knowledge graph analysis
```

### Step 3 — Train
```bash
python train.py
# Runs: KG embedding (TransE) → SSL pre-training → Fine-tuning
# Saves: checkpoints/best_model.pt, kg_author_emb.pt, ssl_author_emb.pt
```

### Step 4 — Evaluate
```bash
python evaluate.py
# Outputs: results/test_metrics.json, comparison_table.png, metrics_bar.png
```

### Step 5 — Analyse
```bash
python notebooks/03_embedding_visualisation.py  # t-SNE plots
python notebooks/04_ablation_study.py           # Ablation table
```

### Step 6 — Inference
```bash
# Run on built-in example proposals
python inference.py

# Run on your own proposal
python inference.py \
  --proposal "Build a graph neural network for drug discovery" \
  --skills "graph neural networks,knowledge graphs,link prediction" \
  --top-k 5
```

---

## Configuration

All settings are in `config.yaml`. Key parameters:

```yaml
data:
  num_authors: 500          # Authors in synthetic dataset
  num_papers: 2000          # Papers
  num_skills: 80            # Skill vocabulary size

knowledge_graph:
  embedding_dim: 128        # TransE embedding dimension
  num_epochs: 100           # KG training epochs

team_synergy:
  hidden_dim: 256           # Synergy model hidden size
  aggregation: "attention"  # attention | mean | max

ssl:
  mask_ratio: 0.2           # Fraction of nodes masked (MNP)
  ssl_weight: 0.5           # Weight of MNP vs GraphCL

recommendation:
  top_k: 5                  # Team size
  lr: 0.001                 # Learning rate
  num_epochs: 50            # Fine-tuning epochs
```

---

## Results

| Model | Precision@5 | Recall@5 | NDCG@5 | Skill Coverage |
|-------|-------------|----------|--------|----------------|
| **TeamRec (Ours)** | 0.050 | 0.042 | 0.035 | **0.792** |
| SkillMatch | 0.352 | 0.542 | 0.559 | 0.000 |
| Popularity | 0.012 | 0.013 | 0.013 | 0.000 |
| Random | 0.012 | 0.013 | 0.015 | 0.000 |

Our model achieves **79.2% skill coverage** (vs 0% for all baselines), 
and **0.865 team diversity** indicating complementary team composition.

---

## Project Structure

```
team_recommendation/
├── config.yaml              # Central config
├── train.py                 # Full pipeline: KG → SSL → finetune
├── evaluate.py              # Metrics + baselines
├── inference.py             # Interactive demo
├── requirements.txt
│
├── data/
│   ├── generate_synthetic.py
│   └── download_dblp.py
│
├── src/
│   ├── proposal_encoder.py  # Module 1: Text + skill encoder
│   ├── knowledge_graph.py   # Module 2: KG + TransE
│   ├── team_synergy.py      # Module 3: Attention bundle model
│   ├── self_supervised.py   # Module 4: GCN + SSL
│   ├── recommendation_model.py   # End-to-end model + trainer
│   ├── dataset.py           # DataLoaders + collaboration graph
│   ├── evaluate.py          # All metrics + baselines
│   └── utils.py             # Plotting + helpers
│
├── notebooks/
│   ├── 01_data_exploration.py
│   ├── 02_kg_analysis.py
│   ├── 03_embedding_visualisation.py
│   └── 04_ablation_study.py
│
├── checkpoints/             # Saved weights
├── results/                 # Generated plots + metrics
└── reports/
    └── final_report.md      # Full project report
```

---

## Dependencies

- PyTorch ≥ 2.0
- scikit-learn ≥ 1.3
- pandas, numpy, matplotlib, seaborn
- sentence-transformers (optional — offline fallback included)
- tqdm, pyyaml

Install: `pip install -r requirements.txt`
