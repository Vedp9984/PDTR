"""
evaluate.py
===========
Evaluation metrics for team recommendation:
  - Precision@k
  - Recall@k
  - F1@k
  - NDCG@k
  - MRR (Mean Reciprocal Rank)
  - Team Coverage (fraction of required skills covered)
  - Diversity score

All functions accept list of predicted author IDs and ground truth author IDs.
"""

import numpy as np
import torch
from typing import List, Dict, Optional, Tuple
import json
import pandas as pd
from tqdm import tqdm


# ── Per-sample metrics ─────────────────────────────────────────────────────────

def precision_at_k(predicted: List[int], ground_truth: List[int], k: int) -> float:
    predicted_k = set(predicted[:k])
    gt_set = set(ground_truth)
    if not predicted_k:
        return 0.0
    return len(predicted_k & gt_set) / k


def recall_at_k(predicted: List[int], ground_truth: List[int], k: int) -> float:
    predicted_k = set(predicted[:k])
    gt_set = set(ground_truth)
    if not gt_set:
        return 0.0
    return len(predicted_k & gt_set) / len(gt_set)


def f1_at_k(predicted: List[int], ground_truth: List[int], k: int) -> float:
    p = precision_at_k(predicted, ground_truth, k)
    r = recall_at_k(predicted, ground_truth, k)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def ndcg_at_k(predicted: List[int], ground_truth: List[int], k: int) -> float:
    gt_set = set(ground_truth)
    dcg = 0.0
    for i, author_id in enumerate(predicted[:k], start=1):
        rel = 1.0 if author_id in gt_set else 0.0
        dcg += rel / np.log2(i + 1)
    # Ideal DCG: all relevant items at top
    ideal_k = min(k, len(gt_set))
    idcg = sum(1.0 / np.log2(i + 1) for i in range(1, ideal_k + 1))
    return dcg / idcg if idcg > 0 else 0.0


def mrr(predicted: List[int], ground_truth: List[int]) -> float:
    gt_set = set(ground_truth)
    for rank, author_id in enumerate(predicted, start=1):
        if author_id in gt_set:
            return 1.0 / rank
    return 0.0


def skill_coverage(
    predicted: List[int],
    required_skills: List[str],
    authors_df: pd.DataFrame,
) -> float:
    """Fraction of required skills covered by the predicted team."""
    if not required_skills:
        return 1.0
    covered = set()
    author_map = {int(row["author_id"]): json.loads(row["primary_skills"])
                  for _, row in authors_df.iterrows()}
    for aid in predicted:
        covered.update(author_map.get(int(aid), []))
    req_set = set(required_skills)
    return len(covered & req_set) / len(req_set)


def team_diversity(
    predicted: List[int],
    author_skill_matrix: np.ndarray,
) -> float:
    """
    Average pairwise distance between team member skill vectors.
    Higher = more diverse team.
    """
    if len(predicted) < 2:
        return 0.0
    vecs = [author_skill_matrix[aid] for aid in predicted if aid < len(author_skill_matrix)]
    if len(vecs) < 2:
        return 0.0
    dists = []
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            cos_sim = np.dot(vecs[i], vecs[j]) / (
                np.linalg.norm(vecs[i]) * np.linalg.norm(vecs[j]) + 1e-8
            )
            dists.append(1.0 - cos_sim)
    return float(np.mean(dists))


# ── Batch evaluation ───────────────────────────────────────────────────────────

def evaluate_model(
    model,
    dataloader,
    proposals_df: pd.DataFrame,
    authors_df: pd.DataFrame,
    skills_df: pd.DataFrame,
    author_skill_matrix: torch.Tensor,
    cfg,
    device: str = "cpu",
) -> Dict[str, float]:
    """
    Runs full evaluation over the test set.
    Returns a dict of metric_name → score.
    """
    model.eval()
    k_list = cfg.evaluation.top_k_list
    top_k = cfg.recommendation.top_k

    all_results = {f"precision@{k}": [] for k in k_list}
    all_results.update({f"recall@{k}": [] for k in k_list})
    all_results.update({f"f1@{k}": [] for k in k_list})
    all_results.update({f"ndcg@{k}": [] for k in k_list})
    all_results["mrr"] = []
    all_results["skill_coverage"] = []
    all_results["diversity"] = []

    skill_to_idx = {row["skill_name"]: i for i, (_, row) in enumerate(skills_df.iterrows())}
    asm_np = author_skill_matrix.numpy() if isinstance(author_skill_matrix, torch.Tensor) \
        else author_skill_matrix

    pbar = tqdm(dataloader, desc="Evaluating", leave=False)
    for batch in pbar:
        texts = batch["proposal_text"]
        skill_vecs = batch["skill_vector"]
        pos_teams = batch["pos_team"]
        pids = batch["proposal_id"]

        for i in range(len(texts)):
            text = texts[i]
            skill_vec = skill_vecs[i]
            gt_team_raw = pos_teams[i].tolist()
            gt_team = [t for t in gt_team_raw if t >= 0]

            # Get required skills for this proposal
            prop_row = proposals_df[proposals_df["proposal_id"] == int(pids[i])].iloc[0]
            required_skills = json.loads(prop_row["required_skills"])

            # Run recommendation
            try:
                predicted = model.recommend(
                    proposal_text=text,
                    required_skills=required_skills,
                    skill_vector=skill_vec,
                    author_skill_matrix=author_skill_matrix,
                    skills_df=skills_df,
                    top_k=top_k,
                    candidate_pool_size=min(50, len(authors_df)),
                    device=device,
                )
            except Exception as e:
                print(f"Warning: recommendation failed: {e}")
                predicted = []

            # Compute metrics
            for k in k_list:
                all_results[f"precision@{k}"].append(precision_at_k(predicted, gt_team, k))
                all_results[f"recall@{k}"].append(recall_at_k(predicted, gt_team, k))
                all_results[f"f1@{k}"].append(f1_at_k(predicted, gt_team, k))
                all_results[f"ndcg@{k}"].append(ndcg_at_k(predicted, gt_team, k))

            all_results["mrr"].append(mrr(predicted, gt_team))
            all_results["skill_coverage"].append(
                skill_coverage(predicted, required_skills, authors_df)
            )
            all_results["diversity"].append(team_diversity(predicted, asm_np))

    # Average over all samples
    avg_results = {k: float(np.mean(v)) for k, v in all_results.items()}
    return avg_results


def print_metrics(metrics: Dict[str, float], title: str = "Evaluation Results"):
    print(f"\n{'='*50}")
    print(f"  {title}")
    print(f"{'='*50}")
    for k, v in sorted(metrics.items()):
        print(f"  {k:<20s}: {v:.4f}")
    print(f"{'='*50}\n")


def compare_models(
    results_dict: Dict[str, Dict[str, float]],
    k: int = 5,
) -> pd.DataFrame:
    """
    Creates a comparison table of multiple models.
    results_dict: {'model_name': metrics_dict}
    """
    rows = []
    metrics_to_show = [
        f"precision@{k}", f"recall@{k}", f"f1@{k}", f"ndcg@{k}", "mrr", "skill_coverage"
    ]
    for model_name, metrics in results_dict.items():
        row = {"Model": model_name}
        for m in metrics_to_show:
            row[m] = round(metrics.get(m, 0.0), 4)
        rows.append(row)
    return pd.DataFrame(rows).set_index("Model")


# ── Baseline models ────────────────────────────────────────────────────────────

class RandomBaseline:
    """Randomly selects k authors from the pool."""

    def __init__(self, num_authors: int, seed: int = 42):
        self.num_authors = num_authors
        np.random.seed(seed)

    def recommend(self, top_k: int, **kwargs) -> List[int]:
        return np.random.choice(self.num_authors, size=top_k, replace=False).tolist()


class SkillMatchBaseline:
    """Greedily selects authors with highest skill overlap."""

    def __init__(self, authors_df: pd.DataFrame, skills_df: pd.DataFrame):
        self.skill_to_idx = {row["skill_name"]: i for i, (_, row) in enumerate(skills_df.iterrows())}
        self.author_skills = {}
        for _, row in authors_df.iterrows():
            try:
                self.author_skills[int(row["author_id"])] = json.loads(row["primary_skills"])
            except Exception:
                self.author_skills[int(row["author_id"])] = []
        self.num_authors = len(authors_df)

    def recommend(self, required_skills: List[str], top_k: int, **kwargs) -> List[int]:
        scores = []
        req_set = set(required_skills)
        for aid, skills in self.author_skills.items():
            overlap = len(set(skills) & req_set)
            scores.append((aid, overlap))
        scores.sort(key=lambda x: -x[1])
        return [s[0] for s in scores[:top_k]]


class PopularityBaseline:
    """Selects most prolific authors (by paper count)."""

    def __init__(self, authors_df: pd.DataFrame):
        sorted_df = authors_df.sort_values("num_papers", ascending=False)
        self.ranked = sorted_df["author_id"].tolist()

    def recommend(self, top_k: int, **kwargs) -> List[int]:
        return [int(aid) for aid in self.ranked[:top_k]]


def evaluate_baseline(
    baseline,
    proposals_df: pd.DataFrame,
    authors_df: pd.DataFrame,
    cfg,
    baseline_name: str = "Baseline",
) -> Dict[str, float]:
    """Evaluate any baseline on the proposals."""
    k_list = cfg.evaluation.top_k_list
    top_k = cfg.recommendation.top_k

    all_results = {f"precision@{k}": [] for k in k_list}
    all_results.update({f"recall@{k}": [] for k in k_list})
    all_results.update({f"ndcg@{k}": [] for k in k_list})
    all_results["mrr"] = []

    for _, row in proposals_df.iterrows():
        gt_team = json.loads(row["ground_truth_team"])
        required_skills = json.loads(row["required_skills"])

        if hasattr(baseline, 'recommend'):
            try:
                # Try with required_skills arg (SkillMatch)
                predicted = baseline.recommend(required_skills=required_skills, top_k=top_k)
            except TypeError:
                predicted = baseline.recommend(top_k=top_k)
        else:
            predicted = []

        for k in k_list:
            all_results[f"precision@{k}"].append(precision_at_k(predicted, gt_team, k))
            all_results[f"recall@{k}"].append(recall_at_k(predicted, gt_team, k))
            all_results[f"ndcg@{k}"].append(ndcg_at_k(predicted, gt_team, k))
        all_results["mrr"].append(mrr(predicted, gt_team))

    return {k: float(np.mean(v)) for k, v in all_results.items()}
