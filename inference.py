"""
inference.py
============
Run the trained model on a custom project proposal to get team recommendations.

Usage:
  python inference.py

  python inference.py --proposal "Build a transformer-based medical summarization system"
                      --skills "transformers,text summarization,few-shot learning"
                      --top-k 5
"""

import os
import sys
import json
import argparse
import torch

sys.path.insert(0, os.path.dirname(__file__))

from src.config import get_config
from src.utils import get_device
from src.dataset import load_processed_data, build_author_skill_matrix, build_skill_vector


EXAMPLE_PROPOSALS = [
    {
        "title": "Real-Time Multilingual News Summarization",
        "description": "We want to build a system that summarizes news articles in 10 languages in real time using transformer models. Special focus on low-resource languages.",
        "skills": ["text summarization", "transformers", "machine translation", "few-shot learning"],
    },
    {
        "title": "Graph-Based Drug Interaction Prediction",
        "description": "Develop a graph neural network framework to predict drug-drug interactions from molecular graphs and knowledge graphs of known interactions.",
        "skills": ["graph neural networks", "knowledge graphs", "link prediction"],
    },
    {
        "title": "Federated Learning for Healthcare Analytics",
        "description": "Build a privacy-preserving learning system for hospitals to train shared models without sharing patient data.",
        "skills": ["federated learning", "distributed computing", "model compression"],
    },
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--proposal", default=None, help="Proposal description text")
    p.add_argument("--skills", default=None, help="Comma-separated required skills")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--interactive", action="store_true", default=True)
    return p.parse_args()


def load_model(cfg, checkpoint_path, authors_df, skills_df, device):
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
    for emb_name, fname in [("kg", "kg_author_emb.pt"), ("ssl", "ssl_author_emb.pt")]:
        path = os.path.join(cfg.training.checkpoint_dir, fname)
        if os.path.exists(path):
            emb = torch.load(path, map_location="cpu")
            if emb_name == "kg":
                model.set_kg_embeddings(emb)
            else:
                model.set_ssl_embeddings(emb)

    if checkpoint_path and os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
        print(f"[✓] Model loaded from {checkpoint_path}")
    else:
        print("[!] No checkpoint found — using untrained model (demo mode).")

    model.to(device)
    model.eval()
    return model


def display_team(predicted_ids, authors_df, required_skills, asm):
    import json
    print("\n" + "─" * 55)
    print("  Recommended Team")
    print("─" * 55)
    for rank, aid in enumerate(predicted_ids, 1):
        row = authors_df[authors_df["author_id"] == aid].iloc[0]
        skills = json.loads(row["primary_skills"])
        overlap = len(set(skills) & set(required_skills))
        print(f"  {rank}. {row['name']:<22s} | {row['institution'][:25]}")
        print(f"     Skills : {', '.join(skills[:4])}")
        print(f"     Skill overlap with proposal: {overlap}/{len(required_skills)}")
        print()
    print("─" * 55)


def run_inference(model, authors_df, skills_df, asm_tensor, proposal_text,
                  required_skills, top_k, device):
    import numpy as np
    skill_vec = torch.tensor(
        build_skill_vector(required_skills, skills_df), dtype=torch.float
    )
    predicted = model.recommend(
        proposal_text=proposal_text,
        required_skills=required_skills,
        skill_vector=skill_vec,
        author_skill_matrix=asm_tensor,
        skills_df=skills_df,
        top_k=top_k,
        candidate_pool_size=min(60, len(authors_df)),
        device=device,
    )
    return predicted


def main():
    args = parse_args()
    cfg = get_config(args.config)
    device = get_device(cfg)

    print(f"\n{'='*60}")
    print(f"  Proposal-Driven Team Recommendation — Inference")
    print(f"{'='*60}\n")

    data = load_processed_data(cfg.data.processed_dir)
    authors_df = data["authors"]
    skills_df  = data["skills"]
    asm = build_author_skill_matrix(authors_df, skills_df)
    asm_tensor = torch.tensor(asm)

    ckpt = args.checkpoint or os.path.join(cfg.training.checkpoint_dir, "best_model.pt")
    model = load_model(cfg, ckpt, authors_df, skills_df, device)

    # ── CLI mode ───────────────────────────────────────────────────────────────
    if args.proposal:
        required_skills = [s.strip() for s in (args.skills or "").split(",") if s.strip()]
        predicted = run_inference(
            model, authors_df, skills_df, asm_tensor,
            args.proposal, required_skills, args.top_k, device,
        )
        print(f"\nProposal : {args.proposal}")
        print(f"Required skills: {required_skills}")
        display_team(predicted, authors_df, required_skills, asm)
        return

    # ── Interactive demo with example proposals ────────────────────────────────
    print("Running inference on example proposals:\n")
    for prop in EXAMPLE_PROPOSALS:
        print(f"📋 Proposal: {prop['title']}")
        print(f"   {prop['description'][:100]}...")
        print(f"   Required skills: {', '.join(prop['skills'])}")

        predicted = run_inference(
            model, authors_df, skills_df, asm_tensor,
            prop["title"] + ". " + prop["description"],
            prop["skills"],
            args.top_k,
            device,
        )
        display_team(predicted, authors_df, prop["skills"], asm)
        print()


if __name__ == "__main__":
    main()
