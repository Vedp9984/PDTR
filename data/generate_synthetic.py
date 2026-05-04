"""
generate_synthetic.py
=====================
Generates a realistic DBLP-style synthetic dataset for Proposal-Driven
Team Recommendation experiments.

Dataset components produced:
  - authors.csv       : author_id, name, institution, primary_skill
  - papers.csv        : paper_id, title, abstract, venue, year, skills
  - authorships.csv   : paper_id, author_id, order
  - skills.csv        : skill_id, skill_name, domain
  - proposals.csv     : proposal_id, title, description, required_skills, ground_truth_team

Usage:
    python data/generate_synthetic.py --config config.yaml
"""

import os
import sys
import json
import random
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.config import get_config

# ── Domain taxonomy ────────────────────────────────────────────────────────────
DOMAINS = {
    "Machine Learning": [
        "deep learning", "neural networks", "gradient descent", "backpropagation",
        "convolutional neural networks", "recurrent neural networks", "transformers",
        "attention mechanism", "generative adversarial networks", "variational autoencoders",
        "reinforcement learning", "transfer learning", "meta-learning", "few-shot learning",
        "federated learning", "continual learning", "multi-task learning"
    ],
    "Natural Language Processing": [
        "text classification", "sentiment analysis", "named entity recognition",
        "machine translation", "question answering", "text summarization",
        "language modeling", "word embeddings", "information extraction",
        "dialogue systems", "coreference resolution", "dependency parsing"
    ],
    "Computer Vision": [
        "object detection", "image segmentation", "image classification",
        "face recognition", "pose estimation", "optical flow",
        "3D reconstruction", "image generation", "video understanding",
        "scene understanding", "visual question answering"
    ],
    "Recommender Systems": [
        "collaborative filtering", "content-based filtering", "matrix factorization",
        "knowledge graphs", "session-based recommendation", "group recommendation",
        "bundle recommendation", "cross-domain recommendation",
        "cold-start problem", "diversity in recommendations"
    ],
    "Graph Learning": [
        "graph neural networks", "graph convolutional networks", "graph attention networks",
        "knowledge graph embedding", "link prediction", "node classification",
        "community detection", "graph generation", "spectral graph theory",
        "message passing", "heterogeneous graphs"
    ],
    "Data Mining": [
        "association rule mining", "frequent pattern mining", "clustering",
        "anomaly detection", "classification", "regression", "feature selection",
        "dimensionality reduction", "time series analysis", "stream mining"
    ],
    "Information Retrieval": [
        "search engines", "query expansion", "document ranking",
        "semantic search", "dense retrieval", "sparse retrieval",
        "learning to rank", "evaluation metrics", "web crawling"
    ],
    "Systems & Scalability": [
        "distributed computing", "parallel processing", "GPU acceleration",
        "model compression", "knowledge distillation", "quantization",
        "pruning", "efficient inference", "edge computing"
    ],
}

VENUES = [
    "NeurIPS", "ICML", "ICLR", "CVPR", "ECCV", "ICCV",
    "ACL", "EMNLP", "NAACL", "SIGIR", "WWW", "KDD", "AAAI",
    "IJCAI", "RecSys", "WSDM", "CIKM", "VLDB", "SIGMOD"
]

INSTITUTIONS = [
    "MIT", "Stanford University", "Carnegie Mellon University",
    "University of California Berkeley", "Oxford University", "Cambridge University",
    "ETH Zurich", "EPFL", "Tsinghua University", "Peking University",
    "University of Toronto", "Google Research", "Microsoft Research",
    "Meta AI", "DeepMind", "OpenAI", "IBM Research", "IIIT Hyderabad",
    "IIT Bombay", "IISc Bangalore"
]

FIRST_NAMES = [
    "Aarav", "Aditya", "Akira", "Alex", "Amara", "Ana", "Aryan",
    "Ben", "Carlos", "Chen", "David", "Elena", "Fatima", "Feng",
    "Gautam", "Hannah", "Ishaan", "James", "Kenji", "Laura",
    "Li", "Lucas", "Maria", "Michael", "Nadia", "Omar", "Priya",
    "Raj", "Riya", "Sam", "Sarah", "Siddharth", "Sofia", "Tom",
    "Vikram", "Wei", "Yuki", "Zhang", "Zoe"
]

LAST_NAMES = [
    "Ahmed", "Anderson", "Brown", "Chen", "Davis", "Garcia",
    "Gupta", "Johnson", "Kim", "Kumar", "Lee", "Li", "Liu",
    "Martin", "Maurya", "Miller", "Patel", "Rodriguez", "Singh",
    "Smith", "Tanaka", "Taylor", "Wang", "Williams", "Wilson",
    "Wu", "Xu", "Yang", "Zhang", "Zhou"
]

PAPER_TEMPLATES = [
    "{skill1} for {task}: A {method} Approach",
    "Towards {adj} {skill1} via {skill2}",
    "{skill1} with {skill2}: A Unified Framework",
    "Efficient {skill1} using {skill2}",
    "Learning {skill1} from {skill2}",
    "A {adj} Survey on {skill1}",
    "{skill1}-Enhanced {task} with {skill2}",
    "Beyond {skill1}: {skill2} for {task}",
    "Scalable {skill1} for Real-World {task}",
    "{adj} {skill1}: Integrating {skill2} and {method}",
]

ADJECTIVES = ["robust", "scalable", "efficient", "adaptive", "hierarchical",
              "unified", "cross-modal", "multi-task", "self-supervised", "contrastive"]
TASKS = ["recommendation", "prediction", "generation", "retrieval", "classification",
         "clustering", "ranking", "summarization", "detection", "understanding"]
METHODS = ["deep learning", "graph neural networks", "attention mechanism",
           "contrastive learning", "transformer", "GAN", "VAE", "reinforcement learning"]

PROPOSAL_TEMPLATES = [
    {
        "title": "Building a Real-Time Fraud Detection System",
        "desc": "We need to develop a system that identifies fraudulent transactions in real time using anomaly detection and deep learning. The system must process streaming data at scale and provide explainable predictions.",
        "skills": ["anomaly detection", "deep learning", "time series analysis", "distributed computing"]
    },
    {
        "title": "Multilingual Sentiment Analysis Platform",
        "desc": "Develop a platform that performs sentiment analysis across 20 languages using transformer-based models. Key challenges include handling low-resource languages and domain adaptation.",
        "skills": ["sentiment analysis", "machine translation", "transformers", "few-shot learning"]
    },
    {
        "title": "Knowledge Graph-Enhanced Recommender System",
        "desc": "Build a recommender system that leverages knowledge graphs to model relationships between users, items, and contextual attributes for improved personalization.",
        "skills": ["knowledge graphs", "collaborative filtering", "graph neural networks", "knowledge graph embedding"]
    },
    {
        "title": "Medical Image Segmentation Pipeline",
        "desc": "Design a deep learning pipeline for segmenting tumors in MRI scans. The system should handle 3D volumes, uncertainty estimation, and work with limited annotated data.",
        "skills": ["image segmentation", "3D reconstruction", "few-shot learning", "convolutional neural networks"]
    },
    {
        "title": "Federated Learning for Privacy-Preserving Analytics",
        "desc": "Implement a federated learning framework that trains models across distributed hospital networks without sharing patient data. Requires handling heterogeneous data distributions.",
        "skills": ["federated learning", "distributed computing", "privacy", "model compression"]
    },
    {
        "title": "Conversational Question Answering System",
        "desc": "Build a dialogue system that maintains context across multi-turn conversations and answers complex questions from document collections using retrieval-augmented generation.",
        "skills": ["question answering", "dialogue systems", "dense retrieval", "language modeling"]
    },
    {
        "title": "Group Recommendation for Collaborative Spaces",
        "desc": "Develop a system that recommends activities and resources to groups such as study teams and project groups, handling conflicting preferences and fairness constraints.",
        "skills": ["group recommendation", "collaborative filtering", "bundle recommendation", "diversity in recommendations"]
    },
    {
        "title": "Video Scene Understanding for Autonomous Driving",
        "desc": "Build a real-time video understanding system for detecting and tracking objects in autonomous driving scenarios, with robustness to weather conditions.",
        "skills": ["video understanding", "object detection", "optical flow", "efficient inference"]
    },
    {
        "title": "Code Bug Detection via Graph Neural Networks",
        "desc": "Develop a system that represents source code as graphs and uses GNNs to detect software bugs and security vulnerabilities automatically.",
        "skills": ["graph neural networks", "graph convolutional networks", "node classification", "anomaly detection"]
    },
    {
        "title": "Cross-Domain Product Recommendation",
        "desc": "Build a recommendation engine that transfers knowledge across different product domains to solve cold-start problems for new users and items.",
        "skills": ["cross-domain recommendation", "cold-start problem", "transfer learning", "matrix factorization"]
    },
]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def build_skills(cfg) -> pd.DataFrame:
    rows = []
    sid = 0
    all_skills = []
    for domain, skills in DOMAINS.items():
        for skill in skills:
            rows.append({"skill_id": sid, "skill_name": skill, "domain": domain})
            all_skills.append(skill)
            sid += 1
    df = pd.DataFrame(rows)
    # Trim to configured num_skills
    df = df.head(cfg.data.num_skills)
    return df


def build_authors(cfg, skills_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    used_names = set()
    skill_names = skills_df["skill_name"].tolist()
    for i in range(cfg.data.num_authors):
        while True:
            fn = random.choice(FIRST_NAMES)
            ln = random.choice(LAST_NAMES)
            name = f"{fn} {ln}"
            if name not in used_names:
                used_names.add(name)
                break
        # Each author has 1-4 primary skills and institution
        author_skills = random.sample(skill_names, k=random.randint(1, 4))
        rows.append({
            "author_id": i,
            "name": name,
            "institution": random.choice(INSTITUTIONS),
            "primary_skills": json.dumps(author_skills),
            "num_papers": 0,  # updated later
            "h_index": random.randint(1, 30),
        })
    return pd.DataFrame(rows)


def build_papers_and_authorships(cfg, authors_df: pd.DataFrame, skills_df: pd.DataFrame):
    skill_names = skills_df["skill_name"].tolist()
    domain_skills = {}
    for _, row in skills_df.iterrows():
        domain_skills.setdefault(row["domain"], []).append(row["skill_name"])

    papers = []
    authorships = []
    author_paper_count = {a: 0 for a in authors_df["author_id"].tolist()}

    # Build author→skills map
    author_skills = {}
    for _, row in authors_df.iterrows():
        author_skills[row["author_id"]] = json.loads(row["primary_skills"])

    for pid in range(cfg.data.num_papers):
        # Pick 2-3 skills for this paper
        paper_skills = random.sample(skill_names, k=random.randint(2, 3))

        # Build title
        tmpl = random.choice(PAPER_TEMPLATES)
        title = tmpl.format(
            skill1=paper_skills[0],
            skill2=paper_skills[1] if len(paper_skills) > 1 else paper_skills[0],
            task=random.choice(TASKS),
            method=random.choice(METHODS),
            adj=random.choice(ADJECTIVES),
        )

        abstract = (
            f"In this paper, we study {paper_skills[0]} in the context of {random.choice(TASKS)}. "
            f"We propose a novel approach based on {paper_skills[-1]} that addresses key challenges "
            f"in existing methods. Our system demonstrates state-of-the-art performance on "
            f"multiple benchmarks, achieving significant improvements over baselines."
        )

        # Team size: 2–6 authors with matching skills
        team_size = random.randint(cfg.data.min_team_size, cfg.data.max_team_size)

        # Score authors by skill overlap
        candidates = []
        for aid, a_skills in author_skills.items():
            overlap = len(set(a_skills) & set(paper_skills))
            candidates.append((aid, overlap + random.random() * 0.5))  # add noise
        candidates.sort(key=lambda x: -x[1])
        # Pick top candidates with probability proportional to overlap
        top_n = min(team_size * 3, len(candidates))
        pool = candidates[:top_n]
        chosen_ids = [p[0] for p in random.sample(pool, min(team_size, len(pool)))]

        for order, aid in enumerate(chosen_ids):
            authorships.append({
                "paper_id": pid,
                "author_id": aid,
                "author_order": order,
            })
            author_paper_count[aid] += 1

        papers.append({
            "paper_id": pid,
            "title": title,
            "abstract": abstract,
            "venue": random.choice(VENUES),
            "year": random.randint(2015, 2025),
            "skills": json.dumps(paper_skills),
            "num_citations": random.randint(0, 500),
        })

    papers_df = pd.DataFrame(papers)
    authorships_df = pd.DataFrame(authorships)

    # Update author paper counts
    for aid, count in author_paper_count.items():
        authors_df.loc[authors_df["author_id"] == aid, "num_papers"] = count

    return papers_df, authorships_df, authors_df


def build_proposals(cfg, skills_df: pd.DataFrame, authors_df: pd.DataFrame,
                    authorships_df: pd.DataFrame, papers_df: pd.DataFrame) -> pd.DataFrame:
    skill_names = skills_df["skill_name"].tolist()
    author_skills_map = {}
    for _, row in authors_df.iterrows():
        author_skills_map[row["author_id"]] = json.loads(row["primary_skills"])

    rows = []
    # Use template proposals + generate random ones
    for i, tmpl in enumerate(PROPOSAL_TEMPLATES):
        required_skills = [s for s in tmpl["skills"] if s in skill_names]
        if not required_skills:
            required_skills = random.sample(skill_names, 3)

        # Find best-matching team
        candidates = []
        for aid, a_skills in author_skills_map.items():
            overlap = len(set(a_skills) & set(required_skills))
            candidates.append((aid, overlap))
        candidates.sort(key=lambda x: -x[1])
        team_size = random.randint(cfg.data.min_team_size, min(cfg.data.max_team_size, 4))
        gt_team = [c[0] for c in candidates[:team_size]]

        rows.append({
            "proposal_id": i,
            "title": tmpl["title"],
            "description": tmpl["desc"],
            "required_skills": json.dumps(required_skills),
            "ground_truth_team": json.dumps(gt_team),
        })

    # Generate extra random proposals
    for i in range(len(PROPOSAL_TEMPLATES), 50):
        n_skills = random.randint(2, 5)
        req_skills = random.sample(skill_names, n_skills)
        skill_str = " and ".join(req_skills[:2])
        title = f"Research Project on {skill_str.title()}"
        desc = (
            f"This project aims to advance the state of the art in {req_skills[0]} "
            f"by integrating {req_skills[1] if len(req_skills) > 1 else req_skills[0]} techniques. "
            f"The work will involve dataset collection, model development, and comprehensive evaluation."
        )

        candidates = []
        for aid, a_skills in author_skills_map.items():
            overlap = len(set(a_skills) & set(req_skills))
            candidates.append((aid, overlap + random.random() * 0.3))
        candidates.sort(key=lambda x: -x[1])
        team_size = random.randint(cfg.data.min_team_size, cfg.data.max_team_size)
        gt_team = [c[0] for c in candidates[:team_size]]

        rows.append({
            "proposal_id": i,
            "title": title,
            "description": desc,
            "required_skills": json.dumps(req_skills),
            "ground_truth_team": json.dumps(gt_team),
        })

    return pd.DataFrame(rows)


def save_datasets(out_dir: str, skills_df, authors_df, papers_df,
                  authorships_df, proposals_df):
    os.makedirs(out_dir, exist_ok=True)
    skills_df.to_csv(os.path.join(out_dir, "skills.csv"), index=False)
    authors_df.to_csv(os.path.join(out_dir, "authors.csv"), index=False)
    papers_df.to_csv(os.path.join(out_dir, "papers.csv"), index=False)
    authorships_df.to_csv(os.path.join(out_dir, "authorships.csv"), index=False)
    proposals_df.to_csv(os.path.join(out_dir, "proposals.csv"), index=False)
    print(f"[✓] Saved {len(skills_df)} skills, {len(authors_df)} authors, "
          f"{len(papers_df)} papers, {len(authorships_df)} authorships, "
          f"{len(proposals_df)} proposals → {out_dir}")


def generate(config_path: str = "config.yaml"):
    cfg = get_config(config_path)
    set_seed(cfg.data.seed)
    out_dir = os.path.join(cfg.data.processed_dir)

    print("Generating synthetic DBLP-style dataset...")
    skills_df = build_skills(cfg)
    print(f"  Skills : {len(skills_df)}")
    authors_df = build_authors(cfg, skills_df)
    print(f"  Authors: {len(authors_df)}")
    papers_df, authorships_df, authors_df = build_papers_and_authorships(cfg, authors_df, skills_df)
    print(f"  Papers : {len(papers_df)}")
    proposals_df = build_proposals(cfg, skills_df, authors_df, authorships_df, papers_df)
    print(f"  Proposals: {len(proposals_df)}")
    save_datasets(out_dir, skills_df, authors_df, papers_df, authorships_df, proposals_df)
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    generate(args.config)
