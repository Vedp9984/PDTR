"""
download_dblp.py
================
Downloads and preprocesses the DBLP-Citation-network V14 dataset
(from AMiner: https://www.aminer.org/citation).

Since the full DBLP dataset is large (several GB), this script:
  1. Downloads a subset via the AMiner API (or a pre-processed sample).
  2. Extracts authors, papers, skills (keywords), and co-authorship edges.
  3. Saves to data/raw/ for further processing.

Usage:
    python data/download_dblp.py --config config.yaml --sample 5000

If the download fails (e.g. no internet), the pipeline falls back to the
synthetic generator automatically (see generate_synthetic.py).
"""

import os
import sys
import json
import requests
import argparse
import zipfile
import io

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.config import get_config


DBLP_SAMPLE_URL = (
    "https://raw.githubusercontent.com/datasets/dblp/master/data/dblp.json"
)


def download_dblp_sample(raw_dir: str, num_papers: int = 2000):
    """
    Attempt to download a small DBLP sample.
    Falls back gracefully if unreachable.
    """
    os.makedirs(raw_dir, exist_ok=True)
    out_path = os.path.join(raw_dir, "dblp_sample.json")

    if os.path.exists(out_path):
        print(f"[✓] DBLP sample already downloaded at {out_path}")
        return True

    print(f"[→] Attempting to download DBLP sample ({num_papers} papers)...")
    try:
        resp = requests.get(DBLP_SAMPLE_URL, timeout=30)
        if resp.status_code == 200:
            data = resp.json()
            # Take first num_papers entries
            subset = data[:num_papers] if isinstance(data, list) else []
            with open(out_path, "w") as f:
                json.dump(subset, f, indent=2)
            print(f"[✓] Downloaded {len(subset)} papers to {out_path}")
            return True
        else:
            print(f"[✗] HTTP {resp.status_code}. Using synthetic data instead.")
            return False
    except Exception as e:
        print(f"[✗] Download failed: {e}. Using synthetic data instead.")
        return False


def parse_dblp_sample(raw_dir: str, processed_dir: str):
    """Parse downloaded DBLP JSON into CSVs."""
    import pandas as pd

    sample_path = os.path.join(raw_dir, "dblp_sample.json")
    if not os.path.exists(sample_path):
        return False

    with open(sample_path) as f:
        data = json.load(f)

    authors_set = {}
    papers = []
    authorships = []

    for pid, entry in enumerate(data):
        if not isinstance(entry, dict):
            continue
        title = entry.get("title", "Untitled")
        abstract = entry.get("abstract", "")
        year = entry.get("year", 2020)
        venue = entry.get("venue", "Unknown")
        keywords = entry.get("keywords", [])
        raw_authors = entry.get("authors", [])

        # Normalise authors
        author_names = []
        if isinstance(raw_authors, list):
            for a in raw_authors:
                name = a.get("name", a) if isinstance(a, dict) else str(a)
                author_names.append(name)

        paper_author_ids = []
        for name in author_names:
            if name not in authors_set:
                aid = len(authors_set)
                authors_set[name] = aid
            paper_author_ids.append(authors_set[name])

        papers.append({
            "paper_id": pid,
            "title": title,
            "abstract": abstract,
            "venue": venue,
            "year": year,
            "skills": json.dumps(keywords),
            "num_citations": entry.get("n_citation", 0),
        })

        for order, aid in enumerate(paper_author_ids):
            authorships.append({
                "paper_id": pid,
                "author_id": aid,
                "author_order": order,
            })

    authors_df = pd.DataFrame([
        {"author_id": aid, "name": name, "institution": "Unknown",
         "primary_skills": "[]", "num_papers": 0, "h_index": 0}
        for name, aid in authors_set.items()
    ])
    papers_df = pd.DataFrame(papers)
    authorships_df = pd.DataFrame(authorships)

    os.makedirs(processed_dir, exist_ok=True)
    authors_df.to_csv(os.path.join(processed_dir, "authors.csv"), index=False)
    papers_df.to_csv(os.path.join(processed_dir, "papers.csv"), index=False)
    authorships_df.to_csv(os.path.join(processed_dir, "authorships.csv"), index=False)
    print(f"[✓] Parsed {len(papers_df)} papers, {len(authors_df)} authors.")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--sample", type=int, default=2000)
    args = parser.parse_args()
    cfg = get_config(args.config)

    success = download_dblp_sample(cfg.data.raw_dir, args.sample)
    if success:
        parse_dblp_sample(cfg.data.raw_dir, cfg.data.processed_dir)
    else:
        print("[→] Falling back to synthetic dataset generation...")
        import subprocess
        subprocess.run([sys.executable, "data/generate_synthetic.py", "--config", args.config])
