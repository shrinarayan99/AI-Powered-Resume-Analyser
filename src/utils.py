"""
General utility functions for configuration, taxonomy loading, text chunking, and logging.
"""

import json
import logging
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml
import numpy as np

# Configure project logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s"
)
logger = logging.getLogger("resume_screening")

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed: int = 42) -> None:
    """Set random seeds across python, numpy, and random for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load configuration from config.yaml."""
    if config_path is None:
        path = PROJECT_ROOT / "config.yaml"
    else:
        path = Path(config_path)

    if not path.exists():
        logger.warning(f"Config file not found at {path}, using defaults.")
        return {
            "scoring": {
                "default_weights": {
                    "w_req": 0.35,
                    "w_pref": 0.15,
                    "w_sem": 0.25,
                    "w_exp": 0.15,
                    "w_edu": 0.10,
                },
                "tau": 0.65,
                "default_k": 5,
            },
            "bands": {
                "strong_match_threshold": 0.75,
                "potential_match_threshold": 0.50,
            },
            "storage": {
                "uploads_dir": "data/uploads",
                "db_path": "data/resume_screening.db",
                "retention_days": 30,
            },
        }

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_skills_taxonomy(taxonomy_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load canonical skills taxonomy containing >=250 skills with categories and aliases."""
    if taxonomy_path is None:
        path = PROJECT_ROOT / "data" / "skills_taxonomy.json"
    else:
        path = Path(taxonomy_path)

    if not path.exists():
        # Fallback to generating it if not found
        from scripts.create_skills_taxonomy import SKILLS
        return SKILLS

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_alias_to_canonical_map(taxonomy: List[Dict[str, Any]]) -> Dict[str, str]:
    """Map lowercased alias/canonical string -> canonical skill name."""
    mapping: Dict[str, str] = {}
    for item in taxonomy:
        canonical = item["canonical"]
        mapping[canonical.lower()] = canonical
        for alias in item.get("aliases", []):
            mapping[alias.lower()] = canonical
    return mapping


def chunk_text(text: str, max_chunk_words: int = 50, overlap: int = 10) -> List[str]:
    """
    Split text into overlapping sentence/phrase chunks for fine-grained chunk embeddings.
    Preserves context while allowing accurate local soft-matching.
    """
    if not text:
        return []
    # Split by sentence boundaries or newlines
    raw_sentences = re.split(r"(?<=[.!?\n])\s+", text)
    sentences = [s.strip() for s in raw_sentences if s.strip()]
    if not sentences:
        words = text.split()
        return [" ".join(words[i:i + max_chunk_words]) for i in range(0, len(words), max_chunk_words - overlap)]

    chunks = []
    current_chunk: List[str] = []
    current_words = 0

    for sentence in sentences:
        words = sentence.split()
        word_count = len(words)
        if current_words + word_count <= max_chunk_words:
            current_chunk.append(sentence)
            current_words += word_count
        else:
            if current_chunk:
                chunks.append(" ".join(current_chunk))
            current_chunk = [sentence]
            current_words = word_count

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks if chunks else [text]
