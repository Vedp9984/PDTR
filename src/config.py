"""
Configuration loader for Team Recommendation project.
"""
import yaml
import os
from dataclasses import dataclass, field
from typing import List, Optional


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


class AttrDict(dict):
    """Dictionary that allows attribute-style access."""
    def __getattr__(self, key):
        try:
            v = self[key]
            if isinstance(v, dict):
                return AttrDict(v)
            return v
        except KeyError:
            raise AttributeError(f"No attribute '{key}'")

    def __setattr__(self, key, value):
        self[key] = value


def get_config(path: str = "config.yaml") -> AttrDict:
    raw = load_config(path)
    return AttrDict(raw)
