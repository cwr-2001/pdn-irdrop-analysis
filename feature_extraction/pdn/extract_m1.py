#!/usr/bin/env python3
"""Backward-compatible wrapper for M1 FOLLOWPIN extraction.

Prefer: python pdn_features.py extract --feature m1 ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pdn_features import main_extract

if __name__ == "__main__":
    main_extract(feature_key="m1")
