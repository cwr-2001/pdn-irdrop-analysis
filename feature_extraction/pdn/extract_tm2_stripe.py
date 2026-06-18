#!/usr/bin/env python3
"""Backward-compatible wrapper for TM2(M7) STRIPE extraction.

Prefer: python pdn_features.py extract --feature tm2 ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pdn_features import main_extract

if __name__ == "__main__":
    main_extract(feature_key="tm2")
