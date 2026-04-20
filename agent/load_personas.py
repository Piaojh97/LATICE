"""Utilities to load user personas from JSON."""

import json
from typing import List, Dict


def load_personas(personas_path: str) -> List[Dict]:
    """
    Load user personas from a JSON file.

    Args:
        personas_path: Path to the personas JSON file.

    Returns:
        List of persona dicts.
    """
    print(f"Loading personas: {personas_path}")
    with open(personas_path, 'r', encoding='utf-8') as f:
        personas = json.load(f)

    # If personas is a dict keyed by user_id, convert to a list
    if isinstance(personas, dict):
        personas = list(personas.values())

    print(f"  Loaded {len(personas)} user personas")
    return personas
