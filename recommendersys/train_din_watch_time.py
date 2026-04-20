"""
Entry point: train DIN recommender from watch-time data (GPU-friendly).
"""

import os
import sys
import argparse

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

from recommendersys.recommender import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DIN recommender from watch-time data")
    parser.add_argument('--use-watch-time', type=bool, default=True,
                        help="Use watch-time based training data (default True)")
    args = parser.parse_args()

    print("=" * 100)
    print("DIN training (watch-time based)")
    print("=" * 100)

    main()
