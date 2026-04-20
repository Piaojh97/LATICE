"""
Train the DIN model from watch-time data.
Tuned for GPU throughput and reproducible runs.
"""

import os
import sys
import argparse
import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

from recommendersys import setup_device, setup_process_name, load_recommender_class
from recommendersys.config import DIN_CONFIG
from recommendersys.data_loader import load_training_data
from recommendersys.recommender import load_watch_time_data
import pandas as pd


def main(args):
    """CLI entry: load data, fit DIN, optionally save checkpoint."""
    print("=" * 100)
    print("DIN training (watch-time supervision)")
    print("=" * 100)

    if args.process_name:
        setup_process_name()

    device = setup_device(gpu_id=args.gpu)
    print(f"Device: {device}")

    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        import numpy as np
        np.random.seed(args.seed)
        print(f"Random seed: {args.seed}")

    RecommenderClass = load_recommender_class()

    print("\n" + "=" * 100)
    print("Stage 1/3: load training data")
    print("=" * 100)

    if args.cache_path:
        cache_path = args.cache_path
    else:
        user_data_basename = os.path.splitext(os.path.basename(args.user_data_path))[0]
        cache_path = f"recommendersys/training_data_cache_{user_data_basename}.csv"

    try:
        from tqdm import tqdm  # noqa: F401
        print("Loading data...")
        train_df, items_df = load_watch_time_data(
            user_data_path=args.user_data_path,
            items_path=args.items_path,
            n_seq_users=args.n_seq_users,
            min_watch_time=args.min_watch_time,
            max_items_per_category=args.max_items_per_category,
            max_items_per_seq=getattr(args, "max_items_per_seq", 50),
            cache_path=cache_path,
        )
        print(f"OK: {len(train_df):,} training rows, {len(items_df):,} items")
    except ImportError:
        train_df, items_df = load_watch_time_data(
            user_data_path=args.user_data_path,
            items_path=args.items_path,
            n_seq_users=args.n_seq_users,
            min_watch_time=args.min_watch_time,
            max_items_per_category=args.max_items_per_category,
            max_items_per_seq=getattr(args, "max_items_per_seq", 50),
            cache_path=cache_path,
        )
        print(f"Loaded {len(train_df):,} training rows, {len(items_df):,} items")

    full_df = train_df.copy()

    print("\n" + "=" * 100)
    print("Stage 2/3: build DIN")
    print("=" * 100)

    batch_size = args.batch_size if args.batch_size else DIN_CONFIG["batch_size"]
    n_epochs = args.n_epochs if args.n_epochs else DIN_CONFIG["n_epochs"]

    print("Hyperparameters:")
    print(f"  embedding_dim: {DIN_CONFIG['embedding_dim']}")
    print(f"  hidden_units: {DIN_CONFIG['hidden_units']}")
    print(f"  learning_rate: {DIN_CONFIG['learning_rate']}")
    print(f"  batch_size: {batch_size}")
    print(f"  n_epochs: {n_epochs}")
    print(f"  max_history_len: {DIN_CONFIG['max_history_len']}")

    recommender = RecommenderClass(
        embedding_dim=DIN_CONFIG["embedding_dim"],
        hidden_units=DIN_CONFIG["hidden_units"],
        learning_rate=DIN_CONFIG["learning_rate"],
        batch_size=batch_size,
        n_epochs=n_epochs,
        max_history_len=DIN_CONFIG["max_history_len"],
        device=device,
    )

    print("Model initialized")

    print("\n" + "=" * 100)
    print("Stage 3/3: fit")
    print("=" * 100)

    if args.single_gpu:
        use_multigpu = False
        print("Single-GPU mode (multi-GPU disabled)")
    elif args.use_multigpu is not None:
        use_multigpu = args.use_multigpu
    else:
        use_multigpu = None

    recommender.fit(train_df, full_df=full_df, use_multigpu=use_multigpu)

    print("\n" + "=" * 100)
    print("Training finished")
    print("=" * 100)

    if args.save_model:
        model_save_path = args.save_path if args.save_path else "recommendersys/din_model_watch_time"
        print(f"\nSaving model to {model_save_path} ...")
        try:
            from tqdm import tqdm  # noqa: F401
            recommender.save(model_save_path, save_format="csv")
            print(f"Saved: {model_save_path}")
        except ImportError:
            recommender.save(model_save_path, save_format="csv")
            print(f"Saved: {model_save_path}")
        except Exception as e:
            print(f"Save failed: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 100)
    print("All stages complete")
    print("=" * 100)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DIN from watch-time CSVs")

    parser.add_argument(
        "--user_data_path",
        type=str,
        default="data/merge/merged_data_1000users.csv",
        help="User-level CSV with seq_* columns",
    )
    parser.add_argument(
        "--items_path",
        type=str,
        default="data/merge/items_10k.csv",
        help="Items CSV",
    )
    parser.add_argument(
        "--cache_path",
        type=str,
        default="recommendersys/training_data_cache.csv",
        help="Optional cache for expanded training rows",
    )

    parser.add_argument(
        "--n_seq_users",
        type=int,
        default=5,
        help="How many seq columns to use (seq0..)",
    )
    parser.add_argument(
        "--min_watch_time",
        type=float,
        default=5.0,
        help="Minimum watch minutes to emit a positive label",
    )
    parser.add_argument(
        "--max_items_per_category",
        type=int,
        default=3,
        help="Max sampled items per watched category",
    )
    parser.add_argument(
        "--max_items_per_seq",
        type=int,
        default=50,
        help="Cap total generated interactions per user per seq",
    )

    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    parser.add_argument("--n_epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--learning_rate", type=float, default=None, help="Unused override hook")

    parser.add_argument(
        "--use_multigpu",
        type=lambda x: (str(x).lower() == "true") if x is not None else None,
        default=None,
        help="Force multi-GPU on/off; None = auto",
    )
    parser.add_argument("--single_gpu", action="store_true", help="Disable DataParallel-style multi-GPU")
    parser.add_argument("--gpu", type=int, default=None, help="CUDA device index")

    parser.add_argument("--seed", type=int, default=None, help="RNG seed")
    parser.add_argument("--save_model", action="store_true", help="Persist weights after training")
    parser.add_argument("--save_path", type=str, default=None, help="Checkpoint prefix path")
    parser.add_argument("--process_name", action="store_true", help="Call setup_process_name()")

    args = parser.parse_args()
    main(args)
