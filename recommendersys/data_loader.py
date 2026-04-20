"""
Build DIN-style training rows from per-user watch-time columns.
"""

import pandas as pd
import numpy as np
import os
import sys
from typing import List, Dict, Tuple, Optional, Union
from collections import defaultdict

# Default level_1_id range when metadata does not enumerate categories
VIDEO_TYPES = list(range(1, 41))


def load_user_watch_data(user_data_path: str, n_seq_users: int = 5) -> pd.DataFrame:
    """Load merged user CSV (seq*_ columns)."""
    print(f"Loading users: {user_data_path}")
    df = pd.read_csv(user_data_path, encoding="utf-8-sig")
    print(f"  rows: {len(df)}")
    return df


def load_items_data(items_path: str) -> pd.DataFrame:
    """Load item metadata CSV."""
    print(f"Loading items: {items_path}")
    df = pd.read_csv(items_path, encoding="utf-8-sig")
    print(f"  rows: {len(df)}")
    return df


def build_category_to_items(items_df: pd.DataFrame) -> Dict[int, np.ndarray]:
    """
    Map category id -> ndarray of pids.

    Prefers `category_id`, then `sv3_category`, then `level_1_id`.
    """
    category_to_items = defaultdict(list)

    category_col = None
    if "category_id" in items_df.columns:
        category_col = "category_id"
    elif "sv3_category" in items_df.columns:
        category_col = "sv3_category"
    elif "level_1_id" in items_df.columns:
        category_col = "level_1_id"

    if category_col is None:
        print(
            "Warning: items_df missing 'category_id', 'sv3_category', and 'level_1_id'; "
            "returning empty mapping."
        )
        return {}

    pids = items_df["pid"].astype(int).values
    raw_category_ids = items_df[category_col].astype(int).values

    valid_mask = (raw_category_ids >= 1) & (raw_category_ids <= 40)
    category_ids = raw_category_ids[valid_mask]
    pids = pids[valid_mask]

    for pid, cat_id in zip(pids, category_ids):
        category_to_items[cat_id].append(pid)

    category_to_items = {
        cat_id: np.array(items, dtype=np.int64) for cat_id, items in category_to_items.items()
    }

    print(f"Built category map: {len(category_to_items)} categories (column={category_col})")
    for cat_id, items in sorted(category_to_items.items()):
        print(f"  category {cat_id}: {len(items)} items")

    return category_to_items


def extract_seq_watch_times(df: pd.DataFrame, user_id: str, seq_num: int) -> Dict[int, float]:
    """Return {category_id: minutes} for one user row and seq index."""
    user_row = df[df["user_id"] == user_id]
    if user_row.empty:
        return {}

    user_row = user_row.iloc[0]
    watch_times: Dict[int, float] = {}

    for cat_id in VIDEO_TYPES:
        col_name = f"seq{seq_num}_{cat_id}_num"
        if col_name in user_row:
            watch_time = user_row[col_name]
            if pd.notna(watch_time) and watch_time > 0:
                watch_times[cat_id] = float(watch_time)

    return watch_times


def convert_watch_time_to_interactions(
    user_id: str,
    watch_times: Dict[int, float],
    category_to_items: Dict[int, np.ndarray],
    min_watch_time: float = 5.0,
    max_items_per_category: int = 3,
    max_items_per_seq: int = 50,
) -> List[Tuple[str, int, int, int]]:
    """
    Sample pseudo interactions from watch-time totals.

    Returns:
        List of (user_id, item_pid, label, category_id).
    """
    interactions: List[Tuple[str, int, int, int]] = []

    sorted_categories = sorted(watch_times.items(), key=lambda x: x[1], reverse=True)

    total_possible_time = 300.0
    rng = np.random.RandomState(hash(user_id) % (2**32))

    for category_id, watch_time in sorted_categories:
        if watch_time < min_watch_time:
            continue

        if len(interactions) >= max_items_per_seq:
            break

        items = category_to_items.get(category_id, None)
        if items is None or len(items) == 0:
            continue

        time_ratio = watch_time / total_possible_time
        base_items = max(1, min(max_items_per_category, int(time_ratio * 5)))
        n_items = min(base_items, len(items), max_items_per_category)

        remaining_slots = max_items_per_seq - len(interactions)
        n_items = min(n_items, remaining_slots)

        if n_items <= 0:
            break

        sampled_items = rng.choice(items, size=n_items, replace=False)

        label = 1 if watch_time >= min_watch_time else 0

        for item_pid in sampled_items:
            interactions.append((user_id, int(item_pid), label, category_id))

    return interactions


def generate_training_data(
    user_df: pd.DataFrame,
    items_df: pd.DataFrame,
    n_seq_users: int = 5,
    min_watch_time: float = 5.0,
    max_items_per_category: int = 3,
    max_items_per_seq: int = 50,
) -> pd.DataFrame:
    """Vectorized-friendly loop that emits a long-format training table."""
    print("\nBuilding training rows...")
    print(f"  seq columns: first {n_seq_users} blocks")
    print(f"  min watch minutes: {min_watch_time}")
    print(f"  max items / category: {max_items_per_category}")
    print(f"  max items / seq: {max_items_per_seq}")

    category_to_items = build_category_to_items(items_df)

    all_seq_cols = [col for col in user_df.columns if col.startswith("seq") and col.endswith("_num")]
    all_categories = set()
    for col in all_seq_cols:
        parts = col.split("_")
        if len(parts) >= 2:
            try:
                cat_id = int(parts[-2])
                all_categories.add(cat_id)
            except ValueError:
                pass

    if len(all_categories) == 0:
        video_types = list(range(1, 41))
    else:
        video_types = sorted(all_categories)

    seq_cols_dict = {}
    for seq_num in range(n_seq_users):
        seq_cols_dict[seq_num] = {cat_id: f"seq{seq_num}_{cat_id}_num" for cat_id in video_types}

    all_interactions: List[Tuple[str, int, int, int]] = []

    print(f"\nScanning {len(user_df)} users...")
    try:
        from tqdm import tqdm

        user_iterator = tqdm(enumerate(user_df["user_id"].astype(str).values), total=len(user_df), desc="users")
    except ImportError:
        user_iterator = enumerate(user_df["user_id"].astype(str).values)

    for idx, user_id in user_iterator:
        user_row = user_df.iloc[idx]

        for seq_num in range(n_seq_users):
            watch_times: Dict[int, float] = {}
            seq_cols = seq_cols_dict[seq_num]

            for cat_id, col_name in seq_cols.items():
                if col_name in user_row:
                    watch_time = user_row[col_name]
                    if pd.notna(watch_time) and watch_time > 0:
                        watch_times[cat_id] = float(watch_time)

            if not watch_times:
                continue

            interactions = convert_watch_time_to_interactions(
                user_id=user_id,
                watch_times=watch_times,
                category_to_items=category_to_items,
                min_watch_time=min_watch_time,
                max_items_per_category=max_items_per_category,
                max_items_per_seq=max_items_per_seq,
            )

            interactions_with_timestamp = [
                (uid, item_id, label, seq_num * 1000 + cat_id)
                for uid, item_id, label, cat_id in interactions
            ]

            all_interactions.extend(interactions_with_timestamp)

    if all_interactions:
        training_df = pd.DataFrame(all_interactions, columns=["userId", "movieId", "label", "Timestamp"])
        training_df["userId"] = training_df["userId"].astype(str)
        training_df["movieId"] = training_df["movieId"].astype(int)
        training_df["label"] = training_df["label"].astype(int)
        training_df["Timestamp"] = training_df["Timestamp"].astype(int)
    else:
        training_df = pd.DataFrame(columns=["userId", "movieId", "label", "Timestamp"])

    print("\nDone:")
    print(f"  rows: {len(training_df)}")
    if len(training_df) > 0:
        print(f"  positives: {(training_df['label'] == 1).sum()}")
        print(f"  negatives: {(training_df['label'] == 0).sum()}")
        print(f"  unique users: {training_df['userId'].nunique()}")
        print(f"  unique items: {training_df['movieId'].nunique()}")

    return training_df


def load_training_data(
    user_data_path: str = "data/merge/merged_data_1000users.csv",
    items_path: str = "data/merge/items_10k.csv",
    n_seq_users: int = 5,
    min_watch_time: float = 5.0,
    max_items_per_category: int = 3,
    max_items_per_seq: int = 50,
    save_path: Optional[str] = None,
) -> pd.DataFrame:
    """End-to-end helper: load CSVs, build rows, optionally persist."""
    user_df = load_user_watch_data(user_data_path, n_seq_users)
    items_df = load_items_data(items_path)

    training_df = generate_training_data(
        user_df=user_df,
        items_df=items_df,
        n_seq_users=n_seq_users,
        min_watch_time=min_watch_time,
        max_items_per_category=max_items_per_category,
        max_items_per_seq=max_items_per_seq,
    )

    if save_path:
        print(f"\nWriting: {save_path}")
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        training_df.to_csv(save_path, index=False, encoding="utf-8-sig")
        print("  saved")

    return training_df


if __name__ == "__main__":
    training_data = load_training_data(
        user_data_path="data/merge/merged_data_1000users.csv",
        items_path="data/merge/items_10k.csv",
        n_seq_users=5,
        min_watch_time=5.0,
        max_items_per_category=50,
        save_path="recommendersys/training_data.csv",
    )
    print("\nPreview:")
    print(training_data.head(10))
