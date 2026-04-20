"""
Recommender training and inspection utilities.

Trains the configured algorithm (see `config.ALGORITHM_MODULE`) on watch-time-derived
interactions, saves checkpoints, and prints a short warm-user recommendation demo.
"""

import numpy as np
import pandas as pd
import os
import torch

from . import setup_device, setup_process_name, load_recommender_class
from .config import (
    ALGORITHM_MODULE,
    ALGORITHM_CLASS,
    MF_CONFIG,
    NCF_CONFIG,
    DeepFM_CONFIG,
    DIN_CONFIG,
    LightGCN_CONFIG,
)
from .data_loader import load_training_data


def load_watch_time_data(
    user_data_path: str = "data/merge/merged_data_1000users.csv",
    items_path: str = "data/merge/items_10k.csv",
    n_seq_users: int = 4,
    min_watch_time: float = 5.0,
    max_items_per_category: int = 3,
    max_items_per_seq: int = 50,
    cache_path: str = "recommendersys/training_data_cache.csv",
):
    """
    Load (or build) the flattened interaction table used for DIN-style training.

    If `cache_path` exists, both interactions and items are read from CSV; otherwise
    `load_training_data` rebuilds interactions and writes them to `cache_path`.

    Args:
        user_data_path: Merged user CSV with seq_* watch-time columns.
        items_path: Item metadata CSV.
        n_seq_users: How many seq blocks (seq0, seq1, …) to expand.
        min_watch_time: Minutes threshold for emitting positives.
        max_items_per_category: Cap on sampled items per watched category.
        max_items_per_seq: Cap on rows generated per user per seq block.
        cache_path: Cache file for expanded `(userId, movieId, label, Timestamp)` rows.

    Returns:
        train_ratings: DataFrame with columns [userId, movieId, label, Timestamp].
        items_df: Item-side DataFrame (same schema as `items_path`).
    """
    if os.path.exists(cache_path):
        try:
            from tqdm import tqdm  # noqa: F401

            print(f"Found cache at {cache_path}; loading…")
            train_ratings = pd.read_csv(cache_path, encoding="utf-8-sig")
            items_df = pd.read_csv(items_path, encoding="utf-8-sig")
            print(f"  Loaded {len(train_ratings):,} interaction rows")
            return train_ratings, items_df
        except Exception as e:
            print(f"  Cache read failed ({e}); regenerating…")

    print("Building training interactions from watch-time columns…")
    train_ratings = load_training_data(
        user_data_path=user_data_path,
        items_path=items_path,
        n_seq_users=n_seq_users,
        min_watch_time=min_watch_time,
        max_items_per_category=max_items_per_category,
        max_items_per_seq=max_items_per_seq,
        save_path=cache_path,
    )

    try:
        from tqdm import tqdm  # noqa: F401

        print("Loading item metadata…")
        items_df = pd.read_csv(items_path, encoding="utf-8-sig")
        print(f"  Loaded {len(items_df):,} items")
    except Exception:
        items_df = pd.read_csv(items_path, encoding="utf-8-sig")

    return train_ratings, items_df


def map_to_rating(score, model_type):
    """
    Map a raw model score to a 1–5 star-style display rating.

    Args:
        score: Raw output (probability in [0, 1] for DIN, logits for MF/LightGCN, etc.).
        model_type: One of ``'DIN'``, ``'MF'``, ``'LightGCN'``, ``'NCF'``, ``'DeepFM'``.

    Returns:
        Float in [1.0, 5.0].
    """
    if model_type in ["NCF", "DeepFM"]:
        return max(1.0, min(5.0, score))
    if model_type == "DIN":
        return score * 4.0 + 1.0
    if model_type in ["MF", "LightGCN"]:
        prob = torch.sigmoid(torch.tensor(score)).item()
        return prob * 4.0 + 1.0
    return max(1.0, min(5.0, score * 4.0 + 1.0))


def predict_rating(recommender, user_id, item_id, model_type):
    """
    Predict a single user–item rating on the 1–5 display scale.

    Args:
        recommender: Fitted model exposing ``predict(user_id, item_id)``.
        user_id: User identifier.
        item_id: Item identifier.
        model_type: Algorithm label (see ``map_to_rating``).

    Returns:
        Scalar rating in [1, 5].
    """
    raw_score = recommender.predict(user_id, item_id)
    return map_to_rating(raw_score, model_type)


def recommend_with_ratings(
    recommender, user_id, n_recommendations, exclude_rated, user_ratings, model_type
):
    """
    Top-N recommendations with scores mapped to the 1–5 display scale.

    Args:
        recommender: Fitted recommender implementing ``recommend``.
        user_id: User id.
        n_recommendations: List length.
        exclude_rated: Whether to mask items already seen in ``user_ratings``.
        user_ratings: Historical rows for this user (same schema as training table).
        model_type: Algorithm label.

    Returns:
        List of ``(movie_id, predicted_rating_1_to_5)``.
    """
    raw_recommendations = recommender.recommend(
        user_id,
        n_recommendations=n_recommendations,
        exclude_rated=exclude_rated,
        user_ratings=user_ratings,
    )

    return [
        (movie_id, map_to_rating(score, model_type))
        for movie_id, score in raw_recommendations
    ]


def select_warm_users(train_df, n_users=5):
    """
    Pick users with the most training rows (simple “active user” heuristic).

    Args:
        train_df: Interaction DataFrame with a ``userId`` column.
        n_users: How many ids to return.

    Returns:
        List of user ids.
    """
    user_counts = train_df["userId"].value_counts()
    return user_counts.head(n_users).index.tolist()


def display_user_recommendations(
    recommender, movies_df, all_ratings, user_id, model_type, n_recommendations=5
):
    """
    Pretty-print historical top ratings and model top-N for one user.

    Args:
        recommender: Fitted recommender.
        movies_df: Item metadata (expects ``movieId``, ``Title``, ``Genres`` when present).
        all_ratings: Full rating / interaction table.
        user_id: User to inspect.
        model_type: Passed through to ``recommend_with_ratings``.
        n_recommendations: Length of the recommendation list.
    """
    print(f"\nUser {user_id}")
    print("-" * 100)

    user_ratings = all_ratings[all_ratings["userId"] == user_id].sort_values(
        "Rating", ascending=False
    )
    user_rated_dict = dict(zip(user_ratings["movieId"], user_ratings["Rating"]))

    print("Top-5 items by historical rating:")
    for rank, (_, row) in enumerate(user_ratings.head(5).iterrows(), 1):
        movie_info = movies_df[movies_df["movieId"] == row["movieId"]]
        if not movie_info.empty:
            title = movie_info.iloc[0]["Title"]
            genres = movie_info.iloc[0]["Genres"]
            rating = row["Rating"]
            print(f"  {rank}. {title} | genres: {genres} | rating: {rating:.1f}")
        else:
            print(f"  {rank}. movieId {row['movieId']} | rating: {row['Rating']:.1f}")

    recommendations = recommend_with_ratings(
        recommender,
        user_id,
        n_recommendations=n_recommendations,
        exclude_rated=False,
        user_ratings=user_ratings,
        model_type=model_type,
    )

    print("\nTop-5 items by predicted score:")
    for rank, (movie_id, predicted_rating) in enumerate(recommendations, 1):
        movie_info = movies_df[movies_df["movieId"] == movie_id]
        if not movie_info.empty:
            title = movie_info.iloc[0]["Title"]
            genres = movie_info.iloc[0]["Genres"]
            if movie_id in user_rated_dict:
                actual = user_rated_dict[movie_id]
                print(
                    f"  {rank}. {title} | genres: {genres} | pred: {predicted_rating:.2f} "
                    f"| [seen] actual: {actual:.1f}"
                )
            else:
                print(f"  {rank}. {title} | genres: {genres} | pred: {predicted_rating:.2f}")
        else:
            if movie_id in user_rated_dict:
                actual = user_rated_dict[movie_id]
                print(
                    f"  {rank}. movieId {movie_id} | pred: {predicted_rating:.2f} "
                    f"| [seen] actual: {actual:.1f}"
                )
            else:
                print(f"  {rank}. movieId {movie_id} | pred: {predicted_rating:.2f}")


def create_recommender(RecommenderClass, device):
    """
    Instantiate the recommender class declared in config.

    Args:
        RecommenderClass: Class object returned by ``load_recommender_class``.
        device: ``torch.device`` for GPU/CPU training.

    Returns:
        Tuple ``(recommender, model_type)`` where ``model_type`` is the short algorithm name.
    """
    model_type = ALGORITHM_MODULE.split(".")[-1]

    if model_type == "MF":
        recommender = RecommenderClass(
            n_latent_factors=MF_CONFIG["n_latent_factors"],
            learning_rate=MF_CONFIG["learning_rate"],
            reg_param=MF_CONFIG["reg_param"],
            n_iterations=MF_CONFIG["n_iterations"],
            device=device,
        )
    elif model_type == "NCF":
        recommender = RecommenderClass(
            embedding_dim=NCF_CONFIG["embedding_dim"],
            mlp_layers=NCF_CONFIG["mlp_layers"],
            learning_rate=NCF_CONFIG["learning_rate"],
            batch_size=NCF_CONFIG["batch_size"],
            n_epochs=NCF_CONFIG["n_epochs"],
            device=device,
        )
    elif model_type == "DeepFM":
        recommender = RecommenderClass(
            embedding_dim=DeepFM_CONFIG["embedding_dim"],
            deep_layers=DeepFM_CONFIG["deep_layers"],
            learning_rate=DeepFM_CONFIG["learning_rate"],
            batch_size=DeepFM_CONFIG["batch_size"],
            n_epochs=DeepFM_CONFIG["n_epochs"],
            drop_rate=DeepFM_CONFIG["drop_rate"],
            device=device,
        )
    elif model_type == "DIN":
        recommender = RecommenderClass(
            embedding_dim=DIN_CONFIG["embedding_dim"],
            hidden_units=DIN_CONFIG["hidden_units"],
            learning_rate=DIN_CONFIG["learning_rate"],
            batch_size=DIN_CONFIG["batch_size"],
            n_epochs=DIN_CONFIG["n_epochs"],
            max_history_len=DIN_CONFIG["max_history_len"],
            device=device,
        )
    elif model_type == "LightGCN":
        recommender = RecommenderClass(
            embedding_dim=LightGCN_CONFIG["embedding_dim"],
            n_layers=LightGCN_CONFIG["n_layers"],
            learning_rate=LightGCN_CONFIG["learning_rate"],
            reg=LightGCN_CONFIG["reg"],
            n_epochs=LightGCN_CONFIG["n_epochs"],
            batch_size=LightGCN_CONFIG["batch_size"],
            device=device,
        )
    else:
        recommender = RecommenderClass()

    return recommender, model_type


def main():
    """Train on watch-time-derived rows, save a checkpoint, and print a short recommendation demo."""

    print("=" * 100)
    print(f"Recommender training — {ALGORITHM_MODULE.split('.')[-1]} ({ALGORITHM_CLASS})")
    print("=" * 100)

    setup_process_name()
    device = setup_device()
    RecommenderClass = load_recommender_class()

    print("\nLoading watch-time supervision…")
    train_df, items_df = load_watch_time_data(
        user_data_path="data/merge/merged_data_1000users.csv",
        items_path="data/merge/items_10k.csv",
        n_seq_users=4,
        min_watch_time=5.0,
        max_items_per_category=3,
        max_items_per_seq=50,
        cache_path="recommendersys/training_data_cache.csv",
    )
    valid_df = pd.DataFrame(columns=train_df.columns)
    test_df = pd.DataFrame(columns=train_df.columns)
    full_df = train_df.copy()
    movies_df = pd.DataFrame({"movieId": items_df["pid"].unique()})

    print("\n" + "=" * 100)
    print("Initializing model")
    print("=" * 100)
    recommender, model_type = create_recommender(RecommenderClass, device)

    print("\n" + "=" * 100)
    print("Fitting")
    print("=" * 100)

    if model_type == "DIN":
        recommender.fit(train_df, full_df=full_df, use_multigpu=None)
    elif model_type == "LightGCN":
        recommender.fit(train_df, full_df=full_df)
    elif model_type == "MF":
        recommender.fit(train_df, full_df=full_df)
    else:
        raise ValueError(f"{model_type} is not wired for watch-time training in this script")

    print("\n" + "=" * 100)
    print("Training finished")
    print("=" * 100)

    model_save_path = "recommendersys/din_model_watch_time"
    print(f"\nSaving checkpoint to {model_save_path} …")
    try:
        recommender.save(model_save_path, save_format="csv")
        print("Save complete")
    except Exception as e:
        print(f"Save failed: {e}")
        import traceback

        traceback.print_exc()

    warm_users = select_warm_users(train_df, n_users=5)
    print(f"\nDemo users (top {len(warm_users)} by interaction count): {warm_users}")

    print("\n" + "=" * 100)
    print("Quick recommendation demo")
    print("=" * 100)

    all_ratings = train_df.copy()

    for user_id in warm_users:
        print(f"\nUser {user_id}")
        print("-" * 100)
        recommendations = recommend_with_ratings(
            recommender,
            user_id,
            n_recommendations=10,
            exclude_rated=True,
            user_ratings=all_ratings[all_ratings["userId"] == user_id],
            model_type=model_type,
        )
        print("Top-10 (exclude rated):")
        for rank, (item_id, predicted_rating) in enumerate(recommendations, 1):
            print(f"  {rank}. item {item_id} | pred score: {predicted_rating:.4f}")

    print("\n" + "=" * 100)
    print("Done")
    print("=" * 100)


if __name__ == "__main__":
    main()
