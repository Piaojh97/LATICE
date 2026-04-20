"""
Heuristic category-mix recommender.

Builds per-user category watch-time totals from historical sequences, then outputs a
normalized category distribution for sampling or analysis (with optional smoothing).
"""

import numpy as np
from typing import List, Dict
from collections import defaultdict


class CategoryDistributionRecommender:
    """
    Lightweight recommender that maps a user's past category watch time to a probability vector.
    """

    def __init__(self, n_categories: int = 35):
        """
        Args:
            n_categories: Upper bound on category ids when synthesizing a cold-start prior.
        """
        self.n_categories = n_categories
        self.user_category_history = {}  # {user_id: {category_id: total_watch_time}}

    def fit(self, training_data: List[Dict]):
        """
        Aggregate per-category watch time from the training payload.

        Args:
            training_data: List of dicts, each shaped like::
                {
                    "user_id": user_id,
                    "sequences": [
                        {
                            "five_hour_seq": seq_num,
                            "category_watch_time": {category_id: watch_time},
                            "total_watch_time": total_time,
                        },
                        ...
                    ],
                }
        """
        print(
            f"Fitting category-distribution recommender on "
            f"{len(training_data)} user-level training records …"
        )

        for user_data in training_data:
            user_id = user_data["user_id"]
            sequences = user_data.get("sequences", [])

            category_watch_time = defaultdict(float)

            for seq in sequences:
                cat_watch_time = seq.get("category_watch_time", {})
                for cat_id, watch_time in cat_watch_time.items():
                    category_watch_time[int(cat_id)] += float(watch_time)

            self.user_category_history[user_id] = dict(category_watch_time)

        print(f"Fit complete — stored category histories for {len(self.user_category_history)} users")

    def recommend_category_distribution(
        self,
        user_id: int,
        total_duration: float = 18000.0,  # unused placeholder (seconds); kept for API stability
        user_agent=None,
    ) -> Dict[int, float]:
        """
        Return a category-id → proportion dict for downstream sampling.

        Resolution order:
            1) Live ``user_agent.watched_items`` (optionally blended with persona priors),
            2) Persona ``content_preferences.category_distribution``,
            3) Cached history from ``fit`` / ``incremental_fit``,
            4) A sparse random Dirichlet prior over a small category subset.

        Args:
            user_id: User identifier (used for fallbacks).
            total_duration: Legacy argument; currently unused.
            user_agent: Optional ``UserAgent`` carrying runtime watch history and persona.

        Returns:
            Normalized nonnegative weights that sum to 1 (up to floating-point error).
        """
        # 1) Runtime history on the agent (strongest signal once browsing has started)
        if user_agent is not None and len(user_agent.watched_items) > 0:
            category_watch_time = defaultdict(float)
            for _, cat, watch_time in user_agent.watched_items:
                category_watch_time[cat] += watch_time

            total_watch_time = sum(category_watch_time.values())
            if total_watch_time > 0:
                history_distribution = {
                    cat_id: watch_time / total_watch_time
                    for cat_id, watch_time in category_watch_time.items()
                }

                persona_distribution = None
                if hasattr(user_agent, "persona"):
                    persona = user_agent.persona
                    if "content_preferences" in persona:
                        prefs = persona["content_preferences"]
                        if isinstance(prefs, dict) and "category_distribution" in prefs:
                            persona_dist = prefs["category_distribution"]
                            persona_distribution = {}
                            for cat_id_str, proportion in persona_dist.items():
                                try:
                                    cat_id = int(cat_id_str)
                                    persona_distribution[cat_id] = float(proportion)
                                except (ValueError, TypeError):
                                    continue

                # Blend persona vs. empirical history; trust history more as the buffer grows
                num_watched_items = len(user_agent.watched_items)
                if num_watched_items < 50:
                    persona_weight = 0.70
                    history_weight = 0.30
                elif num_watched_items < 200:
                    persona_weight = 0.30
                    history_weight = 0.70
                else:
                    persona_weight = 0.10
                    history_weight = 0.90

                if persona_distribution:
                    all_categories = set(history_distribution.keys()) | set(persona_distribution.keys())
                    mixed_distribution = {}
                    for cat_id in all_categories:
                        history_prop = history_distribution.get(cat_id, 0.0)
                        persona_prop = persona_distribution.get(cat_id, 0.0)
                        mixed_prop = history_prop * history_weight + persona_prop * persona_weight
                        if mixed_prop > 0:
                            mixed_distribution[cat_id] = mixed_prop

                    # Penalize categories that already dominate cumulative viewing
                    cumulative_proportions = history_distribution.copy()

                    for cat_id, cum_prop in cumulative_proportions.items():
                        if cum_prop > 0.30:
                            if cum_prop <= 0.40:
                                reduction = 0.10
                            elif cum_prop <= 0.50:
                                reduction = 0.20
                            else:
                                reduction = 0.30

                            if cat_id in mixed_distribution:
                                mixed_distribution[cat_id] *= (1 - reduction)

                    total_mixed = sum(mixed_distribution.values())
                    if total_mixed > 0:
                        mixed_distribution = {
                            cat_id: prop / total_mixed for cat_id, prop in mixed_distribution.items()
                        }

                    category_distribution = self._apply_diversity_smoothing(
                        mixed_distribution,
                        target_top3_concentration=0.60,
                        min_category_proportion=0.01,
                    )
                    return category_distribution
                else:
                    constrained_distribution = {}
                    for cat_id, prop in history_distribution.items():
                        if prop > 0.30:
                            if prop <= 0.40:
                                reduction = 0.10
                            elif prop <= 0.50:
                                reduction = 0.20
                            else:
                                reduction = 0.30
                            constrained_distribution[cat_id] = prop * (1 - reduction)
                        else:
                            constrained_distribution[cat_id] = prop

                    total_constrained = sum(constrained_distribution.values())
                    if total_constrained > 0:
                        constrained_distribution = {
                            cat_id: prop / total_constrained
                            for cat_id, prop in constrained_distribution.items()
                        }

                    category_distribution = self._apply_diversity_smoothing(
                        constrained_distribution,
                        target_top3_concentration=0.60,
                        min_category_proportion=0.01,
                    )
                    return category_distribution

        # 2) Persona-only prior (typical cold start before watch history exists)
        if user_agent is not None and hasattr(user_agent, "persona"):
            persona = user_agent.persona
            if "content_preferences" in persona:
                prefs = persona["content_preferences"]
                if isinstance(prefs, dict) and "category_distribution" in prefs:
                    persona_dist = prefs["category_distribution"]
                    category_distribution = {}
                    for cat_id_str, proportion in persona_dist.items():
                        try:
                            cat_id = int(cat_id_str)
                            category_distribution[cat_id] = float(proportion)
                        except (ValueError, TypeError):
                            continue

                    if category_distribution:
                        if 39 in category_distribution and category_distribution[39] > 0.30:
                            excess = category_distribution[39] - 0.30
                            category_distribution[39] = 0.30

                            other_cats = {
                                cat_id: prop for cat_id, prop in category_distribution.items() if cat_id != 39
                            }
                            if len(other_cats) > 0:
                                total_other = sum(other_cats.values())
                                if total_other > 0:
                                    for cat_id in other_cats.keys():
                                        category_distribution[cat_id] += excess * (
                                            other_cats[cat_id] / total_other
                                        )

                            total = sum(category_distribution.values())
                            if total > 0:
                                category_distribution = {
                                    cat_id: prop / total for cat_id, prop in category_distribution.items()
                                }

                        category_distribution = self._apply_diversity_smoothing(
                            category_distribution,
                            target_top3_concentration=0.60,
                            min_category_proportion=0.01,
                        )
                        return category_distribution

        # 3) Offline history table
        if user_id in self.user_category_history:
            category_watch_time = self.user_category_history[user_id]

            total_watch_time = sum(category_watch_time.values())

            if total_watch_time > 0:
                category_distribution = {
                    cat_id: watch_time / total_watch_time
                    for cat_id, watch_time in category_watch_time.items()
                }
                category_distribution = self._apply_diversity_smoothing(
                    category_distribution,
                    target_top3_concentration=0.60,
                    min_category_proportion=0.01,
                )
                return category_distribution

        # 4) Random sparse prior when nothing else is available
        n_selected_categories = np.random.randint(5, 9)
        selected_categories = np.random.choice(
            range(1, self.n_categories + 1),
            size=n_selected_categories,
            replace=False,
        )

        weights = np.random.dirichlet(np.ones(n_selected_categories) * 2)

        category_distribution = {
            int(cat_id): float(weight) for cat_id, weight in zip(selected_categories, weights)
        }

        return category_distribution

    def incremental_fit(self, incremental_data: List[Dict], n_epochs: int = 5):
        """
        Online update: add newly observed category watch time to the running totals.

        Args:
            incremental_data: Same schema as ``fit``.
            n_epochs: Unused; retained for API compatibility with neural trainers.
        """
        for user_data in incremental_data:
            user_id = user_data["user_id"]
            sequences = user_data.get("sequences", [])

            if user_id not in self.user_category_history:
                self.user_category_history[user_id] = defaultdict(float)

            for seq in sequences:
                cat_watch_time = seq.get("category_watch_time", {})
                for cat_id, watch_time in cat_watch_time.items():
                    self.user_category_history[user_id][int(cat_id)] += float(watch_time)

    def _apply_diversity_smoothing(
        self,
        category_distribution: Dict[int, float],
        target_top3_concentration: float = 0.60,
        min_category_proportion: float = 0.01,
    ) -> Dict[int, float]:
        """
        Rebalance mass so the top-3 categories do not exceed ``target_top3_concentration``.

        Args:
            category_distribution: Input mass vector (need not be normalized).
            target_top3_concentration: Desired cap on the sum of the three largest weights.
            min_category_proportion: Floor applied before renormalization.

        Returns:
            Renormalized distribution satisfying the diversity constraints when possible.
        """
        if not category_distribution:
            return category_distribution

        sorted_proportions = sorted(category_distribution.values(), reverse=True)
        current_top3_concentration = sum(sorted_proportions[:3])

        if current_top3_concentration <= target_top3_concentration:
            smoothed = {}
            total = sum(category_distribution.values())
            for cat_id, prop in category_distribution.items():
                smoothed[cat_id] = max(prop, min_category_proportion)

            total_smoothed = sum(smoothed.values())
            if total_smoothed > 0:
                smoothed = {cat_id: prop / total_smoothed for cat_id, prop in smoothed.items()}

            return smoothed

        sorted_categories = sorted(
            category_distribution.items(),
            key=lambda x: x[1],
            reverse=True,
        )

        excess_concentration = current_top3_concentration - target_top3_concentration
        total_weight = sum(category_distribution.values())
        weight_to_redistribute = excess_concentration * total_weight

        top3_categories = sorted_categories[:3]
        top3_total = sum(prop for _, prop in top3_categories)

        smoothed = {}
        for cat_id, prop in sorted_categories:
            if (cat_id, prop) in top3_categories:
                reduction_ratio = weight_to_redistribute / top3_total if top3_total > 0 else 0
                new_prop = prop * (1 - reduction_ratio)
                smoothed[cat_id] = max(new_prop, min_category_proportion)
            else:
                other_total = sum(p for _, p in sorted_categories[3:])
                if other_total > 0:
                    additional_weight = prop / other_total * weight_to_redistribute
                    smoothed[cat_id] = prop + additional_weight
                else:
                    smoothed[cat_id] = prop

        for cat_id in smoothed:
            smoothed[cat_id] = max(smoothed[cat_id], min_category_proportion)

        total_smoothed = sum(smoothed.values())
        if total_smoothed > 0:
            smoothed = {cat_id: prop / total_smoothed for cat_id, prop in smoothed.items()}

        return smoothed
