"""
Item recommender：Recommended items distributed by category
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
import random


class ItemRecommender:
    """
    Item recommender：Recommended items distributed by category
    """
    
    def __init__(
        self,
        items_df: pd.DataFrame,
        item_to_category: Dict[int, int],
        category_distribution: Optional[Dict[int, float]] = None
    ):
        """
        Initialize item recommender
        
        Args:
            items_df: thingDataFrame，Need to includepidList
            item_to_category: thingIDMapping to categories {item_id: category_id}
            category_distribution: Recommended category distribution（{category_id: proportion}）
        """
        self.items_df = items_df
        self.item_to_category = item_to_category
        self.category_distribution = category_distribution or {}
        
        # Group items by category
        self.items_by_category = {}
        for item_id, category_id in item_to_category.items():
            if category_id not in self.items_by_category:
                self.items_by_category[category_id] = []
            self.items_by_category[category_id].append(item_id)
    
    def recommend_items(
        self,
        n_items: int = 10,
        category_distribution: Optional[Dict[int, float]] = None,
        exclude_items: Optional[List[int]] = None,
        cumulative_watch_time: Optional[Dict[int, float]] = None
    ) -> List[Dict]:
        """
        Recommended items
        
        Args:
            n_items: Recommended item quantity
            category_distribution: Category distribution（if forNone，Use initialization distribution）
            exclude_items: Items to excludeIDlist
            cumulative_watch_time: Cumulative viewing time {category_id: watch_time}，Used to calculate cumulative proportion constraints
        
        Returns:
            items: Recommended item list，Each item contains {'item_id': item_id, 'category_id': category_id}
        """
        if category_distribution is None:
            category_distribution = self.category_distribution
        
        if not category_distribution:
            # If no distribution is specified，Evenly recommended
            return self._recommend_uniform(n_items, exclude_items)
        
        # Recommendations based on category distribution
        exclude_set = set(exclude_items) if exclude_items else set()
        recommended_items = []
        
        # Calculate the number of items that should be recommended for each category
        category_quotas = {}
        remaining_quota = n_items
        
        sorted_categories = sorted(
            category_distribution.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Apply diversity constraints：Dynamically adjust the maximum quota of a single category based on the cumulative viewing ratio
        # Basic maximum quota ratio
        base_max_category_quota_ratio = 0.40  # A single category accounts for the most40%（Reduce concentration）
        
        # If there is cumulative viewing data，Dynamically adjust based on cumulative proportion
        if cumulative_watch_time is not None and len(cumulative_watch_time) > 0:
            total_cumulative_time = sum(cumulative_watch_time.values())
            if total_cumulative_time > 0:
                # Calculate the cumulative proportion of each category
                cumulative_proportions = {
                    cat_id: watch_time / total_cumulative_time
                    for cat_id, watch_time in cumulative_watch_time.items()
                }
                
                # Dynamically calculate maximum quota proportion for each category
                dynamic_max_ratios = {}
                for cat_id in category_distribution.keys():
                    cum_prop = cumulative_proportions.get(cat_id, 0.0)
                    
                    # Dynamically adjust based on cumulative proportion：
                    # - Cumulative proportion < 20%: maximum quota40%
                    # - Cumulative proportion 20-30%: maximum quota30%
                    # - Cumulative proportion 30-40%: maximum quota20%
                    # - Cumulative proportion > 40%: maximum quota15%
                    if cum_prop < 0.20:
                        dynamic_max_ratios[cat_id] = base_max_category_quota_ratio
                    elif cum_prop < 0.30:
                        dynamic_max_ratios[cat_id] = 0.30
                    elif cum_prop < 0.40:
                        dynamic_max_ratios[cat_id] = 0.20
                    else:
                        dynamic_max_ratios[cat_id] = 0.15
            else:
                # No cumulative data，Use base value
                dynamic_max_ratios = {cat_id: base_max_category_quota_ratio 
                                     for cat_id in category_distribution.keys()}
        else:
            # No cumulative data，Use base value
            dynamic_max_ratios = {cat_id: base_max_category_quota_ratio 
                                 for cat_id in category_distribution.keys()}
        
        # Apply dynamic maximum quotas per category
        for cat_id, proportion in sorted_categories:
            if remaining_quota <= 0:
                break
            
            # Get the dynamic maximum quota ratio for this category
            max_ratio = dynamic_max_ratios.get(cat_id, base_max_category_quota_ratio)
            max_category_quota = max(1, int(n_items * max_ratio))
            
            quota = max(1, int(n_items * proportion))
            quota = min(quota, remaining_quota, max_category_quota)  # Apply dynamic maximum quota limits
            category_quotas[cat_id] = quota
            remaining_quota -= quota
        
        for cat_id, proportion in sorted_categories:
            if remaining_quota <= 0:
                break
            
            quota = max(1, int(n_items * proportion))
            quota = min(quota, remaining_quota, max_category_quota)  # Apply maximum quota limit
            category_quotas[cat_id] = quota
            remaining_quota -= quota
        
        # If there is any remaining quota，Prorated to all categories（instead of just giving the first）
        if remaining_quota > 0 and sorted_categories:
            # Calculate the sum of remaining weights
            remaining_categories = [
                (cat_id, prop) for cat_id, prop in sorted_categories
                if cat_id not in category_quotas or category_quotas[cat_id] < dynamic_max_ratios.get(cat_id, base_max_category_quota_ratio) * n_items
            ]
            
            if remaining_categories:
                # Prorate remaining quota
                remaining_total_prop = sum(prop for _, prop in remaining_categories)
                for cat_id, prop in remaining_categories:
                    if remaining_quota <= 0:
                        break
                    max_ratio = dynamic_max_ratios.get(cat_id, base_max_category_quota_ratio)
                    max_quota_for_cat = max(1, int(n_items * max_ratio))
                    additional_quota = int(remaining_quota * prop / remaining_total_prop) if remaining_total_prop > 0 else 0
                    additional_quota = min(additional_quota, remaining_quota, max_quota_for_cat - category_quotas.get(cat_id, 0))
                    if additional_quota > 0:
                        category_quotas[cat_id] = category_quotas.get(cat_id, 0) + additional_quota
                        remaining_quota -= additional_quota
            
            # if there is any left，assigned to the first category（but does not exceed the dynamic maximum quota）
            if remaining_quota > 0 and sorted_categories:
                first_cat = sorted_categories[0][0]
                current_quota = category_quotas.get(first_cat, 0)
                max_ratio = dynamic_max_ratios.get(first_cat, base_max_category_quota_ratio)
                max_quota_for_cat = max(1, int(n_items * max_ratio))
                additional = min(remaining_quota, max_quota_for_cat - current_quota)
                if additional > 0:
                    category_quotas[first_cat] = current_quota + additional
                    remaining_quota -= additional
        
        # Randomly select items from each category
        for cat_id, quota in category_quotas.items():
            if cat_id not in self.items_by_category:
                continue
            
            available_items = [
                item_id for item_id in self.items_by_category[cat_id]
                if item_id not in exclude_set
            ]
            
            if len(available_items) == 0:
                continue
            
            # randomly selected
            selected = random.sample(
                available_items,
                min(quota, len(available_items))
            )
            
            for item_id in selected:
                recommended_items.append({
                    'item_id': item_id,
                    'category_id': cat_id
                })
        
        # if not enough，random supplement
        if len(recommended_items) < n_items:
            remaining = n_items - len(recommended_items)
            all_available = [
                item_id for item_id in self.item_to_category.keys()
                if item_id not in exclude_set and item_id not in [r['item_id'] for r in recommended_items]
            ]
            if len(all_available) > 0:
                additional = random.sample(
                    all_available,
                    min(remaining, len(all_available))
                )
                for item_id in additional:
                    recommended_items.append({
                        'item_id': item_id,
                        'category_id': self.item_to_category.get(item_id, 1)
                    })
        
        return recommended_items[:n_items]
    
    def _recommend_uniform(self, n_items: int, exclude_items: Optional[List[int]]) -> List[Dict]:
        """Evenly recommended（When there is no category distribution）"""
        exclude_set = set(exclude_items) if exclude_items else set()
        all_items = [
            item_id for item_id in self.item_to_category.keys()
            if item_id not in exclude_set
        ]
        
        if len(all_items) == 0:
            return []
        
        selected = random.sample(all_items, min(n_items, len(all_items)))
        
        recommended_items = []
        for item_id in selected:
            recommended_items.append({
                'item_id': item_id,
                'category_id': self.item_to_category.get(item_id, 1)
            })
        
        return recommended_items
    
    def get_item_duration(self, item: Dict) -> float:
        """
        Get the viewing time of an item（Second）
        
        Args:
            item: Item information
        
        Returns:
            duration: Watch time（Second），default5minute=300Second
        """
        # Can be based on item type、Categories, etc. set different durations
        # Here temporarily returns a fixed value5minute（300Second）
        return 300.0

