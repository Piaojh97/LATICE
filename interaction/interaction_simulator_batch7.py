"""
Batch interaction simulator：Dramatically improve performance using batch recommendations and batch decisions
Batch recommendations for all users at once，Then batch process user decisions
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
import time
import json
import os
from collections import defaultdict

from agent.user_agent import UserAgent
from interaction.item_recommender import ItemRecommender

# Try importing a parallel decision function
try:
    from agent.user_agent_parallel import batch_decide_clicks_ray, batch_decide_clicks_parallel_rule_based
    PARALLEL_DECISION_AVAILABLE = True
    PARALLEL_RULE_DECISION_AVAILABLE = True
except ImportError:
    PARALLEL_DECISION_AVAILABLE = False
    PARALLEL_RULE_DECISION_AVAILABLE = False
    print("warn: Unable to import parallel decision function，Sequential decision making will be used")
    try:
        from agent.user_agent_parallel import batch_decide_clicks_parallel_rule_based
        PARALLEL_RULE_DECISION_AVAILABLE = True
    except ImportError:
        PARALLEL_RULE_DECISION_AVAILABLE = False


class BatchInteractionSimulator7:
    """
    Batch interaction simulator class：Use batch recommendations and batch decisions
    Dramatically improve performance，Suitable for large-scale user simulation（1000+user）
    """
    
    def __init__(self, recommender, items_df: pd.DataFrame, 
                 user_agents: List[UserAgent],
                 target_watch_time: float = 300.0,
                 training_data: Optional[List[Dict]] = None,
                 use_parallel_decision: bool = False,
                 n_workers: int = 64,
                 round_num: int = 1,
                 output_dir: Optional[str] = None,
                 ):
        """
        Initialize the batch interaction simulator
        
        Args:
            recommender: Well-trained recommendation system（DINRecommender），Must supportrecommend_batchmethod
            items_df: thingDataFrame，Need to includepidandlevel_1_idList
            user_agents: userAgentlist
            target_watch_time: Target watch time（minute），default300minute（5Hour）
            round_num: Current round number（Used to determine whether it is the first round，default1）
            output_dir: Output directory（for saving/Load the first round recommendation list，defaultNone）
            training_data: Training data list，for trainingCategoryDistributionRecommender
            use_parallel_decision: Whether to use parallel decision making（Ray），defaultFalse
            n_workers: Number of parallel worker processes（default64）
        """
        self.recommender = recommender
        self.items_df = items_df
        self.user_agents = user_agents
        self.target_watch_time = target_watch_time
        self.use_parallel_decision = use_parallel_decision and PARALLEL_DECISION_AVAILABLE
        self.n_workers = n_workers
        self.round_num = round_num
        self.output_dir = output_dir
        
        # Set up all usersAgentthe current round of
        # Set multiple possible property names at the same time，to be compatible with different attribute names used in rule files
        for agent in user_agents:
            agent.current_round = round_num
            agent.interaction_round = round_num
            # Compatible with current_round_num rules（as rules "3030725246"）
            agent.current_round_num = round_num
            # Compatible with _current_round rules（as rules "3467460455"）
            agent._current_round = round_num
        
        # Build itemsIDMapping to categories
        # critical fix：priority useDINmodelitem_category_map，If it does not exist then start fromitems_dfbuild
        self.item_to_category = self._build_item_category_map()
        
        # ifDINThe model hasitem_category_map，use it first（Ensure category mapping consistency）
        if hasattr(recommender, 'item_category_map') and recommender.item_category_map is not None:
            # mergeDINModel's class mapping（higher priority）
            din_category_map = recommender.item_category_map
            # Make sure all items are usedDINModel's class mapping
            for item_id, category_id in din_category_map.items():
                # Supports integer and string typeskey
                if isinstance(item_id, str):
                    item_id_int = int(item_id)
                    self.item_to_category[item_id_int] = category_id
                else:
                    self.item_to_category[item_id] = category_id
                    self.item_to_category[str(item_id)] = category_id  # Also supports stringskey
            
            print(f"Already usedDINModel's class mapping（Include {len(din_category_map)} items，{len(set(din_category_map.values()))} categories）")
        
        # Build userIDarriveUserAgentmapping
        self.user_agent_map = {agent.user_id: agent for agent in user_agents}
        
        # Count among all users m_ratio The minimum and maximum values ​​of（for exploring strategies andcocoonConvert）
        m_ratios = []
        for agent in user_agents:
            persona = getattr(agent, "persona", {})
            m_ratio = persona.get('m_ratio', 0.5)
            m_ratios.append(m_ratio)
        self.min_m_ratio = min(m_ratios) if m_ratios else 0.5
        self.max_m_ratio = max(m_ratios) if m_ratios else 1.0
        print(f"  among all users m_ratio minimum value: {self.min_m_ratio:.4f}, maximum value: {self.max_m_ratio:.4f}")
        
        # Interaction record
        self.interaction_records = []
        
        # Failed user list（Used to record users who cannot compile during the first round of interaction）
        self.failed_users = set()
        
        # categoryactivityvalue（Calculated after each round of simulation）
        self.category_activity = {}
        # categorypotentialvalue（Calculated after each round of simulation）
        self.category_potential = {}
        
        if self.use_parallel_decision:
            print(f"[OK] Enable parallel decision-making（Ray，{n_workers}work processes）")
        else:
            if use_parallel_decision and not PARALLEL_DECISION_AVAILABLE:
                print("[WARNING] Parallel decision making is not available，Sequential decision making will be used")
    
    def _build_item_category_map(self) -> Dict[int, int]:
        """
        Build itemsIDMapping to categories（Use categories directly from item dataID，No mapping required）
        
        Returns:
            {item_id: category_id}
        """
        item_to_category = {}
        
        # Determine categoryIDList（priority usecategory_id，If not then usesv3_category，If there is no more, uselevel_1_id）
        category_col = None
        if 'category_id' in self.items_df.columns:
            category_col = 'category_id'
        elif 'sv3_category' in self.items_df.columns:
            category_col = 'sv3_category'
        elif 'level_1_id' in self.items_df.columns:
            category_col = 'level_1_id'
        
        if category_col is None:
            print("warn: thingDataFrameNot found in'category_id', 'sv3_category'or'level_1_id'List，Default category will be used1")
            for _, row in self.items_df.iterrows():
                item_id = int(row['pid'])
                item_to_category[item_id] = 1  # Default category1
            return item_to_category

        for _, row in self.items_df.iterrows():
            try:
                item_id = int(row['pid'])
                # deal withNaNvalue：If the category value isNaN，Use default categories
                category_val = row[category_col]
                if pd.isna(category_val):
                    item_to_category[item_id] = 6  # Default category6
                    continue
                
                # Try converting to integer
                try:
                    category_id = int(category_val)
                except (ValueError, TypeError):
                    item_to_category[item_id] = 6  # Conversion failed，Use default categories6
                    continue
                
                # Verification categoryIDIs there1-39within range
                if 1 <= category_id <= 39:
                    item_to_category[item_id] = category_id
                else:
                    # if categoryIDinvalid，Use default categories6
                    item_to_category[item_id] = 6
            except (ValueError, TypeError, KeyError) as e:
                # If any errors occur（likepiddoes not exist、Type conversion failure, etc.），Use default categories
                try:
                    item_id = int(row['pid'])
                    item_to_category[item_id] = 6  # Default category6
                except:
                    # If evenpidCan't get it，skip this line
                    continue
        
        return item_to_category
    
    def _ensure_no_consecutive_same_category(self, recommendations, recent_categories, window_size=5):
        """
        Rearrange recommended list，ensure continuitywindow_sizeAvoid duplication of similar content in items
        
        Args:
            recommendations: Recommended list，The format is [(item_id, score), ...]
            recent_categories: List of item categories recently recommended by users（recentwindow_sizeindivual）
            window_size: window size，default5
        
        Returns:
            Recommended list after rearrangement
        """
        if len(recommendations) == 0:
            return []
        
        # Copy recommendation list，Avoid modifying the original list
        remaining_items = list(recommendations)
        reordered_recommendations = []
        current_window_categories = list(recent_categories)  # List of categories for the current window
        
        while len(remaining_items) > 0:
            # Find the next item to add（Do not duplicate categories in the current window）
            found = False
            
            # First try to find items with non-duplicate categories
            for i, (item_id, score) in enumerate(remaining_items):
                item_category = self.item_to_category.get(item_id, 1)
                
                # Check current window（recentwindow_sizeindivual）Does the category already exist in
                if item_category not in current_window_categories:
                    # can be added
                    reordered_recommendations.append((item_id, score))
                    remaining_items.pop(i)
                    
                    # update window：Add new category，Remove oldest category
                    current_window_categories.append(item_category)
                    if len(current_window_categories) > window_size:
                        current_window_categories.pop(0)
                    
                    found = True
                    break
            
            # If no unique categories are found，Choose the item with the highest score（Allow duplicates，But try to keep it diverse）
            if not found:
                # Sort by score，Choose the one with the highest score
                remaining_items.sort(key=lambda x: x[1], reverse=True)
                item_id, score = remaining_items.pop(0)
                item_category = self.item_to_category.get(item_id, 1)
                
                reordered_recommendations.append((item_id, score))
                
                # update window
                current_window_categories.append(item_category)
                if len(current_window_categories) > window_size:
                    current_window_categories.pop(0)
        
        return reordered_recommendations
    
    def _get_user_watched_items_from_history(self, user_id) -> set:
        """
        Get all viewed items from user history of recommendation systemID（Across rounds）
        """
        watched_items = set()
        user_history = getattr(self.recommender, "user_history", None)
        index_item_map = getattr(self.recommender, "index_item_map", None)
        
        if user_history is not None and index_item_map is not None and user_id in user_history:
            history_indices = user_history.get(user_id, [])
            for item_idx in history_indices:
                if item_idx in index_item_map:
                    item_id = index_item_map[item_idx]
                    watched_items.add(item_id)
        return watched_items
    
    def _get_user_category_preferences(self, user_agent: UserAgent) -> Dict[int, float]:
        """
        Get the user's category preference distribution（Based on historical viewing time）
        """
        category_watch_time: Dict[int, float] = {}
        total_watch_time = 0.0
        
        for item_tuple in getattr(user_agent, "watched_items", []):
            if len(item_tuple) >= 3:
                _, category, watch_time = item_tuple[0], item_tuple[1], item_tuple[2]
                category_watch_time[category] = category_watch_time.get(category, 0.0) + float(watch_time)
                total_watch_time += float(watch_time)
        
        if total_watch_time == 0:
            return {}
        
        return {cat: wt / total_watch_time for cat, wt in category_watch_time.items()}
    
    def _identify_core_preference_categories(
        self,
        user_agent: UserAgent,
        n_core: int = 3
    ) -> Tuple[Dict[int, float], Dict[int, float]]:
        """
        Identify users’ core preference categories and exploration categories
        
        【repair】Avoid over-reliance on single-cycle history，Introduce smoothing mechanism：
        1. If there is only a single round of history，Reduce the weight of core preference categories
        2. Limit the maximum share of a single core preference category
        3. Ensure core preference categories are not overly concentrated
        """
        category_preferences = self._get_user_category_preferences(user_agent)
        
        if len(category_preferences) == 0:
            return {}, {}
        
        # 【repair】Check historical data volume，If there is only a single round of history，Apply smoothing
        watched_items = getattr(user_agent, "watched_items", [])
        total_watch_time = sum(item[2] for item in watched_items if len(item) >= 3)
        
        # If the total watch time is less than the target time1.5times（It means that there may be only one round of history），Apply smoothing
        is_single_round_history = total_watch_time < self.target_watch_time * 1.5
        
        sorted_categories = sorted(
            category_preferences.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        core_categories: Dict[int, float] = {}
        cumulative_proportion = 0.0
        
        # 【repair】If there is only a single round of history，Reduce concentration in core preference categories
        max_cumulative_proportion = 0.5 if is_single_round_history else 0.7
        max_single_category_proportion = 0.3 if is_single_round_history else 0.5
        
        for cat_id, prop in sorted_categories:
            # 【repair】Limit the maximum proportion of a single category
            adjusted_prop = min(prop, max_single_category_proportion)
            
            if len(core_categories) < n_core and cumulative_proportion < max_cumulative_proportion:
                core_categories[cat_id] = adjusted_prop
                cumulative_proportion += adjusted_prop
            else:
                break
        
        # 【repair】If the sum of core category weights is less than the threshold，renormalization，Make sure not to over-concentrate
        if len(core_categories) > 0:
            total_core_weight = sum(core_categories.values())
            if total_core_weight > max_cumulative_proportion:
                # Normalize to target scale
                scale_factor = max_cumulative_proportion / total_core_weight
                core_categories = {cat: prop * scale_factor for cat, prop in core_categories.items()}
        
        exploration_categories = {
            cat_id: prop
            for cat_id, prop in sorted_categories
            if cat_id not in core_categories
        }
        
        return core_categories, exploration_categories
    
    def _limit_recommendations_by_category_diversity(
        self,
        recommendations: List[Tuple[int, float]],
        user_agent: UserAgent,
        core_ratio: float = 0.50,
        exploration_ratio: float = 0.30,
        n_core_categories: int = 3,
        min_items_per_category: int = 3
    ) -> List[Tuple[int, float]]:
        """
        Limit recommendation list based on category diversity，Implement core preferences + Exploring a balancing strategy
        （and parallel Version logical alignment）
        """
        if len(recommendations) == 0:
            return []
        
        # Recommendations grouped by category
        recommendations_by_category: Dict[int, List[Tuple[int, float]]] = {}
        for item_id, score in recommendations:
            category = self.item_to_category.get(item_id, 1)
            recommendations_by_category.setdefault(category, []).append((item_id, score))
        
        # Get the user's core preference categories and exploration categories
        core_categories, exploration_categories = self._identify_core_preference_categories(
            user_agent, n_core=n_core_categories
        )
        
        total_items = len(recommendations)
        limited_recommendations: List[Tuple[int, float]] = []
        
        # If there is no preference history（new user），priority use persona Category distribution of
        if len(core_categories) == 0:
            persona = getattr(user_agent, "persona", None)
            if isinstance(persona, dict) and "content_preferences" in persona:
                prefs = persona["content_preferences"]
                if isinstance(prefs, dict) and "category_distribution" in prefs:
                    persona_dist = prefs["category_distribution"]
                    try:
                        sorted_persona = sorted(
                            persona_dist.items(),
                            key=lambda x: float(x[1]),
                            reverse=True
                        )[:n_core_categories]
                        if len(sorted_persona) > 0:
                            core_categories = {int(cat): float(prop) for cat, prop in sorted_persona}
                            total_core_weight = sum(core_categories.values())
                            if total_core_weight > 0:
                                core_categories = {
                                    cat: w / total_core_weight for cat, w in core_categories.items()
                                }
                            
                            exploration_categories = {
                                cat: 1.0 / len(recommendations_by_category)
                                for cat in recommendations_by_category.keys()
                                if cat not in core_categories
                            }
                    except (ValueError, TypeError, KeyError):
                        pass
            
            # if persona Not available，Sorted using recommendation score Top category
            if len(core_categories) == 0 and len(recommendations_by_category) > 0:
                category_max_scores = {
                    cat: max(s[1] for s in items)
                    for cat, items in recommendations_by_category.items()
                }
                sorted_categories = sorted(
                    category_max_scores.items(),
                    key=lambda x: x[1],
                    reverse=True
                )[:n_core_categories]
                
                if len(sorted_categories) > 0:
                    core_categories = {cat: 1.0 / len(sorted_categories) for cat, _ in sorted_categories}
                    exploration_categories = {
                        cat: 1.0 / len(recommendations_by_category)
                        for cat in recommendations_by_category.keys()
                        if cat not in core_categories
                    }
        
        # 【repair】Maximum proportion limit for a single category：If there is only a single round of history，Lower the limit further
        watched_items = getattr(user_agent, "watched_items", [])
        total_watch_time = sum(item[2] for item in watched_items if len(item) >= 3)
        is_single_round_history = total_watch_time < self.target_watch_time * 1.5
        
        # If there is only a single round of history，The maximum proportion of a single category ranges from40%down to30%
        max_category_quota_ratio = 0.30 if is_single_round_history else 0.40
        max_category_quota = max(1, int(total_items * max_category_quota_ratio))
        
        # 【repair】If there is only a single round of history，Reduce the proportion of core preference categories
        adjusted_core_ratio = 0.35 if is_single_round_history else core_ratio
        adjusted_exploration_ratio = 0.45 if is_single_round_history else exploration_ratio
        
        # 1. core preference categories
        n_core_items = int(total_items * adjusted_core_ratio)
        if len(core_categories) > 0:
            total_core_preference = sum(core_categories.values())
            for category, preference in core_categories.items():
                if category in recommendations_by_category:
                    category_items = (
                        int(n_core_items * preference / total_core_preference)
                        if total_core_preference > 0 else 0
                    )
                    category_items = max(min_items_per_category, category_items)
                    category_items = min(category_items, max_category_quota)
                    
                    items = sorted(
                        recommendations_by_category[category],
                        key=lambda x: x[1],
                        reverse=True
                    )
                    limited_recommendations.extend(items[:category_items])
        
        # 2. Explore categories（Use adjusted scale）
        n_exploration_items = int(total_items * adjusted_exploration_ratio)
        if len(exploration_categories) > 0 and n_exploration_items > 0:
            n_exploration_categories = min(10, max(5, len(exploration_categories)))
            sorted_exploration = sorted(
                exploration_categories.items(),
                key=lambda x: x[1],
                reverse=True
            )[:n_exploration_categories]
            
            exploration_items_pool: List[Tuple[int, float]] = []
            items_per_exploration_category = max(1, n_exploration_items // n_exploration_categories)
            
            for category, _ in sorted_exploration:
                if category in recommendations_by_category:
                    items = sorted(
                        recommendations_by_category[category],
                        key=lambda x: x[1],
                        reverse=True
                    )
                    n_items_for_category = min(items_per_exploration_category, len(items), 10)
                    exploration_items_pool.extend(items[:n_items_for_category])
            
            exploration_items_pool.sort(key=lambda x: x[1], reverse=True)
            limited_recommendations.extend(exploration_items_pool[:n_exploration_items])
        
        # 3. If there are still places left，Replenish from all categories（But accept40%limit）
        remaining_slots = total_items - len(limited_recommendations)
        if remaining_slots > 0:
            added_items = {item_id for item_id, _ in limited_recommendations}
            category_counts: Dict[int, int] = {}
            for item_id, _ in limited_recommendations:
                cat = self.item_to_category.get(item_id, 1)
                category_counts[cat] = category_counts.get(cat, 0) + 1
            
            all_remaining_items: List[Tuple[int, float]] = []
            for category, items in recommendations_by_category.items():
                current_count = category_counts.get(category, 0)
                max_allowed = max_category_quota - current_count
                if max_allowed > 0:
                    added_for_cat = 0
                    for item_id, score in items:
                        if item_id not in added_items:
                            all_remaining_items.append((item_id, score))
                            added_for_cat += 1
                            if added_for_cat >= max_allowed:
                                break
            
            all_remaining_items.sort(key=lambda x: x[1], reverse=True)
            limited_recommendations.extend(all_remaining_items[:remaining_slots])
        
        # final inspection：Ensure that a single category does not exceed40%
        final_category_counts: Dict[int, int] = {}
        for item_id, _ in limited_recommendations:
            cat = self.item_to_category.get(item_id, 1)
            final_category_counts[cat] = final_category_counts.get(cat, 0) + 1
        
        for cat, count in final_category_counts.items():
            if count > max_category_quota:
                items_to_remove = []
                for i, (item_id, _) in enumerate(limited_recommendations):
                    if self.item_to_category.get(item_id, 1) == cat:
                        items_to_remove.append(i)
                        if len(items_to_remove) >= (count - max_category_quota):
                            break
                for i in reversed(items_to_remove):
                    limited_recommendations.pop(i)
        
        limited_recommendations.sort(key=lambda x: x[1], reverse=True)
        return limited_recommendations
    
    def _add_random_items_to_recommendations(
        self,
        recommendations: List[Tuple[int, float]],
        all_watched_items: set,
        ratio_random: float = 0.2
    ) -> List[Tuple[int, float]]:
        """
        Add random items to recommended list（about80%Preference + 20%random），Ensure random items cover more categories
        （and parallel Version logical alignment，remove explicit recommender rely）
        """
        if len(recommendations) == 0:
            return []
        
        import random
        
        n_preference = len(recommendations)
        n_random = int(n_preference * ratio_random / (1 - ratio_random))
        if n_random == 0:
            return recommendations
        
        recommendation_item_ids = {item_id for item_id, _ in recommendations}
        current_categories = {
            self.item_to_category.get(item_id, 1) for item_id, _ in recommendations
        }
        
        all_item_ids = set(self.item_to_category.keys())
        available_items = all_item_ids - all_watched_items - recommendation_item_ids
        if len(available_items) == 0:
            return recommendations
        
        available_by_category: Dict[int, List[int]] = {}
        all_categories = set()
        for item_id in available_items:
            cat = self.item_to_category.get(item_id, 1)
            all_categories.add(cat)
            available_by_category.setdefault(cat, []).append(item_id)
        
        random_recommendations: List[Tuple[int, float]] = []
        categories_to_explore = list(all_categories - current_categories)
        categories_to_explore.extend(list(current_categories))
        
        items_per_category = (
            max(1, n_random // len(categories_to_explore))
            if len(categories_to_explore) > 0 else 0
        )
        remaining_random_slots = n_random
        
        for cat in categories_to_explore:
            if remaining_random_slots <= 0:
                break
            if cat in available_by_category and len(available_by_category[cat]) > 0:
                n_select = min(items_per_category, len(available_by_category[cat]), remaining_random_slots)
                selected = random.sample(available_by_category[cat], n_select)
                for item_id in selected:
                    random_recommendations.append((item_id, random.uniform(0.3, 0.5)))
                    available_by_category[cat].remove(item_id)
                    recommendation_item_ids.add(item_id)
                remaining_random_slots -= n_select
        
        if remaining_random_slots > 0:
            remaining_available = [
                item_id
                for items in available_by_category.values()
                for item_id in items
            ]
            if len(remaining_available) > 0:
                n_additional = min(remaining_random_slots, len(remaining_available))
                additional_selected = random.sample(remaining_available, n_additional)
                for item_id in additional_selected:
                    random_recommendations.append((item_id, random.uniform(0.3, 0.5)))
        
        final_recommendations = recommendations + random_recommendations
        final_recommendations.sort(key=lambda x: x[1], reverse=True)
        return final_recommendations
    
    def _postprocess_recommendations(
        self,
        uid,
        raw_recommendations: List[Tuple[int, float]],
        user_agent: UserAgent,
        user_processed_items: Dict[int, set],
        user_recent_categories: Dict[int, List[int]],
        core_ratio: float = 0.50,
        exploration_ratio: float = 0.30,
        random_ratio: float = 0.20,
        K: Optional[int] = None
    ) -> List[Tuple[int, float]]:
        """
        Category distribution adjustment strategy：Classified processing based on user age and round
        - 51under the age of：only usebatch0logical rearrangement（category diversity、Random exploration、Continuous deduplication）
        - 51years and above：
          * first round：usebatch5simple strategy（WillTop10Proportion category30%Quota allocated tobottom10category）
          * Second round and beyond：usebatch7complex strategies（WillTop10Proportion category30%The quota is allocated to based onpotentialvalue selection category）
        
        Args:
            uid: userID
            raw_recommendations: Candidate list C（Ranked from high to low by scores calculated by the recommendation system，bring rel(i)）
            user_agent: userAgent
            user_processed_items: Collection of items processed by the user
            user_recent_categories: List of item categories recently recommended by users
            core_ratio: Proportion of core categories（default0.50，batch0rule）
            exploration_ratio: Explore category share（default0.30，batch0rule）
            random_ratio: Proportion of random items（default0.20，batch0rule）
            K: Output length（if forNone，useraw_recommendationslength）
        
        Returns:
            Processed recommendation list，The length isK
        """
        if not raw_recommendations:
            return []
        
        # Determine output lengthK
        if K is None:
            K = len(raw_recommendations)
        K = min(K, len(raw_recommendations))
        
        # 【step0】Apply first batch0 basic rules：category diversity + Random exploration + Continuous deduplication
        # History viewed（Across rounds） + This round has been processed（View or reject）
        historical_watched = self._get_user_watched_items_from_history(uid)
        all_watched_items = historical_watched | user_processed_items.get(uid, set())
        
        # 1) Category diversity constraints
        recommendations = self._limit_recommendations_by_category_diversity(
            raw_recommendations,
            user_agent=user_agent,
            core_ratio=core_ratio,
            exploration_ratio=exploration_ratio,
            n_core_categories=3,
            min_items_per_category=3
        )
        
        # 2) Added random exploration items
        recommendations = self._add_random_items_to_recommendations(
            recommendations,
            all_watched_items=all_watched_items,
            ratio_random=random_ratio
        )
        
        # 3) limit contiguous5Duplicates of the same type in recommendations
        recommendations = self._ensure_no_consecutive_same_category(
            recommendations,
            recent_categories=user_recent_categories.get(uid, []),
            window_size=5
        )
        
        # Truncated toKindivual（batch0The result after rule processing）
        recommendations = recommendations[:K]
        
        # 【step1】Get user information，Determine whether a category distribution adjustment strategy needs to be applied
        persona = getattr(user_agent, "persona", {})
        age = persona.get('age', 30)
        
        # 51Users under the age of 10 can only usebatch0logical rearrangement
        if age < 51:
            return recommendations[:K]
        
        # 51Users over the age of：Apply category distribution adjustment strategy
        # 【step2】calculatebatch0The proportion of different categories in the recommendation list
        category_counts: Dict[int, int] = {}
        category_items: Dict[int, List[Tuple[int, float]]] = {}
        
        for item_id, score in recommendations:
            category = self.item_to_category.get(item_id, 1)
            category_counts[category] = category_counts.get(category, 0) + 1
            if category not in category_items:
                category_items[category] = []
            category_items[category].append((item_id, score))
        
        total_items = len(recommendations)
        if total_items == 0:
            return recommendations[:K]
        
        # Calculate the proportion of each category
        category_proportions = {
            cat: count / total_items 
            for cat, count in category_counts.items()
        }
        
        # 【step3】find outTop10Proportion Category and Replacement Category
        sorted_categories = sorted(
            category_proportions.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Top10Proportion category（from high to low）
        top10_categories = [cat for cat, _ in sorted_categories[:10]]
        
        # If the total number of categories is less than10indivual，then use all categories
        if len(sorted_categories) < 10:
            top10_categories = [cat for cat, _ in sorted_categories]
        
        # 【judgment strategy】First round of usebatch5simple strategy（bottom10category），Second round and later usebatch7complex strategies（based onpotential）
        category_potential = getattr(self, 'category_potential', {})
        is_first_round = (self.round_num == 1) or (len(category_potential) == 0)
        
        if is_first_round:
            # 【first round strategy】usebatch5simple strategy：usebottom10category（The smallest proportion10categories）
            # reciprocal10categories（from low to high，That is, the smallest proportion10indivual）
            bottom10_categories = [cat for cat, _ in sorted_categories[-10:]]
            
            # If the total number of categories is less than10indivual，then use all categories
            if len(sorted_categories) < 10:
                bottom10_categories = [cat for cat, _ in sorted_categories]
            
            # Build replacement mapping：eachTopCategory corresponds to abottomcategory
            replacement_target_categories = []
            for i in range(min(len(top10_categories), len(bottom10_categories))):
                replacement_target_categories.append(bottom10_categories[i])
        else:
            # 【Strategies for the second round and beyond】usebatch7complex strategies：based onpotentialvalue
            # Find out excepttop10Out of category，potentiallower value（activityHigher and less recommended）oftop10category
            # Get all categoriespotentialvalue（If not present use a very large value）
            
            # excludetop10category，Get remaining categories
            remaining_categories = set(category_proportions.keys()) - set(top10_categories)
            
            # Calculate the remaining categoriespotentialvalue and sort
            remaining_category_potential = []
            for cat in remaining_categories:
                potential = category_potential.get(cat, 999999)  # if notpotentialvalue，Use very large values
                remaining_category_potential.append((cat, potential))
            
            # according topotentialSort from low to high（potentialThe lower the value, the better）
            remaining_category_potential.sort(key=lambda x: x[1], reverse=False)
            
            # choosepotentiallowest valuetop10category（if insufficient10indivual，then use all）
            potential_top10_categories = [cat for cat, _ in remaining_category_potential[:10]]
            
            # If there are not enough categories left10indivual，Use all remaining categories
            if len(potential_top10_categories) < 10:
                potential_top10_categories = [cat for cat, _ in remaining_category_potential]
            
            # Build replacement mapping：Total recommendationtop1correspondpotentialNo.10，top2correspondpotentialNo.9，...
            # Right now：top10_categories[i] correspond potential_top10_categories[-(i+1)]
            replacement_target_categories = []
            for i in range(min(len(top10_categories), len(potential_top10_categories))):
                # top1correspondpotentialNo.10（penultimate1indivual），top2correspondpotentialNo.9（penultimate2indivual）...
                target_idx = len(potential_top10_categories) - 1 - i
                if target_idx >= 0:
                    replacement_target_categories.append(potential_top10_categories[target_idx])
                else:
                    # ifpotentialNot enough categories，usepotentiallowest category
                    replacement_target_categories.append(potential_top10_categories[0] if potential_top10_categories else top10_categories[i])
        
        # 【step4】Calculate the number of items that need to be replaced
        # WillTop10Proportion category30%The list quota is allocated topotentiallower valuetop10category
        replacement_ratio = 0.30
        
        # Calculate eachTopCategory number of items to be replaced
        top_category_replacements: Dict[int, int] = {}
        for i, top_cat in enumerate(top10_categories):
            if top_cat in category_counts:
                # Calculate the number of replacements needed for this category（30%）
                original_count = category_counts[top_cat]
                replace_count = max(1, int(original_count * replacement_ratio))
                # Make sure you don't exceed the actual number of items you have for that category
                replace_count = min(replace_count, original_count)
                top_category_replacements[top_cat] = replace_count
        
        # 【step5】Draw the corresponding item from the entire item poolpotentialLower value category items
        # first，fromraw_recommendationsGroup items by category in（used to get scores）
        raw_items_by_category: Dict[int, List[Tuple[int, float]]] = {}
        for item_id, score in raw_recommendations:
            category = self.item_to_category.get(item_id, 1)
            if category not in raw_items_by_category:
                raw_items_by_category[category] = []
            raw_items_by_category[category].append((item_id, score))
        
        # Then，Group all items by category from the entire item pool
        # Get all itemsID（fromitem_to_categoryMapping）
        all_items_by_category: Dict[int, List[int]] = {}
        for item_id, category in self.item_to_category.items():
            if category not in all_items_by_category:
                all_items_by_category[category] = []
            all_items_by_category[category].append(item_id)
        
        # Build replacement mapping：eachTopCategory corresponds to apotentialCategory with lower value
        replacement_mapping: Dict[int, int] = {}
        for i, top_cat in enumerate(top10_categories):
            if i < len(replacement_target_categories):
                replacement_mapping[top_cat] = replacement_target_categories[i]
        
        # for eachTopCategory Prepare list of items to be replaced（Sort by score from low to high，Prioritize replacement of low-scoring items）
        top_category_items_to_replace: Dict[int, List[Tuple[int, float]]] = {}
        for top_cat in top10_categories:
            if top_cat in category_items:
                items = category_items[top_cat]
                # Sort by score from low to high，Prioritize replacement of low-scoring items
                items_sorted = sorted(items, key=lambda x: x[1])
                replace_count = top_category_replacements.get(top_cat, 0)
                top_category_items_to_replace[top_cat] = items_sorted[:replace_count]
        
        # Build replacement item mapping：eachTopcategory -> Corresponding replacement item list
        # Find from the entire item poolpotentialItems of lower value category，priority useraw_recommendationsItems with points
        replacement_items_by_top_cat: Dict[int, List[Tuple[int, float]]] = {}
        # The record is already inrecommendationsItems inID（These are to be replaced，should not be excluded）
        items_to_be_replaced_ids = set()
        for items_list in top_category_items_to_replace.values():
            items_to_be_replaced_ids.update(item_id for item_id, _ in items_list)
        
        # Get the items the user has viewed（These should be excluded）
        historical_watched = self._get_user_watched_items_from_history(uid)
        all_watched_items = historical_watched | user_processed_items.get(uid, set())
        
        for top_cat, target_cat in replacement_mapping.items():
            replace_count = top_category_replacements.get(top_cat, 0)
            if replace_count > 0:
                replacement_items = []
                
                # Strategy：Prioritize finding this item from the entire item poolpotentialItems of lower value category
                # 1. First fromraw_recommendationsFind in（There are points，higher quality）
                if target_cat in raw_items_by_category:
                    available_from_raw = [
                        (item_id, score) 
                        for item_id, score in raw_items_by_category[target_cat]
                        if item_id not in all_watched_items  # Exclude only watched
                        and item_id not in items_to_be_replaced_ids  # Exclude items from being replaced（avoid replacing yourself）
                    ]
                    available_from_raw.sort(key=lambda x: x[1], reverse=True)
                    replacement_items.extend(available_from_raw[:replace_count])
                
                # 2. if not enough，Find it from the entire item poolpotentialItems of lower value category（Use default score or start fromraw_recommendationsFind the score）
                if len(replacement_items) < replace_count and target_cat in all_items_by_category:
                    needed = replace_count - len(replacement_items)
                    replacement_item_ids = {item_id for item_id, _ in replacement_items}
                    available_from_all = [
                        item_id 
                        for item_id in all_items_by_category[target_cat]
                        if item_id not in all_watched_items 
                        and item_id not in replacement_item_ids
                        and item_id not in items_to_be_replaced_ids  # Exclude items from being replaced
                    ]
                    
                    # Assign points to these items：Prioritize fromraw_recommendationsFind the score，Otherwise use default score0.5
                    for item_id in available_from_all[:needed]:
                        # try to start fromraw_recommendationsThe score for finding the item in
                        score = 0.5  # Default score
                        for rid, rscore in raw_recommendations:
                            if rid == item_id:
                                score = rscore
                                break
                        replacement_items.append((item_id, score))
                
                replacement_items_by_top_cat[top_cat] = replacement_items[:replace_count]
        
        # 【step6】Perform replacement：Traverserecommendations，forTopCategory of items，If it is to be replaced，then replace
        final_recommendations = []
        replacement_counters: Dict[int, int] = {cat: 0 for cat in top10_categories}
        
        for item_id, score in recommendations:
            category = self.item_to_category.get(item_id, 1)
            
            # If the category isTopCategory and replacement amount
            if category in top_category_replacements:
                items_to_replace = top_category_items_to_replace.get(category, [])
                replacement_list = replacement_items_by_top_cat.get(category, [])
                counter = replacement_counters.get(category, 0)
                
                # Check if the current item is in the list to be replaced（Check onlyitem_id）
                items_to_replace_ids = {item_id for item_id, _ in items_to_replace}
                if item_id in items_to_replace_ids:
                    # If replacement items are available，Use replacement items
                    if counter < len(replacement_list):
                        final_recommendations.append(replacement_list[counter])
                        replacement_counters[category] += 1
                    else:
                        # If there are no more replacement items，Keep original items（This shouldn't happen，but for safety）
                        final_recommendations.append((item_id, score))
                else:
                    # Not in replacement list，Keep original items
                    final_recommendations.append((item_id, score))
            else:
                # noTopcategory，Keep original items
                final_recommendations.append((item_id, score))
        
        # Truncated toKindivual
        final_recommendations = final_recommendations[:K]
        
        # 【step7】Keep continuous deduplication constraints after rearrangement，Make sure the final list satisfies"5consecutive items without duplicate categories"
        final_recommendations = self._ensure_no_consecutive_same_category(
            final_recommendations,
            recent_categories=user_recent_categories.get(uid, []),
            window_size=5
        )
        
        # Truncated again toKindivual（Because the length may change after rearrangement）
        final_recommendations = final_recommendations[:K]
        
        return final_recommendations
    
    def _postprocess_recommendations_batch(
        self,
        user_ids: List[int],
        batch_raw_recommendations: Dict[int, List[Tuple[int, float]]],
        user_processed_items: Dict[int, set],
        user_recent_categories: Dict[int, List[int]],
        core_ratio: float = 0.50,
        exploration_ratio: float = 0.30,
        random_ratio: float = 0.20,
        K: Optional[int] = None,
        **kwargs
    ) -> Dict[int, List[Tuple[int, float]]]:
        """
        Batch post-processing recommendation list：After calculating the initial recommendation list in batches，First classify users
        - 51under the age of：Execute onlybatch0rearrange
        - 51years and above：implementbatch0 + batch7Category distribution adjustment strategy（based onpotentialvalue）
        
        Args:
            user_ids: userIDlist
            batch_raw_recommendations: Batch original recommendation results {uid: [(item_id, score), ...]}
            user_processed_items: Collection of items processed by the user
            user_recent_categories: List of item categories recently recommended by users
            core_ratio: Proportion of core categories
            exploration_ratio: Explore category share
            random_ratio: Proportion of random items
            K: Output length
            **kwargs: Other parameters（Passed to individual user handling methods）
        
        Returns:
            Processed recommendation list {uid: [(item_id, score), ...]}
        """
        # Batch processing results
        batch_processed = {}
        
        # 【step1】First classify users：Group by age
        users_under_51 = []
        users_51_plus = []
        
        for uid in user_ids:
            user_agent = self.user_agent_map.get(uid)
            if user_agent is None:
                continue
            
            persona = getattr(user_agent, "persona", {})
            age = persona.get('age', 30)
            
            if age < 51:
                users_under_51.append(uid)
            else:
                users_51_plus.append(uid)
        
        print(f"  [User classification] 51under the age of: {len(users_under_51)} users, 51years and above: {len(users_51_plus)} users")
        
        # 【step2】51Users under the age of：Execute onlybatch0rearrange
        if users_under_51:
            try:
                from tqdm import tqdm
                if len(users_under_51) > 50:
                    user_iterator = tqdm(users_under_51, desc="Post-processing(51under the age of)", unit="user", leave=False)
                else:
                    user_iterator = users_under_51
            except ImportError:
                user_iterator = users_under_51
            
            for uid in user_iterator:
                raw_recs = batch_raw_recommendations.get(uid, [])
                if not raw_recs:
                    batch_processed[uid] = []
                    continue
                
                user_agent = self.user_agent_map.get(uid)
                if user_agent is None:
                    batch_processed[uid] = []
                    continue
                
                # only applybatch0logic
                processed = self._postprocess_recommendations_batch0_only(
                    uid=uid,
                    raw_recommendations=raw_recs,
                    user_agent=user_agent,
                    user_processed_items=user_processed_items,
                    user_recent_categories=user_recent_categories,
                    core_ratio=core_ratio,
                    exploration_ratio=exploration_ratio,
                    random_ratio=random_ratio,
                    K=K if K is not None else len(raw_recs)
                )
                batch_processed[uid] = processed
        
        # 【step3】51Users over the age of：implementbatch0 + batch7Category distribution adjustment strategy（based onpotentialvalue）
        if users_51_plus:
            try:
                from tqdm import tqdm
                if len(users_51_plus) > 50:
                    user_iterator = tqdm(users_51_plus, desc="Post-processing(51years and above)", unit="user", leave=False)
                else:
                    user_iterator = users_51_plus
            except ImportError:
                user_iterator = users_51_plus
            
            for uid in user_iterator:
                raw_recs = batch_raw_recommendations.get(uid, [])
                if not raw_recs:
                    batch_processed[uid] = []
                    continue
                
                user_agent = self.user_agent_map.get(uid)
                if user_agent is None:
                    batch_processed[uid] = []
                    continue
                
                # applicationbatch0 + batch7Category distribution adjustment strategy（based onpotentialvalue）
                processed = self._postprocess_recommendations(
                    uid=uid,
                    raw_recommendations=raw_recs,
                    user_agent=user_agent,
                    user_processed_items=user_processed_items,
                    user_recent_categories=user_recent_categories,
                    core_ratio=core_ratio,
                    exploration_ratio=exploration_ratio,
                    random_ratio=random_ratio,
                    K=K if K is not None else len(raw_recs),
                    **kwargs
                )
                batch_processed[uid] = processed
        
        return batch_processed
    
    def _postprocess_recommendations_batch0_only(
        self,
        uid,
        raw_recommendations: List[Tuple[int, float]],
        user_agent: UserAgent,
        user_processed_items: Dict[int, set],
        user_recent_categories: Dict[int, List[int]],
        core_ratio: float = 0.50,
        exploration_ratio: float = 0.30,
        random_ratio: float = 0.20,
        K: Optional[int] = None
    ) -> List[Tuple[int, float]]:
        """
        Apply onlybatch0logical post-processing（category diversity + Random exploration + Continuous deduplication）
        
        used for51Users under the age of，Execute onlybatch0Rearrange logic。
        """
        if not raw_recommendations:
            return []
        
        # Determine output lengthK
        if K is None:
            K = len(raw_recommendations)
        K = min(K, len(raw_recommendations))
        
        # History viewed（Across rounds） + This round has been processed（View or reject）
        historical_watched = self._get_user_watched_items_from_history(uid)
        all_watched_items = historical_watched | user_processed_items.get(uid, set())
        
        # 1) Category diversity constraints
        recommendations = self._limit_recommendations_by_category_diversity(
            raw_recommendations,
            user_agent=user_agent,
            core_ratio=core_ratio,
            exploration_ratio=exploration_ratio,
            n_core_categories=3,
            min_items_per_category=3
        )
        
        # 2) Added random exploration items
        recommendations = self._add_random_items_to_recommendations(
            recommendations,
            all_watched_items=all_watched_items,
            ratio_random=random_ratio
        )
        
        # 3) limit contiguous5Duplicates of the same type in recommendations
        recommendations = self._ensure_no_consecutive_same_category(
            recommendations,
            recent_categories=user_recent_categories.get(uid, []),
            window_size=5
        )
        
        # Truncated toKindivual
        recommendations = recommendations[:K]
        
        return recommendations
    
    def _process_decision_result(self, round_num, uid, user_agent, item_id, category_id, 
                                 predicted_score, click, user_watched_items, 
                                 round_records, pending_history_updates, user_finished):
        """
        Process the results of a single decision（Extract into independent methods for reuse）
        
        Args:
            round_num: round number
            uid: userID
            user_agent: userAgent
            item_id: thingID
            category_id: categoryID
            predicted_score: predicted score
            click: Whether to click
            user_watched_items: The user has viewed the item collection
            round_records: List of interaction records for this round
            pending_history_updates: List of history records to be updated
            user_finished: User completion status dictionary
        """
        # Record interaction
        record = {
            'round': round_num,
            'user_id': uid,
            'item_id': item_id,
            'item_category': category_id,
            'predicted_score': predicted_score,
            'watched': click,
            'watch_time': 0.0,
            'cumulative_watch_time': user_agent.total_watched_time,
            'timestamp': time.time()
        }
        round_records.append(record)
        
        if click:
            # If click，Record viewing time
            duration_seconds = 300.0  # default5minute = 300Second
            duration_minutes = duration_seconds / 60.0
            
            # Users decide how long to watch
            watch, watch_time_minutes = user_agent.decide_watch(
                item_id=item_id,
                item_category=category_id,
                predicted_score=predicted_score,
                item_duration=duration_minutes
            )
            
            if watch:
                # Update user status
                user_agent.total_watched_time += watch_time_minutes
                # make sure item_id is an integer type
                item_id_int = int(item_id) if not isinstance(item_id, int) else item_id
                user_agent.watched_items.append((item_id_int, category_id, watch_time_minutes))
                user_agent.current_category_watch_time[category_id] = \
                    user_agent.current_category_watch_time.get(category_id, 0.0) + watch_time_minutes
                
                # Update record
                record['watch_time'] = watch_time_minutes * 60.0  # Convert to seconds
                record['cumulative_watch_time'] = user_agent.total_watched_time
                
                # Mark as watched
                user_watched_items[uid].add(item_id)
                
                # 【optimization】Collect interactions that need to update history，Delay batch updates
                pending_history_updates.append({
                    'userId': uid,
                    'movieId': item_id,
                    'label': 1,
                    'Timestamp': int(time.time())
                })
                
                # Check if target duration is reached
                if user_agent.total_watched_time >= self.target_watch_time:
                    user_finished[uid] = True
        else:
            # Items rejected by the user are also marked as processed，Avoid repeated recommendations in the next batch
            # Notice：Although calledwatched_items，but actually used to exclude all processed items
            user_watched_items[uid].add(item_id)
    
    def simulate_all_users_batch(
        self, 
        n_recommendations_per_round: int = 10,
        batch_size: int = 1000,
        pre_generate_size: int = 400,
        regenerate_threshold: int = 100
    ) -> List[Dict]:
        """
        Simulate all user interactions in batches（Dramatically improve performance，Optimized version）
        
        【new logic】Generate a recommendation list once for each user at the beginning of each round（For example400candidates），
        inside this round，The user only clicks from top to bottom based on this static recommendation list./Watch the decision，
        Until the user’s cumulative viewing time in this round reaches target_watch_time（For example300minute）or the list is exhausted。
        if400I’ve finished reading them all and I haven’t reached the point yet.300min，Then put all the unfulfilled300minusers together to batch generate new400Recommended list。
        There will be no internal updates this round DIN of user_history and mem0，Only updates once after the entire round is over。
        
        Args:
            n_recommendations_per_round: Recommended number of items per round（Deprecated，Keep compatibility）
            max_rounds: Maximum number of rounds（Prevent infinite loops）
            batch_size: Batch size when recommending in batches（How many users to handle at one time）
            pre_generate_size: Recommendation list size generated at the start of each round（default400）
            regenerate_threshold: Deprecated，Keep compatibility
        
        Returns:
            List of interaction records for all users
        """
        print(f"\nStart batch simulation {len(self.user_agents)} user interaction（Optimized version：Generate a recommendation list every round）...")
        print(f"batch size: {batch_size} user/batch")
        print(f"Target watch time: {self.target_watch_time} minute")
        print(f"Initial recommendation list size for each round: {pre_generate_size} thing/user")
        print(f"Optimization strategy: Generate a recommendation list once for each user at the beginning of each round")
        print(f"         if{pre_generate_size}I’ve finished reading them all and I haven’t reached the point yet.{self.target_watch_time}min，")
        print(f"         Then put all the unfulfilled{self.target_watch_time}minusers together to batch generate new{pre_generate_size}Recommended list")
        
        # Recording start time
        start_time = time.time()
        
        # Reset all user status（Temporary status of this round），but don't touch DIN / mem0 cross-round history
        for agent in self.user_agents:
            agent.reset_state()
        
        all_records = []
        # Get all usersID
        all_user_ids = [agent.user_id for agent in self.user_agents]
        
        # Keep track of each user's most recently recommended item categories（Used to avoid duplication of consecutive similar content）
        user_recent_categories = {uid: [] for uid in all_user_ids}
        
        # Keep track of the items each user has dealt with this round（View or reject），
        # Only used to avoid repeated recommendations in the same round，Won't write back DIN history
        user_processed_items = {uid: set() for uid in all_user_ids}
        
        # 【This round】Generate recommendation lists for all users at once（static list）
        # Try loading a saved recommendation list（Support any round）
        user_recommendation_queues = {}
        current_round = self.round_num
        saved_recommendations_path = None
        loaded_from_cache = False
        
        if self.output_dir:
            # Save original recommendation list（without post-processing）file path（Support any round）
            saved_raw_recommendations_path = os.path.join(self.output_dir, f'round_{current_round}_raw_recommendations.json')
            print(f"\n[Check the original saved recommendation list] Check path: {saved_raw_recommendations_path}")
            print(f"  Output directory: {self.output_dir}")
            print(f"  Does the file exist?: {os.path.exists(saved_raw_recommendations_path)}")
            if os.path.exists(saved_raw_recommendations_path):
                file_size = os.path.getsize(saved_raw_recommendations_path)
                print(f"  file size: {file_size:,} bytes")
                print(f"\n[Load the original saved recommendation list] Found the saved {current_round} Round original recommendation list: {saved_raw_recommendations_path}")
                try:
                    with open(saved_raw_recommendations_path, 'r', encoding='utf-8') as f:
                        saved_data = json.load(f)
                    # Convert format：fromJSONConvert format to recommendation list format
                    # saved_dataFormat: {user_id: [[item_id, score], ...]}（Original recommendation list，without post-processing）
                    # Create userIDmapping：Supports both string and integer types
                    all_user_ids_set = set(all_user_ids)
                    all_user_ids_str_set = {str(uid) for uid in all_user_ids}
                    
                    loaded_raw_recs = {}  # Stores the loaded original recommendation list
                    
                    for uid_str, recs in saved_data.items():
                        # Try multiple ways to match usersID
                        uid_matched = None
                        
                        # method1: Match string directly
                        if uid_str in all_user_ids_str_set:
                            # Find the corresponding integerID
                            for uid in all_user_ids:
                                if str(uid) == uid_str:
                                    uid_matched = uid
                                    break
                        # method2: Match after converting to integer
                        elif uid_str.isdigit():
                            uid_int = int(uid_str)
                            if uid_int in all_user_ids_set:
                                uid_matched = uid_int
                        
                        if uid_matched is not None:
                            loaded_raw_recs[uid_matched] = recs
                    
                    # 【step1】First classify all users
                    loaded_user_ids = list(loaded_raw_recs.keys())
                    if loaded_user_ids:
                        print(f"  loaded {len(loaded_user_ids)} original recommendation list of users，Start post-processing...")
                        
                        loaded_users_under_51 = []
                        loaded_users_51_plus = []
                        
                        for uid in loaded_user_ids:
                            user_agent = self.user_agent_map.get(uid)
                            if user_agent is None:
                                continue
                            
                            persona = getattr(user_agent, "persona", {})
                            age = persona.get('age', 30)
                            
                            if age < 51:
                                loaded_users_under_51.append(uid)
                            else:
                                loaded_users_51_plus.append(uid)
                        
                        # 【step2】right51Users under the age of：bybatch0Reorder serial post-processing（Add progress bar display）
                        if loaded_users_under_51:
                            try:
                                from tqdm import tqdm
                                user_iterator = tqdm(loaded_users_under_51, desc="Post-processing(51under the age of-batch0)", unit="user", leave=False)
                            except ImportError:
                                user_iterator = loaded_users_under_51
                            
                            for uid in user_iterator:
                                raw_recs = loaded_raw_recs.get(uid, [])
                                if not raw_recs:
                                    user_recommendation_queues[uid] = []
                                    continue
                                
                                user_agent = self.user_agent_map.get(uid)
                                if user_agent is None:
                                    user_recommendation_queues[uid] = []
                                    continue
                                
                                # Execute onlybatch0rearrange
                                processed = self._postprocess_recommendations_batch0_only(
                                    uid=uid,
                                    raw_recommendations=raw_recs,
                                    user_agent=user_agent,
                                    user_processed_items=user_processed_items,
                                    user_recent_categories=user_recent_categories,
                                    K=pre_generate_size
                                )
                                user_recommendation_queues[uid] = processed
                        
                        # 【step3】right51Users over the age of：bybatch0+batch7Reorder serial post-processing（Add progress bar display）
                        if loaded_users_51_plus:
                            try:
                                from tqdm import tqdm
                                user_iterator = tqdm(loaded_users_51_plus, desc="Post-processing(51years and above-batch0+batch7)", unit="user", leave=False)
                            except ImportError:
                                user_iterator = loaded_users_51_plus
                            
                            for uid in user_iterator:
                                raw_recs = loaded_raw_recs.get(uid, [])
                                if not raw_recs:
                                    user_recommendation_queues[uid] = []
                                    continue
                                
                                user_agent = self.user_agent_map.get(uid)
                                if user_agent is None:
                                    user_recommendation_queues[uid] = []
                                    continue
                                
                                # implementbatch0 + batch7Category distribution adjustment strategy（based onpotentialvalue）
                                processed = self._postprocess_recommendations(
                                    uid=uid,
                                    raw_recommendations=raw_recs,
                                    user_agent=user_agent,
                                    user_processed_items=user_processed_items,
                                    user_recent_categories=user_recent_categories,
                                    K=pre_generate_size
                                )
                                user_recommendation_queues[uid] = processed
                    
                    loaded_count = len(user_recommendation_queues)
                    print(f"  ✓ Successfully loaded and post-processed {loaded_count:,} Recommended list of users")
                    if loaded_count == 0 and len(saved_data) > 0:
                        # debugging information：Show why there is no match
                        print(f"  debug: The saved files include {len(saved_data)} users")
                        print(f"  debug: current need {len(all_user_ids)} users")
                        sample_saved = list(saved_data.keys())[:3]
                        sample_current = [str(uid) for uid in list(all_user_ids)[:3]]
                        print(f"  debug: Save users in fileIDExample（forward3indivual）: {sample_saved}")
                        print(f"  debug: current userIDExample（forward3indivual）: {sample_current}")
                        print(f"  debug: Save users in fileIDtype: {type(sample_saved[0]) if sample_saved else 'N/A'}")
                        print(f"  debug: current userIDtype: {type(all_user_ids[0]) if all_user_ids else 'N/A'}")
                    if loaded_count < len(all_user_ids):
                        print(f"  warn: Only loaded {loaded_count}/{len(all_user_ids)} Recommended list of users")
                        # Generate recommendation list for missing users
                        missing_users = [uid for uid in all_user_ids if uid not in user_recommendation_queues]
                        print(f"  for {len(missing_users)} missing user-generated recommendation lists...")
                        if hasattr(self.recommender, 'recommend_batch'):
                            exclude_rated_dict = {uid: False for uid in missing_users}
                            user_ratings_dict = {uid: None for uid in missing_users}
                            batch_recs = self.recommender.recommend_batch(
                                user_ids=missing_users,
                                n_recommendations=pre_generate_size,
                                exclude_rated_dict=exclude_rated_dict,
                                user_ratings_dict=user_ratings_dict,
                                user_batch_size=100
                            )
                            # 【Save the original recommendation list for missing users】Append save to original recommendation list file
                            if self.output_dir:
                                try:
                                    save_raw_path = os.path.join(self.output_dir, f'round_{current_round}_raw_recommendations.json')
                                    # Read existing file（if exists）
                                    if os.path.exists(save_raw_path):
                                        with open(save_raw_path, 'r', encoding='utf-8') as f:
                                            existing_data = json.load(f)
                                    else:
                                        existing_data = {}
                                    # Append original recommendation list for missing users
                                    for uid, recs in batch_recs.items():
                                        existing_data[str(uid)] = recs
                                    # Save updated file
                                    with open(save_raw_path, 'w', encoding='utf-8') as f:
                                        json.dump(existing_data, f, ensure_ascii=False, indent=2)
                                    print(f"  ✓ Saved additionally {len(missing_users)} The original recommendation list of missing users to the {current_round} round file")
                                except Exception as e:
                                    print(f"  warn: Failed to append save the original recommendation list of missing users: {e}")
                            # 【step1】First classify all users
                            missing_users_under_51 = []
                            missing_users_51_plus = []
                            
                            for uid in missing_users:
                                user_agent = self.user_agent_map.get(uid)
                                if user_agent is None:
                                    continue
                                
                                persona = getattr(user_agent, "persona", {})
                                age = persona.get('age', 30)
                                
                                if age < 51:
                                    missing_users_under_51.append(uid)
                                else:
                                    missing_users_51_plus.append(uid)
                            
                            # 【step2】right51Users under the age of：bybatch0Reorder serial post-processing（Add progress bar display）
                            if missing_users_under_51:
                                try:
                                    from tqdm import tqdm
                                    user_iterator = tqdm(missing_users_under_51, desc="Post-processing(51under the age of-batch0)", unit="user", leave=False)
                                except ImportError:
                                    user_iterator = missing_users_under_51
                                
                                for uid in user_iterator:
                                    raw_recs = batch_recs.get(uid, [])
                                    if not raw_recs:
                                        user_recommendation_queues[uid] = []
                                        continue
                                    
                                    user_agent = self.user_agent_map.get(uid)
                                    if user_agent is None:
                                        user_recommendation_queues[uid] = []
                                        continue
                                    
                                    # Execute onlybatch0rearrange
                                    processed = self._postprocess_recommendations_batch0_only(
                                        uid=uid,
                                        raw_recommendations=raw_recs,
                                        user_agent=user_agent,
                                        user_processed_items=user_processed_items,
                                        user_recent_categories=user_recent_categories,
                                        K=pre_generate_size
                                    )
                                    user_recommendation_queues[uid] = processed
                            
                            # 【step3】right51Users over the age of：bybatch0+batch7Reorder serial post-processing（Add progress bar display）
                            if missing_users_51_plus:
                                try:
                                    from tqdm import tqdm
                                    user_iterator = tqdm(missing_users_51_plus, desc="Post-processing(51years and above-batch0+batch7)", unit="user", leave=False)
                                except ImportError:
                                    user_iterator = missing_users_51_plus
                                
                                for uid in user_iterator:
                                    raw_recs = batch_recs.get(uid, [])
                                    if not raw_recs:
                                        user_recommendation_queues[uid] = []
                                        continue
                                    
                                    user_agent = self.user_agent_map.get(uid)
                                    if user_agent is None:
                                        user_recommendation_queues[uid] = []
                                        continue
                                    
                                    # implementbatch0 + batch7Category distribution adjustment strategy（based onpotentialvalue）
                                    processed = self._postprocess_recommendations(
                                        uid=uid,
                                        raw_recommendations=raw_recs,
                                        user_agent=user_agent,
                                        user_processed_items=user_processed_items,
                                        user_recent_categories=user_recent_categories,
                                        K=pre_generate_size
                                    )
                                    user_recommendation_queues[uid] = processed
                        else:
                            for uid in missing_users:
                                raw_recs = self.recommender.recommend(
                                    user_id=uid,
                                    n_recommendations=pre_generate_size,
                                    exclude_rated=False,
                                    user_ratings=None
                                )
                                user_agent = self.user_agent_map.get(uid)
                                processed = self._postprocess_recommendations(
                                    uid=uid,
                                    raw_recommendations=raw_recs,
                                    user_agent=user_agent,
                                    user_processed_items=user_processed_items,
                                    user_recent_categories=user_recent_categories,
                                    K=len(raw_recs) if raw_recs else None
                                )
                                user_recommendation_queues[uid] = processed
                    else:
                        loaded_from_cache = True
                except Exception as e:
                    print(f"  warn: Loading saved recommendation list failed: {e}")
                    print(f"  The recommendation list will be regenerated...")
                    user_recommendation_queues = {}
        
        # If it is not loaded into the recommended list，Then generate a new recommendation list
        if not user_recommendation_queues:
            print(f"\n[Recommended this round] for {len(all_user_ids):,} Generate initial recommendation list for each user（per user {pre_generate_size} candidate items）...")
            rec_gen_start = time.time()
            
            if hasattr(self.recommender, 'recommend_batch'):
                # There is no internal basis for this round"New content to watch this round"Dynamic updates DIN history，Therefore, this round of interaction records are not passed here.，
                # Based only on the history before the call（training data + Incremental training for previous outer rounds）to generate recommendations。
                exclude_rated_dict = {uid: False for uid in all_user_ids}
                user_ratings_dict = {uid: None for uid in all_user_ids}
                
                batch_recs = self.recommender.recommend_batch(
                    user_ids=all_user_ids,
                    n_recommendations=pre_generate_size,
                    exclude_rated_dict=exclude_rated_dict,
                    user_ratings_dict=user_ratings_dict,
                    user_batch_size=100  # Process each time100users
                )
                
                # 【Save original recommendation list】Save original recommendation list（without post-processing，Support any round）
                if self.output_dir:
                    try:
                        os.makedirs(self.output_dir, exist_ok=True)
                        save_raw_path = os.path.join(self.output_dir, f'round_{current_round}_raw_recommendations.json')
                        # Convert format：Convert original recommendation list toJSONSerializable format
                        # Original recommendation list format: {user_id: [[item_id, score], ...]}
                        save_raw_data = {str(uid): recs for uid, recs in batch_recs.items()}
                        with open(save_raw_path, 'w', encoding='utf-8') as f:
                            json.dump(save_raw_data, f, ensure_ascii=False, indent=2)
                        print(f"  ✓ No. {current_round} The original recommended list of rounds has been saved to: {save_raw_path}")
                    except Exception as e:
                        print(f"  warn: Save the first {current_round} Round original recommendation list failed: {e}")
                
                # 【step1】First classify all users
                users_under_51 = []
                users_51_plus = []
                
                for uid in all_user_ids:
                    user_agent = self.user_agent_map.get(uid)
                    if user_agent is None:
                        continue
                    
                    persona = getattr(user_agent, "persona", {})
                    age = persona.get('age', 30)
                    
                    if age < 51:
                        users_under_51.append(uid)
                    else:
                        users_51_plus.append(uid)
                
                print(f"  [User classification] 51under the age of: {len(users_under_51)} users, 51years and above: {len(users_51_plus)} users")
                
                # 【step2】right51Users under the age of：bybatch0Reorder serial post-processing（Add progress bar display）
                if users_under_51:
                    try:
                        from tqdm import tqdm
                        user_iterator = tqdm(users_under_51, desc="Post-processing(51under the age of-batch0)", unit="user", leave=False)
                    except ImportError:
                        user_iterator = users_under_51
                    
                    for uid in user_iterator:
                        raw_recs = batch_recs.get(uid, [])
                        if not raw_recs:
                            user_recommendation_queues[uid] = []
                            continue
                        
                        user_agent = self.user_agent_map.get(uid)
                        if user_agent is None:
                            user_recommendation_queues[uid] = []
                            continue
                        
                        # Execute onlybatch0rearrange
                        processed = self._postprocess_recommendations_batch0_only(
                            uid=uid,
                            raw_recommendations=raw_recs,
                            user_agent=user_agent,
                            user_processed_items=user_processed_items,
                            user_recent_categories=user_recent_categories,
                            K=pre_generate_size
                        )
                        user_recommendation_queues[uid] = processed
                
                # 【step3】right51Users over the age of：bybatch0+batch1Reorder serial post-processing（Add progress bar display）
                if users_51_plus:
                    try:
                        from tqdm import tqdm
                        user_iterator = tqdm(users_51_plus, desc="Post-processing(51years and above-batch0+batch7)", unit="user", leave=False)
                    except ImportError:
                        user_iterator = users_51_plus
                    
                    for uid in user_iterator:
                        raw_recs = batch_recs.get(uid, [])
                        if not raw_recs:
                            user_recommendation_queues[uid] = []
                            continue
                        
                        user_agent = self.user_agent_map.get(uid)
                        if user_agent is None:
                            user_recommendation_queues[uid] = []
                            continue
                        
                        # implementbatch0 + batch1specific rearrangement
                        processed = self._postprocess_recommendations(
                            uid=uid,
                            raw_recommendations=raw_recs,
                            user_agent=user_agent,
                            user_processed_items=user_processed_items,
                            user_recent_categories=user_recent_categories,
                            K=pre_generate_size
                        )
                        user_recommendation_queues[uid] = processed
            else:
                print("  warn: The recommender does not support batch recommendation，Generate one by one using（Poor performance）")
                try:
                    from tqdm import tqdm
                    user_iterator = tqdm(all_user_ids, desc="Generate recommendations", unit="user")
                except ImportError:
                    user_iterator = all_user_ids
                
                for uid in user_iterator:
                    raw_recs = self.recommender.recommend(
                        user_id=uid,
                        n_recommendations=pre_generate_size,
                        exclude_rated=False,
                        user_ratings=None
                    )
                    user_agent = self.user_agent_map.get(uid)
                    processed = self._postprocess_recommendations(
                        uid=uid,
                        raw_recommendations=raw_recs,
                        user_agent=user_agent,
                        user_processed_items=user_processed_items,
                        user_recent_categories=user_recent_categories,
                        K=len(raw_recs) if raw_recs else None
                    )
                    user_recommendation_queues[uid] = processed
            
            rec_gen_time = time.time() - rec_gen_start
            total_recs = sum(len(q) for q in user_recommendation_queues.values())
            print(f"  ✓ Recommendation list generation completed (time consuming: {rec_gen_time:.1f}Second, {rec_gen_time/60:.2f}minute)")
            print(f"  ✓ symbiosis {total_recs:,} Recommended records，average per user {total_recs/len(all_user_ids):.1f} strip")
            
            # Notice：The original recommendation list is saved in recommend_batch Immediately after calling（See code above）
            # The post-processed recommendation list is no longer saved here.，Because the original recommendation list has been saved，Can be re-post-processed at any time
        else:
            if loaded_from_cache:
                total_recs = sum(len(q) for q in user_recommendation_queues.values())
                print(f"  ✓ shared use {total_recs:,} Recommended records，average per user {total_recs/len(all_user_ids):.1f} strip")
        
        # This round’s interaction record and historical update buffer
        pending_history_updates = []
        per_user_category_watch_time = {uid: defaultdict(float) for uid in all_user_ids}
        
        # Track the number of recommendations for each category（Exposures）and views（used for calculationactivityandpotential）
        category_exposures = defaultdict(int)  # category -> Number of recommendations
        category_watches = defaultdict(int)  # category -> views
        
        # for each user，Make decisions in order of recommendation list，until full target_watch_time or the list is exhausted
        decision_start_time = time.time()
        print(f"\n[Decision making in this round] Start processing user decisions（Target watch time: {self.target_watch_time} minute/user）...")
        
        # Track failed users（Used in all rounds）
        is_first_round = (self.round_num == 1)
        failed_user_count = 0  # Failed user counter（The number of new failed users in the current round）
        # Reset failed user list in first round，Subsequent rounds continue to use the existing list of failed users.
        if is_first_round:
            self.failed_users = set()  # Reset failed user list
        
        # first round：Process the initial recommendation list for all users
        iteration = 0
        max_additional_iterations = 2  # Maximum append2Recommended（Anti-jamming mechanism）
        while True:
            iteration += 1
            users_need_more = []
            
            # Handle all user decisions
            for idx, uid in enumerate(all_user_ids):
                # If the user has failed（Skip failed users in all rounds），jump over
                if uid in self.failed_users:
                    continue
                
                user_agent = self.user_agent_map[uid]
                
                # If the user has completed，jump over
                if user_agent.total_watched_time >= self.target_watch_time:
                    continue
                
                # Get the user's recommendation queue（Use directly，Don't copy）
                if uid not in user_recommendation_queues:
                    user_recommendation_queues[uid] = []
                
                queue = user_recommendation_queues[uid]
                
                if len(queue) == 0:
                    continue
                
                duration_seconds = 300.0  # Default for each video 5 minute
                duration_minutes = duration_seconds / 60.0
                
                # Process items currently in the queue，Until the queue is exhausted or the target duration is reached
                user_failed = False
                while user_agent.total_watched_time < self.target_watch_time and queue and not user_failed:
                    # Remove an item from the current queue
                    item_id, predicted_score = queue.pop(0)
                    
                    # Avoid handling the same item twice in the same round
                    if item_id in user_processed_items[uid]:
                        continue
                    
                    category_id = self.item_to_category.get(item_id, 6)
                    
                    # Record category impressions（Number of recommendations）
                    category_exposures[category_id] += 1
                    
                    # Update recently recommended item categories（Constraints for the next batch of recommendations）
                    user_recent_categories[uid].append(category_id)
                    if len(user_recent_categories[uid]) > 5:
                        user_recent_categories[uid].pop(0)
                    
                    # Use rule-based decision-making + Watch time，But not updated in this round mem0
                    # Errors are caught in all rounds，Skip failed users
                    try:
                        watch, watch_time_minutes = user_agent.decide_watch(
                            item_id=item_id,
                            item_category=category_id,
                            predicted_score=predicted_score,
                            item_duration=duration_minutes,
                            update_memory=False  # key：No internal updates in this round mem0
                        )
                    except Exception as e:
                        # All rounds：If the user decision code goes wrong，Skip this user
                        if uid not in self.failed_users:  # avoid double counting
                            self.failed_users.add(uid)
                            failed_user_count += 1
                        user_failed = True
                        # Print detailed error message（Only before5users，Avoid too much output）
                        if failed_user_count <= 5:
                            print(f"user {uid} Decision failure，jump over（No. {failed_user_count} indivual）")
                            print(f"  Error type: {type(e).__name__}")
                            print(f"  error message: {str(e)}")
                        else:
                            print(f"user {uid} Decision failure，jump over（No. {failed_user_count} indivual）")
                        break
                    
                    # Record interaction
                    record = {
                        'round': self.round_num,
                        'user_id': uid,
                        'item_id': item_id,
                        'item_category': category_id,
                        'predicted_score': predicted_score,
                        'watched': watch,
                        'watch_time': watch_time_minutes * 60.0,  # Convert to seconds
                        'cumulative_watch_time': user_agent.total_watched_time,
                        'timestamp': time.time()
                    }
                    all_records.append(record)
                    user_processed_items[uid].add(item_id)
                    
                    if watch:
                        # Mark history for update（Will be updated after the round is over）
                        pending_history_updates.append({
                            'userId': str(uid),
                            'movieId': item_id,
                            'label': 1,
                            'Timestamp': int(record['timestamp'])
                        })
                        
                        # Update category watch time
                        per_user_category_watch_time[uid][category_id] += watch_time_minutes
                
                # if user fails，Skip subsequent processing
                if user_failed:
                    continue
                
                # If the queue is exhausted but the target duration has not been reached，Mark as needing more recommendations
                if user_agent.total_watched_time < self.target_watch_time:
                    users_need_more.append(uid)
            
            # If all users have completed，exit loop
            if not users_need_more:
                break
            
            # Anti-jamming mechanism：If it has been added2Second-rate（iteration > max_additional_iterations），No more recommendations
            # iteration = 1: Initial recommendation processing
            # iteration = 2: First addition
            # iteration = 3: Second addition
            # iteration = 4: should stop（No more appending）
            if iteration > max_additional_iterations:
                print(f"\n[Anti-jamming mechanism] The maximum number of appends has been reached（{max_additional_iterations}times appended），stop for less than full{self.target_watch_time}Minutes of users adding recommendations")
                print(f"  Not full{self.target_watch_time}Minutes of users will be calculated based on how long they have watched")
                break
            
            # Batch generate new recommendation lists for all users who need more recommendations
            # iteration = 1 is the first addition after the initial recommendation processing，iteration = 2 is the second addition
            print(f"\n[Add recommendations in batches] No.{iteration}times appended，for {len(users_need_more):,} Generate a new recommendation list for each user...")
            rec_gen_start = time.time()
            
            if hasattr(self.recommender, 'recommend_batch'):
                # Generate recommendations in batches（True batch processing of multiple users）
                exclude_rated_dict = {uid: True for uid in users_need_more}
                user_ratings_dict = {}
                for uid in users_need_more:
                    if len(user_processed_items[uid]) > 0:
                        user_ratings_dict[uid] = pd.DataFrame(
                            {'movieId': list(user_processed_items[uid])}
                        )
                    else:
                        user_ratings_dict[uid] = pd.DataFrame({'movieId': []})
                
                batch_recs = self.recommender.recommend_batch(
                    user_ids=users_need_more,
                    n_recommendations=pre_generate_size,
                    exclude_rated_dict=exclude_rated_dict,
                    user_ratings_dict=user_ratings_dict,
                    user_batch_size=100  # Process each time100users
                )
                
                # 【step1】First classify all users
                users_need_more_under_51 = []
                users_need_more_51_plus = []
                
                for uid in users_need_more:
                    user_agent = self.user_agent_map.get(uid)
                    if user_agent is None:
                        continue
                    
                    persona = getattr(user_agent, "persona", {})
                    age = persona.get('age', 30)
                    
                    if age < 51:
                        users_need_more_under_51.append(uid)
                    else:
                        users_need_more_51_plus.append(uid)
                
                # 【step2】right51Users under the age of：bybatch0Reorder serial post-processing（Add progress bar display）
                total_new_recs = 0
                if users_need_more_under_51:
                    try:
                        from tqdm import tqdm
                        user_iterator = tqdm(users_need_more_under_51, desc="Additional post-processing(51under the age of-batch0)", unit="user", leave=False)
                    except ImportError:
                        user_iterator = users_need_more_under_51
                    
                    for uid in user_iterator:
                        raw_recs = batch_recs.get(uid, [])
                        if not raw_recs:
                            continue
                        
                        user_agent = self.user_agent_map.get(uid)
                        if user_agent is None:
                            continue
                        
                        # Execute onlybatch0rearrange
                        new_recs = self._postprocess_recommendations_batch0_only(
                            uid=uid,
                            raw_recommendations=raw_recs,
                            user_agent=user_agent,
                            user_processed_items=user_processed_items,
                            user_recent_categories=user_recent_categories,
                            K=pre_generate_size
                        )
                        
                        if new_recs:
                            total_new_recs += len(new_recs)
                            if uid in user_recommendation_queues:
                                user_recommendation_queues[uid].extend(new_recs)
                            else:
                                user_recommendation_queues[uid] = new_recs
                
                # 【step3】right51Users over the age of：bybatch0+batch1Reorder serial post-processing（Add progress bar display）
                if users_need_more_51_plus:
                    try:
                        from tqdm import tqdm
                        user_iterator = tqdm(users_need_more_51_plus, desc="Additional post-processing(51years and above-batch0+batch7)", unit="user", leave=False)
                    except ImportError:
                        user_iterator = users_need_more_51_plus
                    
                    for uid in user_iterator:
                        raw_recs = batch_recs.get(uid, [])
                        if not raw_recs:
                            continue
                        
                        user_agent = self.user_agent_map.get(uid)
                        if user_agent is None:
                            continue
                        
                        # implementbatch0 + batch1specific rearrangement
                        new_recs = self._postprocess_recommendations(
                            uid=uid,
                            raw_recommendations=raw_recs,
                            user_agent=user_agent,
                            user_processed_items=user_processed_items,
                            user_recent_categories=user_recent_categories,
                            K=pre_generate_size
                        )
                        
                        if new_recs:
                            total_new_recs += len(new_recs)
                            if uid in user_recommendation_queues:
                                user_recommendation_queues[uid].extend(new_recs)
                            else:
                                user_recommendation_queues[uid] = new_recs
            else:
                # Fallback to user-by-user recommendations
                try:
                    from tqdm import tqdm
                    user_iterator = tqdm(users_need_more, desc="Additional recommendations", unit="user")
                except ImportError:
                    user_iterator = users_need_more
                
                for uid in user_iterator:
                    raw_recs = self.recommender.recommend(
                        user_id=uid,
                        n_recommendations=pre_generate_size,
                        exclude_rated=True,
                        user_ratings=pd.DataFrame(
                            {'movieId': list(user_processed_items[uid])}
                        ) if len(user_processed_items[uid]) > 0 else None
                    )
                    if raw_recs:
                        user_agent = self.user_agent_map.get(uid)
                        new_recs = self._postprocess_recommendations(
                            uid=uid,
                            raw_recommendations=raw_recs,
                            user_agent=user_agent,
                            user_processed_items=user_processed_items,
                            user_recent_categories=user_recent_categories,
                            K=len(raw_recs) if raw_recs else None
                        )
                        if uid in user_recommendation_queues:
                            user_recommendation_queues[uid].extend(new_recs)
                        else:
                            user_recommendation_queues[uid] = new_recs
            
            rec_gen_time = time.time() - rec_gen_start
            if hasattr(self.recommender, 'recommend_batch'):
                print(f"  ✓ Batch additional recommendations completed (time consuming: {rec_gen_time:.1f}Second, {rec_gen_time/60:.2f}minute)")
                print(f"  ✓ Total added {total_new_recs:,} Recommended records")
            else:
                print(f"  ✓ Additional recommendation completed (time consuming: {rec_gen_time:.1f}Second, {rec_gen_time/60:.2f}minute)")
            
            # If there are still no new recommendations after adding，exit loop
            if all(not user_recommendation_queues.get(uid, []) for uid in users_need_more):
                break
        
        # Brief progress
        decision_time = time.time() - decision_start_time
        completed_users = sum(1 for uid in all_user_ids 
                              if self.user_agent_map[uid].total_watched_time >= self.target_watch_time)
        print(f"\n[Decision completed] Processed {completed_users}/{len(all_user_ids)} users | Total time spent: {decision_time:.1f}Second ({decision_time/60:.1f}minute)")
        
        # After the end of this round，one-time update DIN of user_history
        if pending_history_updates:
            try:
                history_df = pd.DataFrame(pending_history_updates)
                self.recommender.update_user_history(history_df)
                print(f"\n[Historical updates] This round has been {len(history_df)} Write positive feedback DIN User history（one-time update）")
            except Exception as e:
                print(f"\n[Historical update warning] renew DIN User history failed: {e}")
        
        # After the end of this round，Update each user at once mem0 Cumulative watch time for categories in
        for uid in all_user_ids:
            user_agent = self.user_agent_map[uid]
            category_watch = per_user_category_watch_time[uid]
            if not category_watch:
                continue
            for cat_id, watch_minutes in category_watch.items():
                # Here will be“New watch time in this category this round”write once mem0
                try:
                    user_agent._update_category_memory(cat_id, watch_minutes)
                except Exception:
                    # Not because of mem0 Failure affects the overall process
                    continue
        
        # 【New】Count all categoriesactivityvalue：activity = User views / Exposures
        category_activity: Dict[int, float] = {}
        for category_id in set(list(category_exposures.keys()) + list(category_watches.keys())):
            exposures = category_exposures.get(category_id, 0)
            watches = category_watches.get(category_id, 0)
            if exposures > 0:
                activity = watches / exposures
            else:
                activity = 0.0  # if not exposed，activityfor0
            category_activity[category_id] = activity
        
        # 【New】Find the most recommended in this roundtop10category（These categories do not participatepotentialRanking）
        exposure_sorted = sorted(category_exposures.items(), key=lambda x: x[1], reverse=True)
        top10_exposure_categories = [cat_id for cat_id, _ in exposure_sorted[:10]]
        if len(exposure_sorted) < 10:
            top10_exposure_categories = [cat_id for cat_id, _ in exposure_sorted]
        
        print(f"\n[Top10Recommended categories] The most recommended this roundtop10category（Not participatingpotentialRanking）: {top10_exposure_categories}")
        
        # 【New】Count all categoriespotentialvalue：potential = activityRanking（descending order，activityThe higher the ranking, the higher the ranking，int）+ Ranking of recommended times（Ascending order，The fewer recommendations, the higher the ranking.）
        # Notice：excludetop10Recommended categories，These categories are not included in the ranking
        
        # First calculateactivityRanking（descending order，activityThe higher the ranking, the higher the ranking，Ranked from1start）
        # excludetop10Recommended categories
        activity_ranked = sorted(
            [(cat_id, act) for cat_id, act in category_activity.items() if cat_id not in top10_exposure_categories],
            key=lambda x: x[1],
            reverse=True
        )
        activity_rank_dict: Dict[int, int] = {}
        for rank, (cat_id, _) in enumerate(activity_ranked, start=1):
            activity_rank_dict[cat_id] = rank
        
        # Then calculate the ranking of recommended times（Ascending order，The fewer recommendations, the higher the ranking.，Ranked from1start）
        # excludetop10Recommended categories
        exposure_ranked = sorted(
            [(cat_id, exp) for cat_id, exp in category_exposures.items() if cat_id not in top10_exposure_categories],
            key=lambda x: x[1],
            reverse=False
        )
        exposure_rank_dict: Dict[int, int] = {}
        for rank, (cat_id, _) in enumerate(exposure_ranked, start=1):
            exposure_rank_dict[cat_id] = rank
        
        # calculatepotentialvalue：potential = activityRanking + Ranking of recommended times
        # Only to nontop10Recommended category calculationpotentialvalue
        category_potential: Dict[int, int] = {}
        all_categories = set(list(category_activity.keys()) + list(category_exposures.keys()))
        # excludetop10Recommended categories
        eligible_categories = all_categories - set(top10_exposure_categories)
        
        for cat_id in eligible_categories:
            activity_rank = activity_rank_dict.get(cat_id, len(eligible_categories) + 1)  # if notactivity，Worst ranked
            exposure_rank = exposure_rank_dict.get(cat_id, len(eligible_categories) + 1)  # if not exposed，Worst ranked
            potential = activity_rank + exposure_rank
            category_potential[cat_id] = potential
        
        # fortop10Recommended categories，Set up a bigpotentialvalue，Make sure they are not selected as replacement targets
        for cat_id in top10_exposure_categories:
            category_potential[cat_id] = 999999
        
        # storageactivityandpotentialWorth offering_postprocess_recommendationsuse
        self.category_activity = category_activity
        self.category_potential = category_potential
        
        print(f"\n[categoryActivityandPotentialcalculate] Calculated {len(category_activity)} categoryactivityandpotentialvalue")
        if len(category_activity) > 0:
            # showactivityhighest before5categories
            sorted_activity = sorted(category_activity.items(), key=lambda x: x[1], reverse=True)
            print(f"  Activityhighest before5categories:")
            for cat_id, act in sorted_activity[:5]:
                exposures = category_exposures.get(cat_id, 0)
                watches = category_watches.get(cat_id, 0)
                potential = category_potential.get(cat_id, 999)
                print(f"    category{cat_id}: activity={act:.4f}, potential={potential} (Number of views={watches}, Exposures={exposures})")
        
        total_time = time.time() - start_time
        print(f"\n[Batch simulation completed]")
        print(f"  Total interactions: {len(all_records)}")
        print(f"  Total time spent in this round: {total_time:.1f}Second ({total_time / 60:.1f}minute)")
        
        self.interaction_records = all_records
        return all_records
    
    def simulate_all_users(self, **kwargs) -> List[Dict]:
        """
        Compatible interface：simulate_all_users_batchalias
        """
        return self.simulate_all_users_batch(**kwargs)
    
    def save_interactions(self, output_path: str):
        """
        Save interaction records toCSVdocument
        
        Args:
            output_path: Output file path
        """
        if len(self.interaction_records) == 0:
            print("warn: No interaction record to save")
            return
        
        df = pd.DataFrame(self.interaction_records)
        df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"Interaction record saved to: {output_path}")
    
    def get_interaction_summary(self) -> Dict:
        """
        Get interaction summary statistics
        
        Returns:
            Summary Statistics Dictionary
        """
        if len(self.interaction_records) == 0:
            # Returns an empty dictionary containing all required keys，avoidKeyError
            return {
                'total_interactions': 0,
                'total_watched': 0,
                'watch_rate': 0.0,
                'total_watch_time': 0.0,
                'avg_watch_time_per_item': 0.0,
                'num_users': 0,
                'num_items': 0,
                'avg_interactions_per_user': 0.0,
                'user_stats': []
            }
        
        df = pd.DataFrame(self.interaction_records)
        
        # Convert toPythonprimitive type（avoidJSONserialization error）
        def convert_to_python_type(val):
            """Willnumpy/pandasType conversion toPythonprimitive type"""
            if pd.isna(val):
                return None
            if isinstance(val, (np.integer, np.int64, np.int32)):
                return int(val)
            elif isinstance(val, (np.floating, np.float64, np.float32)):
                return float(val)
            elif isinstance(val, (bool, np.bool_)):
                return bool(val)
            return val
        
        # Notice: in the interaction record watch_time The field unit is"Second"
        # for ease of understanding，The statistical results here are uniformly converted to"minute"
        total_watch_time_seconds = float(df['watch_time'].sum())
        avg_watch_time_per_item_seconds = (
            float(df[df['watched']]['watch_time'].mean())
            if df['watched'].sum() > 0 else 0.0
        )
        
        summary = {
            'total_interactions': int(len(df)),
            'total_watched': int(df['watched'].sum()),
            'watch_rate': float(df['watched'].mean()),
            # Convert to minutes
            'total_watch_time': total_watch_time_seconds / 60.0,
            'avg_watch_time_per_item': avg_watch_time_per_item_seconds / 60.0,
            'num_users': int(df['user_id'].nunique()),
            'num_items': int(df['item_id'].nunique()),
            'avg_interactions_per_user': float(len(df) / df['user_id'].nunique()) if df['user_id'].nunique() > 0 else 0.0
        }
        
        # Statistics by user
        user_stats = df.groupby('user_id').agg({
            'watched': ['sum', 'count'],
            'watch_time': 'sum'
        }).reset_index()
        user_stats.columns = ['user_id', 'watched_count', 'total_interactions', 'total_watch_time']
        
        # Convert types in user statistics
        user_stats_dict = user_stats.to_dict('records')
        for stat in user_stats_dict:
            for key, val in stat.items():
                stat[key] = convert_to_python_type(val)
        
        summary['user_stats'] = user_stats_dict
        
        return summary

