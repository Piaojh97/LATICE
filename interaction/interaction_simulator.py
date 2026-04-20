"""
interactive simulator：Simulate the interaction between the recommendation system and the user
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
import time
from collections import defaultdict

from agent.user_agent import UserAgent
from interaction.category_distribution_recommender import CategoryDistributionRecommender
from interaction.item_recommender import ItemRecommender


class InteractionSimulator:
    """
    Interactive simulator class：Manage recommendation systems and usersAgentinteraction between
    """
    
    def __init__(self, recommender, items_df: pd.DataFrame, 
                 user_agents: List[UserAgent],
                 target_watch_time: float = 300.0,
                 training_data: Optional[List[Dict]] = None):
        """
        Initialize the interactive simulator
        
        Args:
            recommender: Well-trained recommendation system（DINRecommender）（no longer used，reserved for compatibility）
            items_df: thingDataFrame，Need to includepidandlevel_1_idList
            user_agents: userAgentlist
            target_watch_time: Target watch time（minute），default300minute（5Hour）
            training_data: Training data list，for trainingCategoryDistributionRecommender
        """
        self.recommender = recommender
        self.items_df = items_df
        self.user_agents = user_agents
        self.target_watch_time = target_watch_time
        
        # Build itemsIDMapping to categories
        self.item_to_category = self._build_item_category_map()
        
        # Initialize the category distribution recommender
        self.category_recommender = CategoryDistributionRecommender(n_categories=35)
        if training_data:
            self.category_recommender.fit(training_data)
        
        # Initialize item recommender（Reuse item data）
        self.item_recommender = ItemRecommender(
            items_df=items_df,
            item_to_category=self.item_to_category
        )
        
        # Interaction record
        self.interaction_records = []
    
    def _build_item_category_map(self) -> Dict[int, int]:
        """
        Build itemsIDMapping to categories
        
        Returns:
            {item_id: category_id}
        """
        item_to_category = {}
        
        # Need to import category mapping function
        import sys
        import os
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(current_dir))
        sys.path.insert(0, project_root)
        
        try:
            from data.shortvideo4.category_mapping_sv2_to_sv3 import map_level1_to_sv3_category
            
            for _, row in self.items_df.iterrows():
                item_id = int(row['pid'])
                if 'level_1_id' in row and pd.notna(row['level_1_id']):
                    level_1_id = int(row['level_1_id'])
                    category_id = map_level1_to_sv3_category(level_1_id)
                    item_to_category[item_id] = category_id
                else:
                    # if notlevel_1_id，Use default mapping
                    category_id = (item_id % 35) + 1
                    item_to_category[item_id] = category_id
        except ImportError:
            print("warn: Unable to import category mapping function，Use default mapping")
            # Use default mapping：according toitem_idmold35+1get category（1-35）
            for _, row in self.items_df.iterrows():
                item_id = int(row['pid'])
                category_id = (item_id % 35) + 1
                item_to_category[item_id] = category_id
        
        return item_to_category
    
    def get_item_category(self, item_id: int) -> int:
        """
        Get item category
        
        Args:
            item_id: thingID
        
        Returns:
            categoryID
        """
        return self.item_to_category.get(item_id, 1)  # Default category1
    
    def _get_user_category_preferences(self, user_agent) -> dict:
        """
        Get the user's category preference distribution（Based on historical viewing time）
        
        Args:
            user_agent: userAgent
        
        Returns:
            category preference dictionary {category_id: preference_score}，has been normalized to0-1
        """
        category_watch_time = {}
        total_watch_time = 0.0
        
        # Statistics of historical viewing time（including current round）
        # Notice：watched_itemsThe format is [(item_id, category, watch_time), ...]
        for item_tuple in user_agent.watched_items:
            if len(item_tuple) >= 3:
                item_id, category, watch_time = item_tuple[0], item_tuple[1], item_tuple[2]
                if category not in category_watch_time:
                    category_watch_time[category] = 0.0
                category_watch_time[category] += watch_time
                total_watch_time += watch_time
        
        # If there is no historical data，Returns an empty dictionary（Express no preference）
        if total_watch_time == 0:
            return {}
        
        # normalized to0-1
        category_preferences = {
            cat: watch_time / total_watch_time 
            for cat, watch_time in category_watch_time.items()
        }
        
        return category_preferences
    
    def _identify_core_preference_categories(self, user_agent, n_core: int = 3) -> tuple:
        """
        Identify users’ core preference categories and exploration categories（and batch0 Alignment）
        
        Args:
            user_agent: userAgent
            n_core: Number of core preference categories（default3indivual）
        
        Returns:
            (core_categories, exploration_categories): 
            - core_categories: {category_id: preference_score} core preference categories
            - exploration_categories: {category_id: preference_score} Explore categories
        """
        category_preferences = self._get_user_category_preferences(user_agent)
        
        if len(category_preferences) == 0:
            return {}, {}
        
        # Sort by preference score
        sorted_categories = sorted(
            category_preferences.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # core preference categories：Top Nindivual，And the cumulative proportion exceeds70%category
        core_categories = {}
        cumulative_proportion = 0.0
        
        for cat_id, prop in sorted_categories:
            if len(core_categories) < n_core and cumulative_proportion < 0.7:
                core_categories[cat_id] = prop
                cumulative_proportion += prop
            else:
                break
        
        # Explore categories：All other categories
        exploration_categories = {
            cat_id: prop 
            for cat_id, prop in sorted_categories 
            if cat_id not in core_categories
        }
        
        return core_categories, exploration_categories
    
    def _limit_recommendations_by_category_diversity(self, recommendations: list, 
                                                     user_agent,
                                                     core_ratio: float = 0.50,
                                                     exploration_ratio: float = 0.30,
                                                     random_ratio: float = 0.20,
                                                     n_core_categories: int = 3,
                                                     min_items_per_category: int = 3) -> list:
        """
        Limit recommendation list based on category diversity，Implement core preferences+explore+random balancing strategy
        
        Args:
            recommendations: Recommended list [(item_id, score), ...]
            user_agent: userAgent
            core_ratio: Proportion of core preference categories（default50%）
            exploration_ratio: Explore category share（default30%）
            random_ratio: Random category proportion（default20%，will be in_add_random_itemsmedium processing）
            n_core_categories: Number of core preference categories（default3indivual）
            min_items_per_category: Minimum number of recommendations per category
        
        Returns:
            Restricted recommendation list
        """
        if len(recommendations) == 0:
            return []
        
        # Recommendations grouped by category
        recommendations_by_category = {}
        for item_id, score in recommendations:
            category = self.get_item_category(item_id)
            if category not in recommendations_by_category:
                recommendations_by_category[category] = []
            recommendations_by_category[category].append((item_id, score))
        
        # Get the user's core preference categories and exploration categories
        core_categories, exploration_categories = self._identify_core_preference_categories(
            user_agent, n_core=n_core_categories
        )
        
        total_items = len(recommendations)
        limited_recommendations = []
        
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
        
        # Maximum proportion limit for a single category（40%）
        max_category_quota_ratio = 0.40
        max_category_quota = max(1, int(total_items * max_category_quota_ratio))
        
        # 1. core preference categories：distribute50%recommended amount（3core preference categories）
        n_core_items = int(total_items * core_ratio)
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
        
        # 2. Explore categories：distribute30%recommended amount（5-10exploration categories）
        n_exploration_items = int(total_items * exploration_ratio)
        if len(exploration_categories) > 0 and n_exploration_items > 0:
            n_exploration_categories = min(10, max(5, len(exploration_categories)))
            sorted_exploration = sorted(
                exploration_categories.items(),
                key=lambda x: x[1],
                reverse=True
            )[:n_exploration_categories]
            
            exploration_items_pool = []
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
            category_counts = {}
            for item_id, _ in limited_recommendations:
                cat = self.get_item_category(item_id)
                category_counts[cat] = category_counts.get(cat, 0) + 1
            
            all_remaining_items = []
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
        final_category_counts = {}
        for item_id, _ in limited_recommendations:
            cat = self.get_item_category(item_id)
            final_category_counts[cat] = final_category_counts.get(cat, 0) + 1
        
        for cat, count in final_category_counts.items():
            if count > max_category_quota:
                items_to_remove = []
                for i, (item_id, _) in enumerate(limited_recommendations):
                    if self.get_item_category(item_id) == cat:
                        items_to_remove.append(i)
                        if len(items_to_remove) >= (count - max_category_quota):
                            break
                for i in reversed(items_to_remove):
                    limited_recommendations.pop(i)
        
        limited_recommendations.sort(key=lambda x: x[1], reverse=True)
        return limited_recommendations
    
    def _add_random_items_to_recommendations(
        self,
        recommendations: list,
        all_watched_items: set,
        ratio_random: float = 0.2
    ) -> list:
        """
        Add random items to recommended list（about80%Preference + 20%random），Ensure random items cover more categories
        （and batch0 Version logical alignment）
        
        Args:
            recommendations: Current recommendation list [(item_id, score), ...]（Recommended by preference80%）
            all_watched_items: Viewed item collection
            ratio_random: Random item ratio（default0.2，Right now20%）
        
        Returns:
            Recommended list after adding random items（80%Preference + 20%random）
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
            self.get_item_category(item_id) for item_id, _ in recommendations
        }
        
        all_item_ids = set(self.item_to_category.keys())
        available_items = all_item_ids - all_watched_items - recommendation_item_ids
        if len(available_items) == 0:
            return recommendations
        
        available_by_category = {}
        all_categories = set()
        for item_id in available_items:
            cat = self.get_item_category(item_id)
            all_categories.add(cat)
            available_by_category.setdefault(cat, []).append(item_id)
        
        random_recommendations = []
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
    
    def _get_user_watched_items_from_history(self, user_id: int) -> set:
        """
        Get all viewed items from user history of recommendation systemID
        
        Args:
            user_id: userID
        
        Returns:
            Viewed itemsIDcollection of
        """
        watched_items = set()
        
        if (self.recommender.user_history is not None and 
            user_id in self.recommender.user_history and
            self.recommender.index_item_map is not None):
            
            # Get the user's historical item index list
            history_indices = self.recommender.user_history.get(user_id, [])
            
            # Convert item index to itemID
            for item_idx in history_indices:
                if item_idx in self.recommender.index_item_map:
                    item_id = self.recommender.index_item_map[item_idx]
                    watched_items.add(item_id)
        
        return watched_items
    
    def _ensure_no_consecutive_same_category(self, recommendations, recent_categories, window_size=5):
        """
        Rearrange recommended list，ensure continuitywindow_sizeAvoid duplication of similar content in items
        （and batch0 Version logical alignment）
        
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
                item_category = self.get_item_category(item_id)
                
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
                item_category = self.get_item_category(item_id)
                
                reordered_recommendations.append((item_id, score))
                
                # update window
                current_window_categories.append(item_category)
                if len(current_window_categories) > window_size:
                    current_window_categories.pop(0)
        
        return reordered_recommendations
    
    def _postprocess_recommendations(
        self,
        uid,
        raw_recommendations: List[Tuple[int, float]],
        user_agent: UserAgent,
        user_processed_items: set,
        user_recent_categories: List[int],
        core_ratio: float = 0.50,
        exploration_ratio: float = 0.30,
        random_ratio: float = 0.20
    ) -> List[Tuple[int, float]]:
        """
        Will batch0 in【category diversity + Random exploration + Continuous deduplication】Logic unified encapsulation，
        Post-process each user’s recommendation list。
        （and batch0 Version logical alignment）
        
        Args:
            uid: userID
            raw_recommendations: Original recommendation list [(item_id, score), ...]
            user_agent: userAgent
            user_processed_items: Collection of items processed by the user（This round has been processed）
            user_recent_categories: List of item categories recently recommended by users
            core_ratio: Proportion of core preference categories（default0.50）
            exploration_ratio: Explore category share（default0.30）
            random_ratio: Random category proportion（default0.20）
        
        Returns:
            Post-processed recommendation list
        """
        if not raw_recommendations:
            return []
        
        # History viewed（Across rounds） + This round has been processed（View or reject）
        historical_watched = self._get_user_watched_items_from_history(uid)
        all_watched_items = historical_watched | user_processed_items
        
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
            recent_categories=user_recent_categories,
            window_size=5
        )
        
        return recommendations
    
    def simulate_single_user(self, user_agent: UserAgent, 
                            n_recommendations_per_round: int = 10,
                            max_rounds: int = 1000) -> List[Dict]:
        """
        Simulate the interaction process of a single user（Until target watch time is reached）
        useExampleProject recommendation logic：Recommendations based on category distribution
        
        Args:
            user_agent: userAgent
            n_recommendations_per_round: Recommended number of items per round
            max_rounds: Maximum number of rounds（Prevent infinite loops）
        
        Returns:
            Interaction record list
        """
        user_agent.reset_state()
        user_records = []
        
        # Initialize cumulative viewing time（Each cycle starts again）
        accumulated = defaultdict(float)
        current_total = 0.0  # minute
        
        # Get recommended category distribution（useuser_agenthistorical data）
        target_duration_seconds = self.target_watch_time * 60  # Convert to seconds
        category_distribution = self.category_recommender.recommend_category_distribution(
            user_agent.user_id,
            total_duration=target_duration_seconds,
            user_agent=user_agent  # incominguser_agentto use current historical data
        )
        
        # Create a temporary recommender，Use category distribution
        item_recommender = ItemRecommender(
            items_df=self.items_df,
            item_to_category=self.item_to_category,
            category_distribution=category_distribution
        )
        
        excluded_items = []
        iteration = 0
        
        # Continue to recommend until the target duration is reached
        while current_total < self.target_watch_time:
            iteration += 1
            if iteration % 100 == 0:
                print(f"    Recommended {iteration} wheel，Current accumulated time: {current_total:.1f}/{self.target_watch_time:.1f}minute")
            
            # Recommended items（Pass in the cumulative viewing time for diversity constraints）
            recommended_items = item_recommender.recommend_items(
                n_items=n_recommendations_per_round,
                exclude_items=excluded_items,
                cumulative_watch_time=accumulated  # Pass in the cumulative viewing time
            )
            
            if len(recommended_items) == 0:
                break
            
            # for each recommended item，User decision
            for item in recommended_items:
                item_id = item['item_id']
                category_id = item['category_id']
                
                # User decision（usedecide_clickmethod）
                click = user_agent.decide_click(item_id, category_id)
                
                # Record interaction
                record = {
                    'round': 1,  # simplify，No distinction between rounds
                    'user_id': user_agent.user_id,
                    'item_id': item_id,
                    'item_category': category_id,
                    'predicted_score': 0.0,  # ExampleProject does not use prediction scores
                    'watched': click,
                    'watch_time': 0.0,
                    'cumulative_watch_time': current_total,
                    'timestamp': time.time()
                }
                user_records.append(record)
                
                if click:
                    # If click，Record viewing time（default5minute）
                    duration_minutes = 5.0  # default5minute
                    accumulated[category_id] += duration_minutes
                    current_total += duration_minutes
                    
                    # Update user status
                    user_agent.total_watched_time += duration_minutes
                    # make sure item_id is an integer type
                    item_id_int = int(item_id) if not isinstance(item_id, int) else item_id
                    user_agent.watched_items.append((item_id_int, category_id, duration_minutes))
                    user_agent.current_category_watch_time[category_id] = \
                        user_agent.current_category_watch_time.get(category_id, 0.0) + duration_minutes
                    
                    # Update record
                    record['watch_time'] = duration_minutes
                    record['cumulative_watch_time'] = current_total
                    
                    # If the target duration is reached，stop
                    if current_total >= self.target_watch_time:
                        break
                else:
                    # No click，Add to exclusion list
                    excluded_items.append(item_id)
        
        return user_records
    
    def simulate_all_users(self, n_recommendations_per_round: int = 10) -> List[Dict]:
        """
        Simulate all user interactions
        
        Args:
            n_recommendations_per_round: Recommended number of items per round
        
        Returns:
            List of interaction records for all users
        """
        all_records = []
        
        for user_agent in self.user_agents:
            print(f"Impersonating user {user_agent.user_id} interaction...")
            user_records = self.simulate_single_user(
                user_agent=user_agent,
                n_recommendations_per_round=n_recommendations_per_round
            )
            all_records.extend(user_records)
            
            # Print user interaction summary
            total_watch_time = user_agent.total_watched_time
            num_watched = len([r for r in user_records if r['watched']])
            print(f"  user {user_agent.user_id}: Watch time={total_watch_time:.2f}minute, "
                  f"Number of items viewed={num_watched}, Total interactions={len(user_records)}")
        
        self.interaction_records = all_records
        return all_records
    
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
            return {}
        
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
        
        summary = {
            'total_interactions': int(len(df)),
            'total_watched': int(df['watched'].sum()),
            'watch_rate': float(df['watched'].mean()),
            'total_watch_time': float(df['watch_time'].sum()),
            'avg_watch_time_per_item': float(df[df['watched']]['watch_time'].mean()) if df['watched'].sum() > 0 else 0.0,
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

