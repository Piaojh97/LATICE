"""
Parallel interactive simulator：Using multiple processes to handle user interactions in parallel
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
import time
from collections import defaultdict
import multiprocessing as mp
from functools import partial
import pickle
import os
import sys
import torch

from agent.user_agent import UserAgent

# Add project root directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, project_root)


# global variables，for sharing among worker processes
_global_recommender_path = None
_global_items_df_path = None

def _simulate_user_worker(args):
    """
    Worker process function：Simulate a single user's interaction（Need to be defined at module level，so thatpickle）
    
    Args:
        args: (user_agent_data, recommender_path, items_df_path, 
               item_to_category, target_watch_time, n_recommendations_per_round)
    
    Returns:
        user_records: List of interaction records for this user
    """
    (user_agent_data, recommender_path, items_df_path, 
     item_to_category, target_watch_time, n_recommendations_per_round) = args
    
    # Reimport（in child process）
    import sys
    import os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    
    from agent.user_agent import UserAgent
    from algorithm.DIN import DINRecommender
    from recommendersys.config import DIN_CONFIG
    
    # Rebuild userAgent
    user_agent = UserAgent(user_agent_data['persona'], 
                          random_seed=user_agent_data.get('random_seed'))
    
    # Load recommendation system（One copy per process，Avoid sharing issues）
    # Notice：Each process will load the model intoCPU（avoidGPUmemory conflict）
    recommender = DINRecommender(
        embedding_dim=DIN_CONFIG['embedding_dim'],
        hidden_units=DIN_CONFIG['hidden_units'],
        learning_rate=DIN_CONFIG['learning_rate'],
        batch_size=DIN_CONFIG['batch_size'],
        n_epochs=DIN_CONFIG['n_epochs'],
        max_history_len=DIN_CONFIG['max_history_len'],
        device=torch.device('cpu')  # Child process usesCPU，avoidGPUmemory conflict
    )
    recommender.load(recommender_path)
    
    # Load item data
    items_df = pd.read_csv(items_df_path, encoding='utf-8-sig')
    
    # Helper function：Obtain user history viewed items from recommendation system
    def get_user_watched_items_from_history(user_id, recommender):
        """Get all viewed items from user history of recommendation systemID"""
        watched_items = set()
        if (recommender.user_history is not None and 
            user_id in recommender.user_history and
            recommender.index_item_map is not None):
            history_indices = recommender.user_history.get(user_id, [])
            for item_idx in history_indices:
                if item_idx in recommender.index_item_map:
                    item_id = recommender.index_item_map[item_idx]
                    watched_items.add(item_id)
        return watched_items
    
    # Helper function：Get user category preferences
    def get_user_category_preferences(user_agent, item_to_category):
        """Get the user's category preference distribution（Based on historical viewing time）"""
        category_watch_time = {}
        total_watch_time = 0.0
        
        for item_tuple in user_agent.watched_items:
            if len(item_tuple) >= 3:
                item_id, category, watch_time = item_tuple[0], item_tuple[1], item_tuple[2]
                if category not in category_watch_time:
                    category_watch_time[category] = 0.0
                category_watch_time[category] += watch_time
                total_watch_time += watch_time
        
        if total_watch_time == 0:
            return {}
        
        return {cat: wt / total_watch_time for cat, wt in category_watch_time.items()}
    
    # Helper function：Identify core preference categories and exploration categories
    def identify_core_preference_categories(user_agent, item_to_category, n_core=3):
        """Identify users’ core preference categories and exploration categories"""
        category_preferences = get_user_category_preferences(user_agent, item_to_category)
        
        if len(category_preferences) == 0:
            return {}, {}
        
        # Sort by preference score
        sorted_categories = sorted(
            category_preferences.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # core preference categories：Top Nindivual，And the cumulative proportion exceeds50%category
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
    
    # Helper function：Limit the category diversity of your recommendation list（Improved version）
    def limit_recommendations_by_category_diversity(recommendations, user_agent, item_to_category,
                                                     core_ratio=0.50, exploration_ratio=0.30,
                                                     n_core_categories=3, min_items_per_category=3):
        """Limit recommendation list based on category diversity，Implement core preferences+explore+random balancing strategy"""
        if len(recommendations) == 0:
            return []
        
        # Recommendations grouped by category
        recommendations_by_category = {}
        for item_id, score in recommendations:
            category = item_to_category.get(item_id, 1)
            if category not in recommendations_by_category:
                recommendations_by_category[category] = []
            recommendations_by_category[category].append((item_id, score))
        
        # Get the user's core preference categories and exploration categories
        core_categories, exploration_categories = identify_core_preference_categories(
            user_agent, item_to_category, n_core=n_core_categories
        )
        
        total_items = len(recommendations)
        limited_recommendations = []
        
        # If there is no preference history（new user），priority usepersonaCategory distribution of（Round 1hour）
        if len(core_categories) == 0:
            # priority1: try to start frompersonaGet category distribution（Round 1used when）
            if hasattr(user_agent, 'persona'):
                persona = user_agent.persona
                if 'content_preferences' in persona:
                    prefs = persona['content_preferences']
                    if isinstance(prefs, dict) and 'category_distribution' in prefs:
                        persona_dist = prefs['category_distribution']
                        # usepersonaofTopcategories as core categories
                        try:
                            sorted_persona = sorted(
                                persona_dist.items(),
                                key=lambda x: float(x[1]),
                                reverse=True
                            )[:n_core_categories]
                            
                            if len(sorted_persona) > 0:
                                core_categories = {int(cat): float(prop) for cat, prop in sorted_persona}
                                # Normalized core category weights
                                total_core_weight = sum(core_categories.values())
                                if total_core_weight > 0:
                                    core_categories = {cat: w / total_core_weight for cat, w in core_categories.items()}
                                
                                # Set exploration categories（All other categories）
                                exploration_categories = {
                                    cat: 1.0 / len(recommendations_by_category) 
                                    for cat in recommendations_by_category.keys() 
                                    if cat not in core_categories
                                }
                        except (ValueError, TypeError, KeyError) as e:
                            # ifpersonaThere is a problem with the data format，continue to useDINmodelTopcategory
                            pass
            
            # priority2: ifpersonaNot available，Sorted using recommendation scoreTopcategory（DINModel prediction）
            if len(core_categories) == 0:
                # Sort by category highest score，chooseTopcategory
                category_max_scores = {
                    cat: max(s[1] for s in items) 
                    for cat, items in recommendations_by_category.items()
                }
                sorted_categories = sorted(
                    category_max_scores.items(),
                    key=lambda x: x[1],
                    reverse=True
                )[:n_core_categories]
                
                core_categories = {cat: 1.0 / len(sorted_categories) for cat, _ in sorted_categories}
                exploration_categories = {
                    cat: 1.0 / len(recommendations_by_category) 
                    for cat in recommendations_by_category.keys() 
                    if cat not in core_categories
                }
        
        # Apply maximum proportion limit for a single category（40%）
        max_category_quota_ratio = 0.40  # A single category accounts for the most40%
        max_category_quota = max(1, int(total_items * max_category_quota_ratio))
        
        # 1. core preference categories：distribute50%recommended amount（subject to a single category40%limit）
        n_core_items = int(total_items * core_ratio)
        if len(core_categories) > 0:
            # Distribute the number of recommendations for core categories in proportion to preference
            total_core_preference = sum(core_categories.values())
            for category, preference in core_categories.items():
                if category in recommendations_by_category:
                    category_items = int(n_core_items * preference / total_core_preference) if total_core_preference > 0 else 0
                    category_items = max(min_items_per_category, category_items)
                    # Apply maximum proportion limit for a single category
                    category_items = min(category_items, max_category_quota)
                    
                    items = sorted(recommendations_by_category[category], key=lambda x: x[1], reverse=True)
                    limited_recommendations.extend(items[:category_items])
        
        # 2. Explore categories：distribute30%recommended amount（Make sure it really takes effect）
        n_exploration_items = int(total_items * exploration_ratio)
        # Make sure you have enough categories to explore，At least5categories
        n_exploration_categories = min(10, max(5, len(exploration_categories)))  # At least5indivual，most10indivual
        
        if len(exploration_categories) > 0:
            # Choose from Explore Categories，Give priority to those with high recommendation scores
            sorted_exploration = sorted(
                exploration_categories.items(),
                key=lambda x: x[1],
                reverse=True
            )[:n_exploration_categories]
            
            exploration_items_pool = []
            # Make sure there are items for each exploration category
            items_per_exploration_category = max(1, n_exploration_items // n_exploration_categories)
            
            for category, _ in sorted_exploration:
                if category in recommendations_by_category:
                    items = sorted(recommendations_by_category[category], key=lambda x: x[1], reverse=True)
                    # Each exploration category takes at leastitems_per_exploration_categoryindivual，Take the mostTop 10indivual
                    n_items_for_category = min(items_per_exploration_category, len(items), 10)
                    exploration_items_pool.extend(items[:n_items_for_category])
            
            # Sort by score，PickTop N（ensure thatexploration_ratio）
            exploration_items_pool.sort(key=lambda x: x[1], reverse=True)
            limited_recommendations.extend(exploration_items_pool[:n_exploration_items])
        
        # 3. If there are still places left，Replenish from all categories（High priority scores，But accept40%limit）
        remaining_slots = total_items - len(limited_recommendations)
        if remaining_slots > 0:
            added_items = {item_id for item_id, _ in limited_recommendations}
            
            # Count the number of items currently added in each category
            category_counts = {}
            for item_id, _ in limited_recommendations:
                cat = item_to_category.get(item_id, 1)
                category_counts[cat] = category_counts.get(cat, 0) + 1
            
            # Choose from all categories，But make sure not to exceed40%limit
            all_remaining_items = []
            for category, items in recommendations_by_category.items():
                current_count = category_counts.get(category, 0)
                max_allowed = max_category_quota - current_count
                
                if max_allowed > 0:
                    for item_id, score in items:
                        if item_id not in added_items:
                            all_remaining_items.append((item_id, score))
                            if len([x for x in all_remaining_items if item_to_category.get(x[0], 1) == category]) >= max_allowed:
                                break
            
            all_remaining_items.sort(key=lambda x: x[1], reverse=True)
            limited_recommendations.extend(all_remaining_items[:remaining_slots])
        
        # final inspection：Ensure that a single category does not exceed40%
        final_category_counts = {}
        for item_id, _ in limited_recommendations:
            cat = item_to_category.get(item_id, 1)
            final_category_counts[cat] = final_category_counts.get(cat, 0) + 1
        
        # If a category exceeds40%，Need to be reallocated
        for cat, count in final_category_counts.items():
            if count > max_category_quota:
                # Remove items that exceed limits
                items_to_remove = []
                for i, (item_id, score) in enumerate(limited_recommendations):
                    if item_to_category.get(item_id, 1) == cat:
                        items_to_remove.append(i)
                        if len(items_to_remove) >= (count - max_category_quota):
                            break
                
                # Remove from back to front（Keep high score items）
                for i in reversed(items_to_remove):
                    limited_recommendations.pop(i)
        
        # Sort by score
        limited_recommendations.sort(key=lambda x: x[1], reverse=True)
        return limited_recommendations
    
    # Helper function：Add random items to recommended list（Enhanced version：Make sure to cover all categories）
    def add_random_items_to_recommendations(recommendations, all_watched_items, item_to_category,
                                            recommender, ratio_random=0.2):
        """Add random items to recommended list（90%Preference + 10%random），Make sure random items cover all categories"""
        if len(recommendations) == 0:
            return []
        
        import random
        
        # Count the number of random items
        n_preference = len(recommendations)
        n_random = int(n_preference * ratio_random / (1 - ratio_random))
        
        if n_random == 0:
            return recommendations
        
        # Count the number of items in each category currently recommended
        recommendation_item_ids = {item_id for item_id, _ in recommendations}
        current_categories = set()
        for item_id, _ in recommendations:
            cat = item_to_category.get(item_id, 1)
            current_categories.add(cat)
        
        # Choose randomly from all items（Exclude watched and recommended）
        all_item_ids = set(item_to_category.keys())
        available_items = all_item_ids - all_watched_items - recommendation_item_ids
        
        if len(available_items) == 0:
            return recommendations
        
        # Available items grouped by category
        available_by_category = {}
        all_categories = set()
        for item_id in available_items:
            cat = item_to_category.get(item_id, 1)
            all_categories.add(cat)
            if cat not in available_by_category:
                available_by_category[cat] = []
            available_by_category[cat].append(item_id)
        
        # Make sure random items cover all categories（Prioritize categories not currently included in recommendations）
        random_recommendations = []
        categories_to_explore = list(all_categories - current_categories)  # Prioritize exploring new categories
        categories_to_explore.extend(list(current_categories))  # Then add existing categories
        
        # For each category select at least1random items（if available）
        items_per_category = max(1, n_random // len(categories_to_explore)) if len(categories_to_explore) > 0 else 0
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
        
        # If there are still places left，Choose randomly from all available items
        if remaining_random_slots > 0:
            remaining_available = [item_id for items in available_by_category.values() for item_id in items]
            if len(remaining_available) > 0:
                n_additional = min(remaining_random_slots, len(remaining_available))
                additional_selected = random.sample(remaining_available, n_additional)
                for item_id in additional_selected:
                    random_recommendations.append((item_id, random.uniform(0.3, 0.5)))
        
        # Merge and sort recommendation lists
        final_recommendations = recommendations + random_recommendations
        final_recommendations.sort(key=lambda x: x[1], reverse=True)
        
        return final_recommendations
    
    # Helper function：ensure continuity5Avoid duplication of similar content in recommended items
    def ensure_no_consecutive_same_category(recommendations, item_to_category, recent_categories, window_size=5):
        """
        Rearrange recommended list，ensure continuitywindow_sizeAvoid duplication of similar content in items
        
        Args:
            recommendations: Recommended list，The format is [(item_id, score), ...]
            item_to_category: thingIDMapping to categories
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
                item_category = item_to_category.get(item_id, 1)
                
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
                item_category = item_to_category.get(item_id, 1)
                
                reordered_recommendations.append((item_id, score))
                
                # update window
                current_window_categories.append(item_category)
                if len(current_window_categories) > window_size:
                    current_window_categories.pop(0)
        
        return reordered_recommendations
    
    # Reset user status
    user_agent.reset_state()
    user_records = []
    round_num = 0
    # Only record items that have been actually viewed in the current round（Used to remove duplicates）
    watched_item_ids_current_round = set()
    # Track the categories of items recently recommended by users（Used to avoid duplication of consecutive similar content）
    recent_recommended_categories = []
    max_rounds = 1000
    
    # simulate interaction
    while user_agent.total_watched_time < target_watch_time and round_num < max_rounds:
        round_num += 1
        recommendation_batch = 0  # Record the number of recommended batches in this round
        
        # Keep recommending this round，Until the target duration is reached or new recommendations cannot be obtained
        while user_agent.total_watched_time < target_watch_time:
            recommendation_batch += 1
            
            # Get recommendation list（Exclude all historically viewed items）
            try:
                # Get all historically viewed items from the recommendation system（Across rounds）
                historical_watched_items = get_user_watched_items_from_history(
                    user_agent.user_id, recommender
                )
                
                # Merge items viewed in the current round
                all_watched_items = historical_watched_items | watched_item_ids_current_round
                
                # Build exclusion list（Used in recommendation systems）
                user_ratings_df = pd.DataFrame([
                    {'movieId': item_id} for item_id in all_watched_items
                ])
                
                # Exclude all viewed items from recommendations
                # Significantly increase the number of recommendations：At least recommended every round500-1000items，Make sure there are enough candidates
                min_recommendations = max(500, n_recommendations_per_round * 50)
                raw_recommendations = recommender.recommend(
                    user_id=user_agent.user_id,
                    n_recommendations=min_recommendations,
                    exclude_rated=True if len(user_ratings_df) > 0 else False,
                    user_ratings=user_ratings_df if len(user_ratings_df) > 0 else None
                )
                
                # Limit recommendations based on category diversity
                recommendations = limit_recommendations_by_category_diversity(
                    raw_recommendations,
                    user_agent,
                    item_to_category,
                    core_ratio=0.50,
                    exploration_ratio=0.30,
                    n_core_categories=3,
                    min_items_per_category=3
                )
                
                # Add to20%of random items，80%Keep recommended by preference
                recommendations = add_random_items_to_recommendations(
                    recommendations,
                    all_watched_items,
                    item_to_category,
                    recommender,
                    ratio_random=0.2
                )
                
                # Apply continuously5Constraints to avoid duplication of similar content in items
                recommendations = ensure_no_consecutive_same_category(
                    recommendations,
                    item_to_category,
                    recent_recommended_categories,
                    window_size=5
                )
                
                # If the recommended quantity is still insufficient，Try to get more recommendations and filter manually
                if len(recommendations) < 100:
                    try:
                        max_recommendations = min(10000, recommender.n_items)  # Most recommended of all items
                        all_recommendations_raw = recommender.recommend(
                            user_id=user_agent.user_id,
                            n_recommendations=max_recommendations,
                            exclude_rated=False,
                            user_ratings=None
                        )
                        # Manually filter viewed items
                        all_recommendations = [
                            (item_id, score) for item_id, score in all_recommendations_raw
                            if item_id not in all_watched_items
                        ]
                        # Apply category diversity restrictions again
                        recommendations = limit_recommendations_by_category_diversity(
                            all_recommendations,
                            user_agent,
                            item_to_category,
                            core_ratio=0.50,
                            exploration_ratio=0.30,
                            n_core_categories=3,
                            min_items_per_category=3
                        )
                        # Add random items
                        recommendations = add_random_items_to_recommendations(
                            recommendations,
                            all_watched_items,
                            item_to_category,
                            recommender,
                            ratio_random=0.2
                        )
                        # Apply continuously5Constraints to avoid duplication of similar content in items
                        recommendations = ensure_no_consecutive_same_category(
                            recommendations,
                            item_to_category,
                            recent_recommended_categories,
                            window_size=5
                        )
                    except Exception as e:
                        pass
                
                # If there is still no recommendation，Indicates that all items have been processed
                if len(recommendations) == 0:
                    historical_watched_items = get_user_watched_items_from_history(
                        user_agent.user_id, recommender
                    )
                    all_watched_count = len(historical_watched_items | watched_item_ids_current_round)
                    print(f"  warn: user {user_agent.user_id} In the first{round_num}wheel{recommendation_batch}Unable to obtain new recommendations after approval，"
                          f"Number of items processed={all_watched_count}/{recommender.n_items}，"
                          f"Current viewing time={user_agent.total_watched_time:.2f}minute")
                    break  # Exit inner loop，Go to next round
                    
            except Exception as e:
                print(f"warn: user {user_agent.user_id} Recommendation failed: {e}")
                import traceback
                traceback.print_exc()
                break  # Exit inner loop
            
            # Processing recommendation lists
            items_processed_in_batch = 0
            for item_id, predicted_score in recommendations:
                if user_agent.total_watched_time >= target_watch_time:
                    break
                
                # If the item has already been processed in the current round，jump over（Avoid duplication of processing）
                if item_id in watched_item_ids_current_round:
                    continue
                
                items_processed_in_batch += 1
                
                # Get item category
                item_category = item_to_category.get(item_id, 1)
                
                # Update recently recommended item categories（Constraints for the next batch of recommendations）
                recent_recommended_categories.append(item_category)
                if len(recent_recommended_categories) > 5:
                    recent_recommended_categories.pop(0)
                
                # User decides whether to watch
                watch, watch_time = user_agent.decide_watch(
                    item_id=item_id,
                    item_category=item_category,
                    predicted_score=predicted_score,
                    item_duration=5.0
                )
                
                # Record interaction
                record = {
                    'round': round_num,
                    'user_id': user_agent.user_id,
                    'item_id': item_id,
                    'item_category': item_category,
                    'predicted_score': predicted_score,
                    'watched': watch,
                    'watch_time': watch_time if watch else 0.0,
                    'cumulative_watch_time': user_agent.total_watched_time,
                    'timestamp': time.time()
                }
                user_records.append(record)
                
                # Only items that are actually viewed are added to the watched collection，and update the recommendation system history
                if watch:
                    watched_item_ids_current_round.add(item_id)
                    
                    # Update user history of recommendation system（Used for next batch of recommendations）
                    try:
                        new_interaction = pd.DataFrame([{
                            'userId': user_agent.user_id,
                            'movieId': item_id,
                            'label': 1,
                            'Timestamp': int(time.time())
                        }])
                        recommender.update_user_history(new_interaction)
                    except Exception as e:
                        pass
                else:
                    # For rejected items，Also marked as processed（Avoid repeated recommendations in the same round）
                    watched_item_ids_current_round.add(item_id)
            
            # If all recommended items in this batch have been processed，Continue to get the next batch of recommendations
            # （The cycle will continue，Get recommendations again，Unless the target duration is reached or new recommendations cannot be obtained）
    
    return {
        'user_id': user_agent.user_id,
        'records': user_records,
        'total_watch_time': user_agent.total_watched_time,
        'num_watched': len([r for r in user_records if r['watched']])
    }


class ParallelInteractionSimulator:
    """
    Parallel interactive simulator class：Using multiple processes to handle user interactions in parallel
    """
    
    def __init__(self, recommender, items_df: pd.DataFrame, 
                 user_agents: List[UserAgent],
                 target_watch_time: float = 300.0,
                 n_workers: Optional[int] = None):
        """
        Initialize the parallel interactive simulator
        
        Args:
            recommender: Well-trained recommendation system（DINRecommender）
            items_df: thingDataFrame
            user_agents: userAgentlist
            target_watch_time: Target watch time（minute）
            n_workers: Number of worker processes（NoneIndicates the use ofCPUNumber of cores）
        """
        self.recommender = recommender
        self.items_df = items_df
        self.user_agents = user_agents
        self.target_watch_time = target_watch_time
        
        # Set the number of worker processes
        if n_workers is None:
            # Used by defaultCPUNumber of cores，but no more than64（GPUNumber of worker processes）
            n_workers = min(mp.cpu_count(), 64)
        self.n_workers = n_workers
        
        # Build itemsIDMapping to categories
        self.item_to_category = self._build_item_category_map()
        
        # Interaction record
        self.interaction_records = []
    
    def _build_item_category_map(self) -> Dict[int, int]:
        """Build itemsIDMapping to categories"""
        item_to_category = {}
        
        try:
            from data.shortvideo4.category_mapping_sv2_to_sv3 import map_level1_to_sv3_category
            
            for _, row in self.items_df.iterrows():
                item_id = int(row['pid'])
                if 'level_1_id' in row and pd.notna(row['level_1_id']):
                    level_1_id = int(row['level_1_id'])
                    category_id = map_level1_to_sv3_category(level_1_id)
                    item_to_category[item_id] = category_id
                else:
                    category_id = (item_id % 35) + 1
                    item_to_category[item_id] = category_id
        except ImportError:
            for _, row in self.items_df.iterrows():
                item_id = int(row['pid'])
                category_id = (item_id % 35) + 1
                item_to_category[item_id] = category_id
        
        return item_to_category
    
    def simulate_all_users(self, n_recommendations_per_round: int = 10) -> List[Dict]:
        """
        Simulate all user interactions in parallel
        
        Args:
            n_recommendations_per_round: Recommended number of items per round
        
        Returns:
            List of interaction records for all users
        """
        print(f"\nStart parallel simulation {len(self.user_agents)} user interaction...")
        print(f"use {self.n_workers} work processes")
        
        # Save temporary files（For passing to child process）
        temp_dir = "temp_interaction_parallel"
        os.makedirs(temp_dir, exist_ok=True)
        
        items_df_path = os.path.join(temp_dir, "items_df.csv")
        
        # Save recommendation system（The child process will reload）
        # First try using an existing model path
        recommender_path = getattr(self.recommender, '_saved_path', None)
        
        # Check if the path exists
        if recommender_path:
            model_file = recommender_path + "_model.pt" if not recommender_path.endswith("_model.pt") else recommender_path
            if not os.path.exists(model_file):
                recommender_path = None
        
        if recommender_path is None:
            # Temporarily save recommendation system
            recommender_path = os.path.join(temp_dir, "recommender_temp")
            try:
                print(f"Temporarily save the recommendation system to: {recommender_path}")
                self.recommender.save(recommender_path, save_format='csv')
                self.recommender._saved_path = recommender_path
            except Exception as e:
                print(f"warn: Failed to save recommendation system: {e}")
                # Use default path
                recommender_path = "recommendersys/din_model_watch_time"
                print(f"Use default path: {recommender_path}")
        
        # save itemsDataFrame
        self.items_df.to_csv(items_df_path, index=False, encoding='utf-8-sig')
        
        # Prepare task parameters
        tasks = []
        for i, user_agent in enumerate(self.user_agents):
            user_agent_data = {
                'persona': user_agent.persona,
                'random_seed': 42 + i  # Maintain random seed consistency
            }
            tasks.append((
                user_agent_data,
                recommender_path,
                items_df_path,
                self.item_to_category,
                self.target_watch_time,
                n_recommendations_per_round
            ))
        
        # Parallel processing using process pool
        start_time = time.time()
        all_results = []
        total_users = len(self.user_agents)
        
        print(f"\n⏳ Start parallel processing {total_users} users...")
        print(f"   Number of worker processes: {self.n_workers}")
        print(f"   Number of recommendations per round: {n_recommendations_per_round}")
        
        with mp.Pool(processes=self.n_workers) as pool:
            # useimap_unorderedto get progress
            results = pool.imap_unordered(_simulate_user_worker, tasks)
            
            completed = 0
            last_progress_time = start_time
            for result in results:
                completed += 1
                all_results.append(result)
                current_time = time.time()
                elapsed = current_time - start_time
                
                # every completed10users or each10Print progress once every second
                if completed % 10 == 0 or completed == total_users or (current_time - last_progress_time) >= 10:
                    last_progress_time = current_time
                    progress_pct = (completed / total_users) * 100
                    avg_time_per_user = elapsed / completed if completed > 0 else 0
                    remaining_users = total_users - completed
                    estimated_remaining = avg_time_per_user * remaining_users
                    
                    print(f"  📈 schedule: {completed}/{total_users} ({progress_pct:.1f}%) "
                          f"| Elapsed time: {elapsed:.0f}Second ({elapsed/60:.1f}minute) "
                          f"| average: {avg_time_per_user:.1f}Second/user", end="")
                    if remaining_users > 0 and completed > 0:
                        print(f" | Estimated remaining: {estimated_remaining:.0f}Second ({estimated_remaining/60:.1f}minute)")
                    else:
                        print()
        
        elapsed_time = time.time() - start_time
        
        # Merge records for all users
        all_records = []
        total_watch_time_sum = 0
        total_watched_items = 0
        total_interactions = 0
        
        # Statistics（Don't print each user's details，Only print statistics）
        for result in all_results:
            all_records.extend(result['records'])
            total_watch_time_sum += result['total_watch_time']
            total_watched_items += result['num_watched']
            total_interactions += len(result['records'])
        
        self.interaction_records = all_records
        
        print(f"\n✅ Parallel simulation completed！")
        print(f"   📊 Statistics:")
        print(f"      Total time spent: {elapsed_time:.1f}Second ({elapsed_time/60:.2f}minute)")
        print(f"      average per user: {elapsed_time/len(self.user_agents):.2f}Second")
        print(f"      Total watch time: {total_watch_time_sum:.2f}minute")
        print(f"      Total number of items viewed: {total_watched_items}")
        print(f"      Total interactions: {total_interactions}")
        print(f"      Average viewing time per user: {total_watch_time_sum/len(self.user_agents):.2f}minute")
        
        # Clean temporary files
        try:
            import shutil
            if os.path.exists(temp_dir) and temp_dir.startswith("temp_"):
                shutil.rmtree(temp_dir)
        except:
            pass
        
        return all_records
    
    def save_interactions(self, output_path: str):
        """Save interaction records toCSVdocument"""
        if len(self.interaction_records) == 0:
            print("warn: No interaction record to save")
            return
        
        df = pd.DataFrame(self.interaction_records)
        df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"Interaction record saved to: {output_path}")
    
    def get_interaction_summary(self) -> Dict:
        """Get interaction summary statistics"""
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

