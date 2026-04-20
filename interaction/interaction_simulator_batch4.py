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


class BatchInteractionSimulator4:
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
                 output_dir: Optional[str] = None):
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
        
        # batch4 Do not use exploration budget and exploration history（Only make recommendations for equal-probable distributions）
        
        # Interaction record
        self.interaction_records = []
        
        # Failed user list（Used to record users who cannot compile during the first round of interaction）
        self.failed_users = set()
        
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
    
    def _get_user_watched_items_from_history(self, user_id) -> set:
        """
        Get all viewed items from user history of recommendation systemID（Across rounds）
        """
        watched_items = set()
        user_history = getattr(self.recommender, "user_history", None)
        index_item_map = getattr(self.recommender, "index_item_map", None)
        
        if user_history is not None and index_item_map is not None:
            # Try both string and integer typeskey
            uid_str = str(user_id)
            uid_int = user_id
            
            history_indices = []
            if uid_str in user_history:
                history_indices = user_history.get(uid_str, [])
            elif uid_int in user_history:
                history_indices = user_history.get(uid_int, [])
            
            for item_idx in history_indices:
                # Try both integer and string types
                item_id = index_item_map.get(item_idx, None)
                if item_id is None:
                    item_id = index_item_map.get(str(item_idx), None)
                if item_id is not None:
                    watched_items.add(item_id)
        return watched_items
    
    def _build_category_to_items_map(self) -> Dict[int, List[int]]:
        """
        Build a mapping of categories to item lists（fromitem_to_categoryReverse build）
        
        Returns:
            {category_id: [item_id, ...]}
        """
        category_to_items: Dict[int, List[int]] = defaultdict(list)
        for item_id, category_id in self.item_to_category.items():
            category_to_items[category_id].append(item_id)
        return category_to_items
    
    def _build_balanced_recommendations_by_category(
        self,
        user_id: int,
        total_items: int,
        exclude_items: Optional[set] = None
    ) -> List[Tuple[int, float]]:
        """
        Distribution by category，Called separately for each categoryDINrecommend，Then take the corresponding number of high-scoring items from each category。
        
        practice：
        1. First determine how many items to take from each category（Equally probable distribution）
        2. for each category，useDINofpredict_batchRate all items in this category
        3. Take the corresponding number of high-scoring items from each category
        4. Finally, sort by category，Ensure that users see an even distribution of recommendation list categories
        
        Args:
            user_id: userID
            total_items: total item quantity
            exclude_items: Collection of items to exclude（Optional）
        
        Returns:
            Recommended list [(item_id, score), ...]，Sort by category
        """
        if total_items <= 0:
            return []
        
        exclude_items = exclude_items or set()
        
        # Build a category-to-item mapping
        category_to_items = self._build_category_to_items_map()
        if not category_to_items:
            # If there is no category mapping，fallback to original method
            return []
        
        # Get all categories（Exclude categories with no items）
        all_categories = sorted([cat for cat, items in category_to_items.items() if len(items) > 0])
        if not all_categories:
            return []
        
        n_categories = len(all_categories)
        
        # Basic quota + Split the remainder equally
        base_quota = total_items // n_categories
        remainder = total_items % n_categories
        
        # Calculate quota for each category
        category_quotas: Dict[int, int] = {}
        for idx, cat in enumerate(all_categories):
            quota = base_quota + (1 if idx < remainder else 0)
            category_quotas[cat] = quota
        
        # for each category，batch callDINrecommend
        selected_by_category: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
        
        # Check if the recommender supportspredict_batch
        has_predict_batch = hasattr(self.recommender, 'predict_batch')
        
        try:
            from tqdm import tqdm
            category_iterator = tqdm(all_categories, desc="Generate recommendations by category", unit="category", leave=False)
        except ImportError:
            category_iterator = all_categories
        
        for cat in category_iterator:
            quota = category_quotas[cat]
            if quota <= 0:
                continue
            
            # Get all items in this category（Exclude excluded items）
            cat_items = [item_id for item_id in category_to_items[cat] if item_id not in exclude_items]
            if not cat_items:
                continue
            
            # Batch predict scores for all items in this category
            if has_predict_batch:
                # Use batch prediction（faster）
                scores = self.recommender.predict_batch(user_id, cat_items)
                # build(item_id, score)list
                cat_recommendations = [(item_id, float(score)) for item_id, score in zip(cat_items, scores)]
            else:
                # Fallback to forecast-by-cast
                cat_recommendations = []
                for item_id in cat_items:
                    score = self.recommender.predict(user_id, item_id)
                    cat_recommendations.append((item_id, float(score)))
            
            # Sort by score in descending order，Before picking upquotaindivual
            cat_recommendations.sort(key=lambda x: x[1], reverse=True)
            selected_by_category[cat] = cat_recommendations[:quota]
        
        # If there are not enough items in certain categories，Need to make up from other categories
        total_selected = sum(len(items) for items in selected_by_category.values())
        if total_selected < total_items:
            # Collect all unselected high score items
            leftover_items: List[Tuple[int, float]] = []
            for cat in all_categories:
                quota = category_quotas[cat]
                cat_items = [item_id for item_id in category_to_items[cat] if item_id not in exclude_items]
                if not cat_items:
                    continue
                
                # Batch prediction
                if has_predict_batch:
                    scores = self.recommender.predict_batch(user_id, cat_items)
                    cat_recommendations = [(item_id, float(score)) for item_id, score in zip(cat_items, scores)]
                else:
                    cat_recommendations = []
                    for item_id in cat_items:
                        score = self.recommender.predict(user_id, item_id)
                        cat_recommendations.append((item_id, float(score)))
                
                cat_recommendations.sort(key=lambda x: x[1], reverse=True)
                # PickquotaAll items after are used as the remaining pool
                if len(cat_recommendations) > quota:
                    leftover_items.extend(cat_recommendations[quota:])
            
            # Polling for replenishment by category
            leftover_by_category: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
            for item_id, score in leftover_items:
                category = self.item_to_category.get(item_id, 1)
                leftover_by_category[category].append((item_id, score))
            
            # The remaining items in each category are sorted in descending order of score
            for cat, items in leftover_by_category.items():
                items.sort(key=lambda x: x[1], reverse=True)
            
            # Calculate the currently selected quantity for each category
            selected_by_category_count: Dict[int, int] = {
                cat: len(items) for cat, items in selected_by_category.items()
            }
            
            # Polling to make up，Prioritize replenishment from categories with smaller quantities
            leftover_categories = sorted(leftover_by_category.keys())
            while total_selected < total_items and leftover_categories:
                # calculateleftover_categoriesThe current quantity of each category in
                category_counts = {}
                for cat in leftover_categories:
                    if cat in leftover_by_category and len(leftover_by_category[cat]) > 0:
                        category_counts[cat] = selected_by_category_count.get(cat, 0)
                
                if not category_counts:
                    break
                
                # Select the category with the lowest current number（If there are multiple，Select categoryIDsmallest）
                min_count = min(category_counts.values())
                candidates = [cat for cat, count in category_counts.items() if count == min_count]
                cat = min(candidates)
                
                if cat in leftover_by_category and len(leftover_by_category[cat]) > 0:
                    item_id, score = leftover_by_category[cat].pop(0)
                    selected_by_category[cat].append((item_id, score))
                    selected_by_category_count[cat] = selected_by_category_count.get(cat, 0) + 1
                    total_selected += 1
                    if len(leftover_by_category[cat]) == 0:
                        leftover_categories.remove(cat)
                        if not leftover_categories:
                            break
        
        # Each category is kept in descending order by score（Ensure that high scores within each category are given priority）
        for cat, items in selected_by_category.items():
            items.sort(key=lambda x: x[1], reverse=True)
        
        # Polling method alternately takes items from each category，Ensure that users see an even distribution of recommendation list categories
        final_items: List[Tuple[int, float]] = []
        category_lists = {cat: list(items) for cat, items in selected_by_category.items()}
        category_indices = {cat: 0 for cat in category_lists.keys()}
        
        # Poll until all items have been retrieved
        while len(final_items) < total_items:
            made_progress = False
            for cat in sorted(category_lists.keys()):
                if len(final_items) >= total_items:
                    break
                if category_indices[cat] < len(category_lists[cat]):
                    final_items.append(category_lists[cat][category_indices[cat]])
                    category_indices[cat] += 1
                    made_progress = True
            if not made_progress:
                break
        
        return final_items[:total_items]
    
    def _build_balanced_recommendations(
        self,
        raw_recommendations: List[Tuple[int, float]],
        total_items: int
    ) -> List[Tuple[int, float]]:
        """
        Draw items from the original recommendation list evenly by category，The composition length is total_items list of。
        
        【Deprecated】This method is reserved for backward compatibility，The new logic should use_build_balanced_recommendations_by_category。
        """
        if not raw_recommendations:
            return []
        
        # Prevent the number of requests from exceeding the original number of candidates
        total_items = min(total_items, len(raw_recommendations))
        if total_items <= 0:
            return []
        
        # Group by category
        recommendations_by_category: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
        for item_id, score in raw_recommendations:
            category = self.item_to_category.get(item_id, 1)
            recommendations_by_category[category].append((item_id, score))
        
        if not recommendations_by_category:
            # When category information cannot be found，Before intercepting directly total_items indivual
            return raw_recommendations[:total_items]
        
        # Each category is sorted by score from high to low.
        for cat, items in recommendations_by_category.items():
            items.sort(key=lambda x: x[1], reverse=True)
        
        categories = sorted(recommendations_by_category.keys())
        n_categories = len(categories)
        
        if n_categories == 0:
            return raw_recommendations[:total_items]
        
        # Basic quota + Split the remainder equally
        base_quota = total_items // n_categories
        remainder = total_items % n_categories
        
        selected_items: List[Tuple[int, float]] = []
        leftover_pool: List[Tuple[int, float]] = []
        
        for idx, cat in enumerate(categories):
            quota = base_quota + (1 if idx < remainder else 0)
            cat_items = recommendations_by_category[cat]
            if quota <= 0:
                # No quota，The entire category is put into the residual pool
                leftover_pool.extend(cat_items)
                continue
            
            take = min(quota, len(cat_items))
            if take > 0:
                selected_items.extend(cat_items[:take])
            if take < len(cat_items):
                # There are remaining high-scoring items in this category，Subsequent use can be used to make up for the shortage of places in other categories.
                leftover_pool.extend(cat_items[take:])
        
        # 【key】In order to maintain the equal probability distribution of the categories，When replenishing, you should also replenish it in a balanced manner according to categories.
        # If you haven't collected enough yet total_items，Need to be balanced by category from leftover_pool complement
        if len(selected_items) < total_items and leftover_pool:
            # Will leftover_pool Group by category
            leftover_by_category: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
            for item_id, score in leftover_pool:
                category = self.item_to_category.get(item_id, 1)
                leftover_by_category[category].append((item_id, score))
            
            # The remaining items in each category are sorted in descending order of score
            for cat, items in leftover_by_category.items():
                items.sort(key=lambda x: x[1], reverse=True)
            
            # Calculate the currently selected quantity for each category
            selected_by_category_count: Dict[int, int] = defaultdict(int)
            for item_id, score in selected_items:
                category = self.item_to_category.get(item_id, 1)
                selected_by_category_count[category] += 1
            
            # Calculate target quota for each category（For reference when making up）
            need = total_items - len(selected_items)
            # 【critical fix】When replenishing, priority will be given to categories with smaller quantities.，Ensure that the final number of each category is as balanced as possible
            leftover_categories = sorted(leftover_by_category.keys())
            if leftover_categories:
                # Polling to make up，Each time, priority is taken from the category with the smallest current number.1indivual
                while len(selected_items) < total_items and leftover_categories:
                    # calculateleftover_categoriesThe current quantity of each category in
                    category_counts = {}
                    for cat in leftover_categories:
                        if cat in leftover_by_category and len(leftover_by_category[cat]) > 0:
                            category_counts[cat] = selected_by_category_count.get(cat, 0)
                    
                    if not category_counts:
                        break
                    
                    # Select the category with the lowest current number（If there are multiple，Select categoryIDsmallest）
                    min_count = min(category_counts.values())
                    candidates = [cat for cat, count in category_counts.items() if count == min_count]
                    cat = min(candidates)  # Select categoryIDsmallest
                    
                    if cat in leftover_by_category and len(leftover_by_category[cat]) > 0:
                        selected_items.append(leftover_by_category[cat].pop(0))
                        selected_by_category_count[cat] = selected_by_category_count.get(cat, 0) + 1
                        if len(leftover_by_category[cat]) == 0:
                            leftover_categories.remove(cat)
                            if not leftover_categories:
                                break
        
        # 【critical modifications】In order to maintain the equal probability distribution of the categories，Not sorted by score，Instead, they are sorted by category
        # Group selected items by category
        selected_by_category: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
        for item_id, score in selected_items:
            category = self.item_to_category.get(item_id, 1)
            selected_by_category[category].append((item_id, score))
        
        # Each category is kept in descending order by score（Ensure that high scores within each category are given priority）
        for cat, items in selected_by_category.items():
            items.sort(key=lambda x: x[1], reverse=True)
        
        # Polling method alternately takes items from each category，Ensure that users see an even distribution of recommendation list categories
        final_items: List[Tuple[int, float]] = []
        category_lists = {cat: list(items) for cat, items in selected_by_category.items()}
        category_indices = {cat: 0 for cat in category_lists.keys()}
        
        # Poll until all items have been retrieved
        while len(final_items) < total_items:
            made_progress = False
            for cat in sorted(category_lists.keys()):
                if len(final_items) >= total_items:
                    break
                if category_indices[cat] < len(category_lists[cat]):
                    final_items.append(category_lists[cat][category_indices[cat]])
                    category_indices[cat] += 1
                    made_progress = True
            if not made_progress:
                break
        
        return final_items[:total_items]
    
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
        Batch-simulate interactions for all users (performance-optimized path).
        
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
        
        # Keep track of the items each user has dealt with this round（View or reject），
        # Only used to avoid repeated recommendations in the same round，Won't write back DIN history
        user_processed_items = {uid: set() for uid in all_user_ids}
        
        # 【This round】Generate recommendation lists for all users at once（static list）
        # If it is the first round，Try loading a saved recommendation list
        user_recommendation_queues = {}
        is_first_round = (self.round_num == 1)
        saved_recommendations_path = None
        loaded_from_cache = False
        
        if is_first_round and self.output_dir:
            saved_recommendations_path = os.path.join(self.output_dir, 'round_1_recommendations.json')
            print(f"\n[Check your saved recommendations list] Check path: {saved_recommendations_path}")
            print(f"  Output directory: {self.output_dir}")
            print(f"  Does the file exist?: {os.path.exists(saved_recommendations_path)}")
            if os.path.exists(saved_recommendations_path):
                file_size = os.path.getsize(saved_recommendations_path)
                print(f"  file size: {file_size:,} bytes")
                print(f"\n[Load a saved recommendation list] Discover your saved list of first round recommendations: {saved_recommendations_path}")
                try:
                    with open(saved_recommendations_path, 'r', encoding='utf-8') as f:
                        saved_data = json.load(f)
                    # Convert format：fromJSONConvert format to recommendation list format
                    # saved_dataFormat: {user_id: [[item_id, score], ...]}
                    # Create userIDmapping：Supports both string and integer types
                    all_user_ids_set = set(all_user_ids)
                    all_user_ids_str_set = {str(uid) for uid in all_user_ids}
                    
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
                            user_recommendation_queues[uid_matched] = recs
                    
                    # Recommended list for loading，Re-generate using the category-by-category recommendation method（Ensure equal probability distribution）
                    for uid in list(user_recommendation_queues.keys()):
                        exclude_items = user_processed_items.get(uid, set())
                        balanced_recs = self._build_balanced_recommendations_by_category(
                            user_id=uid,
                            total_items=pre_generate_size,
                            exclude_items=exclude_items
                        )
                        user_recommendation_queues[uid] = balanced_recs
                    
                    loaded_count = len(user_recommendation_queues)
                    print(f"  ✓ successfully loaded {loaded_count:,} Recommended list of users")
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
                            
                            # 【step2】right51Users under the age of：do it directly“Balanced extraction by category”，Not going on anymore batch0 rearrange
                            if missing_users_under_51:
                                try:
                                    from tqdm import tqdm
                                    user_iterator = tqdm(missing_users_under_51, desc="Post-processing(51under the age of-batch0)", unit="user", leave=False)
                                except ImportError:
                                    user_iterator = missing_users_under_51
                                
                                for uid in user_iterator:
                                    # Use the new recommendation method by category
                                    exclude_items = user_processed_items.get(uid, set())
                                    balanced_recs = self._build_balanced_recommendations_by_category(
                                        user_id=uid,
                                        total_items=pre_generate_size,
                                        exclude_items=exclude_items
                                    )
                                    user_recommendation_queues[uid] = balanced_recs
                            
                            # 【step3】right51Users over the age of：Also use the recommendation method by category
                            if missing_users_51_plus:
                                try:
                                    from tqdm import tqdm
                                    user_iterator = tqdm(missing_users_51_plus, desc="Post-processing(51years and above)", unit="user", leave=False)
                                except ImportError:
                                    user_iterator = missing_users_51_plus
                                
                                for uid in user_iterator:
                                    # Use the new recommendation method by category
                                    exclude_items = user_processed_items.get(uid, set())
                                    balanced_recs = self._build_balanced_recommendations_by_category(
                                        user_id=uid,
                                        total_items=pre_generate_size,
                                        exclude_items=exclude_items
                                    )
                                    user_recommendation_queues[uid] = balanced_recs
                        else:
                            for uid in missing_users:
                                # Use the new recommendation method by category
                                exclude_items = user_processed_items.get(uid, set())
                                balanced_recs = self._build_balanced_recommendations_by_category(
                                    user_id=uid,
                                    total_items=pre_generate_size,
                                    exclude_items=exclude_items
                                )
                                user_recommendation_queues[uid] = balanced_recs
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
                
                # No more distinction between age and execution batch0/batch3 rearrange，Directly perform balanced extraction by category on each user's candidate list
                try:
                    from tqdm import tqdm
                    user_iterator = tqdm(all_user_ids, desc="Structure and other category distribution recommended list", unit="user", leave=False)
                except ImportError:
                    user_iterator = all_user_ids
                
                for uid in user_iterator:
                    # Use the new recommendation method by category：Called separately for each categoryDINrecommend
                    exclude_items = user_processed_items.get(uid, set())
                    balanced_recs = self._build_balanced_recommendations_by_category(
                        user_id=uid,
                        total_items=pre_generate_size,
                        exclude_items=exclude_items
                    )
                    user_recommendation_queues[uid] = balanced_recs
            else:
                print("  warn: The recommender does not support batch recommendation，Generate one by one using（Poor performance）")
                try:
                    from tqdm import tqdm
                    user_iterator = tqdm(all_user_ids, desc="Generate recommendations", unit="user")
                except ImportError:
                    user_iterator = all_user_ids
                
                for uid in user_iterator:
                    # Use the new recommendation method by category：Called separately for each categoryDINrecommend
                    exclude_items = user_processed_items.get(uid, set())
                    balanced_recs = self._build_balanced_recommendations_by_category(
                        user_id=uid,
                        total_items=pre_generate_size,
                        exclude_items=exclude_items
                    )
                    user_recommendation_queues[uid] = balanced_recs
            
            rec_gen_time = time.time() - rec_gen_start
            total_recs = sum(len(q) for q in user_recommendation_queues.values())
            print(f"  ✓ Recommendation list generation completed (time consuming: {rec_gen_time:.1f}Second, {rec_gen_time/60:.2f}minute)")
            print(f"  ✓ symbiosis {total_recs:,} Recommended records，average per user {total_recs/len(all_user_ids):.1f} strip")
            
            # If it is the first round，Save recommendation list
            if is_first_round and self.output_dir:
                try:
                    os.makedirs(self.output_dir, exist_ok=True)
                    save_path = os.path.join(self.output_dir, 'round_1_recommendations.json')
                    # Convert format：Convert recommendation list toJSONSerializable format
                    # Recommended list format: {user_id: [[item_id, score], ...]}
                    save_data = {str(uid): recs for uid, recs in user_recommendation_queues.items()}
                    with open(save_path, 'w', encoding='utf-8') as f:
                        json.dump(save_data, f, ensure_ascii=False, indent=2)
                    print(f"  ✓ The first round recommendation list has been saved to: {save_path}")
                except Exception as e:
                    print(f"  warn: Failed to save first round recommendation list: {e}")
        else:
            if loaded_from_cache:
                total_recs = sum(len(q) for q in user_recommendation_queues.values())
                print(f"  ✓ shared use {total_recs:,} Recommended records，average per user {total_recs/len(all_user_ids):.1f} strip")
        
        # This round’s interaction record and historical update buffer
        pending_history_updates = []
        per_user_category_watch_time = {uid: defaultdict(float) for uid in all_user_ids}
        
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
                        print(f"user {uid} Compilation failed，jump over（No. {failed_user_count} indivual）")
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
                
                # no longer distinguish between age and batch0/batch3 rearrange，Directly generate additional lists by category balancing
                total_new_recs = 0
                try:
                    from tqdm import tqdm
                    user_iterator = tqdm(users_need_more, desc="Added structure and other category distribution recommendation list", unit="user", leave=False)
                except ImportError:
                    user_iterator = users_need_more
                
                for uid in user_iterator:
                    # Use the new recommendation method by category：Called separately for each categoryDINrecommend
                    exclude_items = user_processed_items.get(uid, set())
                    new_recs = self._build_balanced_recommendations_by_category(
                        user_id=uid,
                        total_items=pre_generate_size,
                        exclude_items=exclude_items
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
                    # Use the new recommendation method by category：Called separately for each categoryDINrecommend
                    exclude_items = user_processed_items.get(uid, set())
                    new_recs = self._build_balanced_recommendations_by_category(
                        user_id=uid,
                        total_items=pre_generate_size,
                        exclude_items=exclude_items
                    )
                    if new_recs:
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

