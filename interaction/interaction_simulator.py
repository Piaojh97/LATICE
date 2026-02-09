"""
交互模拟器：模拟推荐系统与用户之间的交互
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
    交互模拟器类：管理推荐系统和用户Agent之间的交互
    """
    
    def __init__(self, recommender, items_df: pd.DataFrame, 
                 user_agents: List[UserAgent],
                 target_watch_time: float = 300.0,
                 training_data: Optional[List[Dict]] = None):
        """
        初始化交互模拟器
        
        Args:
            recommender: 训练好的推荐系统（DINRecommender）（不再使用，保留以兼容）
            items_df: 物品DataFrame，需包含pid和level_1_id列
            user_agents: 用户Agent列表
            target_watch_time: 目标观看时长（分钟），默认300分钟（5小时）
            training_data: 训练数据列表，用于训练CategoryDistributionRecommender
        """
        self.recommender = recommender
        self.items_df = items_df
        self.user_agents = user_agents
        self.target_watch_time = target_watch_time
        
        # 构建物品ID到类别的映射
        self.item_to_category = self._build_item_category_map()
        
        # 初始化类别分布推荐器
        self.category_recommender = CategoryDistributionRecommender(n_categories=35)
        if training_data:
            self.category_recommender.fit(training_data)
        
        # 初始化物品推荐器（复用物品数据）
        self.item_recommender = ItemRecommender(
            items_df=items_df,
            item_to_category=self.item_to_category
        )
        
        # 交互记录
        self.interaction_records = []
    
    def _build_item_category_map(self) -> Dict[int, int]:
        """
        构建物品ID到类别的映射
        
        Returns:
            {item_id: category_id}
        """
        item_to_category = {}
        
        # 需要导入类别映射函数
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
                    # 如果没有level_1_id，使用默认映射
                    category_id = (item_id % 35) + 1
                    item_to_category[item_id] = category_id
        except ImportError:
            print("警告: 无法导入类别映射函数，使用默认映射")
            # 使用默认映射：根据item_id模35+1得到类别（1-35）
            for _, row in self.items_df.iterrows():
                item_id = int(row['pid'])
                category_id = (item_id % 35) + 1
                item_to_category[item_id] = category_id
        
        return item_to_category
    
    def get_item_category(self, item_id: int) -> int:
        """
        获取物品类别
        
        Args:
            item_id: 物品ID
        
        Returns:
            类别ID
        """
        return self.item_to_category.get(item_id, 1)  # 默认类别1
    
    def _get_user_category_preferences(self, user_agent) -> dict:
        """
        获取用户的类别偏好分布（基于历史观看时长）
        
        Args:
            user_agent: 用户Agent
        
        Returns:
            类别偏好字典 {category_id: preference_score}，已归一化到0-1
        """
        category_watch_time = {}
        total_watch_time = 0.0
        
        # 统计历史观看时长（包括当前轮次）
        # 注意：watched_items格式为 [(item_id, category, watch_time), ...]
        for item_tuple in user_agent.watched_items:
            if len(item_tuple) >= 3:
                item_id, category, watch_time = item_tuple[0], item_tuple[1], item_tuple[2]
                if category not in category_watch_time:
                    category_watch_time[category] = 0.0
                category_watch_time[category] += watch_time
                total_watch_time += watch_time
        
        # 如果没有历史数据，返回空字典（表示无偏好）
        if total_watch_time == 0:
            return {}
        
        # 归一化到0-1
        category_preferences = {
            cat: watch_time / total_watch_time 
            for cat, watch_time in category_watch_time.items()
        }
        
        return category_preferences
    
    def _identify_core_preference_categories(self, user_agent, n_core: int = 3) -> tuple:
        """
        识别用户的核心偏好类别和探索类别（与 batch0 对齐）
        
        Args:
            user_agent: 用户Agent
            n_core: 核心偏好类别数量（默认3个）
        
        Returns:
            (core_categories, exploration_categories): 
            - core_categories: {category_id: preference_score} 核心偏好类别
            - exploration_categories: {category_id: preference_score} 探索类别
        """
        category_preferences = self._get_user_category_preferences(user_agent)
        
        if len(category_preferences) == 0:
            return {}, {}
        
        # 按偏好分数排序
        sorted_categories = sorted(
            category_preferences.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # 核心偏好类别：Top N个，且占比累计超过70%的类别
        core_categories = {}
        cumulative_proportion = 0.0
        
        for cat_id, prop in sorted_categories:
            if len(core_categories) < n_core and cumulative_proportion < 0.7:
                core_categories[cat_id] = prop
                cumulative_proportion += prop
            else:
                break
        
        # 探索类别：其他所有类别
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
        根据类别多样性限制推荐列表，实现核心偏好+探索+随机的平衡策略
        
        Args:
            recommendations: 推荐列表 [(item_id, score), ...]
            user_agent: 用户Agent
            core_ratio: 核心偏好类别占比（默认50%）
            exploration_ratio: 探索类别占比（默认30%）
            random_ratio: 随机类别占比（默认20%，会在_add_random_items中处理）
            n_core_categories: 核心偏好类别数量（默认3个）
            min_items_per_category: 每个类别最少推荐数量
        
        Returns:
            限制后的推荐列表
        """
        if len(recommendations) == 0:
            return []
        
        # 按类别分组推荐
        recommendations_by_category = {}
        for item_id, score in recommendations:
            category = self.get_item_category(item_id)
            if category not in recommendations_by_category:
                recommendations_by_category[category] = []
            recommendations_by_category[category].append((item_id, score))
        
        # 获取用户的核心偏好类别和探索类别
        core_categories, exploration_categories = self._identify_core_preference_categories(
            user_agent, n_core=n_core_categories
        )
        
        total_items = len(recommendations)
        limited_recommendations = []
        
        # 如果没有偏好历史（新用户），优先使用 persona 的类别分布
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
            
            # 如果 persona 不可用，使用推荐分数排序的 Top 类别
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
        
        # 单个类别最大占比限制（40%）
        max_category_quota_ratio = 0.40
        max_category_quota = max(1, int(total_items * max_category_quota_ratio))
        
        # 1. 核心偏好类别：分配50%的推荐量（3个左右核心偏好类别）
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
        
        # 2. 探索类别：分配30%的推荐量（5-10个探索类别）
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
        
        # 3. 如果还有剩余位置，从所有类别中补充（但受40%限制）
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
        
        # 最终检查：确保单个类别不超过40%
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
        在推荐列表中添加随机物品（约80%偏好 + 20%随机），确保随机物品覆盖更多类别
        （与 batch0 版本逻辑对齐）
        
        Args:
            recommendations: 当前推荐列表 [(item_id, score), ...]（按偏好推荐的80%）
            all_watched_items: 已观看物品集合
            ratio_random: 随机物品比例（默认0.2，即20%）
        
        Returns:
            添加随机物品后的推荐列表（80%偏好 + 20%随机）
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
        从推荐系统的用户历史中获取所有已观看的物品ID
        
        Args:
            user_id: 用户ID
        
        Returns:
            已观看物品ID的集合
        """
        watched_items = set()
        
        if (self.recommender.user_history is not None and 
            user_id in self.recommender.user_history and
            self.recommender.index_item_map is not None):
            
            # 获取用户的历史物品索引列表
            history_indices = self.recommender.user_history.get(user_id, [])
            
            # 将物品索引转换为物品ID
            for item_idx in history_indices:
                if item_idx in self.recommender.index_item_map:
                    item_id = self.recommender.index_item_map[item_idx]
                    watched_items.add(item_id)
        
        return watched_items
    
    def _ensure_no_consecutive_same_category(self, recommendations, recent_categories, window_size=5):
        """
        重排推荐列表，确保连续window_size个物品中避免同类内容重复出现
        （与 batch0 版本逻辑对齐）
        
        Args:
            recommendations: 推荐列表，格式为 [(item_id, score), ...]
            recent_categories: 用户最近推荐的物品类别列表（最近window_size个）
            window_size: 窗口大小，默认5
        
        Returns:
            重排后的推荐列表
        """
        if len(recommendations) == 0:
            return []
        
        # 复制推荐列表，避免修改原列表
        remaining_items = list(recommendations)
        reordered_recommendations = []
        current_window_categories = list(recent_categories)  # 当前窗口的类别列表
        
        while len(remaining_items) > 0:
            # 找到下一个可以添加的物品（不与当前窗口中的类别重复）
            found = False
            
            # 首先尝试找到类别不重复的物品
            for i, (item_id, score) in enumerate(remaining_items):
                item_category = self.get_item_category(item_id)
                
                # 检查当前窗口（最近window_size个）中是否已有该类别
                if item_category not in current_window_categories:
                    # 可以添加
                    reordered_recommendations.append((item_id, score))
                    remaining_items.pop(i)
                    
                    # 更新窗口：添加新类别，移除最旧的类别
                    current_window_categories.append(item_category)
                    if len(current_window_categories) > window_size:
                        current_window_categories.pop(0)
                    
                    found = True
                    break
            
            # 如果找不到不重复的类别，选择分数最高的物品（允许重复，但尽量保持多样性）
            if not found:
                # 按分数排序，选择分数最高的
                remaining_items.sort(key=lambda x: x[1], reverse=True)
                item_id, score = remaining_items.pop(0)
                item_category = self.get_item_category(item_id)
                
                reordered_recommendations.append((item_id, score))
                
                # 更新窗口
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
        将 batch0 中的【类别多样性 + 随机探索 + 连续去重】逻辑统一封装，
        对每个用户的推荐列表进行后处理。
        （与 batch0 版本逻辑对齐）
        
        Args:
            uid: 用户ID
            raw_recommendations: 原始推荐列表 [(item_id, score), ...]
            user_agent: 用户Agent
            user_processed_items: 用户已处理的物品集合（本轮已处理）
            user_recent_categories: 用户最近推荐的物品类别列表
            core_ratio: 核心偏好类别占比（默认0.50）
            exploration_ratio: 探索类别占比（默认0.30）
            random_ratio: 随机类别占比（默认0.20）
        
        Returns:
            后处理后的推荐列表
        """
        if not raw_recommendations:
            return []
        
        # 历史已观看（跨轮次） + 本轮已处理（观看或拒绝）
        historical_watched = self._get_user_watched_items_from_history(uid)
        all_watched_items = historical_watched | user_processed_items
        
        # 1) 类别多样性约束
        recommendations = self._limit_recommendations_by_category_diversity(
            raw_recommendations,
            user_agent=user_agent,
            core_ratio=core_ratio,
            exploration_ratio=exploration_ratio,
            n_core_categories=3,
            min_items_per_category=3
        )
        
        # 2) 添加随机探索物品
        recommendations = self._add_random_items_to_recommendations(
            recommendations,
            all_watched_items=all_watched_items,
            ratio_random=random_ratio
        )
        
        # 3) 限制连续5个推荐中同类重复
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
        模拟单个用户的交互过程（直到达到目标观看时长）
        使用Example项目的推荐逻辑：基于类别分布推荐
        
        Args:
            user_agent: 用户Agent
            n_recommendations_per_round: 每轮推荐的物品数量
            max_rounds: 最大轮数（防止无限循环）
        
        Returns:
            交互记录列表
        """
        user_agent.reset_state()
        user_records = []
        
        # 初始化累计观看时长（每个周期重新开始）
        accumulated = defaultdict(float)
        current_total = 0.0  # 分钟
        
        # 获取推荐的类别分布（使用user_agent的历史数据）
        target_duration_seconds = self.target_watch_time * 60  # 转换为秒
        category_distribution = self.category_recommender.recommend_category_distribution(
            user_agent.user_id,
            total_duration=target_duration_seconds,
            user_agent=user_agent  # 传入user_agent以使用当前历史数据
        )
        
        # 创建临时推荐器，使用类别分布
        item_recommender = ItemRecommender(
            items_df=self.items_df,
            item_to_category=self.item_to_category,
            category_distribution=category_distribution
        )
        
        excluded_items = []
        iteration = 0
        
        # 持续推荐直到达到目标时长
        while current_total < self.target_watch_time:
            iteration += 1
            if iteration % 100 == 0:
                print(f"    已推荐 {iteration} 轮，当前累计时长: {current_total:.1f}/{self.target_watch_time:.1f}分钟")
            
            # 推荐物品（传入累计观看时长用于多样性约束）
            recommended_items = item_recommender.recommend_items(
                n_items=n_recommendations_per_round,
                exclude_items=excluded_items,
                cumulative_watch_time=accumulated  # 传入累计观看时长
            )
            
            if len(recommended_items) == 0:
                break
            
            # 对每个推荐物品，用户决策
            for item in recommended_items:
                item_id = item['item_id']
                category_id = item['category_id']
                
                # 用户决策（使用decide_click方法）
                click = user_agent.decide_click(item_id, category_id)
                
                # 记录交互
                record = {
                    'round': 1,  # 简化，不区分轮次
                    'user_id': user_agent.user_id,
                    'item_id': item_id,
                    'item_category': category_id,
                    'predicted_score': 0.0,  # Example项目不使用预测分数
                    'watched': click,
                    'watch_time': 0.0,
                    'cumulative_watch_time': current_total,
                    'timestamp': time.time()
                }
                user_records.append(record)
                
                if click:
                    # 如果点击，记录观看时长（默认5分钟）
                    duration_minutes = 5.0  # 默认5分钟
                    accumulated[category_id] += duration_minutes
                    current_total += duration_minutes
                    
                    # 更新用户状态
                    user_agent.total_watched_time += duration_minutes
                    # 确保 item_id 是整数类型
                    item_id_int = int(item_id) if not isinstance(item_id, int) else item_id
                    user_agent.watched_items.append((item_id_int, category_id, duration_minutes))
                    user_agent.current_category_watch_time[category_id] = \
                        user_agent.current_category_watch_time.get(category_id, 0.0) + duration_minutes
                    
                    # 更新记录
                    record['watch_time'] = duration_minutes
                    record['cumulative_watch_time'] = current_total
                    
                    # 如果达到目标时长，停止
                    if current_total >= self.target_watch_time:
                        break
                else:
                    # 不点击，加入排除列表
                    excluded_items.append(item_id)
        
        return user_records
    
    def simulate_all_users(self, n_recommendations_per_round: int = 10) -> List[Dict]:
        """
        模拟所有用户的交互过程
        
        Args:
            n_recommendations_per_round: 每轮推荐的物品数量
        
        Returns:
            所有用户的交互记录列表
        """
        all_records = []
        
        for user_agent in self.user_agents:
            print(f"正在模拟用户 {user_agent.user_id} 的交互...")
            user_records = self.simulate_single_user(
                user_agent=user_agent,
                n_recommendations_per_round=n_recommendations_per_round
            )
            all_records.extend(user_records)
            
            # 打印用户交互摘要
            total_watch_time = user_agent.total_watched_time
            num_watched = len([r for r in user_records if r['watched']])
            print(f"  用户 {user_agent.user_id}: 观看时长={total_watch_time:.2f}分钟, "
                  f"观看物品数={num_watched}, 总交互数={len(user_records)}")
        
        self.interaction_records = all_records
        return all_records
    
    def save_interactions(self, output_path: str):
        """
        保存交互记录到CSV文件
        
        Args:
            output_path: 输出文件路径
        """
        if len(self.interaction_records) == 0:
            print("警告: 没有交互记录可保存")
            return
        
        df = pd.DataFrame(self.interaction_records)
        df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"交互记录已保存到: {output_path}")
    
    def get_interaction_summary(self) -> Dict:
        """
        获取交互摘要统计
        
        Returns:
            摘要统计字典
        """
        if len(self.interaction_records) == 0:
            return {}
        
        df = pd.DataFrame(self.interaction_records)
        
        # 转换为Python原生类型（避免JSON序列化错误）
        def convert_to_python_type(val):
            """将numpy/pandas类型转换为Python原生类型"""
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
        
        # 按用户统计
        user_stats = df.groupby('user_id').agg({
            'watched': ['sum', 'count'],
            'watch_time': 'sum'
        }).reset_index()
        user_stats.columns = ['user_id', 'watched_count', 'total_interactions', 'total_watch_time']
        
        # 转换用户统计数据中的类型
        user_stats_dict = user_stats.to_dict('records')
        for stat in user_stats_dict:
            for key, val in stat.items():
                stat[key] = convert_to_python_type(val)
        
        summary['user_stats'] = user_stats_dict
        
        return summary

