"""
批量交互模拟器：使用批量推荐和批量决策大幅提升性能
一次性为所有用户批量推荐，然后批量处理用户决策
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

# 尝试导入并行决策函数
try:
    from agent.user_agent_parallel import batch_decide_clicks_ray, batch_decide_clicks_parallel_rule_based
    PARALLEL_DECISION_AVAILABLE = True
    PARALLEL_RULE_DECISION_AVAILABLE = True
except ImportError:
    PARALLEL_DECISION_AVAILABLE = False
    PARALLEL_RULE_DECISION_AVAILABLE = False
    print("警告: 无法导入并行决策函数，将使用顺序决策")
    try:
        from agent.user_agent_parallel import batch_decide_clicks_parallel_rule_based
        PARALLEL_RULE_DECISION_AVAILABLE = True
    except ImportError:
        PARALLEL_RULE_DECISION_AVAILABLE = False


class BatchInteractionSimulator3:
    """
    批量交互模拟器类：使用批量推荐和批量决策
    大幅提升性能，适合大规模用户模拟（1000+用户）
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
        初始化批量交互模拟器
        
        Args:
            recommender: 训练好的推荐系统（DINRecommender），必须支持recommend_batch方法
            items_df: 物品DataFrame，需包含pid和level_1_id列
            user_agents: 用户Agent列表
            target_watch_time: 目标观看时长（分钟），默认300分钟（5小时）
            round_num: 当前轮次编号（用于判断是否为第一轮，默认1）
            output_dir: 输出目录（用于保存/加载第一轮推荐列表，默认None）
            training_data: 训练数据列表，用于训练CategoryDistributionRecommender
            use_parallel_decision: 是否使用并行决策（Ray），默认False
            n_workers: 并行工作进程数（默认64）
        """
        self.recommender = recommender
        self.items_df = items_df
        self.user_agents = user_agents
        self.target_watch_time = target_watch_time
        self.use_parallel_decision = use_parallel_decision and PARALLEL_DECISION_AVAILABLE
        self.n_workers = n_workers
        self.round_num = round_num
        self.output_dir = output_dir
        
        # 设置所有用户Agent的当前轮次
        # 同时设置多个可能的属性名，以兼容规则文件中使用的不同属性名
        for agent in user_agents:
            agent.current_round = round_num
            agent.interaction_round = round_num
            # 兼容使用 current_round_num 的规则（如规则 "3030725246"）
            agent.current_round_num = round_num
            # 兼容使用 _current_round 的规则（如规则 "3467460455"）
            agent._current_round = round_num
        
        # 构建物品ID到类别的映射
        # 关键修复：优先使用DIN模型的item_category_map，如果不存在则从items_df构建
        self.item_to_category = self._build_item_category_map()
        
        # 如果DIN模型有item_category_map，优先使用它（确保类别映射一致性）
        if hasattr(recommender, 'item_category_map') and recommender.item_category_map is not None:
            # 合并DIN模型的类别映射（优先级更高）
            din_category_map = recommender.item_category_map
            # 确保所有物品都使用DIN模型的类别映射
            for item_id, category_id in din_category_map.items():
                # 支持整数和字符串类型的key
                if isinstance(item_id, str):
                    item_id_int = int(item_id)
                    self.item_to_category[item_id_int] = category_id
                else:
                    self.item_to_category[item_id] = category_id
                    self.item_to_category[str(item_id)] = category_id  # 同时支持字符串key
            
            print(f"已使用DIN模型的类别映射（包含 {len(din_category_map)} 个物品，{len(set(din_category_map.values()))} 个类别）")
        
        # 构建用户ID到UserAgent的映射
        self.user_agent_map = {agent.user_id: agent for agent in user_agents}
        
        # 为每个用户维护探索预算和探索历史（渐进式探索频控策略）
        # explore_budget: 探索预算，范围 [0, 1]，初始值 0.3
        # explore_history: 最近几次探索位的交互记录 [(item_id, clicked, watch_time_minutes), ...]
        self.user_explore_budget = {agent.user_id: 0.3 for agent in user_agents}
        self.user_explore_history = {agent.user_id: [] for agent in user_agents}
        # 记录每个推荐列表中哪些是探索位（用于后续更新预算）
        self.user_explore_items = {agent.user_id: set() for agent in user_agents}
        
        # 交互记录
        self.interaction_records = []
        
        # 失败用户列表（用于第一轮交互时记录无法编译的用户）
        self.failed_users = set()
        
        if self.use_parallel_decision:
            print(f"[OK] 启用并行决策（Ray，{n_workers}个工作进程）")
        else:
            if use_parallel_decision and not PARALLEL_DECISION_AVAILABLE:
                print("[WARNING] 并行决策不可用，将使用顺序决策")
    
    def _build_item_category_map(self) -> Dict[int, int]:
        """
        构建物品ID到类别的映射（直接使用物品数据中的类别ID，不需要映射）
        
        Returns:
            {item_id: category_id}
        """
        item_to_category = {}
        
        # 确定类别ID列名（优先使用category_id，如果没有则使用sv3_category，再没有则使用level_1_id）
        category_col = None
        if 'category_id' in self.items_df.columns:
            category_col = 'category_id'
        elif 'sv3_category' in self.items_df.columns:
            category_col = 'sv3_category'
        elif 'level_1_id' in self.items_df.columns:
            category_col = 'level_1_id'
        
        if category_col is None:
            print("警告: 物品DataFrame中未找到'category_id', 'sv3_category'或'level_1_id'列，将使用默认类别1")
            for _, row in self.items_df.iterrows():
                item_id = int(row['pid'])
                item_to_category[item_id] = 1  # 默认类别1
            return item_to_category

        for _, row in self.items_df.iterrows():
            try:
                item_id = int(row['pid'])
                # 处理NaN值：如果类别值为NaN，使用默认类别
                category_val = row[category_col]
                if pd.isna(category_val):
                    item_to_category[item_id] = 6  # 默认类别6
                    continue
                
                # 尝试转换为整数
                try:
                    category_id = int(category_val)
                except (ValueError, TypeError):
                    item_to_category[item_id] = 6  # 转换失败，使用默认类别6
                    continue
                
                # 验证类别ID是否在1-39范围内
                if 1 <= category_id <= 39:
                    item_to_category[item_id] = category_id
                else:
                    # 如果类别ID无效，使用默认类别6
                    item_to_category[item_id] = 6
            except (ValueError, TypeError, KeyError) as e:
                # 如果出现任何错误（如pid不存在、类型转换失败等），使用默认类别
                try:
                    item_id = int(row['pid'])
                    item_to_category[item_id] = 6  # 默认类别6
                except:
                    # 如果连pid都无法获取，跳过这一行
                    continue
        
        return item_to_category
    
    def _ensure_no_consecutive_same_category(self, recommendations, recent_categories, window_size=5):
        """
        重排推荐列表，确保连续window_size个物品中避免同类内容重复出现
        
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
                item_category = self.item_to_category.get(item_id, 1)
                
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
                item_category = self.item_to_category.get(item_id, 1)
                
                reordered_recommendations.append((item_id, score))
                
                # 更新窗口
                current_window_categories.append(item_category)
                if len(current_window_categories) > window_size:
                    current_window_categories.pop(0)
        
        return reordered_recommendations
    
    def _get_user_watched_items_from_history(self, user_id) -> set:
        """
        从推荐系统的用户历史中获取所有已观看的物品ID（跨轮次）
        """
        watched_items = set()
        user_history = getattr(self.recommender, "user_history", None)
        index_item_map = getattr(self.recommender, "index_item_map", None)
        
        if user_history is not None and index_item_map is not None:
            # 尝试字符串和整数两种类型的key
            uid_str = str(user_id)
            uid_int = user_id
            
            history_indices = []
            if uid_str in user_history:
                history_indices = user_history.get(uid_str, [])
            elif uid_int in user_history:
                history_indices = user_history.get(uid_int, [])
            
            for item_idx in history_indices:
                # 尝试整数和字符串两种类型
                item_id = index_item_map.get(item_idx, None)
                if item_id is None:
                    item_id = index_item_map.get(str(item_idx), None)
                if item_id is not None:
                    watched_items.add(item_id)
        return watched_items
    
    def _get_user_category_preferences(self, user_agent: UserAgent) -> Dict[int, float]:
        """
        获取用户的类别偏好分布（基于历史观看时长）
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
        识别用户的核心偏好类别和探索类别
        """
        category_preferences = self._get_user_category_preferences(user_agent)
        
        if len(category_preferences) == 0:
            return {}, {}
        
        sorted_categories = sorted(
            category_preferences.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        core_categories: Dict[int, float] = {}
        cumulative_proportion = 0.0
        
        for cat_id, prop in sorted_categories:
            if len(core_categories) < n_core and cumulative_proportion < 0.7:
                core_categories[cat_id] = prop
                cumulative_proportion += prop
            else:
                break
        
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
        根据类别多样性限制推荐列表，实现核心偏好 + 探索的平衡策略
        （与 parallel 版本逻辑对齐）
        """
        if len(recommendations) == 0:
            return []
        
        # 按类别分组推荐
        recommendations_by_category: Dict[int, List[Tuple[int, float]]] = {}
        for item_id, score in recommendations:
            category = self.item_to_category.get(item_id, 1)
            recommendations_by_category.setdefault(category, []).append((item_id, score))
        
        # 获取用户的核心偏好类别和探索类别
        core_categories, exploration_categories = self._identify_core_preference_categories(
            user_agent, n_core=n_core_categories
        )
        
        total_items = len(recommendations)
        limited_recommendations: List[Tuple[int, float]] = []
        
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
        
        # 1. 核心偏好类别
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
        
        # 2. 探索类别
        n_exploration_items = int(total_items * exploration_ratio)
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
        
        # 3. 如果还有剩余位置，从所有类别中补充（但受40%限制）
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
        
        # 最终检查：确保单个类别不超过40%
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
        在推荐列表中添加随机物品（约80%偏好 + 20%随机），确保随机物品覆盖更多类别
        （与 parallel 版本逻辑对齐，去掉显式 recommender 依赖）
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
    
    def _calculate_exploration_fatigue(self, uid: int, recent_n: int = 5) -> float:
        """
        计算用户的探索疲劳度
        
        Args:
            uid: 用户ID
            recent_n: 考虑最近几次探索位（默认5次）
        
        Returns:
            疲劳度，范围 [0, 1]，越高表示越疲劳
        """
        explore_history = self.user_explore_history.get(uid, [])
        if len(explore_history) == 0:
            return 0.0
        
        # 只考虑最近 recent_n 次探索位
        recent_history = explore_history[-recent_n:]
        
        # 计算跳过率（未点击的比例）
        skipped_count = sum(1 for _, clicked, _ in recent_history if not clicked)
        skip_rate = skipped_count / len(recent_history) if recent_history else 0.0
        
        # 计算短观看率（点击但观看时间很短的比例，阈值设为1分钟）
        short_watch_count = sum(1 for _, clicked, watch_time in recent_history 
                                if clicked and watch_time < 1.0)
        short_watch_rate = short_watch_count / len(recent_history) if recent_history else 0.0
        
        # 疲劳度 = 跳过率 * 0.6 + 短观看率 * 0.4
        fatigue = skip_rate * 0.6 + short_watch_rate * 0.4
        
        return min(1.0, fatigue)
    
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
        K: Optional[int] = None,
        L: int = 20,
        p0: float = 0.1,
        a: float = 0.2,
        b: float = 0.15,
        c: float = 0.3,
        p_min: float = 0.02,
        p_max: float = 0.3,
        explore_pool_start: int = None,
        explore_pool_end: int = None,
        min_watch_time_threshold: float = 2.0
    ) -> List[Tuple[int, float]]:
        """
        渐进式探索频控策略：根据用户年龄分类处理
        - 51岁以下：只使用batch0逻辑的重排（类别多样性、随机探索、连续去重）
        - 51岁以上：在batch0重排基础上进行batch3特异性重排（使用频控 + 渐进，让用户以更平滑的方式走出茧房）
        
        Args:
            uid: 用户ID
            raw_recommendations: 候选列表 C（已按推荐系统计算的分数从高到低排好，带 rel(i)）
            user_agent: 用户Agent
            user_processed_items: 用户已处理物品集合
            user_recent_categories: 用户最近推荐的物品类别列表
            core_ratio: 核心类别占比（默认0.50，batch0规则）
            exploration_ratio: 探索类别占比（默认0.30，batch0规则）
            random_ratio: 随机物品占比（默认0.20，batch0规则）
            K: 输出长度（如果为None，使用raw_recommendations的长度）
            L: 最近L次观看历史（用于过滤重复，默认20）
            p0: 基础探索比例（默认0.1）
            a: 茧房程度系数（默认0.2）
            b: 老年用户系数（默认0.15）
            c: 疲劳度系数（默认0.3）
            p_min: 最小探索比例（默认0.02）
            p_max: 最大探索比例（默认0.3）
            explore_pool_start: 探索池起始排名（如果为None，使用K+1）
            explore_pool_end: 探索池结束排名（如果为None，使用K+100）
            min_watch_time_threshold: 最小观看时长阈值（分钟），用于判断探索位是否成功（默认2.0）
        
        Returns:
            处理后的推荐列表，长度为K，并标记哪些是探索位
        """
        if not raw_recommendations:
            return []
        
        # 确定输出长度K
        if K is None:
            K = len(raw_recommendations)
        K = min(K, len(raw_recommendations))
        
        # 【步骤0】先应用 batch0 的基础规则：类别多样性 + 随机探索 + 连续去重
        # 历史已观看（跨轮次） + 本轮已处理（观看或拒绝）
        historical_watched = self._get_user_watched_items_from_history(uid)
        all_watched_items = historical_watched | user_processed_items.get(uid, set())
        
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
            recent_categories=user_recent_categories.get(uid, []),
            window_size=5
        )
        
        # 【步骤1】在此基础上应用渐进式探索频控策略
        # 获取用户信息
        persona = getattr(user_agent, "persona", {})
        age = persona.get('age', 30)
        
        # 【修改】51岁以下的用户统一只使用batch0逻辑的重排
        if age < 51:
            # 确定输出长度K
            if K is None:
                K = len(recommendations)
            K = min(K, len(recommendations))
            return recommendations[:K]
        
        # 51岁以上的用户使用在batch0重排基础上进行的进一步batch3特异性重排
        m_ratio = persona.get('m_ratio', 0.5)  # m_ratio 值，越低表示茧房程度越高
        
        # 将 m_ratio 转换为 cocoon 值（茧房程度，越高表示陷入越严重）
        # m_ratio 越低 -> cocoon 越高（陷入越严重）
        # m_ratio 越高 -> cocoon 越低（陷入越不严重）
        cocoon = np.clip(1.0 - m_ratio, 0.0, 1.0)
        
        # 判断是否为老年用户（51岁以上，只要使用特异性重排就加强干预程度）
        is_old = 1 if age >= 51 else 0
        
        # 获取探索预算
        explore_budget = self.user_explore_budget.get(uid, 0.3)
        
        # 计算疲劳度
        fatigue = self._calculate_exploration_fatigue(uid, recent_n=5)
        
        # 计算本次探索比例 p
        p = p0 + a * cocoon + b * is_old - c * fatigue
        p = max(p_min, min(p, p_max))  # clamp 到 [p_min, p_max]
        
        # 考虑探索预算的限制
        p = min(p, explore_budget)
        
        # 计算探索物品数量
        n_explore = round(K * p)
        n_explore = max(1, min(n_explore, K // 2))  # 至少1个，最多不超过K的一半
        
        # 获取用户最近L次观看历史
        recent_watched_items = set()
        watched_items = getattr(user_agent, "watched_items", [])
        for item_tuple in watched_items[-L:]:
            if len(item_tuple) >= 1:
                item_id = item_tuple[0]
                recent_watched_items.add(item_id)
        
        # 步骤2: 取"主列表" L_main：从 batch0 处理后的推荐列表中，过滤掉最近 L 次观看中出现过的 item
        L_main = []
        for item_id, score in recommendations:
            if item_id not in recent_watched_items:
                L_main.append((item_id, score))
        
        # 如果主列表不足K个，从原始候选中顺延补齐（排除最近观看的）
        if len(L_main) < K:
            remaining_slots = K - len(L_main)
            main_item_ids = {x[0] for x in L_main}
            for item_id, score in raw_recommendations:
                if item_id not in recent_watched_items and item_id not in main_item_ids:
                    L_main.append((item_id, score))
                    remaining_slots -= 1
                    if remaining_slots <= 0:
                        break
        
        # 步骤3: 取"探索池" Pool_explore：从原始候选的中后段取一段
        if explore_pool_start is None:
            explore_pool_start = K + 1
        if explore_pool_end is None:
            explore_pool_end = min(K + 100, len(raw_recommendations))
        
        Pool_explore = []
        for item_id, score in raw_recommendations[explore_pool_start-1:explore_pool_end]:
            if item_id not in recent_watched_items and item_id not in {x[0] for x in L_main}:
                Pool_explore.append((item_id, score))
        
        # 如果探索池为空，从所有候选中选择（排除主列表和最近观看的）
        if len(Pool_explore) == 0:
            main_item_ids = {x[0] for x in L_main}
            for item_id, score in raw_recommendations:
                if item_id not in recent_watched_items and item_id not in main_item_ids:
                    Pool_explore.append((item_id, score))
        
        # 步骤4: 从 Pool_explore 里按 rel(i) 做一个轻度加权抽样选出 n_explore 个探索 item
        explore_items = []
        if len(Pool_explore) > 0 and n_explore > 0:
            # 计算权重（基于推荐分数，进行轻度加权）
            items = Pool_explore[:min(len(Pool_explore), n_explore * 10)]  # 只考虑前n_explore*10个
            if len(items) > 0:
                scores = np.array([score for _, score in items])
                # 归一化分数到[0, 1]
                min_score = scores.min()
                max_score = scores.max()
                if max_score > min_score:
                    normalized_scores = (scores - min_score) / (max_score - min_score)
                else:
                    normalized_scores = np.ones(len(scores))
                
                # 轻度加权：基础权重0.3 + 归一化分数*0.7
                weights = 0.3 + 0.7 * normalized_scores
                weights = weights / weights.sum()  # 归一化
                
                # 加权抽样
                n_select = min(n_explore, len(items))
                selected_indices = np.random.choice(
                    len(items), 
                    size=n_select, 
                    replace=False, 
                    p=weights
                )
                explore_items = [items[i] for i in selected_indices]
        
        # 步骤5: 混排探索 item 到主列表
        # 根据疲劳度决定插入位置：疲劳度高时，插入位置更靠后
        final_recommendations = list(L_main)
        explore_item_ids = {x[0] for x in explore_items}
        
        # 从主列表中移除探索物品（如果存在）
        final_recommendations = [(item_id, score) for item_id, score in final_recommendations 
                                 if item_id not in explore_item_ids]
        
        # 根据疲劳度决定插入位置
        # 疲劳度低（<0.3）：从第3位开始，每隔5个插1个
        # 疲劳度中（0.3-0.6）：从第8位开始，每隔5个插1个
        # 疲劳度高（>0.6）：从第13位开始，每隔5个插1个
        if fatigue < 0.3:
            start_pos = 3
        elif fatigue < 0.6:
            start_pos = 8
        else:
            start_pos = 13
        
        # 固定位置插入
        insert_positions = []
        pos = start_pos
        while pos < len(final_recommendations) + len(explore_items) and len(insert_positions) < len(explore_items):
            insert_positions.append(pos)
            pos += 5
        
        # 如果探索物品数量多于插入位置，补充到最后
        if len(explore_items) > len(insert_positions):
            remaining_explore = explore_items[len(insert_positions):]
            for item in remaining_explore:
                insert_positions.append(len(final_recommendations) + len(insert_positions))
        
        # 按位置从大到小插入，避免索引变化
        insert_positions.sort(reverse=True)
        for i, pos in enumerate(insert_positions):
            if i < len(explore_items):
                final_recommendations.insert(pos, explore_items[i])
        
        # 输出长度截断为K
        final_recommendations = final_recommendations[:K]
        
        # 【修复】在探索物品混排后，再次应用连续去重约束，确保最终结果满足"5个连续物品不出现重复类别"的约束
        # 这很重要，因为探索物品的插入可能会破坏之前应用的连续去重约束
        final_recommendations = self._ensure_no_consecutive_same_category(
            final_recommendations,
            recent_categories=user_recent_categories.get(uid, []),
            window_size=5
        )
        
        # 再次截断到K个（因为重排后可能长度变化）
        final_recommendations = final_recommendations[:K]
        
        # 记录本次推荐中的探索物品（用于后续更新预算）
        self.user_explore_items[uid] = explore_item_ids
        
        return final_recommendations
    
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
        仅应用batch0逻辑的后处理（类别多样性 + 随机探索 + 连续去重）
        
        用于51岁以下用户，只执行batch0重排逻辑。
        """
        if not raw_recommendations:
            return []
        
        # 确定输出长度K
        if K is None:
            K = len(raw_recommendations)
        K = min(K, len(raw_recommendations))
        
        # 历史已观看（跨轮次） + 本轮已处理（观看或拒绝）
        historical_watched = self._get_user_watched_items_from_history(uid)
        all_watched_items = historical_watched | user_processed_items.get(uid, set())
        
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
            recent_categories=user_recent_categories.get(uid, []),
            window_size=5
        )
        
        # 截断到K个
        recommendations = recommendations[:K]
        
        return recommendations
    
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
        批量后处理推荐列表：在批量计算出初始推荐列表后，先对用户进行分类
        - 51岁以下：只执行batch0重排
        - 51岁以上：执行batch0 + batch3特异性重排（渐进式探索频控策略）
        
        Args:
            user_ids: 用户ID列表
            batch_raw_recommendations: 批量原始推荐结果 {uid: [(item_id, score), ...]}
            user_processed_items: 用户已处理物品集合
            user_recent_categories: 用户最近推荐的物品类别列表
            core_ratio: 核心类别占比
            exploration_ratio: 探索类别占比
            random_ratio: 随机物品占比
            K: 输出长度
            **kwargs: 其他参数（传递给单个用户处理方法）
        
        Returns:
            处理后的推荐列表 {uid: [(item_id, score), ...]}
        """
        # 批量处理结果
        batch_processed = {}
        
        # 【步骤1】先对用户进行分类：按年龄分组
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
        
        print(f"  [用户分类] 51岁以下: {len(users_under_51)} 个用户, 51岁以上: {len(users_51_plus)} 个用户")
        
        # 【步骤2】51岁以下用户：只执行batch0重排
        if users_under_51:
            try:
                from tqdm import tqdm
                if len(users_under_51) > 50:
                    user_iterator = tqdm(users_under_51, desc="后处理(51岁以下)", unit="用户", leave=False)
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
                
                # 只应用batch0逻辑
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
        
        # 【步骤3】51岁以上用户：执行batch0 + batch3特异性重排
        if users_51_plus:
            try:
                from tqdm import tqdm
                if len(users_51_plus) > 50:
                    user_iterator = tqdm(users_51_plus, desc="后处理(51岁以上)", unit="用户", leave=False)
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
                
                # 应用batch0 + batch3特异性重排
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
    
    def _update_explore_budget(self, uid: int, item_id: int, clicked: bool, watch_time_minutes: float, 
                               min_watch_time_threshold: float = 2.0, 
                               budget_increase: float = 0.05, 
                               budget_decrease: float = 0.1):
        """
        更新用户的探索预算
        
        Args:
            uid: 用户ID
            item_id: 物品ID
            clicked: 是否点击
            watch_time_minutes: 观看时长（分钟）
            min_watch_time_threshold: 最小观看时长阈值（分钟），用于判断探索位是否成功
            budget_increase: 预算增加量（默认0.05）
            budget_decrease: 预算减少量（默认0.1）
        """
        # 检查是否是探索位
        if item_id not in self.user_explore_items.get(uid, set()):
            return
        
        # 记录到探索历史
        explore_history = self.user_explore_history.get(uid, [])
        explore_history.append((item_id, clicked, watch_time_minutes))
        # 只保留最近10次探索位的历史
        if len(explore_history) > 10:
            explore_history.pop(0)
        self.user_explore_history[uid] = explore_history
        
        # 更新探索预算
        explore_budget = self.user_explore_budget.get(uid, 0.3)
        
        if clicked and watch_time_minutes >= min_watch_time_threshold:
            # 探索位被点击且观看时长不低，略微提高预算
            explore_budget = min(1.0, explore_budget + budget_increase)
        else:
            # 探索位被跳过或观看时长很短，检查是否连续失败
            recent_history = explore_history[-3:]  # 检查最近3次
            if len(recent_history) >= 3:
                # 如果最近3次都失败，降低预算
                all_failed = all(not clicked or watch_time_minutes < min_watch_time_threshold 
                                for _, clicked, watch_time_minutes in recent_history)
                if all_failed:
                    explore_budget = max(0.0, explore_budget - budget_decrease)
        
        # 确保预算在 [0, 1] 范围内
        explore_budget = max(0.0, min(1.0, explore_budget))
        self.user_explore_budget[uid] = explore_budget
    
    def _process_decision_result(self, round_num, uid, user_agent, item_id, category_id, 
                                 predicted_score, click, user_watched_items, 
                                 round_records, pending_history_updates, user_finished):
        """
        处理单个决策结果（提取为独立方法以便复用）
        
        Args:
            round_num: 轮次编号
            uid: 用户ID
            user_agent: 用户Agent
            item_id: 物品ID
            category_id: 类别ID
            predicted_score: 预测分数
            click: 是否点击
            user_watched_items: 用户已观看物品集合
            round_records: 本轮交互记录列表
            pending_history_updates: 待更新的历史记录列表
            user_finished: 用户完成状态字典
        """
        # 记录交互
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
            # 如果点击，记录观看时长
            duration_seconds = 300.0  # 默认5分钟 = 300秒
            duration_minutes = duration_seconds / 60.0
            
            # 用户决策观看时长
            watch, watch_time_minutes = user_agent.decide_watch(
                item_id=item_id,
                item_category=category_id,
                predicted_score=predicted_score,
                item_duration=duration_minutes
            )
            
            if watch:
                # 更新用户状态
                user_agent.total_watched_time += watch_time_minutes
                # 确保 item_id 是整数类型
                item_id_int = int(item_id) if not isinstance(item_id, int) else item_id
                user_agent.watched_items.append((item_id_int, category_id, watch_time_minutes))
                user_agent.current_category_watch_time[category_id] = \
                    user_agent.current_category_watch_time.get(category_id, 0.0) + watch_time_minutes
                
                # 更新记录
                record['watch_time'] = watch_time_minutes * 60.0  # 转换为秒
                record['cumulative_watch_time'] = user_agent.total_watched_time
                
                # 标记为已观看
                user_watched_items[uid].add(item_id)
                
                # 【优化】收集需要更新历史的交互，延迟批量更新
                pending_history_updates.append({
                    'userId': uid,
                    'movieId': item_id,
                    'label': 1,
                    'Timestamp': int(time.time())
                })
                
                # 检查是否达到目标时长
                if user_agent.total_watched_time >= self.target_watch_time:
                    user_finished[uid] = True
        else:
            # 用户拒绝的物品也标记为已处理，避免下一批次重复推荐
            # 注意：虽然叫watched_items，但实际上用于排除所有已处理的物品
            user_watched_items[uid].add(item_id)
    
    def simulate_all_users_batch(
        self, 
        n_recommendations_per_round: int = 10,
        batch_size: int = 1000,
        pre_generate_size: int = 400,
        regenerate_threshold: int = 100
    ) -> List[Dict]:
        """
        批量模拟所有用户的交互过程（大幅提升性能，优化版）
        
        【新逻辑】每轮开始时为每个用户生成一次推荐列表（例如400个候选），
        在本轮内部，用户只基于这一份静态推荐列表从上到下依次做点击/观看决策，
        直到该用户本轮累计观看时长达到 target_watch_time（例如300分钟）或列表耗尽。
        如果400个都看完了还没达到300min，则把所有未满300min的用户一起批量生成新的400推荐列表。
        本轮内部不会更新 DIN 的 user_history 和 mem0，只在整轮结束后一次性更新。
        
        Args:
            n_recommendations_per_round: 每轮推荐的物品数量（已废弃，保留兼容性）
            max_rounds: 最大轮数（防止无限循环）
            batch_size: 批量推荐时的批次大小（一次处理多少个用户）
            pre_generate_size: 每轮开始时生成的推荐列表大小（默认400）
            regenerate_threshold: 已废弃，保留兼容性
        
        Returns:
            所有用户的交互记录列表
        """
        print(f"\n开始批量模拟 {len(self.user_agents)} 个用户的交互（优化版：每轮生成一次推荐列表）...")
        print(f"批量大小: {batch_size} 用户/批次")
        print(f"目标观看时长: {self.target_watch_time} 分钟")
        print(f"每轮初始推荐列表大小: {pre_generate_size} 物品/用户")
        print(f"优化策略: 每轮开始时为每个用户生成一次推荐列表")
        print(f"         如果{pre_generate_size}个都看完了还没达到{self.target_watch_time}min，")
        print(f"         则把所有未满{self.target_watch_time}min的用户一起批量生成新的{pre_generate_size}推荐列表")
        
        # 记录开始时间
        start_time = time.time()
        
        # 重置所有用户状态（本轮的临时状态），但不触碰 DIN / mem0 的跨轮次历史
        for agent in self.user_agents:
            agent.reset_state()
        
        all_records = []
        # 获取所有用户ID
        all_user_ids = [agent.user_id for agent in self.user_agents]
        
        # 跟踪每个用户最近推荐的物品类别（用于避免连续同类内容重复）
        user_recent_categories = {uid: [] for uid in all_user_ids}
        
        # 跟踪每个用户在本轮中已经处理过的物品（观看或拒绝），
        # 仅用于避免同一轮内重复推荐，不会写回 DIN 的历史
        user_processed_items = {uid: set() for uid in all_user_ids}
        
        # 【本轮】为所有用户一次性生成推荐列表（静态列表）
        # 如果是第一轮，尝试加载已保存的推荐列表
        user_recommendation_queues = {}
        is_first_round = (self.round_num == 1)
        saved_recommendations_path = None
        loaded_from_cache = False
        
        if is_first_round and self.output_dir:
            saved_recommendations_path = os.path.join(self.output_dir, 'round_1_recommendations.json')
            print(f"\n[检查保存的推荐列表] 检查路径: {saved_recommendations_path}")
            print(f"  输出目录: {self.output_dir}")
            print(f"  文件是否存在: {os.path.exists(saved_recommendations_path)}")
            if os.path.exists(saved_recommendations_path):
                file_size = os.path.getsize(saved_recommendations_path)
                print(f"  文件大小: {file_size:,} bytes")
                print(f"\n[加载保存的推荐列表] 发现已保存的第一轮推荐列表: {saved_recommendations_path}")
                try:
                    with open(saved_recommendations_path, 'r', encoding='utf-8') as f:
                        saved_data = json.load(f)
                    # 转换格式：从JSON格式转换为推荐列表格式
                    # saved_data格式: {user_id: [[item_id, score], ...]}
                    # 创建用户ID映射：支持字符串和整数两种类型
                    all_user_ids_set = set(all_user_ids)
                    all_user_ids_str_set = {str(uid) for uid in all_user_ids}
                    
                    for uid_str, recs in saved_data.items():
                        # 尝试多种方式匹配用户ID
                        uid_matched = None
                        
                        # 方法1: 直接匹配字符串
                        if uid_str in all_user_ids_str_set:
                            # 找到对应的整数ID
                            for uid in all_user_ids:
                                if str(uid) == uid_str:
                                    uid_matched = uid
                                    break
                        # 方法2: 转换为整数后匹配
                        elif uid_str.isdigit():
                            uid_int = int(uid_str)
                            if uid_int in all_user_ids_set:
                                uid_matched = uid_int
                        
                        if uid_matched is not None:
                            user_recommendation_queues[uid_matched] = recs
                    
                    # 对加载的推荐列表应用与 parallel 对齐的后处理逻辑
                    for uid in list(user_recommendation_queues.keys()):
                        raw_recs = user_recommendation_queues.get(uid, [])
                        user_agent = self.user_agent_map.get(uid)
                        processed = self._postprocess_recommendations(
                            uid=uid,
                            raw_recommendations=raw_recs,
                            user_agent=user_agent,
                            user_processed_items=user_processed_items,
                            user_recent_categories=user_recent_categories
                        )
                        user_recommendation_queues[uid] = processed
                    
                    loaded_count = len(user_recommendation_queues)
                    print(f"  ✓ 成功加载 {loaded_count:,} 个用户的推荐列表")
                    if loaded_count == 0 and len(saved_data) > 0:
                        # 调试信息：显示为什么没有匹配上
                        print(f"  调试: 保存的文件中有 {len(saved_data)} 个用户")
                        print(f"  调试: 当前需要 {len(all_user_ids)} 个用户")
                        sample_saved = list(saved_data.keys())[:3]
                        sample_current = [str(uid) for uid in list(all_user_ids)[:3]]
                        print(f"  调试: 保存文件中的用户ID示例（前3个）: {sample_saved}")
                        print(f"  调试: 当前用户ID示例（前3个）: {sample_current}")
                        print(f"  调试: 保存文件中的用户ID类型: {type(sample_saved[0]) if sample_saved else 'N/A'}")
                        print(f"  调试: 当前用户ID类型: {type(all_user_ids[0]) if all_user_ids else 'N/A'}")
                    if loaded_count < len(all_user_ids):
                        print(f"  警告: 只加载了 {loaded_count}/{len(all_user_ids)} 个用户的推荐列表")
                        # 为缺失的用户生成推荐列表
                        missing_users = [uid for uid in all_user_ids if uid not in user_recommendation_queues]
                        print(f"  为 {len(missing_users)} 个缺失的用户生成推荐列表...")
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
                            # 【步骤1】先对所有用户进行分类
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
                            
                            # 【步骤2】对51岁以下的用户：以batch0重排串行后处理（增加进度条显示）
                            if missing_users_under_51:
                                try:
                                    from tqdm import tqdm
                                    user_iterator = tqdm(missing_users_under_51, desc="后处理(51岁以下-batch0)", unit="用户", leave=False)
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
                                    
                                    # 只执行batch0重排
                                    processed = self._postprocess_recommendations_batch0_only(
                                        uid=uid,
                                        raw_recommendations=raw_recs,
                                        user_agent=user_agent,
                                        user_processed_items=user_processed_items,
                                        user_recent_categories=user_recent_categories,
                                        K=pre_generate_size
                                    )
                                    user_recommendation_queues[uid] = processed
                            
                            # 【步骤3】对51岁以上的用户：以batch0+batch3重排串行后处理（增加进度条显示）
                            if missing_users_51_plus:
                                try:
                                    from tqdm import tqdm
                                    user_iterator = tqdm(missing_users_51_plus, desc="后处理(51岁以上-batch0+batch3)", unit="用户", leave=False)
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
                                    
                                    # 执行batch0 + batch3特异性重排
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
                                    user_recent_categories=user_recent_categories
                                )
                                user_recommendation_queues[uid] = processed
                    else:
                        loaded_from_cache = True
                except Exception as e:
                    print(f"  警告: 加载保存的推荐列表失败: {e}")
                    print(f"  将重新生成推荐列表...")
                    user_recommendation_queues = {}
        
        # 如果没有加载到推荐列表，则生成新的推荐列表
        if not user_recommendation_queues:
            print(f"\n[本轮推荐] 为 {len(all_user_ids):,} 个用户生成初始推荐列表（每个用户 {pre_generate_size} 个候选物品）...")
            rec_gen_start = time.time()
            
            if hasattr(self.recommender, 'recommend_batch'):
                # 本轮内部不根据"本轮新看的内容"动态更新 DIN 历史，故这里不传入本轮交互记录，
                # 只基于调用前的历史（训练数据 + 之前外层轮次的增量训练）来生成推荐。
                exclude_rated_dict = {uid: False for uid in all_user_ids}
                user_ratings_dict = {uid: None for uid in all_user_ids}
                
                batch_recs = self.recommender.recommend_batch(
                    user_ids=all_user_ids,
                    n_recommendations=pre_generate_size,
                    exclude_rated_dict=exclude_rated_dict,
                    user_ratings_dict=user_ratings_dict,
                    user_batch_size=100  # 每次同时处理100个用户
                )
                
                # 【步骤1】先对所有用户进行分类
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
                
                print(f"  [用户分类] 51岁以下: {len(users_under_51)} 个用户, 51岁以上: {len(users_51_plus)} 个用户")
                
                # 【步骤2】对51岁以下的用户：以batch0重排串行后处理（增加进度条显示）
                if users_under_51:
                    try:
                        from tqdm import tqdm
                        user_iterator = tqdm(users_under_51, desc="后处理(51岁以下-batch0)", unit="用户", leave=False)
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
                        
                        # 只执行batch0重排
                        processed = self._postprocess_recommendations_batch0_only(
                            uid=uid,
                            raw_recommendations=raw_recs,
                            user_agent=user_agent,
                            user_processed_items=user_processed_items,
                            user_recent_categories=user_recent_categories,
                            K=pre_generate_size
                        )
                        user_recommendation_queues[uid] = processed
                
                # 【步骤3】对51岁以上的用户：以batch0+batch3重排串行后处理（增加进度条显示）
                if users_51_plus:
                    try:
                        from tqdm import tqdm
                        user_iterator = tqdm(users_51_plus, desc="后处理(51岁以上-batch0+batch3)", unit="用户", leave=False)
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
                        
                        # 执行batch0 + batch3特异性重排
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
                print("  警告: 推荐器不支持批量推荐，使用逐个生成（性能较差）")
                try:
                    from tqdm import tqdm
                    user_iterator = tqdm(all_user_ids, desc="生成推荐", unit="用户")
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
                        user_recent_categories=user_recent_categories
                    )
                    user_recommendation_queues[uid] = processed
            
            rec_gen_time = time.time() - rec_gen_start
            total_recs = sum(len(q) for q in user_recommendation_queues.values())
            print(f"  ✓ 推荐列表生成完成 (耗时: {rec_gen_time:.1f}秒, {rec_gen_time/60:.2f}分钟)")
            print(f"  ✓ 共生成 {total_recs:,} 条推荐记录，平均每用户 {total_recs/len(all_user_ids):.1f} 条")
            
            # 如果是第一轮，保存推荐列表
            if is_first_round and self.output_dir:
                try:
                    os.makedirs(self.output_dir, exist_ok=True)
                    save_path = os.path.join(self.output_dir, 'round_1_recommendations.json')
                    # 转换格式：将推荐列表转换为JSON可序列化格式
                    # 推荐列表格式: {user_id: [[item_id, score], ...]}
                    save_data = {str(uid): recs for uid, recs in user_recommendation_queues.items()}
                    with open(save_path, 'w', encoding='utf-8') as f:
                        json.dump(save_data, f, ensure_ascii=False, indent=2)
                    print(f"  ✓ 第一轮推荐列表已保存到: {save_path}")
                except Exception as e:
                    print(f"  警告: 保存第一轮推荐列表失败: {e}")
        else:
            if loaded_from_cache:
                total_recs = sum(len(q) for q in user_recommendation_queues.values())
                print(f"  ✓ 共使用 {total_recs:,} 条推荐记录，平均每用户 {total_recs/len(all_user_ids):.1f} 条")
        
        # 本轮的交互记录与历史更新缓冲
        pending_history_updates = []
        per_user_category_watch_time = {uid: defaultdict(float) for uid in all_user_ids}
        
        # 对每个用户，按推荐列表顺序依次决策，直到看满 target_watch_time 或列表耗尽
        decision_start_time = time.time()
        print(f"\n[本轮决策] 开始处理用户决策（目标观看时长: {self.target_watch_time} 分钟/用户）...")
        
        # 跟踪失败的用户（所有轮次都使用）
        is_first_round = (self.round_num == 1)
        failed_user_count = 0  # 失败用户计数器（当前轮次新增的失败用户数）
        # 第一轮时重置失败用户列表，后续轮次继续使用已有的失败用户列表
        if is_first_round:
            self.failed_users = set()  # 重置失败用户列表
        
        # 第一轮：处理所有用户的初始推荐列表
        iteration = 0
        max_additional_iterations = 2  # 最多追加2次推荐（防卡死机制）
        while True:
            iteration += 1
            users_need_more = []
            
            # 处理所有用户的决策
            for idx, uid in enumerate(all_user_ids):
                # 如果该用户已经失败（所有轮次都跳过失败用户），跳过
                if uid in self.failed_users:
                    continue
                
                user_agent = self.user_agent_map[uid]
                
                # 如果用户已完成，跳过
                if user_agent.total_watched_time >= self.target_watch_time:
                    continue
                
                # 获取该用户的推荐队列（直接使用，不拷贝）
                if uid not in user_recommendation_queues:
                    user_recommendation_queues[uid] = []
                
                queue = user_recommendation_queues[uid]
                
                if len(queue) == 0:
                    continue
                
                duration_seconds = 300.0  # 每个视频默认 5 分钟
                duration_minutes = duration_seconds / 60.0
                
                # 处理当前队列中的物品，直到队列耗尽或达到目标时长
                user_failed = False
                while user_agent.total_watched_time < self.target_watch_time and queue and not user_failed:
                    # 从当前队列中取出一个物品
                    item_id, predicted_score = queue.pop(0)
                    
                    # 避免同一轮内重复处理同一物品
                    if item_id in user_processed_items[uid]:
                        continue
                    
                    category_id = self.item_to_category.get(item_id, 6)
                    
                    # 更新最近推荐的物品类别（用于下一批推荐的约束）
                    user_recent_categories[uid].append(category_id)
                    if len(user_recent_categories[uid]) > 5:
                        user_recent_categories[uid].pop(0)
                    
                    # 使用规则式决策 + 观看时长，但不在本轮内更新 mem0
                    # 所有轮次都捕获错误，跳过失败的用户
                    try:
                        watch, watch_time_minutes = user_agent.decide_watch(
                            item_id=item_id,
                            item_category=category_id,
                            predicted_score=predicted_score,
                            item_duration=duration_minutes,
                            update_memory=False  # 关键：本轮内部不更新 mem0
                        )
                    except Exception as e:
                        # 所有轮次：如果用户决策代码出错，跳过该用户
                        if uid not in self.failed_users:  # 避免重复计数
                            self.failed_users.add(uid)
                            failed_user_count += 1
                        user_failed = True
                        print(f"用户 {uid} 编译未通过，跳过（第 {failed_user_count} 个）")
                        break
                    
                    # 记录交互
                    record = {
                        'round': self.round_num,
                        'user_id': uid,
                        'item_id': item_id,
                        'item_category': category_id,
                        'predicted_score': predicted_score,
                        'watched': watch,
                        'watch_time': watch_time_minutes * 60.0,  # 转换为秒
                        'cumulative_watch_time': user_agent.total_watched_time,
                        'timestamp': time.time()
                    }
                    all_records.append(record)
                    user_processed_items[uid].add(item_id)
                    
                    # 更新探索预算（如果是探索位）
                    # 注意：即使没有点击，也要更新预算（跳过也是探索失败）
                    self._update_explore_budget(
                        uid=uid,
                        item_id=item_id,
                        clicked=watch,
                        watch_time_minutes=watch_time_minutes if watch else 0.0
                    )
                    
                    if watch:
                        # 标记为待更新历史（整轮结束后统一更新）
                        pending_history_updates.append({
                            'userId': str(uid),
                            'movieId': item_id,
                            'label': 1,
                            'Timestamp': int(record['timestamp'])
                        })
                        
                        # 更新类别观看时长
                        per_user_category_watch_time[uid][category_id] += watch_time_minutes
                
                # 如果用户失败，跳过后续处理
                if user_failed:
                    continue
                
                # 如果队列耗尽但还没达到目标时长，标记为需要更多推荐
                if user_agent.total_watched_time < self.target_watch_time:
                    users_need_more.append(uid)
            
            # 如果所有用户都已完成，退出循环
            if not users_need_more:
                break
            
            # 防卡死机制：如果已经追加了2次（iteration > max_additional_iterations），不再追加推荐
            # iteration = 1: 初始推荐处理
            # iteration = 2: 第一次追加
            # iteration = 3: 第二次追加
            # iteration = 4: 应该停止（不再追加）
            if iteration > max_additional_iterations:
                print(f"\n[防卡死机制] 已达到最大追加次数（{max_additional_iterations}次追加），停止为未满{self.target_watch_time}分钟的用户追加推荐")
                print(f"  未满{self.target_watch_time}分钟的用户将按已观看时长计算")
                break
            
            # 批量为所有需要更多推荐的用户生成新的推荐列表
            # iteration = 1 时是初始推荐处理后的第一次追加，iteration = 2 时是第二次追加
            print(f"\n[批量追加推荐] 第{iteration}次追加，为 {len(users_need_more):,} 个用户生成新的推荐列表...")
            rec_gen_start = time.time()
            
            if hasattr(self.recommender, 'recommend_batch'):
                # 批量生成推荐（真正批量处理多个用户）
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
                    user_batch_size=100  # 每次同时处理100个用户
                )
                
                # 【步骤1】先对所有用户进行分类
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
                
                # 【步骤2】对51岁以下的用户：以batch0重排串行后处理（增加进度条显示）
                total_new_recs = 0
                if users_need_more_under_51:
                    try:
                        from tqdm import tqdm
                        user_iterator = tqdm(users_need_more_under_51, desc="追加后处理(51岁以下-batch0)", unit="用户", leave=False)
                    except ImportError:
                        user_iterator = users_need_more_under_51
                    
                    for uid in user_iterator:
                        raw_recs = batch_recs.get(uid, [])
                        if not raw_recs:
                            continue
                        
                        user_agent = self.user_agent_map.get(uid)
                        if user_agent is None:
                            continue
                        
                        # 只执行batch0重排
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
                
                # 【步骤3】对51岁以上的用户：以batch0+batch3重排串行后处理（增加进度条显示）
                if users_need_more_51_plus:
                    try:
                        from tqdm import tqdm
                        user_iterator = tqdm(users_need_more_51_plus, desc="追加后处理(51岁以上-batch0+batch3)", unit="用户", leave=False)
                    except ImportError:
                        user_iterator = users_need_more_51_plus
                    
                    for uid in user_iterator:
                        raw_recs = batch_recs.get(uid, [])
                        if not raw_recs:
                            continue
                        
                        user_agent = self.user_agent_map.get(uid)
                        if user_agent is None:
                            continue
                        
                        # 执行batch0 + batch3特异性重排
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
                # 回退到逐个用户推荐
                try:
                    from tqdm import tqdm
                    user_iterator = tqdm(users_need_more, desc="追加推荐", unit="用户")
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
                            user_recent_categories=user_recent_categories
                        )
                        if uid in user_recommendation_queues:
                            user_recommendation_queues[uid].extend(new_recs)
                        else:
                            user_recommendation_queues[uid] = new_recs
            
            rec_gen_time = time.time() - rec_gen_start
            if hasattr(self.recommender, 'recommend_batch'):
                print(f"  ✓ 批量追加推荐完成 (耗时: {rec_gen_time:.1f}秒, {rec_gen_time/60:.2f}分钟)")
                print(f"  ✓ 共追加 {total_new_recs:,} 条推荐记录")
            else:
                print(f"  ✓ 追加推荐完成 (耗时: {rec_gen_time:.1f}秒, {rec_gen_time/60:.2f}分钟)")
            
            # 如果追加后仍然没有新推荐，退出循环
            if all(not user_recommendation_queues.get(uid, []) for uid in users_need_more):
                break
        
        # 简要进度
        decision_time = time.time() - decision_start_time
        completed_users = sum(1 for uid in all_user_ids 
                              if self.user_agent_map[uid].total_watched_time >= self.target_watch_time)
        print(f"\n[决策完成] 已处理 {completed_users}/{len(all_user_ids)} 个用户 | 总耗时: {decision_time:.1f}秒 ({decision_time/60:.1f}分钟)")
        
        # 本轮结束后，一次性更新 DIN 的 user_history
        if pending_history_updates:
            try:
                history_df = pd.DataFrame(pending_history_updates)
                self.recommender.update_user_history(history_df)
                print(f"\n[历史更新] 已将本轮 {len(history_df)} 条正反馈写入 DIN 用户历史（一次性更新）")
            except Exception as e:
                print(f"\n[历史更新警告] 更新 DIN 用户历史失败: {e}")
        
        # 本轮结束后，一次性更新每个用户在 mem0 中的类别累计观看时长
        for uid in all_user_ids:
            user_agent = self.user_agent_map[uid]
            category_watch = per_user_category_watch_time[uid]
            if not category_watch:
                continue
            for cat_id, watch_minutes in category_watch.items():
                # 这里将“本轮在该类别新增的观看时长”一次性写入 mem0
                try:
                    user_agent._update_category_memory(cat_id, watch_minutes)
                except Exception:
                    # 不因 mem0 失败影响整体流程
                    continue
        
        total_time = time.time() - start_time
        print(f"\n[批量模拟完成]")
        print(f"  总交互数: {len(all_records)}")
        print(f"  本轮总耗时: {total_time:.1f}秒 ({total_time / 60:.1f}分钟)")
        
        self.interaction_records = all_records
        return all_records
    
    def simulate_all_users(self, **kwargs) -> List[Dict]:
        """
        兼容接口：simulate_all_users_batch的别名
        """
        return self.simulate_all_users_batch(**kwargs)
    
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
        
        # 注意: 交互记录中的 watch_time 字段单位是"秒"
        # 为了便于理解，这里的统计结果统一转换为"分钟"
        total_watch_time_seconds = float(df['watch_time'].sum())
        avg_watch_time_per_item_seconds = (
            float(df[df['watched']]['watch_time'].mean())
            if df['watched'].sum() > 0 else 0.0
        )
        
        summary = {
            'total_interactions': int(len(df)),
            'total_watched': int(df['watched'].sum()),
            'watch_rate': float(df['watched'].mean()),
            # 转换为分钟
            'total_watch_time': total_watch_time_seconds / 60.0,
            'avg_watch_time_per_item': avg_watch_time_per_item_seconds / 60.0,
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

