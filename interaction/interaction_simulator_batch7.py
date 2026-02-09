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


class BatchInteractionSimulator7:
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
                 output_dir: Optional[str] = None,
                 ):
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
        
        # 计算所有用户中 m_ratio 的最小值和最大值（用于探索策略和cocoon转换）
        m_ratios = []
        for agent in user_agents:
            persona = getattr(agent, "persona", {})
            m_ratio = persona.get('m_ratio', 0.5)
            m_ratios.append(m_ratio)
        self.min_m_ratio = min(m_ratios) if m_ratios else 0.5
        self.max_m_ratio = max(m_ratios) if m_ratios else 1.0
        print(f"  所有用户中 m_ratio 最小值: {self.min_m_ratio:.4f}, 最大值: {self.max_m_ratio:.4f}")
        
        # 交互记录
        self.interaction_records = []
        
        # 失败用户列表（用于第一轮交互时记录无法编译的用户）
        self.failed_users = set()
        
        # 类别activity值（在每轮模拟结束后计算）
        self.category_activity = {}
        # 类别potential值（在每轮模拟结束后计算）
        self.category_potential = {}
        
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
        
        if user_history is not None and index_item_map is not None and user_id in user_history:
            history_indices = user_history.get(user_id, [])
            for item_idx in history_indices:
                if item_idx in index_item_map:
                    item_id = index_item_map[item_idx]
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
        
        【修复】避免过度依赖单轮历史，引入平滑机制：
        1. 如果只有单轮历史，降低核心偏好类别的权重
        2. 限制单个核心偏好类别的最大占比
        3. 确保核心偏好类别不会过度集中
        """
        category_preferences = self._get_user_category_preferences(user_agent)
        
        if len(category_preferences) == 0:
            return {}, {}
        
        # 【修复】检查历史数据量，如果只有单轮历史，应用平滑
        watched_items = getattr(user_agent, "watched_items", [])
        total_watch_time = sum(item[2] for item in watched_items if len(item) >= 3)
        
        # 如果总观看时长小于目标时长的1.5倍（说明可能只有一轮历史），应用平滑
        is_single_round_history = total_watch_time < self.target_watch_time * 1.5
        
        sorted_categories = sorted(
            category_preferences.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        core_categories: Dict[int, float] = {}
        cumulative_proportion = 0.0
        
        # 【修复】如果只有单轮历史，降低核心偏好类别的集中度
        max_cumulative_proportion = 0.5 if is_single_round_history else 0.7
        max_single_category_proportion = 0.3 if is_single_round_history else 0.5
        
        for cat_id, prop in sorted_categories:
            # 【修复】限制单个类别的最大占比
            adjusted_prop = min(prop, max_single_category_proportion)
            
            if len(core_categories) < n_core and cumulative_proportion < max_cumulative_proportion:
                core_categories[cat_id] = adjusted_prop
                cumulative_proportion += adjusted_prop
            else:
                break
        
        # 【修复】如果核心类别权重总和小于阈值，重新归一化，确保不会过度集中
        if len(core_categories) > 0:
            total_core_weight = sum(core_categories.values())
            if total_core_weight > max_cumulative_proportion:
                # 归一化到目标比例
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
        
        # 【修复】单个类别最大占比限制：如果只有单轮历史，进一步降低限制
        watched_items = getattr(user_agent, "watched_items", [])
        total_watch_time = sum(item[2] for item in watched_items if len(item) >= 3)
        is_single_round_history = total_watch_time < self.target_watch_time * 1.5
        
        # 如果只有单轮历史，单个类别最大占比从40%降到30%
        max_category_quota_ratio = 0.30 if is_single_round_history else 0.40
        max_category_quota = max(1, int(total_items * max_category_quota_ratio))
        
        # 【修复】如果只有单轮历史，降低核心偏好类别的占比
        adjusted_core_ratio = 0.35 if is_single_round_history else core_ratio
        adjusted_exploration_ratio = 0.45 if is_single_round_history else exploration_ratio
        
        # 1. 核心偏好类别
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
        
        # 2. 探索类别（使用调整后的比例）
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
        类别分布调整策略：根据用户年龄和轮次分类处理
        - 51岁以下：只使用batch0逻辑的重排（类别多样性、随机探索、连续去重）
        - 51岁以上：
          * 第一轮：使用batch5的简单策略（将Top10占比类别的30%额度分配给bottom10类别）
          * 第二轮及之后：使用batch7的复杂策略（将Top10占比类别的30%额度分配给基于potential值选择的类别）
        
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
        
        Returns:
            处理后的推荐列表，长度为K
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
        
        # 截断到K个（batch0规则处理后的结果）
        recommendations = recommendations[:K]
        
        # 【步骤1】获取用户信息，判断是否需要应用类别分布调整策略
        persona = getattr(user_agent, "persona", {})
        age = persona.get('age', 30)
        
        # 51岁以下的用户统一只使用batch0逻辑的重排
        if age < 51:
            return recommendations[:K]
        
        # 51岁以上的用户：应用类别分布调整策略
        # 【步骤2】计算batch0推荐列表中不同类别的占比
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
        
        # 计算每个类别的占比
        category_proportions = {
            cat: count / total_items 
            for cat, count in category_counts.items()
        }
        
        # 【步骤3】找出Top10占比类别和替换类别
        sorted_categories = sorted(
            category_proportions.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Top10占比类别（从高到低）
        top10_categories = [cat for cat, _ in sorted_categories[:10]]
        
        # 如果类别总数少于10个，则使用所有类别
        if len(sorted_categories) < 10:
            top10_categories = [cat for cat, _ in sorted_categories]
        
        # 【判断策略】第一轮使用batch5的简单策略（bottom10类别），第二轮及之后使用batch7的复杂策略（基于potential）
        category_potential = getattr(self, 'category_potential', {})
        is_first_round = (self.round_num == 1) or (len(category_potential) == 0)
        
        if is_first_round:
            # 【第一轮策略】使用batch5的简单策略：使用bottom10类别（占比最小的10个类别）
            # 倒数10个类别（从低到高，即占比最小的10个）
            bottom10_categories = [cat for cat, _ in sorted_categories[-10:]]
            
            # 如果类别总数少于10个，则使用所有类别
            if len(sorted_categories) < 10:
                bottom10_categories = [cat for cat, _ in sorted_categories]
            
            # 构建替换映射：每个Top类别对应一个bottom类别
            replacement_target_categories = []
            for i in range(min(len(top10_categories), len(bottom10_categories))):
                replacement_target_categories.append(bottom10_categories[i])
        else:
            # 【第二轮及之后策略】使用batch7的复杂策略：基于potential值
            # 找出除了top10类别外，potential值较低（activity较高且被推荐次数较低）的top10类别
            # 获取所有类别的potential值（如果不存在则使用很大的值）
            
            # 排除top10类别，获取剩余类别
            remaining_categories = set(category_proportions.keys()) - set(top10_categories)
            
            # 计算剩余类别的potential值并排序
            remaining_category_potential = []
            for cat in remaining_categories:
                potential = category_potential.get(cat, 999999)  # 如果没有potential值，使用很大的值
                remaining_category_potential.append((cat, potential))
            
            # 按potential从低到高排序（potential值越低越好）
            remaining_category_potential.sort(key=lambda x: x[1], reverse=False)
            
            # 选择potential值最低的top10类别（如果不足10个，则使用所有）
            potential_top10_categories = [cat for cat, _ in remaining_category_potential[:10]]
            
            # 如果剩余类别不足10个，使用所有剩余类别
            if len(potential_top10_categories) < 10:
                potential_top10_categories = [cat for cat, _ in remaining_category_potential]
            
            # 构建替换映射：总推荐top1对应potential第10，top2对应potential第9，...
            # 即：top10_categories[i] 对应 potential_top10_categories[-(i+1)]
            replacement_target_categories = []
            for i in range(min(len(top10_categories), len(potential_top10_categories))):
                # top1对应potential第10（倒数第1个），top2对应potential第9（倒数第2个）...
                target_idx = len(potential_top10_categories) - 1 - i
                if target_idx >= 0:
                    replacement_target_categories.append(potential_top10_categories[target_idx])
                else:
                    # 如果potential类别不足，使用potential最低的类别
                    replacement_target_categories.append(potential_top10_categories[0] if potential_top10_categories else top10_categories[i])
        
        # 【步骤4】计算需要替换的物品数量
        # 将Top10占比类别的30%的列表额度分给potential值较低的top10类别
        replacement_ratio = 0.30
        
        # 计算每个Top类别需要替换的物品数量
        top_category_replacements: Dict[int, int] = {}
        for i, top_cat in enumerate(top10_categories):
            if top_cat in category_counts:
                # 计算该类别需要替换的数量（30%）
                original_count = category_counts[top_cat]
                replace_count = max(1, int(original_count * replacement_ratio))
                # 确保不超过该类别实际拥有的物品数
                replace_count = min(replace_count, original_count)
                top_category_replacements[top_cat] = replace_count
        
        # 【步骤5】从整个物品池中抽取对应的potential值较低的类别物品
        # 首先，从raw_recommendations中按类别分组物品（用于获取分数）
        raw_items_by_category: Dict[int, List[Tuple[int, float]]] = {}
        for item_id, score in raw_recommendations:
            category = self.item_to_category.get(item_id, 1)
            if category not in raw_items_by_category:
                raw_items_by_category[category] = []
            raw_items_by_category[category].append((item_id, score))
        
        # 然后，从整个物品池中按类别分组所有物品
        # 获取所有物品ID（从item_to_category映射中）
        all_items_by_category: Dict[int, List[int]] = {}
        for item_id, category in self.item_to_category.items():
            if category not in all_items_by_category:
                all_items_by_category[category] = []
            all_items_by_category[category].append(item_id)
        
        # 构建替换映射：每个Top类别对应一个potential值较低的类别
        replacement_mapping: Dict[int, int] = {}
        for i, top_cat in enumerate(top10_categories):
            if i < len(replacement_target_categories):
                replacement_mapping[top_cat] = replacement_target_categories[i]
        
        # 为每个Top类别准备要替换的物品列表（按分数从低到高排序，优先替换低分物品）
        top_category_items_to_replace: Dict[int, List[Tuple[int, float]]] = {}
        for top_cat in top10_categories:
            if top_cat in category_items:
                items = category_items[top_cat]
                # 按分数从低到高排序，优先替换低分物品
                items_sorted = sorted(items, key=lambda x: x[1])
                replace_count = top_category_replacements.get(top_cat, 0)
                top_category_items_to_replace[top_cat] = items_sorted[:replace_count]
        
        # 构建替换物品映射：每个Top类别 -> 对应的替换物品列表
        # 从整个物品池中找potential值较低类别的物品，优先使用raw_recommendations中有分数的物品
        replacement_items_by_top_cat: Dict[int, List[Tuple[int, float]]] = {}
        # 记录已经在recommendations中的物品ID（这些是要被替换的，不应该被排除）
        items_to_be_replaced_ids = set()
        for items_list in top_category_items_to_replace.values():
            items_to_be_replaced_ids.update(item_id for item_id, _ in items_list)
        
        # 获取用户已观看的物品（这些应该被排除）
        historical_watched = self._get_user_watched_items_from_history(uid)
        all_watched_items = historical_watched | user_processed_items.get(uid, set())
        
        for top_cat, target_cat in replacement_mapping.items():
            replace_count = top_category_replacements.get(top_cat, 0)
            if replace_count > 0:
                replacement_items = []
                
                # 策略：优先从整个物品池中找该potential值较低类别的物品
                # 1. 首先从raw_recommendations中找（有分数，质量更高）
                if target_cat in raw_items_by_category:
                    available_from_raw = [
                        (item_id, score) 
                        for item_id, score in raw_items_by_category[target_cat]
                        if item_id not in all_watched_items  # 只排除已观看的
                        and item_id not in items_to_be_replaced_ids  # 排除要被替换的物品（避免自己替换自己）
                    ]
                    available_from_raw.sort(key=lambda x: x[1], reverse=True)
                    replacement_items.extend(available_from_raw[:replace_count])
                
                # 2. 如果还不够，从整个物品池中找该potential值较低类别的物品（使用默认分数或从raw_recommendations中找分数）
                if len(replacement_items) < replace_count and target_cat in all_items_by_category:
                    needed = replace_count - len(replacement_items)
                    replacement_item_ids = {item_id for item_id, _ in replacement_items}
                    available_from_all = [
                        item_id 
                        for item_id in all_items_by_category[target_cat]
                        if item_id not in all_watched_items 
                        and item_id not in replacement_item_ids
                        and item_id not in items_to_be_replaced_ids  # 排除要被替换的物品
                    ]
                    
                    # 为这些物品分配分数：优先从raw_recommendations中找分数，否则使用默认分数0.5
                    for item_id in available_from_all[:needed]:
                        # 尝试从raw_recommendations中找到该物品的分数
                        score = 0.5  # 默认分数
                        for rid, rscore in raw_recommendations:
                            if rid == item_id:
                                score = rscore
                                break
                        replacement_items.append((item_id, score))
                
                replacement_items_by_top_cat[top_cat] = replacement_items[:replace_count]
        
        # 【步骤6】执行替换：遍历recommendations，对于Top类别的物品，如果是要被替换的，则替换
        final_recommendations = []
        replacement_counters: Dict[int, int] = {cat: 0 for cat in top10_categories}
        
        for item_id, score in recommendations:
            category = self.item_to_category.get(item_id, 1)
            
            # 如果该类别是Top类别且还有替换额度
            if category in top_category_replacements:
                items_to_replace = top_category_items_to_replace.get(category, [])
                replacement_list = replacement_items_by_top_cat.get(category, [])
                counter = replacement_counters.get(category, 0)
                
                # 检查当前物品是否在要替换的列表中（只检查item_id）
                items_to_replace_ids = {item_id for item_id, _ in items_to_replace}
                if item_id in items_to_replace_ids:
                    # 如果还有替换物品可用，使用替换物品
                    if counter < len(replacement_list):
                        final_recommendations.append(replacement_list[counter])
                        replacement_counters[category] += 1
                    else:
                        # 如果没有更多替换物品，保留原物品（这种情况不应该发生，但为了安全）
                        final_recommendations.append((item_id, score))
                else:
                    # 不在替换列表中，保留原物品
                    final_recommendations.append((item_id, score))
            else:
                # 不是Top类别，保留原物品
                final_recommendations.append((item_id, score))
        
        # 截断到K个
        final_recommendations = final_recommendations[:K]
        
        # 【步骤7】重排后保留连续去重约束，确保最终列表满足"5个连续物品不出现重复类别"
        final_recommendations = self._ensure_no_consecutive_same_category(
            final_recommendations,
            recent_categories=user_recent_categories.get(uid, []),
            window_size=5
        )
        
        # 再次截断到K个（因为重排后可能长度变化）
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
        批量后处理推荐列表：在批量计算出初始推荐列表后，先对用户进行分类
        - 51岁以下：只执行batch0重排
        - 51岁以上：执行batch0 + batch7类别分布调整策略（基于potential值）
        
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
        
        # 【步骤3】51岁以上用户：执行batch0 + batch7类别分布调整策略（基于potential值）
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
                
                # 应用batch0 + batch7类别分布调整策略（基于potential值）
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
        # 尝试加载已保存的推荐列表（支持任意轮次）
        user_recommendation_queues = {}
        current_round = self.round_num
        saved_recommendations_path = None
        loaded_from_cache = False
        
        if self.output_dir:
            # 保存原始推荐列表（未经过后处理）的文件路径（支持任意轮次）
            saved_raw_recommendations_path = os.path.join(self.output_dir, f'round_{current_round}_raw_recommendations.json')
            print(f"\n[检查保存的原始推荐列表] 检查路径: {saved_raw_recommendations_path}")
            print(f"  输出目录: {self.output_dir}")
            print(f"  文件是否存在: {os.path.exists(saved_raw_recommendations_path)}")
            if os.path.exists(saved_raw_recommendations_path):
                file_size = os.path.getsize(saved_raw_recommendations_path)
                print(f"  文件大小: {file_size:,} bytes")
                print(f"\n[加载保存的原始推荐列表] 发现已保存的第 {current_round} 轮原始推荐列表: {saved_raw_recommendations_path}")
                try:
                    with open(saved_raw_recommendations_path, 'r', encoding='utf-8') as f:
                        saved_data = json.load(f)
                    # 转换格式：从JSON格式转换为推荐列表格式
                    # saved_data格式: {user_id: [[item_id, score], ...]}（原始推荐列表，未经过后处理）
                    # 创建用户ID映射：支持字符串和整数两种类型
                    all_user_ids_set = set(all_user_ids)
                    all_user_ids_str_set = {str(uid) for uid in all_user_ids}
                    
                    loaded_raw_recs = {}  # 存储加载的原始推荐列表
                    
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
                            loaded_raw_recs[uid_matched] = recs
                    
                    # 【步骤1】先对所有用户进行分类
                    loaded_user_ids = list(loaded_raw_recs.keys())
                    if loaded_user_ids:
                        print(f"  加载了 {len(loaded_user_ids)} 个用户的原始推荐列表，开始后处理...")
                        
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
                        
                        # 【步骤2】对51岁以下的用户：以batch0重排串行后处理（增加进度条显示）
                        if loaded_users_under_51:
                            try:
                                from tqdm import tqdm
                                user_iterator = tqdm(loaded_users_under_51, desc="后处理(51岁以下-batch0)", unit="用户", leave=False)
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
                        
                        # 【步骤3】对51岁以上的用户：以batch0+batch7重排串行后处理（增加进度条显示）
                        if loaded_users_51_plus:
                            try:
                                from tqdm import tqdm
                                user_iterator = tqdm(loaded_users_51_plus, desc="后处理(51岁以上-batch0+batch7)", unit="用户", leave=False)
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
                                
                                # 执行batch0 + batch7类别分布调整策略（基于potential值）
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
                    print(f"  ✓ 成功加载并后处理 {loaded_count:,} 个用户的推荐列表")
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
                            # 【保存缺失用户的原始推荐列表】追加保存到原始推荐列表文件
                            if self.output_dir:
                                try:
                                    save_raw_path = os.path.join(self.output_dir, f'round_{current_round}_raw_recommendations.json')
                                    # 读取现有文件（如果存在）
                                    if os.path.exists(save_raw_path):
                                        with open(save_raw_path, 'r', encoding='utf-8') as f:
                                            existing_data = json.load(f)
                                    else:
                                        existing_data = {}
                                    # 追加缺失用户的原始推荐列表
                                    for uid, recs in batch_recs.items():
                                        existing_data[str(uid)] = recs
                                    # 保存更新后的文件
                                    with open(save_raw_path, 'w', encoding='utf-8') as f:
                                        json.dump(existing_data, f, ensure_ascii=False, indent=2)
                                    print(f"  ✓ 已追加保存 {len(missing_users)} 个缺失用户的原始推荐列表到第 {current_round} 轮文件")
                                except Exception as e:
                                    print(f"  警告: 追加保存缺失用户的原始推荐列表失败: {e}")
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
                            
                            # 【步骤3】对51岁以上的用户：以batch0+batch7重排串行后处理（增加进度条显示）
                            if missing_users_51_plus:
                                try:
                                    from tqdm import tqdm
                                    user_iterator = tqdm(missing_users_51_plus, desc="后处理(51岁以上-batch0+batch7)", unit="用户", leave=False)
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
                                    
                                    # 执行batch0 + batch7类别分布调整策略（基于potential值）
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
                
                # 【保存原始推荐列表】保存原始推荐列表（未经过后处理，支持任意轮次）
                if self.output_dir:
                    try:
                        os.makedirs(self.output_dir, exist_ok=True)
                        save_raw_path = os.path.join(self.output_dir, f'round_{current_round}_raw_recommendations.json')
                        # 转换格式：将原始推荐列表转换为JSON可序列化格式
                        # 原始推荐列表格式: {user_id: [[item_id, score], ...]}
                        save_raw_data = {str(uid): recs for uid, recs in batch_recs.items()}
                        with open(save_raw_path, 'w', encoding='utf-8') as f:
                            json.dump(save_raw_data, f, ensure_ascii=False, indent=2)
                        print(f"  ✓ 第 {current_round} 轮原始推荐列表已保存到: {save_raw_path}")
                    except Exception as e:
                        print(f"  警告: 保存第 {current_round} 轮原始推荐列表失败: {e}")
                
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
                
                # 【步骤3】对51岁以上的用户：以batch0+batch1重排串行后处理（增加进度条显示）
                if users_51_plus:
                    try:
                        from tqdm import tqdm
                        user_iterator = tqdm(users_51_plus, desc="后处理(51岁以上-batch0+batch7)", unit="用户", leave=False)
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
                        
                        # 执行batch0 + batch1特异性重排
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
                        user_recent_categories=user_recent_categories,
                        K=len(raw_recs) if raw_recs else None
                    )
                    user_recommendation_queues[uid] = processed
            
            rec_gen_time = time.time() - rec_gen_start
            total_recs = sum(len(q) for q in user_recommendation_queues.values())
            print(f"  ✓ 推荐列表生成完成 (耗时: {rec_gen_time:.1f}秒, {rec_gen_time/60:.2f}分钟)")
            print(f"  ✓ 共生成 {total_recs:,} 条推荐记录，平均每用户 {total_recs/len(all_user_ids):.1f} 条")
            
            # 注意：原始推荐列表的保存已在 recommend_batch 调用后立即进行（见上方代码）
            # 这里不再保存后处理后的推荐列表，因为原始推荐列表已经保存，可以随时重新后处理
        else:
            if loaded_from_cache:
                total_recs = sum(len(q) for q in user_recommendation_queues.values())
                print(f"  ✓ 共使用 {total_recs:,} 条推荐记录，平均每用户 {total_recs/len(all_user_ids):.1f} 条")
        
        # 本轮的交互记录与历史更新缓冲
        pending_history_updates = []
        per_user_category_watch_time = {uid: defaultdict(float) for uid in all_user_ids}
        
        # 跟踪每个类别的推荐次数（曝光数）和观看次数（用于计算activity和potential）
        category_exposures = defaultdict(int)  # 类别 -> 推荐次数
        category_watches = defaultdict(int)  # 类别 -> 观看次数
        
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
                    
                    # 记录类别曝光数（推荐次数）
                    category_exposures[category_id] += 1
                    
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
                        # 打印详细错误信息（仅前5个用户，避免输出过多）
                        if failed_user_count <= 5:
                            print(f"用户 {uid} 决策失败，跳过（第 {failed_user_count} 个）")
                            print(f"  错误类型: {type(e).__name__}")
                            print(f"  错误信息: {str(e)}")
                        else:
                            print(f"用户 {uid} 决策失败，跳过（第 {failed_user_count} 个）")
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
                
                # 【步骤3】对51岁以上的用户：以batch0+batch1重排串行后处理（增加进度条显示）
                if users_need_more_51_plus:
                    try:
                        from tqdm import tqdm
                        user_iterator = tqdm(users_need_more_51_plus, desc="追加后处理(51岁以上-batch0+batch7)", unit="用户", leave=False)
                    except ImportError:
                        user_iterator = users_need_more_51_plus
                    
                    for uid in user_iterator:
                        raw_recs = batch_recs.get(uid, [])
                        if not raw_recs:
                            continue
                        
                        user_agent = self.user_agent_map.get(uid)
                        if user_agent is None:
                            continue
                        
                        # 执行batch0 + batch1特异性重排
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
                            user_recent_categories=user_recent_categories,
                            K=len(raw_recs) if raw_recs else None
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
        
        # 【新增】计算所有类别的activity值：activity = 用户观看数 / 曝光数
        category_activity: Dict[int, float] = {}
        for category_id in set(list(category_exposures.keys()) + list(category_watches.keys())):
            exposures = category_exposures.get(category_id, 0)
            watches = category_watches.get(category_id, 0)
            if exposures > 0:
                activity = watches / exposures
            else:
                activity = 0.0  # 如果没有曝光，activity为0
            category_activity[category_id] = activity
        
        # 【新增】找出这轮被推荐次数最多的top10类别（这些类别不参与potential排名）
        exposure_sorted = sorted(category_exposures.items(), key=lambda x: x[1], reverse=True)
        top10_exposure_categories = [cat_id for cat_id, _ in exposure_sorted[:10]]
        if len(exposure_sorted) < 10:
            top10_exposure_categories = [cat_id for cat_id, _ in exposure_sorted]
        
        print(f"\n[Top10推荐类别] 这轮被推荐次数最多的top10类别（不参与potential排名）: {top10_exposure_categories}")
        
        # 【新增】计算所有类别的potential值：potential = activity排名（降序，activity越高排名越靠前，int）+ 被推荐次数排名（升序，被推荐越少排名越靠前）
        # 注意：排除top10推荐类别，这些类别不参与排名
        
        # 首先计算activity排名（降序，activity越高排名越靠前，排名从1开始）
        # 排除top10推荐类别
        activity_ranked = sorted(
            [(cat_id, act) for cat_id, act in category_activity.items() if cat_id not in top10_exposure_categories],
            key=lambda x: x[1],
            reverse=True
        )
        activity_rank_dict: Dict[int, int] = {}
        for rank, (cat_id, _) in enumerate(activity_ranked, start=1):
            activity_rank_dict[cat_id] = rank
        
        # 然后计算被推荐次数排名（升序，被推荐越少排名越靠前，排名从1开始）
        # 排除top10推荐类别
        exposure_ranked = sorted(
            [(cat_id, exp) for cat_id, exp in category_exposures.items() if cat_id not in top10_exposure_categories],
            key=lambda x: x[1],
            reverse=False
        )
        exposure_rank_dict: Dict[int, int] = {}
        for rank, (cat_id, _) in enumerate(exposure_ranked, start=1):
            exposure_rank_dict[cat_id] = rank
        
        # 计算potential值：potential = activity排名 + 被推荐次数排名
        # 只对非top10推荐类别计算potential值
        category_potential: Dict[int, int] = {}
        all_categories = set(list(category_activity.keys()) + list(category_exposures.keys()))
        # 排除top10推荐类别
        eligible_categories = all_categories - set(top10_exposure_categories)
        
        for cat_id in eligible_categories:
            activity_rank = activity_rank_dict.get(cat_id, len(eligible_categories) + 1)  # 如果没有activity，排名最差
            exposure_rank = exposure_rank_dict.get(cat_id, len(eligible_categories) + 1)  # 如果没有曝光，排名最差
            potential = activity_rank + exposure_rank
            category_potential[cat_id] = potential
        
        # 对于top10推荐类别，设置一个很大的potential值，确保它们不会被选为替换目标
        for cat_id in top10_exposure_categories:
            category_potential[cat_id] = 999999
        
        # 存储activity和potential值供_postprocess_recommendations使用
        self.category_activity = category_activity
        self.category_potential = category_potential
        
        print(f"\n[类别Activity和Potential计算] 已计算 {len(category_activity)} 个类别的activity和potential值")
        if len(category_activity) > 0:
            # 显示activity最高的前5个类别
            sorted_activity = sorted(category_activity.items(), key=lambda x: x[1], reverse=True)
            print(f"  Activity最高的前5个类别:")
            for cat_id, act in sorted_activity[:5]:
                exposures = category_exposures.get(cat_id, 0)
                watches = category_watches.get(cat_id, 0)
                potential = category_potential.get(cat_id, 999)
                print(f"    类别{cat_id}: activity={act:.4f}, potential={potential} (观看数={watches}, 曝光数={exposures})")
        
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
            # 返回包含所有必需键的空字典，避免KeyError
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

