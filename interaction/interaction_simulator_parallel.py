"""
并行交互模拟器：使用多进程并行处理用户交互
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

# 添加项目根目录到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, project_root)


# 全局变量，用于在工作进程中共享
_global_recommender_path = None
_global_items_df_path = None

def _simulate_user_worker(args):
    """
    工作进程函数：模拟单个用户的交互（需要在模块级别定义，以便pickle）
    
    Args:
        args: (user_agent_data, recommender_path, items_df_path, 
               item_to_category, target_watch_time, n_recommendations_per_round)
    
    Returns:
        user_records: 该用户的交互记录列表
    """
    (user_agent_data, recommender_path, items_df_path, 
     item_to_category, target_watch_time, n_recommendations_per_round) = args
    
    # 重新导入（在子进程中）
    import sys
    import os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    
    from agent.user_agent import UserAgent
    from algorithm.DIN import DINRecommender
    from recommendersys.config import DIN_CONFIG
    
    # 重建用户Agent
    user_agent = UserAgent(user_agent_data['persona'], 
                          random_seed=user_agent_data.get('random_seed'))
    
    # 加载推荐系统（每个进程一个副本，避免共享问题）
    # 注意：每个进程会加载模型到CPU（避免GPU内存冲突）
    recommender = DINRecommender(
        embedding_dim=DIN_CONFIG['embedding_dim'],
        hidden_units=DIN_CONFIG['hidden_units'],
        learning_rate=DIN_CONFIG['learning_rate'],
        batch_size=DIN_CONFIG['batch_size'],
        n_epochs=DIN_CONFIG['n_epochs'],
        max_history_len=DIN_CONFIG['max_history_len'],
        device=torch.device('cpu')  # 子进程使用CPU，避免GPU内存冲突
    )
    recommender.load(recommender_path)
    
    # 加载物品数据
    items_df = pd.read_csv(items_df_path, encoding='utf-8-sig')
    
    # 辅助函数：从推荐系统获取用户历史已观看物品
    def get_user_watched_items_from_history(user_id, recommender):
        """从推荐系统的用户历史中获取所有已观看的物品ID"""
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
    
    # 辅助函数：获取用户类别偏好
    def get_user_category_preferences(user_agent, item_to_category):
        """获取用户的类别偏好分布（基于历史观看时长）"""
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
    
    # 辅助函数：识别核心偏好类别和探索类别
    def identify_core_preference_categories(user_agent, item_to_category, n_core=3):
        """识别用户的核心偏好类别和探索类别"""
        category_preferences = get_user_category_preferences(user_agent, item_to_category)
        
        if len(category_preferences) == 0:
            return {}, {}
        
        # 按偏好分数排序
        sorted_categories = sorted(
            category_preferences.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # 核心偏好类别：Top N个，且占比累计超过50%的类别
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
    
    # 辅助函数：限制推荐列表的类别多样性（改进版）
    def limit_recommendations_by_category_diversity(recommendations, user_agent, item_to_category,
                                                     core_ratio=0.50, exploration_ratio=0.30,
                                                     n_core_categories=3, min_items_per_category=3):
        """根据类别多样性限制推荐列表，实现核心偏好+探索+随机的平衡策略"""
        if len(recommendations) == 0:
            return []
        
        # 按类别分组推荐
        recommendations_by_category = {}
        for item_id, score in recommendations:
            category = item_to_category.get(item_id, 1)
            if category not in recommendations_by_category:
                recommendations_by_category[category] = []
            recommendations_by_category[category].append((item_id, score))
        
        # 获取用户的核心偏好类别和探索类别
        core_categories, exploration_categories = identify_core_preference_categories(
            user_agent, item_to_category, n_core=n_core_categories
        )
        
        total_items = len(recommendations)
        limited_recommendations = []
        
        # 如果没有偏好历史（新用户），优先使用persona的类别分布（Round 1时）
        if len(core_categories) == 0:
            # 优先级1: 尝试从persona获取类别分布（Round 1时使用）
            if hasattr(user_agent, 'persona'):
                persona = user_agent.persona
                if 'content_preferences' in persona:
                    prefs = persona['content_preferences']
                    if isinstance(prefs, dict) and 'category_distribution' in prefs:
                        persona_dist = prefs['category_distribution']
                        # 使用persona的Top类别作为核心类别
                        try:
                            sorted_persona = sorted(
                                persona_dist.items(),
                                key=lambda x: float(x[1]),
                                reverse=True
                            )[:n_core_categories]
                            
                            if len(sorted_persona) > 0:
                                core_categories = {int(cat): float(prop) for cat, prop in sorted_persona}
                                # 归一化核心类别权重
                                total_core_weight = sum(core_categories.values())
                                if total_core_weight > 0:
                                    core_categories = {cat: w / total_core_weight for cat, w in core_categories.items()}
                                
                                # 设置探索类别（其他所有类别）
                                exploration_categories = {
                                    cat: 1.0 / len(recommendations_by_category) 
                                    for cat in recommendations_by_category.keys() 
                                    if cat not in core_categories
                                }
                        except (ValueError, TypeError, KeyError) as e:
                            # 如果persona数据格式有问题，继续使用DIN模型的Top类别
                            pass
            
            # 优先级2: 如果persona不可用，使用推荐分数排序的Top类别（DIN模型预测）
            if len(core_categories) == 0:
                # 按类别最高分排序，选择Top类别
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
        
        # 应用单个类别最大占比限制（40%）
        max_category_quota_ratio = 0.40  # 单个类别最多占40%
        max_category_quota = max(1, int(total_items * max_category_quota_ratio))
        
        # 1. 核心偏好类别：分配50%的推荐量（但受单个类别40%限制）
        n_core_items = int(total_items * core_ratio)
        if len(core_categories) > 0:
            # 按偏好比例分配核心类别的推荐数
            total_core_preference = sum(core_categories.values())
            for category, preference in core_categories.items():
                if category in recommendations_by_category:
                    category_items = int(n_core_items * preference / total_core_preference) if total_core_preference > 0 else 0
                    category_items = max(min_items_per_category, category_items)
                    # 应用单个类别最大占比限制
                    category_items = min(category_items, max_category_quota)
                    
                    items = sorted(recommendations_by_category[category], key=lambda x: x[1], reverse=True)
                    limited_recommendations.extend(items[:category_items])
        
        # 2. 探索类别：分配30%的推荐量（确保真正生效）
        n_exploration_items = int(total_items * exploration_ratio)
        # 确保探索类别数量足够，至少5个类别
        n_exploration_categories = min(10, max(5, len(exploration_categories)))  # 至少5个，最多10个
        
        if len(exploration_categories) > 0:
            # 从探索类别中选择，优先选择推荐分数高的
            sorted_exploration = sorted(
                exploration_categories.items(),
                key=lambda x: x[1],
                reverse=True
            )[:n_exploration_categories]
            
            exploration_items_pool = []
            # 确保每个探索类别都有物品
            items_per_exploration_category = max(1, n_exploration_items // n_exploration_categories)
            
            for category, _ in sorted_exploration:
                if category in recommendations_by_category:
                    items = sorted(recommendations_by_category[category], key=lambda x: x[1], reverse=True)
                    # 每个探索类别至少取items_per_exploration_category个，最多取Top 10个
                    n_items_for_category = min(items_per_exploration_category, len(items), 10)
                    exploration_items_pool.extend(items[:n_items_for_category])
            
            # 按分数排序，取Top N（确保达到exploration_ratio）
            exploration_items_pool.sort(key=lambda x: x[1], reverse=True)
            limited_recommendations.extend(exploration_items_pool[:n_exploration_items])
        
        # 3. 如果还有剩余位置，从所有类别中补充（优先分数高的，但受40%限制）
        remaining_slots = total_items - len(limited_recommendations)
        if remaining_slots > 0:
            added_items = {item_id for item_id, _ in limited_recommendations}
            
            # 统计当前各类别已添加的物品数
            category_counts = {}
            for item_id, _ in limited_recommendations:
                cat = item_to_category.get(item_id, 1)
                category_counts[cat] = category_counts.get(cat, 0) + 1
            
            # 从所有类别中选择，但确保不超过40%限制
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
        
        # 最终检查：确保单个类别不超过40%
        final_category_counts = {}
        for item_id, _ in limited_recommendations:
            cat = item_to_category.get(item_id, 1)
            final_category_counts[cat] = final_category_counts.get(cat, 0) + 1
        
        # 如果某个类别超过40%，需要重新分配
        for cat, count in final_category_counts.items():
            if count > max_category_quota:
                # 移除超出限制的物品
                items_to_remove = []
                for i, (item_id, score) in enumerate(limited_recommendations):
                    if item_to_category.get(item_id, 1) == cat:
                        items_to_remove.append(i)
                        if len(items_to_remove) >= (count - max_category_quota):
                            break
                
                # 从后往前移除（保持高分物品）
                for i in reversed(items_to_remove):
                    limited_recommendations.pop(i)
        
        # 按分数排序
        limited_recommendations.sort(key=lambda x: x[1], reverse=True)
        return limited_recommendations
    
    # 辅助函数：添加随机物品到推荐列表（增强版：确保覆盖所有类别）
    def add_random_items_to_recommendations(recommendations, all_watched_items, item_to_category,
                                            recommender, ratio_random=0.2):
        """在推荐列表中添加随机物品（90%偏好 + 10%随机），确保随机物品覆盖所有类别"""
        if len(recommendations) == 0:
            return []
        
        import random
        
        # 计算随机物品数量
        n_preference = len(recommendations)
        n_random = int(n_preference * ratio_random / (1 - ratio_random))
        
        if n_random == 0:
            return recommendations
        
        # 统计当前推荐中各类别的物品数
        recommendation_item_ids = {item_id for item_id, _ in recommendations}
        current_categories = set()
        for item_id, _ in recommendations:
            cat = item_to_category.get(item_id, 1)
            current_categories.add(cat)
        
        # 从所有物品中随机选择（排除已观看的和已在推荐列表中的）
        all_item_ids = set(item_to_category.keys())
        available_items = all_item_ids - all_watched_items - recommendation_item_ids
        
        if len(available_items) == 0:
            return recommendations
        
        # 按类别分组可用物品
        available_by_category = {}
        all_categories = set()
        for item_id in available_items:
            cat = item_to_category.get(item_id, 1)
            all_categories.add(cat)
            if cat not in available_by_category:
                available_by_category[cat] = []
            available_by_category[cat].append(item_id)
        
        # 确保随机物品覆盖所有类别（优先选择当前推荐中没有的类别）
        random_recommendations = []
        categories_to_explore = list(all_categories - current_categories)  # 优先探索新类别
        categories_to_explore.extend(list(current_categories))  # 然后补充已有类别
        
        # 每个类别至少选择1个随机物品（如果可用）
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
        
        # 如果还有剩余位置，从所有可用物品中随机选择
        if remaining_random_slots > 0:
            remaining_available = [item_id for items in available_by_category.values() for item_id in items]
            if len(remaining_available) > 0:
                n_additional = min(remaining_random_slots, len(remaining_available))
                additional_selected = random.sample(remaining_available, n_additional)
                for item_id in additional_selected:
                    random_recommendations.append((item_id, random.uniform(0.3, 0.5)))
        
        # 合并推荐列表并排序
        final_recommendations = recommendations + random_recommendations
        final_recommendations.sort(key=lambda x: x[1], reverse=True)
        
        return final_recommendations
    
    # 辅助函数：确保连续5个推荐物品中避免同类内容重复出现
    def ensure_no_consecutive_same_category(recommendations, item_to_category, recent_categories, window_size=5):
        """
        重排推荐列表，确保连续window_size个物品中避免同类内容重复出现
        
        Args:
            recommendations: 推荐列表，格式为 [(item_id, score), ...]
            item_to_category: 物品ID到类别的映射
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
                item_category = item_to_category.get(item_id, 1)
                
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
                item_category = item_to_category.get(item_id, 1)
                
                reordered_recommendations.append((item_id, score))
                
                # 更新窗口
                current_window_categories.append(item_category)
                if len(current_window_categories) > window_size:
                    current_window_categories.pop(0)
        
        return reordered_recommendations
    
    # 重置用户状态
    user_agent.reset_state()
    user_records = []
    round_num = 0
    # 只记录当前轮次真正观看过的物品（用于去重）
    watched_item_ids_current_round = set()
    # 跟踪用户最近推荐的物品类别（用于避免连续同类内容重复）
    recent_recommended_categories = []
    max_rounds = 1000
    
    # 模拟交互
    while user_agent.total_watched_time < target_watch_time and round_num < max_rounds:
        round_num += 1
        recommendation_batch = 0  # 记录这一轮中推荐批次数
        
        # 在这一轮中持续推荐，直到达到目标时长或无法获取新推荐
        while user_agent.total_watched_time < target_watch_time:
            recommendation_batch += 1
            
            # 获取推荐列表（排除所有历史已观看的物品）
            try:
                # 从推荐系统获取所有历史已观看的物品（跨轮次）
                historical_watched_items = get_user_watched_items_from_history(
                    user_agent.user_id, recommender
                )
                
                # 合并当前轮次已观看的物品
                all_watched_items = historical_watched_items | watched_item_ids_current_round
                
                # 构建排除列表（用于推荐系统）
                user_ratings_df = pd.DataFrame([
                    {'movieId': item_id} for item_id in all_watched_items
                ])
                
                # 推荐时排除所有已观看的物品
                # 大幅增加推荐数量：每轮至少推荐500-1000个物品，确保有足够的候选
                min_recommendations = max(500, n_recommendations_per_round * 50)
                raw_recommendations = recommender.recommend(
                    user_id=user_agent.user_id,
                    n_recommendations=min_recommendations,
                    exclude_rated=True if len(user_ratings_df) > 0 else False,
                    user_ratings=user_ratings_df if len(user_ratings_df) > 0 else None
                )
                
                # 根据类别多样性限制推荐
                recommendations = limit_recommendations_by_category_diversity(
                    raw_recommendations,
                    user_agent,
                    item_to_category,
                    core_ratio=0.50,
                    exploration_ratio=0.30,
                    n_core_categories=3,
                    min_items_per_category=3
                )
                
                # 添加20%的随机物品，80%保持按偏好推荐
                recommendations = add_random_items_to_recommendations(
                    recommendations,
                    all_watched_items,
                    item_to_category,
                    recommender,
                    ratio_random=0.2
                )
                
                # 应用连续5个物品中避免同类内容重复的约束
                recommendations = ensure_no_consecutive_same_category(
                    recommendations,
                    item_to_category,
                    recent_recommended_categories,
                    window_size=5
                )
                
                # 如果推荐数量仍然不足，尝试获取更多推荐并手动过滤
                if len(recommendations) < 100:
                    try:
                        max_recommendations = min(10000, recommender.n_items)  # 最多推荐所有物品
                        all_recommendations_raw = recommender.recommend(
                            user_id=user_agent.user_id,
                            n_recommendations=max_recommendations,
                            exclude_rated=False,
                            user_ratings=None
                        )
                        # 手动过滤已观看的物品
                        all_recommendations = [
                            (item_id, score) for item_id, score in all_recommendations_raw
                            if item_id not in all_watched_items
                        ]
                        # 再次应用类别多样性限制
                        recommendations = limit_recommendations_by_category_diversity(
                            all_recommendations,
                            user_agent,
                            item_to_category,
                            core_ratio=0.50,
                            exploration_ratio=0.30,
                            n_core_categories=3,
                            min_items_per_category=3
                        )
                        # 添加随机物品
                        recommendations = add_random_items_to_recommendations(
                            recommendations,
                            all_watched_items,
                            item_to_category,
                            recommender,
                            ratio_random=0.2
                        )
                        # 应用连续5个物品中避免同类内容重复的约束
                        recommendations = ensure_no_consecutive_same_category(
                            recommendations,
                            item_to_category,
                            recent_recommended_categories,
                            window_size=5
                        )
                    except Exception as e:
                        pass
                
                # 如果还是没有推荐，说明所有物品都已处理
                if len(recommendations) == 0:
                    historical_watched_items = get_user_watched_items_from_history(
                        user_agent.user_id, recommender
                    )
                    all_watched_count = len(historical_watched_items | watched_item_ids_current_round)
                    print(f"  警告: 用户 {user_agent.user_id} 在第{round_num}轮第{recommendation_batch}批后无法获取新推荐，"
                          f"已处理物品数={all_watched_count}/{recommender.n_items}，"
                          f"当前观看时长={user_agent.total_watched_time:.2f}分钟")
                    break  # 退出内层循环，进入下一轮
                    
            except Exception as e:
                print(f"警告: 用户 {user_agent.user_id} 推荐失败: {e}")
                import traceback
                traceback.print_exc()
                break  # 退出内层循环
            
            # 处理推荐列表
            items_processed_in_batch = 0
            for item_id, predicted_score in recommendations:
                if user_agent.total_watched_time >= target_watch_time:
                    break
                
                # 如果该物品在当前轮次已经处理过，跳过（避免重复处理）
                if item_id in watched_item_ids_current_round:
                    continue
                
                items_processed_in_batch += 1
                
                # 获取物品类别
                item_category = item_to_category.get(item_id, 1)
                
                # 更新最近推荐的物品类别（用于下一批推荐的约束）
                recent_recommended_categories.append(item_category)
                if len(recent_recommended_categories) > 5:
                    recent_recommended_categories.pop(0)
                
                # 用户决定是否观看
                watch, watch_time = user_agent.decide_watch(
                    item_id=item_id,
                    item_category=item_category,
                    predicted_score=predicted_score,
                    item_duration=5.0
                )
                
                # 记录交互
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
                
                # 只有真正观看的物品才加入已观看集合，并更新推荐系统历史
                if watch:
                    watched_item_ids_current_round.add(item_id)
                    
                    # 更新推荐系统的用户历史（用于下一批推荐）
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
                    # 对于拒绝的物品，也标记为已处理（避免同一轮重复推荐）
                    watched_item_ids_current_round.add(item_id)
            
            # 如果这一批推荐的物品都处理完了，继续获取下一批推荐
            # （循环会继续，重新获取推荐，除非达到目标时长或无法获取新推荐）
    
    return {
        'user_id': user_agent.user_id,
        'records': user_records,
        'total_watch_time': user_agent.total_watched_time,
        'num_watched': len([r for r in user_records if r['watched']])
    }


class ParallelInteractionSimulator:
    """
    并行交互模拟器类：使用多进程并行处理用户交互
    """
    
    def __init__(self, recommender, items_df: pd.DataFrame, 
                 user_agents: List[UserAgent],
                 target_watch_time: float = 300.0,
                 n_workers: Optional[int] = None):
        """
        初始化并行交互模拟器
        
        Args:
            recommender: 训练好的推荐系统（DINRecommender）
            items_df: 物品DataFrame
            user_agents: 用户Agent列表
            target_watch_time: 目标观看时长（分钟）
            n_workers: 工作进程数（None表示使用CPU核心数）
        """
        self.recommender = recommender
        self.items_df = items_df
        self.user_agents = user_agents
        self.target_watch_time = target_watch_time
        
        # 设置工作进程数
        if n_workers is None:
            # 默认使用CPU核心数，但不超过64（GPU工作进程数）
            n_workers = min(mp.cpu_count(), 64)
        self.n_workers = n_workers
        
        # 构建物品ID到类别的映射
        self.item_to_category = self._build_item_category_map()
        
        # 交互记录
        self.interaction_records = []
    
    def _build_item_category_map(self) -> Dict[int, int]:
        """构建物品ID到类别的映射"""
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
        并行模拟所有用户的交互过程
        
        Args:
            n_recommendations_per_round: 每轮推荐的物品数量
        
        Returns:
            所有用户的交互记录列表
        """
        print(f"\n开始并行模拟 {len(self.user_agents)} 个用户的交互...")
        print(f"使用 {self.n_workers} 个工作进程")
        
        # 保存临时文件（用于传递给子进程）
        temp_dir = "temp_interaction_parallel"
        os.makedirs(temp_dir, exist_ok=True)
        
        items_df_path = os.path.join(temp_dir, "items_df.csv")
        
        # 保存推荐系统（子进程会重新加载）
        # 首先尝试使用已有的模型路径
        recommender_path = getattr(self.recommender, '_saved_path', None)
        
        # 检查路径是否存在
        if recommender_path:
            model_file = recommender_path + "_model.pt" if not recommender_path.endswith("_model.pt") else recommender_path
            if not os.path.exists(model_file):
                recommender_path = None
        
        if recommender_path is None:
            # 临时保存推荐系统
            recommender_path = os.path.join(temp_dir, "recommender_temp")
            try:
                print(f"临时保存推荐系统到: {recommender_path}")
                self.recommender.save(recommender_path, save_format='csv')
                self.recommender._saved_path = recommender_path
            except Exception as e:
                print(f"警告: 保存推荐系统失败: {e}")
                # 使用默认路径
                recommender_path = "recommendersys/din_model_watch_time"
                print(f"使用默认路径: {recommender_path}")
        
        # 保存物品DataFrame
        self.items_df.to_csv(items_df_path, index=False, encoding='utf-8-sig')
        
        # 准备任务参数
        tasks = []
        for i, user_agent in enumerate(self.user_agents):
            user_agent_data = {
                'persona': user_agent.persona,
                'random_seed': 42 + i  # 保持随机种子一致性
            }
            tasks.append((
                user_agent_data,
                recommender_path,
                items_df_path,
                self.item_to_category,
                self.target_watch_time,
                n_recommendations_per_round
            ))
        
        # 使用进程池并行处理
        start_time = time.time()
        all_results = []
        total_users = len(self.user_agents)
        
        print(f"\n⏳ 开始并行处理 {total_users} 个用户...")
        print(f"   工作进程数: {self.n_workers}")
        print(f"   每轮推荐数: {n_recommendations_per_round}")
        
        with mp.Pool(processes=self.n_workers) as pool:
            # 使用imap_unordered以获取进度
            results = pool.imap_unordered(_simulate_user_worker, tasks)
            
            completed = 0
            last_progress_time = start_time
            for result in results:
                completed += 1
                all_results.append(result)
                current_time = time.time()
                elapsed = current_time - start_time
                
                # 每完成10个用户或每10秒打印一次进度
                if completed % 10 == 0 or completed == total_users or (current_time - last_progress_time) >= 10:
                    last_progress_time = current_time
                    progress_pct = (completed / total_users) * 100
                    avg_time_per_user = elapsed / completed if completed > 0 else 0
                    remaining_users = total_users - completed
                    estimated_remaining = avg_time_per_user * remaining_users
                    
                    print(f"  📈 进度: {completed}/{total_users} ({progress_pct:.1f}%) "
                          f"| 已用时: {elapsed:.0f}秒 ({elapsed/60:.1f}分钟) "
                          f"| 平均: {avg_time_per_user:.1f}秒/用户", end="")
                    if remaining_users > 0 and completed > 0:
                        print(f" | 预计剩余: {estimated_remaining:.0f}秒 ({estimated_remaining/60:.1f}分钟)")
                    else:
                        print()
        
        elapsed_time = time.time() - start_time
        
        # 合并所有用户的记录
        all_records = []
        total_watch_time_sum = 0
        total_watched_items = 0
        total_interactions = 0
        
        # 统计信息（不打印每个用户的详细信息，只打印统计）
        for result in all_results:
            all_records.extend(result['records'])
            total_watch_time_sum += result['total_watch_time']
            total_watched_items += result['num_watched']
            total_interactions += len(result['records'])
        
        self.interaction_records = all_records
        
        print(f"\n✅ 并行模拟完成！")
        print(f"   📊 统计信息:")
        print(f"      总耗时: {elapsed_time:.1f}秒 ({elapsed_time/60:.2f}分钟)")
        print(f"      平均每用户: {elapsed_time/len(self.user_agents):.2f}秒")
        print(f"      总观看时长: {total_watch_time_sum:.2f}分钟")
        print(f"      总观看物品数: {total_watched_items}")
        print(f"      总交互数: {total_interactions}")
        print(f"      平均每用户观看时长: {total_watch_time_sum/len(self.user_agents):.2f}分钟")
        
        # 清理临时文件
        try:
            import shutil
            if os.path.exists(temp_dir) and temp_dir.startswith("temp_"):
                shutil.rmtree(temp_dir)
        except:
            pass
        
        return all_records
    
    def save_interactions(self, output_path: str):
        """保存交互记录到CSV文件"""
        if len(self.interaction_records) == 0:
            print("警告: 没有交互记录可保存")
            return
        
        df = pd.DataFrame(self.interaction_records)
        df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"交互记录已保存到: {output_path}")
    
    def get_interaction_summary(self) -> Dict:
        """获取交互摘要统计"""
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

