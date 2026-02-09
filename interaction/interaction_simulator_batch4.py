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


class BatchInteractionSimulator4:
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
        
        # batch4 不使用探索预算和探索历史（只做等概分布推荐）
        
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
    
    def _build_category_to_items_map(self) -> Dict[int, List[int]]:
        """
        构建类别到物品列表的映射（从item_to_category反向构建）
        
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
        按类别等概分配，针对每个类别单独调用DIN推荐，然后从每个类别中取对应数量的高分物品。
        
        做法：
        1. 先确定每个类别要取多少个物品（等概分配）
        2. 针对每个类别，使用DIN的predict_batch为该类别的所有物品打分
        3. 从每个类别中取对应数量的高分物品
        4. 最后按类别轮询排列，确保用户看到的推荐列表类别分布均匀
        
        Args:
            user_id: 用户ID
            total_items: 总物品数量
            exclude_items: 要排除的物品集合（可选）
        
        Returns:
            推荐列表 [(item_id, score), ...]，按类别轮询排列
        """
        if total_items <= 0:
            return []
        
        exclude_items = exclude_items or set()
        
        # 构建类别到物品的映射
        category_to_items = self._build_category_to_items_map()
        if not category_to_items:
            # 如果没有类别映射，回退到原始方法
            return []
        
        # 获取所有类别（排除没有物品的类别）
        all_categories = sorted([cat for cat, items in category_to_items.items() if len(items) > 0])
        if not all_categories:
            return []
        
        n_categories = len(all_categories)
        
        # 基础配额 + 余数均摊
        base_quota = total_items // n_categories
        remainder = total_items % n_categories
        
        # 计算每个类别的配额
        category_quotas: Dict[int, int] = {}
        for idx, cat in enumerate(all_categories):
            quota = base_quota + (1 if idx < remainder else 0)
            category_quotas[cat] = quota
        
        # 针对每个类别，批量调用DIN推荐
        selected_by_category: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
        
        # 检查推荐器是否支持predict_batch
        has_predict_batch = hasattr(self.recommender, 'predict_batch')
        
        try:
            from tqdm import tqdm
            category_iterator = tqdm(all_categories, desc="按类别生成推荐", unit="类别", leave=False)
        except ImportError:
            category_iterator = all_categories
        
        for cat in category_iterator:
            quota = category_quotas[cat]
            if quota <= 0:
                continue
            
            # 获取该类别的所有物品（排除已排除的物品）
            cat_items = [item_id for item_id in category_to_items[cat] if item_id not in exclude_items]
            if not cat_items:
                continue
            
            # 批量预测该类别的所有物品得分
            if has_predict_batch:
                # 使用批量预测（更快）
                scores = self.recommender.predict_batch(user_id, cat_items)
                # 构建(item_id, score)列表
                cat_recommendations = [(item_id, float(score)) for item_id, score in zip(cat_items, scores)]
            else:
                # 回退到逐个预测
                cat_recommendations = []
                for item_id in cat_items:
                    score = self.recommender.predict(user_id, item_id)
                    cat_recommendations.append((item_id, float(score)))
            
            # 按分数降序排序，取前quota个
            cat_recommendations.sort(key=lambda x: x[1], reverse=True)
            selected_by_category[cat] = cat_recommendations[:quota]
        
        # 如果某些类别物品不足，需要从其他类别补足
        total_selected = sum(len(items) for items in selected_by_category.values())
        if total_selected < total_items:
            # 收集所有未选中的高分物品
            leftover_items: List[Tuple[int, float]] = []
            for cat in all_categories:
                quota = category_quotas[cat]
                cat_items = [item_id for item_id in category_to_items[cat] if item_id not in exclude_items]
                if not cat_items:
                    continue
                
                # 批量预测
                if has_predict_batch:
                    scores = self.recommender.predict_batch(user_id, cat_items)
                    cat_recommendations = [(item_id, float(score)) for item_id, score in zip(cat_items, scores)]
                else:
                    cat_recommendations = []
                    for item_id in cat_items:
                        score = self.recommender.predict(user_id, item_id)
                        cat_recommendations.append((item_id, float(score)))
                
                cat_recommendations.sort(key=lambda x: x[1], reverse=True)
                # 取quota个之后的所有物品作为剩余池
                if len(cat_recommendations) > quota:
                    leftover_items.extend(cat_recommendations[quota:])
            
            # 按类别轮询补足
            leftover_by_category: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
            for item_id, score in leftover_items:
                category = self.item_to_category.get(item_id, 1)
                leftover_by_category[category].append((item_id, score))
            
            # 每个类别的剩余物品按分数降序排序
            for cat, items in leftover_by_category.items():
                items.sort(key=lambda x: x[1], reverse=True)
            
            # 计算每个类别当前已选的数量
            selected_by_category_count: Dict[int, int] = {
                cat: len(items) for cat, items in selected_by_category.items()
            }
            
            # 轮询补足，优先从数量较少的类别补足
            leftover_categories = sorted(leftover_by_category.keys())
            while total_selected < total_items and leftover_categories:
                # 计算leftover_categories中每个类别的当前数量
                category_counts = {}
                for cat in leftover_categories:
                    if cat in leftover_by_category and len(leftover_by_category[cat]) > 0:
                        category_counts[cat] = selected_by_category_count.get(cat, 0)
                
                if not category_counts:
                    break
                
                # 选择当前数量最少的类别（如果有多个，选择类别ID最小的）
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
        
        # 每个类别内部保持按分数降序（保证每个类别内是高分优先）
        for cat, items in selected_by_category.items():
            items.sort(key=lambda x: x[1], reverse=True)
        
        # 轮询方式交替从各个类别取物品，确保用户看到的推荐列表类别分布均匀
        final_items: List[Tuple[int, float]] = []
        category_lists = {cat: list(items) for cat, items in selected_by_category.items()}
        category_indices = {cat: 0 for cat in category_lists.keys()}
        
        # 轮询直到取完所有物品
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
        按类别均衡地从原始推荐列表中抽取物品，构成长度为 total_items 的列表。
        
        【已废弃】此方法保留用于向后兼容，新逻辑应使用_build_balanced_recommendations_by_category。
        """
        if not raw_recommendations:
            return []
        
        # 防止请求的数目超过原始候选数量
        total_items = min(total_items, len(raw_recommendations))
        if total_items <= 0:
            return []
        
        # 按类别分组
        recommendations_by_category: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
        for item_id, score in raw_recommendations:
            category = self.item_to_category.get(item_id, 1)
            recommendations_by_category[category].append((item_id, score))
        
        if not recommendations_by_category:
            # 找不到类别信息时，直接截取前 total_items 个
            return raw_recommendations[:total_items]
        
        # 每个类别内部按分数从高到低排序
        for cat, items in recommendations_by_category.items():
            items.sort(key=lambda x: x[1], reverse=True)
        
        categories = sorted(recommendations_by_category.keys())
        n_categories = len(categories)
        
        if n_categories == 0:
            return raw_recommendations[:total_items]
        
        # 基础配额 + 余数均摊
        base_quota = total_items // n_categories
        remainder = total_items % n_categories
        
        selected_items: List[Tuple[int, float]] = []
        leftover_pool: List[Tuple[int, float]] = []
        
        for idx, cat in enumerate(categories):
            quota = base_quota + (1 if idx < remainder else 0)
            cat_items = recommendations_by_category[cat]
            if quota <= 0:
                # 没有名额，整个类别放入剩余池
                leftover_pool.extend(cat_items)
                continue
            
            take = min(quota, len(cat_items))
            if take > 0:
                selected_items.extend(cat_items[:take])
            if take < len(cat_items):
                # 该类别还有剩余的高分物品，后续可用于补足其他类别名额不足
                leftover_pool.extend(cat_items[take:])
        
        # 【关键】为了保持类别等概率分布，补足时也要按类别均衡补足
        # 如果还没凑够 total_items，需要按类别均衡地从 leftover_pool 中补足
        if len(selected_items) < total_items and leftover_pool:
            # 将 leftover_pool 按类别分组
            leftover_by_category: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
            for item_id, score in leftover_pool:
                category = self.item_to_category.get(item_id, 1)
                leftover_by_category[category].append((item_id, score))
            
            # 每个类别的剩余物品按分数降序排序
            for cat, items in leftover_by_category.items():
                items.sort(key=lambda x: x[1], reverse=True)
            
            # 计算每个类别当前已选的数量
            selected_by_category_count: Dict[int, int] = defaultdict(int)
            for item_id, score in selected_items:
                category = self.item_to_category.get(item_id, 1)
                selected_by_category_count[category] += 1
            
            # 计算每个类别的目标配额（用于补足时参考）
            need = total_items - len(selected_items)
            # 【关键修复】补足时优先从数量较少的类别补足，确保最终各类别数量尽量均衡
            leftover_categories = sorted(leftover_by_category.keys())
            if leftover_categories:
                # 轮询补足，每次优先从当前数量最少的类别取1个
                while len(selected_items) < total_items and leftover_categories:
                    # 计算leftover_categories中每个类别的当前数量
                    category_counts = {}
                    for cat in leftover_categories:
                        if cat in leftover_by_category and len(leftover_by_category[cat]) > 0:
                            category_counts[cat] = selected_by_category_count.get(cat, 0)
                    
                    if not category_counts:
                        break
                    
                    # 选择当前数量最少的类别（如果有多个，选择类别ID最小的）
                    min_count = min(category_counts.values())
                    candidates = [cat for cat, count in category_counts.items() if count == min_count]
                    cat = min(candidates)  # 选择类别ID最小的
                    
                    if cat in leftover_by_category and len(leftover_by_category[cat]) > 0:
                        selected_items.append(leftover_by_category[cat].pop(0))
                        selected_by_category_count[cat] = selected_by_category_count.get(cat, 0) + 1
                        if len(leftover_by_category[cat]) == 0:
                            leftover_categories.remove(cat)
                            if not leftover_categories:
                                break
        
        # 【关键修改】为了保持类别等概率分布，不按分数排序，而是按类别轮询排列
        # 将已选物品按类别分组
        selected_by_category: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
        for item_id, score in selected_items:
            category = self.item_to_category.get(item_id, 1)
            selected_by_category[category].append((item_id, score))
        
        # 每个类别内部保持按分数降序（保证每个类别内是高分优先）
        for cat, items in selected_by_category.items():
            items.sort(key=lambda x: x[1], reverse=True)
        
        # 轮询方式交替从各个类别取物品，确保用户看到的推荐列表类别分布均匀
        final_items: List[Tuple[int, float]] = []
        category_lists = {cat: list(items) for cat, items in selected_by_category.items()}
        category_indices = {cat: 0 for cat in category_lists.keys()}
        
        # 轮询直到取完所有物品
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
                    
                    # 对加载的推荐列表，重新使用按类别推荐方法生成（确保等概分布）
                    for uid in list(user_recommendation_queues.keys()):
                        exclude_items = user_processed_items.get(uid, set())
                        balanced_recs = self._build_balanced_recommendations_by_category(
                            user_id=uid,
                            total_items=pre_generate_size,
                            exclude_items=exclude_items
                        )
                        user_recommendation_queues[uid] = balanced_recs
                    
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
                            
                            # 【步骤2】对51岁以下的用户：直接做“按类别均衡抽取”，不再进行 batch0 重排
                            if missing_users_under_51:
                                try:
                                    from tqdm import tqdm
                                    user_iterator = tqdm(missing_users_under_51, desc="后处理(51岁以下-batch0)", unit="用户", leave=False)
                                except ImportError:
                                    user_iterator = missing_users_under_51
                                
                                for uid in user_iterator:
                                    # 使用新的按类别推荐方法
                                    exclude_items = user_processed_items.get(uid, set())
                                    balanced_recs = self._build_balanced_recommendations_by_category(
                                        user_id=uid,
                                        total_items=pre_generate_size,
                                        exclude_items=exclude_items
                                    )
                                    user_recommendation_queues[uid] = balanced_recs
                            
                            # 【步骤3】对51岁以上的用户：同样使用按类别推荐方法
                            if missing_users_51_plus:
                                try:
                                    from tqdm import tqdm
                                    user_iterator = tqdm(missing_users_51_plus, desc="后处理(51岁以上)", unit="用户", leave=False)
                                except ImportError:
                                    user_iterator = missing_users_51_plus
                                
                                for uid in user_iterator:
                                    # 使用新的按类别推荐方法
                                    exclude_items = user_processed_items.get(uid, set())
                                    balanced_recs = self._build_balanced_recommendations_by_category(
                                        user_id=uid,
                                        total_items=pre_generate_size,
                                        exclude_items=exclude_items
                                    )
                                    user_recommendation_queues[uid] = balanced_recs
                        else:
                            for uid in missing_users:
                                # 使用新的按类别推荐方法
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
                
                # 不再区分年龄和执行 batch0/batch3 重排，直接对每个用户的候选列表做按类别均衡抽取
                try:
                    from tqdm import tqdm
                    user_iterator = tqdm(all_user_ids, desc="构造等类别分布推荐列表", unit="用户", leave=False)
                except ImportError:
                    user_iterator = all_user_ids
                
                for uid in user_iterator:
                    # 使用新的按类别推荐方法：针对每个类别单独调用DIN推荐
                    exclude_items = user_processed_items.get(uid, set())
                    balanced_recs = self._build_balanced_recommendations_by_category(
                        user_id=uid,
                        total_items=pre_generate_size,
                        exclude_items=exclude_items
                    )
                    user_recommendation_queues[uid] = balanced_recs
            else:
                print("  警告: 推荐器不支持批量推荐，使用逐个生成（性能较差）")
                try:
                    from tqdm import tqdm
                    user_iterator = tqdm(all_user_ids, desc="生成推荐", unit="用户")
                except ImportError:
                    user_iterator = all_user_ids
                
                for uid in user_iterator:
                    # 使用新的按类别推荐方法：针对每个类别单独调用DIN推荐
                    exclude_items = user_processed_items.get(uid, set())
                    balanced_recs = self._build_balanced_recommendations_by_category(
                        user_id=uid,
                        total_items=pre_generate_size,
                        exclude_items=exclude_items
                    )
                    user_recommendation_queues[uid] = balanced_recs
            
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
                
                # 不再区分年龄和做 batch0/batch3 重排，直接按类别均衡生成追加列表
                total_new_recs = 0
                try:
                    from tqdm import tqdm
                    user_iterator = tqdm(users_need_more, desc="追加构造等类别分布推荐列表", unit="用户", leave=False)
                except ImportError:
                    user_iterator = users_need_more
                
                for uid in user_iterator:
                    # 使用新的按类别推荐方法：针对每个类别单独调用DIN推荐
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
                # 回退到逐个用户推荐
                try:
                    from tqdm import tqdm
                    user_iterator = tqdm(users_need_more, desc="追加推荐", unit="用户")
                except ImportError:
                    user_iterator = users_need_more
                
                for uid in user_iterator:
                    # 使用新的按类别推荐方法：针对每个类别单独调用DIN推荐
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

