"""
类别分布推荐器：基于用户历史观看数据生成类别分布
"""

import numpy as np
from typing import List, Dict
from collections import defaultdict


class CategoryDistributionRecommender:
    """
    类别分布推荐器：基于用户历史观看数据生成类别分布
    """
    
    def __init__(self, n_categories: int = 35):
        """
        初始化类别分布推荐器
        
        Args:
            n_categories: 类别总数
        """
        self.n_categories = n_categories
        # 存储用户的历史类别观看时长
        self.user_category_history = {}  # {user_id: {category_id: total_watch_time}}
    
    def fit(self, training_data: List[Dict]):
        """
        训练模型（基于用户历史观看数据）
        
        Args:
            training_data: 训练数据列表，每个元素包含：
                {
                    "user_id": user_id,
                    "sequences": [
                        {
                            "five_hour_seq": seq_num,
                            "category_watch_time": {category_id: watch_time},
                            "total_watch_time": total_time
                        },
                        ...
                    ]
                }
        """
        print(f"正在训练类别分布推荐器（基于 {len(training_data)} 个用户的历史数据）...")
        
        for user_data in training_data:
            user_id = user_data['user_id']
            sequences = user_data.get('sequences', [])
            
            # 统计用户所有序列的类别观看时长
            category_watch_time = defaultdict(float)
            
            for seq in sequences:
                cat_watch_time = seq.get('category_watch_time', {})
                for cat_id, watch_time in cat_watch_time.items():
                    category_watch_time[int(cat_id)] += float(watch_time)
            
            self.user_category_history[user_id] = dict(category_watch_time)
        
        print(f"训练完成，记录了 {len(self.user_category_history)} 个用户的类别观看历史")
    
    def recommend_category_distribution(
        self,
        user_id: int,
        total_duration: float = 18000.0,  # 默认5小时=18000秒
        user_agent=None  # 可选：用户Agent，用于从当前历史获取类别分布
    ) -> Dict[int, float]:
        """
        为用户推荐类别分布
        
        Args:
            user_id: 用户ID
            total_duration: 目标总时长（秒）
            user_agent: 可选，用户Agent，用于从当前历史获取类别分布
        
        Returns:
            category_distribution: {category_id: proportion} 类别分布字典
        """
        # 优先级1: 使用user_agent的当前历史数据（如果有）
        # 增强：混合persona和历史数据，而不是完全依赖历史数据
        if user_agent is not None and len(user_agent.watched_items) > 0:
            # 获取当前历史数据
            category_watch_time = defaultdict(float)
            for _, cat, watch_time in user_agent.watched_items:
                category_watch_time[cat] += watch_time
            
            total_watch_time = sum(category_watch_time.values())
            if total_watch_time > 0:
                # 计算历史数据的类别分布
                history_distribution = {
                    cat_id: watch_time / total_watch_time
                    for cat_id, watch_time in category_watch_time.items()
                }
                
                # 尝试获取persona中的类别分布
                persona_distribution = None
                if hasattr(user_agent, 'persona'):
                    persona = user_agent.persona
                    if 'content_preferences' in persona:
                        prefs = persona['content_preferences']
                        if isinstance(prefs, dict) and 'category_distribution' in prefs:
                            persona_dist = prefs['category_distribution']
                            persona_distribution = {}
                            for cat_id_str, proportion in persona_dist.items():
                                try:
                                    cat_id = int(cat_id_str)
                                    persona_distribution[cat_id] = float(proportion)
                                except (ValueError, TypeError):
                                    continue
                
                # 混合历史数据和persona数据
                # 根据观看历史长度动态调整权重：
                # - 观看历史少（<50个物品）：persona权重70%，历史权重30%
                # - 观看历史中等（50-200个物品）：persona权重30%，历史权重70%
                # - 观看历史多（>200个物品）：persona权重10%，历史权重90%
                num_watched_items = len(user_agent.watched_items)
                if num_watched_items < 50:
                    persona_weight = 0.70
                    history_weight = 0.30
                elif num_watched_items < 200:
                    persona_weight = 0.30
                    history_weight = 0.70
                else:
                    persona_weight = 0.10
                    history_weight = 0.90
                
                # 如果有persona数据，进行混合
                if persona_distribution:
                    # 合并所有类别
                    all_categories = set(history_distribution.keys()) | set(persona_distribution.keys())
                    mixed_distribution = {}
                    for cat_id in all_categories:
                        history_prop = history_distribution.get(cat_id, 0.0)
                        persona_prop = persona_distribution.get(cat_id, 0.0)
                        mixed_prop = history_prop * history_weight + persona_prop * persona_weight
                        if mixed_prop > 0:
                            mixed_distribution[cat_id] = mixed_prop
                    
                    # 应用累计观看约束：如果某个类别累计占比过高，强制降低
                    # 计算累计占比
                    cumulative_proportions = history_distribution.copy()
                    
                    # 对累计占比超过30%的类别进行降权
                    for cat_id, cum_prop in cumulative_proportions.items():
                        if cum_prop > 0.30:
                            # 累计占比越高，降权越多
                            # 30-40%: 降低10%
                            # 40-50%: 降低20%
                            # >50%: 降低30%
                            if cum_prop <= 0.40:
                                reduction = 0.10
                            elif cum_prop <= 0.50:
                                reduction = 0.20
                            else:
                                reduction = 0.30
                            
                            # 应用降权
                            if cat_id in mixed_distribution:
                                mixed_distribution[cat_id] *= (1 - reduction)
                    
                    # 重新归一化
                    total_mixed = sum(mixed_distribution.values())
                    if total_mixed > 0:
                        mixed_distribution = {
                            cat_id: prop / total_mixed
                            for cat_id, prop in mixed_distribution.items()
                        }
                    
                    # 应用多样性平滑
                    category_distribution = self._apply_diversity_smoothing(
                        mixed_distribution,
                        target_top3_concentration=0.60,
                        min_category_proportion=0.01
                    )
                    return category_distribution
                else:
                    # 没有persona数据，只使用历史数据，但仍需应用累计观看约束
                    # 对累计占比超过30%的类别进行降权
                    constrained_distribution = {}
                    for cat_id, prop in history_distribution.items():
                        if prop > 0.30:
                            # 累计占比越高，降权越多
                            if prop <= 0.40:
                                reduction = 0.10
                            elif prop <= 0.50:
                                reduction = 0.20
                            else:
                                reduction = 0.30
                            constrained_distribution[cat_id] = prop * (1 - reduction)
                        else:
                            constrained_distribution[cat_id] = prop
                    
                    # 重新归一化
                    total_constrained = sum(constrained_distribution.values())
                    if total_constrained > 0:
                        constrained_distribution = {
                            cat_id: prop / total_constrained
                            for cat_id, prop in constrained_distribution.items()
                        }
                    
                    # 应用多样性平滑
                    category_distribution = self._apply_diversity_smoothing(
                        constrained_distribution,
                        target_top3_concentration=0.60,
                        min_category_proportion=0.01
                    )
                    return category_distribution
        
        # 优先级2: 从persona中获取类别分布（第一轮时使用）
        if user_agent is not None and hasattr(user_agent, 'persona'):
            persona = user_agent.persona
            if 'content_preferences' in persona:
                prefs = persona['content_preferences']
                if isinstance(prefs, dict) and 'category_distribution' in prefs:
                    # 从persona中提取类别分布
                    persona_dist = prefs['category_distribution']
                    # 转换为整数键的字典
                    category_distribution = {}
                    for cat_id_str, proportion in persona_dist.items():
                        try:
                            cat_id = int(cat_id_str)
                            category_distribution[cat_id] = float(proportion)
                        except (ValueError, TypeError):
                            continue
                    
                    if category_distribution:
                        # 增强：对类别39设置特殊上限（即使它是Top1，也限制最大占比不超过30%）
                        # 检查类别39的占比
                        if 39 in category_distribution and category_distribution[39] > 0.30:
                            # 如果类别39占比超过30%，强制降低到30%
                            excess = category_distribution[39] - 0.30
                            category_distribution[39] = 0.30
                            
                            # 将多余的权重重新分配给其他类别
                            other_cats = {cat_id: prop for cat_id, prop in category_distribution.items() if cat_id != 39}
                            if len(other_cats) > 0:
                                total_other = sum(other_cats.values())
                                if total_other > 0:
                                    for cat_id in other_cats.keys():
                                        category_distribution[cat_id] += excess * (other_cats[cat_id] / total_other)
                            
                            # 重新归一化
                            total = sum(category_distribution.values())
                            if total > 0:
                                category_distribution = {
                                    cat_id: prop / total
                                    for cat_id, prop in category_distribution.items()
                                }
                        
                        # 应用多样性平滑：降低集中度，增加分布多样性
                        category_distribution = self._apply_diversity_smoothing(
                            category_distribution,
                            target_top3_concentration=0.60,  # 目标Top3集中度60%（接近真实数据）
                            min_category_proportion=0.01  # 最小类别比例1%
                        )
                        return category_distribution
        
        # 优先级3: 如果用户有历史数据，使用历史数据生成分布
        if user_id in self.user_category_history:
            category_watch_time = self.user_category_history[user_id]
            
            # 计算总观看时长
            total_watch_time = sum(category_watch_time.values())
            
            if total_watch_time > 0:
                # 归一化为比例
                category_distribution = {
                    cat_id: watch_time / total_watch_time
                    for cat_id, watch_time in category_watch_time.items()
                }
                # 应用多样性平滑
                category_distribution = self._apply_diversity_smoothing(
                    category_distribution,
                    target_top3_concentration=0.60,
                    min_category_proportion=0.01
                )
                return category_distribution
        
        # 优先级4: 如果没有历史数据，返回均匀分布（但只包含部分类别，模拟真实情况）
        # 随机选择5-8个类别，分配不均匀的权重
        n_selected_categories = np.random.randint(5, 9)
        selected_categories = np.random.choice(
            range(1, self.n_categories + 1),
            size=n_selected_categories,
            replace=False
        )
        
        # 生成不均匀的权重（使用Dirichlet分布）
        weights = np.random.dirichlet(np.ones(n_selected_categories) * 2)
        
        category_distribution = {
            int(cat_id): float(weight)
            for cat_id, weight in zip(selected_categories, weights)
        }
        
        return category_distribution
    
    def incremental_fit(self, incremental_data: List[Dict], n_epochs: int = 5):
        """
        增量训练（使用新的交互数据更新模型）
        
        Args:
            incremental_data: 增量数据列表，格式与fit相同
            n_epochs: 训练轮数（这里简单更新历史数据）
        """
        for user_data in incremental_data:
            user_id = user_data['user_id']
            sequences = user_data.get('sequences', [])
            
            # 初始化或获取用户的历史数据
            if user_id not in self.user_category_history:
                self.user_category_history[user_id] = defaultdict(float)
            
            # 更新类别观看时长
            for seq in sequences:
                cat_watch_time = seq.get('category_watch_time', {})
                for cat_id, watch_time in cat_watch_time.items():
                    self.user_category_history[user_id][int(cat_id)] += float(watch_time)
    
    def _apply_diversity_smoothing(
        self,
        category_distribution: Dict[int, float],
        target_top3_concentration: float = 0.60,
        min_category_proportion: float = 0.01
    ) -> Dict[int, float]:
        """
        应用多样性平滑，降低集中度，增加分布多样性
        
        Args:
            category_distribution: 原始类别分布
            target_top3_concentration: 目标Top3集中度（默认0.60，接近真实数据）
            min_category_proportion: 最小类别比例（确保每个类别都有一定比例）
        
        Returns:
            平滑后的类别分布
        """
        if not category_distribution:
            return category_distribution
        
        # 计算当前Top3集中度
        sorted_proportions = sorted(category_distribution.values(), reverse=True)
        current_top3_concentration = sum(sorted_proportions[:3])
        
        # 如果当前集中度已经低于目标，不需要调整
        if current_top3_concentration <= target_top3_concentration:
            # 但仍需确保最小比例
            smoothed = {}
            total = sum(category_distribution.values())
            for cat_id, prop in category_distribution.items():
                smoothed[cat_id] = max(prop, min_category_proportion)
            
            # 重新归一化
            total_smoothed = sum(smoothed.values())
            if total_smoothed > 0:
                smoothed = {cat_id: prop / total_smoothed for cat_id, prop in smoothed.items()}
            
            return smoothed
        
        # 需要降低集中度
        # 策略：将Top3类别的部分权重重新分配给其他类别
        
        # 排序类别
        sorted_categories = sorted(
            category_distribution.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # 计算需要重新分配的权重
        excess_concentration = current_top3_concentration - target_top3_concentration
        total_weight = sum(category_distribution.values())
        weight_to_redistribute = excess_concentration * total_weight
        
        # 从Top3类别中按比例减少权重
        top3_categories = sorted_categories[:3]
        top3_total = sum(prop for _, prop in top3_categories)
        
        smoothed = {}
        for cat_id, prop in sorted_categories:
            if (cat_id, prop) in top3_categories:
                # Top3类别：按比例减少权重
                reduction_ratio = weight_to_redistribute / top3_total if top3_total > 0 else 0
                new_prop = prop * (1 - reduction_ratio)
                smoothed[cat_id] = max(new_prop, min_category_proportion)
            else:
                # 其他类别：增加权重
                # 按原始比例分配重新分配的权重
                other_total = sum(p for _, p in sorted_categories[3:])
                if other_total > 0:
                    additional_weight = prop / other_total * weight_to_redistribute
                    smoothed[cat_id] = prop + additional_weight
                else:
                    smoothed[cat_id] = prop
        
        # 确保最小比例
        for cat_id in smoothed:
            smoothed[cat_id] = max(smoothed[cat_id], min_category_proportion)
        
        # 重新归一化
        total_smoothed = sum(smoothed.values())
        if total_smoothed > 0:
            smoothed = {cat_id: prop / total_smoothed for cat_id, prop in smoothed.items()}
        
        return smoothed

