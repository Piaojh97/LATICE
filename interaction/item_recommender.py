"""
物品推荐器：按照类别分布推荐物品
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
import random


class ItemRecommender:
    """
    物品推荐器：按照类别分布推荐物品
    """
    
    def __init__(
        self,
        items_df: pd.DataFrame,
        item_to_category: Dict[int, int],
        category_distribution: Optional[Dict[int, float]] = None
    ):
        """
        初始化物品推荐器
        
        Args:
            items_df: 物品DataFrame，需包含pid列
            item_to_category: 物品ID到类别的映射 {item_id: category_id}
            category_distribution: 推荐的类别分布（{category_id: proportion}）
        """
        self.items_df = items_df
        self.item_to_category = item_to_category
        self.category_distribution = category_distribution or {}
        
        # 按类别分组物品
        self.items_by_category = {}
        for item_id, category_id in item_to_category.items():
            if category_id not in self.items_by_category:
                self.items_by_category[category_id] = []
            self.items_by_category[category_id].append(item_id)
    
    def recommend_items(
        self,
        n_items: int = 10,
        category_distribution: Optional[Dict[int, float]] = None,
        exclude_items: Optional[List[int]] = None,
        cumulative_watch_time: Optional[Dict[int, float]] = None
    ) -> List[Dict]:
        """
        推荐物品
        
        Args:
            n_items: 推荐物品数量
            category_distribution: 类别分布（如果为None，使用初始化时的分布）
            exclude_items: 要排除的物品ID列表
            cumulative_watch_time: 累计观看时长 {category_id: watch_time}，用于计算累计占比约束
        
        Returns:
            items: 推荐的物品列表，每个物品包含 {'item_id': item_id, 'category_id': category_id}
        """
        if category_distribution is None:
            category_distribution = self.category_distribution
        
        if not category_distribution:
            # 如果没有指定分布，均匀推荐
            return self._recommend_uniform(n_items, exclude_items)
        
        # 根据类别分布推荐
        exclude_set = set(exclude_items) if exclude_items else set()
        recommended_items = []
        
        # 计算每个类别应该推荐的物品数
        category_quotas = {}
        remaining_quota = n_items
        
        sorted_categories = sorted(
            category_distribution.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # 应用多样性约束：根据累计观看占比动态调整单个类别的最大配额
        # 基础最大配额比例
        base_max_category_quota_ratio = 0.40  # 单个类别最多占40%（降低集中度）
        
        # 如果有累计观看数据，根据累计占比动态调整
        if cumulative_watch_time is not None and len(cumulative_watch_time) > 0:
            total_cumulative_time = sum(cumulative_watch_time.values())
            if total_cumulative_time > 0:
                # 计算每个类别的累计占比
                cumulative_proportions = {
                    cat_id: watch_time / total_cumulative_time
                    for cat_id, watch_time in cumulative_watch_time.items()
                }
                
                # 为每个类别动态计算最大配额比例
                dynamic_max_ratios = {}
                for cat_id in category_distribution.keys():
                    cum_prop = cumulative_proportions.get(cat_id, 0.0)
                    
                    # 根据累计占比动态调整：
                    # - 累计占比 < 20%: 最大配额40%
                    # - 累计占比 20-30%: 最大配额30%
                    # - 累计占比 30-40%: 最大配额20%
                    # - 累计占比 > 40%: 最大配额15%
                    if cum_prop < 0.20:
                        dynamic_max_ratios[cat_id] = base_max_category_quota_ratio
                    elif cum_prop < 0.30:
                        dynamic_max_ratios[cat_id] = 0.30
                    elif cum_prop < 0.40:
                        dynamic_max_ratios[cat_id] = 0.20
                    else:
                        dynamic_max_ratios[cat_id] = 0.15
            else:
                # 没有累计数据，使用基础值
                dynamic_max_ratios = {cat_id: base_max_category_quota_ratio 
                                     for cat_id in category_distribution.keys()}
        else:
            # 没有累计数据，使用基础值
            dynamic_max_ratios = {cat_id: base_max_category_quota_ratio 
                                 for cat_id in category_distribution.keys()}
        
        # 为每个类别应用动态最大配额
        for cat_id, proportion in sorted_categories:
            if remaining_quota <= 0:
                break
            
            # 获取该类别的动态最大配额比例
            max_ratio = dynamic_max_ratios.get(cat_id, base_max_category_quota_ratio)
            max_category_quota = max(1, int(n_items * max_ratio))
            
            quota = max(1, int(n_items * proportion))
            quota = min(quota, remaining_quota, max_category_quota)  # 应用动态最大配额限制
            category_quotas[cat_id] = quota
            remaining_quota -= quota
        
        for cat_id, proportion in sorted_categories:
            if remaining_quota <= 0:
                break
            
            quota = max(1, int(n_items * proportion))
            quota = min(quota, remaining_quota, max_category_quota)  # 应用最大配额限制
            category_quotas[cat_id] = quota
            remaining_quota -= quota
        
        # 如果还有剩余配额，按比例分配给所有类别（而不是只给第一个）
        if remaining_quota > 0 and sorted_categories:
            # 计算剩余权重总和
            remaining_categories = [
                (cat_id, prop) for cat_id, prop in sorted_categories
                if cat_id not in category_quotas or category_quotas[cat_id] < dynamic_max_ratios.get(cat_id, base_max_category_quota_ratio) * n_items
            ]
            
            if remaining_categories:
                # 按比例分配剩余配额
                remaining_total_prop = sum(prop for _, prop in remaining_categories)
                for cat_id, prop in remaining_categories:
                    if remaining_quota <= 0:
                        break
                    max_ratio = dynamic_max_ratios.get(cat_id, base_max_category_quota_ratio)
                    max_quota_for_cat = max(1, int(n_items * max_ratio))
                    additional_quota = int(remaining_quota * prop / remaining_total_prop) if remaining_total_prop > 0 else 0
                    additional_quota = min(additional_quota, remaining_quota, max_quota_for_cat - category_quotas.get(cat_id, 0))
                    if additional_quota > 0:
                        category_quotas[cat_id] = category_quotas.get(cat_id, 0) + additional_quota
                        remaining_quota -= additional_quota
            
            # 如果还有剩余，分配给第一个类别（但不超过动态最大配额）
            if remaining_quota > 0 and sorted_categories:
                first_cat = sorted_categories[0][0]
                current_quota = category_quotas.get(first_cat, 0)
                max_ratio = dynamic_max_ratios.get(first_cat, base_max_category_quota_ratio)
                max_quota_for_cat = max(1, int(n_items * max_ratio))
                additional = min(remaining_quota, max_quota_for_cat - current_quota)
                if additional > 0:
                    category_quotas[first_cat] = current_quota + additional
                    remaining_quota -= additional
        
        # 从每个类别中随机选择物品
        for cat_id, quota in category_quotas.items():
            if cat_id not in self.items_by_category:
                continue
            
            available_items = [
                item_id for item_id in self.items_by_category[cat_id]
                if item_id not in exclude_set
            ]
            
            if len(available_items) == 0:
                continue
            
            # 随机选择
            selected = random.sample(
                available_items,
                min(quota, len(available_items))
            )
            
            for item_id in selected:
                recommended_items.append({
                    'item_id': item_id,
                    'category_id': cat_id
                })
        
        # 如果还不够，随机补充
        if len(recommended_items) < n_items:
            remaining = n_items - len(recommended_items)
            all_available = [
                item_id for item_id in self.item_to_category.keys()
                if item_id not in exclude_set and item_id not in [r['item_id'] for r in recommended_items]
            ]
            if len(all_available) > 0:
                additional = random.sample(
                    all_available,
                    min(remaining, len(all_available))
                )
                for item_id in additional:
                    recommended_items.append({
                        'item_id': item_id,
                        'category_id': self.item_to_category.get(item_id, 1)
                    })
        
        return recommended_items[:n_items]
    
    def _recommend_uniform(self, n_items: int, exclude_items: Optional[List[int]]) -> List[Dict]:
        """均匀推荐（当没有类别分布时）"""
        exclude_set = set(exclude_items) if exclude_items else set()
        all_items = [
            item_id for item_id in self.item_to_category.keys()
            if item_id not in exclude_set
        ]
        
        if len(all_items) == 0:
            return []
        
        selected = random.sample(all_items, min(n_items, len(all_items)))
        
        recommended_items = []
        for item_id in selected:
            recommended_items.append({
                'item_id': item_id,
                'category_id': self.item_to_category.get(item_id, 1)
            })
        
        return recommended_items
    
    def get_item_duration(self, item: Dict) -> float:
        """
        获取物品的观看时长（秒）
        
        Args:
            item: 物品信息
        
        Returns:
            duration: 观看时长（秒），默认5分钟=300秒
        """
        # 可以根据物品类型、类别等设置不同的时长
        # 这里暂时返回固定值5分钟（300秒）
        return 300.0

