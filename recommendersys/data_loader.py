"""
数据加载模块
将观看时长数据转换为DIN算法可用的训练数据格式
"""

import pandas as pd
import numpy as np
import os
import sys
from typing import List, Dict, Tuple, Optional, Union
from collections import defaultdict

# 视频类型列表 - 直接使用level_1_id，包含所有可能的level_1_id值
# 根据物品池中的实际level_1_id动态确定，默认包含1-40
VIDEO_TYPES = list(range(1, 41))  # 包含1-40，覆盖所有可能的level_1_id


def load_user_watch_data(user_data_path: str, n_seq_users: int = 5) -> pd.DataFrame:
    """
    加载用户观看数据（前n_seq_users个seq的数据）
    
    Args:
        user_data_path: merged_data_1000users.csv路径
        n_seq_users: 使用的seq数量（默认4，即seq0-seq3）
    
    Returns:
        用户数据DataFrame
    """
    print(f"正在加载用户数据: {user_data_path}")
    df = pd.read_csv(user_data_path, encoding='utf-8-sig')
    print(f"  加载完成，共 {len(df)} 个用户")
    return df


def load_items_data(items_path: str) -> pd.DataFrame:
    """
    加载物品数据
    
    Args:
        items_path: items_10k.csv路径
    
    Returns:
        物品DataFrame
    """
    print(f"正在加载物品数据: {items_path}")
    df = pd.read_csv(items_path, encoding='utf-8-sig')
    print(f"  加载完成，共 {len(df)} 个物品")
    return df


def build_category_to_items(items_df: pd.DataFrame) -> Dict[int, np.ndarray]:
    """
    构建类别到物品列表的映射（优化版本，使用numpy数组）
    直接使用物品数据中的类别ID，不需要映射
    
    Args:
        items_df: 物品DataFrame，需包含pid和类别ID列（category_id, sv3_category或level_1_id）
    
    Returns:
        category_to_items: {category_id: np.ndarray(item_pid_list)}
    """
    category_to_items = defaultdict(list)
    
    # 确定类别ID列名（优先使用category_id，如果没有则使用sv3_category，再没有则使用level_1_id）
    category_col = None
    if 'category_id' in items_df.columns:
        category_col = 'category_id'
    elif 'sv3_category' in items_df.columns:
        category_col = 'sv3_category'
    elif 'level_1_id' in items_df.columns:
        category_col = 'level_1_id'
    
    if category_col is None:
        print("警告: 物品DataFrame中未找到'category_id', 'sv3_category'或'level_1_id'列，无法构建类别映射。")
        return {}

    pids = items_df['pid'].astype(int).values
    raw_category_ids = items_df[category_col].astype(int).values
    
    # 过滤掉无效的类别ID（确保在1-40范围内，支持所有level_1_id）
    valid_mask = (raw_category_ids >= 1) & (raw_category_ids <= 40)
    category_ids = raw_category_ids[valid_mask]
    pids = pids[valid_mask]
    
    # 使用numpy加速分组
    for pid, cat_id in zip(pids, category_ids):
        category_to_items[cat_id].append(pid)
    
    # 转换为numpy数组以加速后续访问
    category_to_items = {cat_id: np.array(items, dtype=np.int64) 
                        for cat_id, items in category_to_items.items()}
    
    print(f"类别到物品映射构建完成，共 {len(category_to_items)} 个类别")
    print(f"  使用的类别列: {category_col}")
    for cat_id, items in sorted(category_to_items.items()):
        print(f"  类别 {cat_id}: {len(items)} 个物品")
    
    return category_to_items


def extract_seq_watch_times(df: pd.DataFrame, user_id: str, seq_num: int) -> Dict[int, float]:
    """
    提取指定用户指定seq的观看时长数据
    
    Args:
        df: 用户数据DataFrame
        user_id: 用户ID
        seq_num: seq编号（0-3）
    
    Returns:
        watch_times: {category_id: watch_time_minutes}
    """
    user_row = df[df['user_id'] == user_id]
    if user_row.empty:
        return {}
    
    user_row = user_row.iloc[0]
    watch_times = {}
    
    for cat_id in VIDEO_TYPES:
        col_name = f'seq{seq_num}_{cat_id}_num'
        if col_name in user_row:
            watch_time = user_row[col_name]
            if pd.notna(watch_time) and watch_time > 0:
                watch_times[cat_id] = float(watch_time)
    
    return watch_times


def convert_watch_time_to_interactions(
    user_id: str,
    watch_times: Dict[int, float],
    category_to_items: Dict[int, np.ndarray],
    min_watch_time: float = 5.0,
    max_items_per_category: int = 3,  # 进一步减少：每个类别最多3个物品
    max_items_per_seq: int = 50  # 新增：每个seq最多50个物品（进一步限制总样本量）
) -> List[Tuple[str, int, int, int]]:
    """
    将观看时长数据转换为用户-物品交互数据（大幅优化版本，减少样本量）
    
    Args:
        user_id: 用户ID
        watch_times: {category_id: watch_time_minutes}
        category_to_items: {category_id: np.ndarray(item_pid_list)}
        min_watch_time: 最小观看时长阈值（分钟），超过此值的类别才会生成交互
        max_items_per_category: 每个类别最多采样多少个物品（默认3）
        max_items_per_seq: 每个seq最多采样多少个物品（默认50，进一步限制）
    
    Returns:
        interactions: [(user_id, item_pid, label, category_id)]
        label: 1表示正样本，0表示负样本
    """
    interactions = []
    
    # 按观看时长排序，优先处理观看时长较长的类别
    sorted_categories = sorted(watch_times.items(), key=lambda x: x[1], reverse=True)
    
    total_possible_time = 300.0  # 每个seq总时长300分钟
    rng = np.random.RandomState(hash(user_id) % (2**32))  # 使用用户ID作为随机种子
    
    # 使用numpy加速随机采样
    for category_id, watch_time in sorted_categories:
        if watch_time < min_watch_time:
            continue
        
        # 检查是否已达到每个seq的最大物品数限制
        if len(interactions) >= max_items_per_seq:
            break
        
        # 获取该类别下的物品数组
        items = category_to_items.get(category_id, None)
        if items is None or len(items) == 0:
            continue
        
        # 优化策略：每个类别最多采样2-3个物品
        # 根据观看时长比例决定采样数，但严格限制上限
        time_ratio = watch_time / total_possible_time
        # 基础采样数：根据观看时长比例，但限制在1-3之间
        base_items = max(1, min(max_items_per_category, int(time_ratio * 5)))  # 最多5*ratio，但不超过max_items_per_category
        n_items = min(base_items, len(items), max_items_per_category)
        
        # 考虑seq级别的限制
        remaining_slots = max_items_per_seq - len(interactions)
        n_items = min(n_items, remaining_slots)
        
        if n_items <= 0:
            break
        
        # 随机采样物品（使用固定随机种子以确保可重复性）
        sampled_items = rng.choice(items, size=n_items, replace=False)
        
        # 标签：观看时长超过阈值记为1
        label = 1 if watch_time >= min_watch_time else 0
        
        # 批量添加交互记录
        for item_pid in sampled_items:
            interactions.append((user_id, int(item_pid), label, category_id))
    
    return interactions


def generate_training_data(
    user_df: pd.DataFrame,
    items_df: pd.DataFrame,
    n_seq_users: int = 5,
    min_watch_time: float = 5.0,
    max_items_per_category: int = 3,  # 每个类别最多3个物品
    max_items_per_seq: int = 50  # 每个seq最多50个物品
) -> pd.DataFrame:
    """
    生成训练数据（优化版本，使用向量化操作）
    
    Args:
        user_df: 用户数据DataFrame
        items_df: 物品数据DataFrame
        n_seq_users: 使用的seq数量
        min_watch_time: 最小观看时长阈值
        max_items_per_category: 每个类别最多采样物品数
    
    Returns:
        training_df: DataFrame with columns [userId, movieId, label, Timestamp]
    """
    print(f"\n开始生成训练数据...")
    print(f"  使用前 {n_seq_users} 个seq (seq0-seq{n_seq_users-1})")
    print(f"  最小观看时长阈值: {min_watch_time} 分钟")
    print(f"  每个类别最多采样: {max_items_per_category} 个物品")
    print(f"  每个seq最多采样: {max_items_per_seq} 个物品")
    
    # 构建类别到物品的映射
    category_to_items = build_category_to_items(items_df)
    
    # 预提取seq列名以加速访问
    # 直接使用level_1_id，从用户数据中动态获取所有存在的类别
    # 先检查用户数据中有哪些类别列
    all_seq_cols = [col for col in user_df.columns if col.startswith('seq') and col.endswith('_num')]
    # 从列名中提取类别ID（格式：seq{num}_{cat_id}_num）
    all_categories = set()
    for col in all_seq_cols:
        parts = col.split('_')
        if len(parts) >= 2:
            try:
                cat_id = int(parts[-2])  # 倒数第二部分是类别ID
                all_categories.add(cat_id)
            except:
                pass
    
    # 如果没有找到类别，使用默认范围（1-40，覆盖所有可能的level_1_id）
    if len(all_categories) == 0:
        VIDEO_TYPES = list(range(1, 41))
    else:
        VIDEO_TYPES = sorted(all_categories)
    
    seq_cols_dict = {}
    for seq_num in range(n_seq_users):
        seq_cols_dict[seq_num] = {cat_id: f'seq{seq_num}_{cat_id}_num' 
                                  for cat_id in VIDEO_TYPES}
    
    # 收集所有交互数据
    all_interactions = []
    
    print(f"\n正在处理 {len(user_df)} 个用户...")
    # 使用iterrows优化：预先提取用户ID列表
    user_ids = user_df['user_id'].astype(str).values
    
    # 尝试使用tqdm显示进度条
    try:
        from tqdm import tqdm
        use_tqdm = True
        user_iterator = tqdm(enumerate(user_ids), total=len(user_ids), desc="生成训练数据", unit="用户")
    except ImportError:
        use_tqdm = False
        user_iterator = enumerate(user_ids)
    
    for idx, user_id in user_iterator:
        user_row = user_df.iloc[idx]
        
        # 处理每个seq的数据
        for seq_num in range(n_seq_users):
            watch_times = {}
            seq_cols = seq_cols_dict[seq_num]
            
            # 批量提取观看时长（避免重复查找列）
            for cat_id, col_name in seq_cols.items():
                if col_name in user_row:
                    watch_time = user_row[col_name]
                    if pd.notna(watch_time) and watch_time > 0:
                        watch_times[cat_id] = float(watch_time)
            
            if not watch_times:
                continue
            
            # 转换为交互数据
            interactions = convert_watch_time_to_interactions(
                user_id=user_id,
                watch_times=watch_times,
                category_to_items=category_to_items,
                min_watch_time=min_watch_time,
                max_items_per_category=max_items_per_category,
                max_items_per_seq=max_items_per_seq
            )
            
            # 添加时间戳（seq_num用于排序，确保序列顺序正确）
            interactions_with_timestamp = [
                (uid, item_id, label, seq_num * 1000 + cat_id)
                for uid, item_id, label, cat_id in interactions
            ]
            
            all_interactions.extend(interactions_with_timestamp)
        
        # 更新进度条信息（如果使用tqdm）
        if use_tqdm and (idx + 1) % 10 == 0:
            user_iterator.set_postfix({"交互数": len(all_interactions)})
    
    # 使用pandas直接创建DataFrame（比numpy数组转换更快）
    if all_interactions:
        training_df = pd.DataFrame(
            all_interactions,
            columns=['userId', 'movieId', 'label', 'Timestamp']
        )
        # 确保数据类型正确
        training_df['userId'] = training_df['userId'].astype(str)
        training_df['movieId'] = training_df['movieId'].astype(int)
        training_df['label'] = training_df['label'].astype(int)
        training_df['Timestamp'] = training_df['Timestamp'].astype(int)
    else:
        training_df = pd.DataFrame(columns=['userId', 'movieId', 'label', 'Timestamp'])
    
    print(f"\n训练数据生成完成:")
    print(f"  总交互数: {len(training_df)}")
    if len(training_df) > 0:
        print(f"  正样本数: {len(training_df[training_df['label'] == 1])}")
        print(f"  负样本数: {len(training_df[training_df['label'] == 0])}")
        print(f"  唯一用户数: {training_df['userId'].nunique()}")
        print(f"  唯一物品数: {training_df['movieId'].nunique()}")
    
    return training_df


def load_training_data(
    user_data_path: str = "data/merge/merged_data_1000users.csv",
    items_path: str = "data/merge/items_10k.csv",
    n_seq_users: int = 5,
    min_watch_time: float = 5.0,
    max_items_per_category: int = 3,  # 每个类别最多3个物品
    max_items_per_seq: int = 50,  # 每个seq最多50个物品
    save_path: Optional[str] = None
) -> pd.DataFrame:
    """
    加载并生成训练数据的完整流程
    
    Args:
        user_data_path: 用户数据路径
        items_path: 物品数据路径
        n_seq_users: 使用的seq数量
        min_watch_time: 最小观看时长阈值
        max_items_per_category: 每个类别最多采样物品数
        save_path: 可选，保存生成的训练数据路径
    
    Returns:
        training_df: 训练数据DataFrame
    """
    # 加载数据
    user_df = load_user_watch_data(user_data_path, n_seq_users)
    items_df = load_items_data(items_path)
    
    # 生成训练数据
    training_df = generate_training_data(
        user_df=user_df,
        items_df=items_df,
        n_seq_users=n_seq_users,
        min_watch_time=min_watch_time,
        max_items_per_category=max_items_per_category,
        max_items_per_seq=max_items_per_seq
    )
    
    # 保存数据（如果指定了保存路径）
    if save_path:
        print(f"\n正在保存训练数据到: {save_path}")
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        training_df.to_csv(save_path, index=False, encoding='utf-8-sig')
        print(f"  保存完成")
    
    return training_df


if __name__ == "__main__":
    # 测试数据加载
    training_data = load_training_data(
        user_data_path="data/merge/merged_data_1000users.csv",
        items_path="data/merge/items_10k.csv",
        n_seq_users=5,
        min_watch_time=5.0,
        max_items_per_category=50,
        save_path="recommendersys/training_data.csv"
    )
    print("\n训练数据预览:")
    print(training_data.head(10))

