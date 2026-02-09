"""
增量训练模块：基于交互数据对DIN模型进行增量训练
"""

import pandas as pd
import os
import sys
from typing import Optional

# 添加项目根目录到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, project_root)

from algorithm.DIN import DINRecommender


def prepare_training_data(interaction_records: list, save_path: Optional[str] = None) -> pd.DataFrame:
    """
    将交互记录转换为DIN训练数据格式
    
    Args:
        interaction_records: 交互记录列表，每个记录包含：
            - user_id: 用户ID
            - item_id: 物品ID
            - watched: 是否观看
            - watch_time: 观看时长
            - timestamp: 时间戳
        save_path: 可选，保存路径
    
    Returns:
        训练数据DataFrame，包含列: userId, movieId, label, Timestamp
    """
    training_data = []
    
    for record in interaction_records:
        # 处理 timestamp：可能是数字、Timestamp 对象或字符串
        timestamp = record.get('timestamp', 0)
        if pd.isna(timestamp):
            timestamp = 0
        elif isinstance(timestamp, pd.Timestamp):
            # 如果是 pandas Timestamp，转换为 Unix 时间戳
            timestamp = int(timestamp.timestamp())
        else:
            # 尝试转换为整数
            try:
                timestamp = int(float(timestamp))
            except (ValueError, TypeError):
                timestamp = 0
        
        # 判断是否观看：如果有 watch_time 且 > 0，或者有 watched/clicked 字段为 True
        watched = False
        if record.get('watch_time', 0) > 0:
            watched = True
        elif record.get('watched', False) or record.get('clicked', False):
            watched = True
        
        training_data.append({
            'userId': record['user_id'],
            'movieId': record['item_id'],
            'label': 1 if watched else 0,  # 观看为正样本，不观看为负样本
            'Timestamp': timestamp
        })
    
    df = pd.DataFrame(training_data)
    
    # 如果没有数据，返回空DataFrame
    if len(df) == 0:
        return pd.DataFrame(columns=['userId', 'movieId', 'label', 'Timestamp'])
    
    # 确保数据类型正确（避免 nullable Int64 类型导致的排序错误）
    df['userId'] = df['userId'].astype('int64')
    df['movieId'] = df['movieId'].astype('int64')
    df['label'] = df['label'].astype('int64')
    df['Timestamp'] = df['Timestamp'].astype('int64')
    
    # 按时间排序
    df = df.sort_values('Timestamp').reset_index(drop=True)
    
    # 如果指定了保存路径，保存数据
    if save_path:
        df.to_csv(save_path, index=False, encoding='utf-8-sig')
        print(f"训练数据已保存到: {save_path}")
    
    return df


def incremental_train(recommender: DINRecommender, 
                     interaction_records: list,
                     embedding_dim: Optional[int] = None,
                     hidden_units: Optional[list] = None,
                     n_epochs: int = 5,
                     batch_size: int = 64,
                     learning_rate: float = 0.001,
                     reduce_params: bool = True,
                     model_output_dir: Optional[str] = None):
    """
    对DIN模型进行增量训练
    
    Args:
        recommender: 已加载的DIN推荐器
        interaction_records: 交互记录列表
        embedding_dim: 新的embedding维度（如果为None则使用原模型的）
        hidden_units: 新的hidden_units（如果为None则使用原模型的）
        n_epochs: 训练轮数（增量训练可以使用较少轮数）
        batch_size: 批次大小
        learning_rate: 学习率（增量训练可以使用较小的学习率）
        reduce_params: 是否减小模型参数以节省时间（减小embedding_dim和hidden_units）
    
    Returns:
        训练后的推荐器
    """
    print("="*80)
    print("开始增量训练")
    print("="*80)
    
    # 准备训练数据
    print("\n准备训练数据...")
    train_df = prepare_training_data(interaction_records)
    print(f"训练数据: {len(train_df)} 条记录")
    
    # 如果训练数据为空，跳过训练但返回原推荐器（保持可用）
    if len(train_df) == 0:
        print("⚠️  警告: 训练数据为空，跳过增量训练，返回原推荐器")
        return recommender
    
    print(f"正样本: {train_df['label'].sum()} 条")
    print(f"负样本: {(train_df['label'] == 0).sum()} 条")
    
    # 如果reduce_params为True，调整模型参数以节省时间
    if reduce_params:
        if embedding_dim is None:
            # 减小embedding维度（从192减到64或更小）
            original_dim = recommender.embedding_dim
            embedding_dim = max(64, original_dim // 2)  # 减小到原来的1/2，至少64
            print(f"减小embedding_dim: {original_dim} -> {embedding_dim}")
        
        if hidden_units is None:
            # 减小hidden units
            original_hidden = recommender.hidden_units
            hidden_units = [max(100, h // 2) for h in original_hidden]  # 减小到原来的一半，至少100
            print(f"减小hidden_units: {original_hidden} -> {hidden_units}")
        
        # 检查是否需要创建新模型（参数是否改变）
        if (embedding_dim != recommender.embedding_dim or 
            hidden_units != recommender.hidden_units):
            # 创建新的推荐器（使用较小的参数）
            print("\n创建新的推荐器（使用减小后的参数）...")
            new_recommender = DINRecommender(
                embedding_dim=embedding_dim,
                hidden_units=hidden_units,
                learning_rate=learning_rate,
                batch_size=batch_size,
                n_epochs=n_epochs,
                max_history_len=recommender.max_history_len,
                device=recommender.device
            )
            
            # 使用原推荐器的映射（保持用户和物品映射一致）
            new_recommender.user_index_map = recommender.user_index_map.copy()
            new_recommender.item_index_map = recommender.item_index_map.copy()
            new_recommender.index_user_map = recommender.index_user_map.copy()
            new_recommender.index_item_map = recommender.index_item_map.copy()
            new_recommender.n_users = recommender.n_users
            new_recommender.n_items = recommender.n_items
            new_recommender.user_history = recommender.user_history.copy()
            
            # 复制类别映射（如果存在）
            if recommender.item_category_map is not None:
                new_recommender.item_category_map = recommender.item_category_map.copy()
            if recommender.category_index_map is not None:
                new_recommender.category_index_map = recommender.category_index_map.copy()
            new_recommender.n_categories = recommender.n_categories
            
            # 构造完整的full_df，包含所有原始物品和用户
            # 这是关键：确保映射包含所有物品，而不仅仅是这一轮交互的物品
            print("\n构造完整的物品和用户映射...")
            
            # 获取所有原始物品和用户ID
            original_item_ids = set(recommender.item_index_map.keys())
            original_user_ids = set(recommender.user_index_map.keys())
            
            # 获取新增的物品和用户（可能不存在）
            new_item_ids = set(train_df['movieId'].unique())
            new_user_ids = set(train_df['userId'].unique())
            
            # 合并所有物品和用户ID
            all_item_ids = original_item_ids | new_item_ids
            all_user_ids = original_user_ids | new_user_ids
            
            # 构造full_df：为了_build_mappings能够识别所有物品和用户，
            # 我们创建一个最小化的DataFrame，每个物品和用户至少出现一次
            # 使用第一个用户作为"虚拟用户"来关联所有物品，避免笛卡尔积
            full_records = []
            if len(all_user_ids) > 0:
                # 统一转换为字符串类型以便排序
                all_user_ids_str = [str(uid) for uid in all_user_ids]
                first_user_id = sorted(all_user_ids_str)[0]
                for item_id in all_item_ids:
                    full_records.append({
                        'userId': first_user_id,
                        'movieId': item_id,
                        'label': 0,  # 虚拟记录，标签不重要
                        'Timestamp': 0
                    })
            
            # 确保所有用户都出现（使用第一个物品作为"虚拟物品"）
            if len(all_item_ids) > 0:
                # 统一转换为字符串类型以便排序
                all_item_ids_str = [str(iid) for iid in all_item_ids]
                first_item_id = sorted(all_item_ids_str)[0]
                for user_id in all_user_ids:
                    full_records.append({
                        'userId': str(user_id),  # 确保统一为字符串
                        'movieId': first_item_id,
                        'label': 0,
                        'Timestamp': 0
                    })
            
            # 合并train_df和虚拟记录（train_df优先，包含真实的交互数据）
            full_df = pd.concat([
                train_df,
                pd.DataFrame(full_records)
            ], ignore_index=True).drop_duplicates(subset=['userId', 'movieId'], keep='first')
            
            print(f"完整映射包含: {len(all_user_ids)} 个用户, {len(all_item_ids)} 个物品")
            
            # 从头训练
            print("使用减小后的参数从头训练...")
            
            # 获取类别映射（从原推荐器中复制，如果不存在则尝试从保存的文件加载）
            item_category_map = recommender.item_category_map.copy() if recommender.item_category_map is not None else None
            
            # 关键修复：如果item_category_map为None，尝试从最近保存的模型文件中加载
            if item_category_map is None or len(item_category_map) == 0:
                category_map_file = None
                
                # 优先从指定的模型输出目录查找
                if model_output_dir:
                    # 查找指定目录下的round_*_model_category_map.csv
                    for round_num in range(10, 0, -1):
                        potential_file = os.path.join(model_output_dir, f"round_{round_num}_model_category_map.csv")
                        if os.path.exists(potential_file):
                            category_map_file = potential_file
                            break
                
                # 如果没找到，尝试从interaction_results目录查找（向后兼容）
                if not category_map_file:
                    current_dir = os.getcwd()
                    for round_num in range(10, 0, -1):
                        potential_file = os.path.join(current_dir, "interaction_results", f"round_{round_num}_model_category_map.csv")
                        if os.path.exists(potential_file):
                            category_map_file = potential_file
                            break
                
                # 如果还没找到，尝试从当前工作目录查找baseline目录
                if not category_map_file:
                    current_dir = os.getcwd()
                    baseline_dir = os.path.join(current_dir, "baseline", "Agent4Rec")
                    if os.path.exists(baseline_dir):
                        # 查找baseline目录下所有simulation_*目录
                        for sim_dir in sorted(os.listdir(baseline_dir), reverse=True):
                            sim_path = os.path.join(baseline_dir, sim_dir)
                            if os.path.isdir(sim_path) and sim_dir.startswith("simulation_"):
                                for round_num in range(10, 0, -1):
                                    potential_file = os.path.join(sim_path, f"round_{round_num}_model_category_map.csv")
                                    if os.path.exists(potential_file):
                                        category_map_file = potential_file
                                        break
                                if category_map_file:
                                    break
                
                if category_map_file and os.path.exists(category_map_file):
                    try:
                        category_map_df = pd.read_csv(category_map_file)
                        item_category_map = {int(row['item_id']): int(row['category_id']) 
                                            for _, row in category_map_df.iterrows()}
                        print(f"从文件加载类别映射: {category_map_file} (包含 {len(item_category_map)} 个物品)")
                    except Exception as e:
                        print(f"警告: 无法从文件加载类别映射 {category_map_file}: {e}")
                        item_category_map = None
            
            if item_category_map:
                print(f"使用类别特征: {len(set(item_category_map.values()))} 个类别")
            else:
                print("警告: 未找到类别映射，增量训练将不使用类别特征")
            
            # 检查fit方法是否支持use_multigpu参数
            import inspect
            sig = inspect.signature(new_recommender.fit)
            if 'use_multigpu' in sig.parameters:
                new_recommender.fit(train_df, full_df=full_df, use_multigpu=True, item_category_map=item_category_map)
            else:
                new_recommender.fit(train_df, full_df=full_df, item_category_map=item_category_map)
            
            return new_recommender
        else:
            # 参数未改变，直接增量训练
            print("\n参数未改变，使用原模型进行增量训练...")
            
            # 构造完整的full_df，保持所有物品映射
            print("构造完整的物品和用户映射...")
            original_item_ids = set(recommender.item_index_map.keys())
            original_user_ids = set(recommender.user_index_map.keys())
            new_item_ids = set(train_df['movieId'].unique())
            new_user_ids = set(train_df['userId'].unique())
            all_item_ids = original_item_ids | new_item_ids
            all_user_ids = original_user_ids | new_user_ids
            
            # 构造full_df：最小化方式，避免笛卡尔积
            full_records = []
            if len(all_user_ids) > 0:
                # 统一转换为字符串类型以便排序
                all_user_ids_str = [str(uid) for uid in all_user_ids]
                first_user_id = sorted(all_user_ids_str)[0]
                for item_id in all_item_ids:
                    full_records.append({
                        'userId': first_user_id,
                        'movieId': item_id,
                        'label': 0,
                        'Timestamp': 0
                    })
            if len(all_item_ids) > 0:
                # 统一转换为字符串类型以便排序
                all_item_ids_str = [str(iid) for iid in all_item_ids]
                first_item_id = sorted(all_item_ids_str)[0]
                for user_id in all_user_ids:
                    full_records.append({
                        'userId': str(user_id),  # 确保统一为字符串
                        'movieId': first_item_id,
                        'label': 0,
                        'Timestamp': 0
                    })
            
            full_df = pd.concat([
                train_df,
                pd.DataFrame(full_records)
            ], ignore_index=True).drop_duplicates(subset=['userId', 'movieId'], keep='first')
            
            print(f"完整映射包含: {len(all_user_ids)} 个用户, {len(all_item_ids)} 个物品")
            
            recommender.learning_rate = learning_rate
            recommender.batch_size = batch_size
            recommender.n_epochs = n_epochs
            
            # 获取类别映射（从推荐器中获取，如果不存在则尝试从保存的文件加载）
            item_category_map = recommender.item_category_map.copy() if recommender.item_category_map is not None else None
            
            # 关键修复：如果item_category_map为None，尝试从最近保存的模型文件中加载
            if item_category_map is None or len(item_category_map) == 0:
                category_map_file = None
                
                # 优先从指定的模型输出目录查找
                if model_output_dir:
                    for round_num in range(10, 0, -1):
                        potential_file = os.path.join(model_output_dir, f"round_{round_num}_model_category_map.csv")
                        if os.path.exists(potential_file):
                            category_map_file = potential_file
                            break
                
                # 如果没找到，尝试从interaction_results目录查找（向后兼容）
                if not category_map_file:
                    current_dir = os.getcwd()
                    for round_num in range(10, 0, -1):
                        potential_file = os.path.join(current_dir, "interaction_results", f"round_{round_num}_model_category_map.csv")
                        if os.path.exists(potential_file):
                            category_map_file = potential_file
                            break
                
                # 如果还没找到，尝试从当前工作目录查找baseline目录
                if not category_map_file:
                    current_dir = os.getcwd()
                    baseline_dir = os.path.join(current_dir, "baseline", "Agent4Rec")
                    if os.path.exists(baseline_dir):
                        for sim_dir in sorted(os.listdir(baseline_dir), reverse=True):
                            sim_path = os.path.join(baseline_dir, sim_dir)
                            if os.path.isdir(sim_path) and sim_dir.startswith("simulation_"):
                                for round_num in range(10, 0, -1):
                                    potential_file = os.path.join(sim_path, f"round_{round_num}_model_category_map.csv")
                                    if os.path.exists(potential_file):
                                        category_map_file = potential_file
                                        break
                                if category_map_file:
                                    break
                
                if category_map_file and os.path.exists(category_map_file):
                    try:
                        category_map_df = pd.read_csv(category_map_file)
                        item_category_map = {int(row['item_id']): int(row['category_id']) 
                                            for _, row in category_map_df.iterrows()}
                        print(f"从文件加载类别映射: {category_map_file} (包含 {len(item_category_map)} 个物品)")
                    except Exception as e:
                        print(f"警告: 无法从文件加载类别映射 {category_map_file}: {e}")
                        item_category_map = None
            
            if item_category_map:
                print(f"使用类别特征: {len(set(item_category_map.values()))} 个类别")
            else:
                print("警告: 未找到类别映射，增量训练将不使用类别特征")
            
            # 检查fit方法是否支持use_multigpu参数
            import inspect
            sig = inspect.signature(recommender.fit)
            if 'use_multigpu' in sig.parameters:
                recommender.fit(train_df, full_df=full_df, use_multigpu=True, item_category_map=item_category_map)
            else:
                recommender.fit(train_df, full_df=full_df, item_category_map=item_category_map)
            return recommender
    else:
        # 不减小参数，直接增量训练
        print("\n使用原模型参数进行增量训练...")
        
        # 构造完整的full_df，保持所有物品映射
        print("构造完整的物品和用户映射...")
        original_item_ids = set(recommender.item_index_map.keys())
        original_user_ids = set(recommender.user_index_map.keys())
        new_item_ids = set(train_df['movieId'].unique())
        new_user_ids = set(train_df['userId'].unique())
        all_item_ids = original_item_ids | new_item_ids
        all_user_ids = original_user_ids | new_user_ids
        
        # 构造full_df
        full_records = []
        for item_id in all_item_ids:
            for user_id in all_user_ids:
                full_records.append({
                    'userId': str(user_id),  # 确保统一为字符串
                    'movieId': item_id,
                    'label': 0,
                    'Timestamp': 0
                })
        
        full_df = pd.concat([
            train_df,
            pd.DataFrame(full_records)
        ], ignore_index=True).drop_duplicates(subset=['userId', 'movieId'], keep='first')
        
        print(f"完整映射包含: {len(all_user_ids)} 个用户, {len(all_item_ids)} 个物品")
        
        recommender.learning_rate = learning_rate
        recommender.batch_size = batch_size
        recommender.n_epochs = n_epochs
        
        # 获取类别映射（从推荐器中获取，如果不存在则尝试从保存的文件加载）
        item_category_map = recommender.item_category_map.copy() if recommender.item_category_map is not None else None
        
        # 关键修复：如果item_category_map为None，尝试从最近保存的模型文件中加载
        if item_category_map is None or len(item_category_map) == 0:
            category_map_file = None
            
            # 优先从指定的模型输出目录查找
            if model_output_dir:
                for round_num in range(10, 0, -1):
                    potential_file = os.path.join(model_output_dir, f"round_{round_num}_model_category_map.csv")
                    if os.path.exists(potential_file):
                        category_map_file = potential_file
                        break
            
            # 如果没找到，尝试从interaction_results目录查找（向后兼容）
            if not category_map_file:
                current_dir = os.getcwd()
                for round_num in range(10, 0, -1):
                    potential_file = os.path.join(current_dir, "interaction_results", f"round_{round_num}_model_category_map.csv")
                    if os.path.exists(potential_file):
                        category_map_file = potential_file
                        break
            
            # 如果还没找到，尝试从当前工作目录查找baseline目录
            if not category_map_file:
                current_dir = os.getcwd()
                baseline_dir = os.path.join(current_dir, "baseline", "Agent4Rec")
                if os.path.exists(baseline_dir):
                    for sim_dir in sorted(os.listdir(baseline_dir), reverse=True):
                        sim_path = os.path.join(baseline_dir, sim_dir)
                        if os.path.isdir(sim_path) and sim_dir.startswith("simulation_"):
                            for round_num in range(10, 0, -1):
                                potential_file = os.path.join(sim_path, f"round_{round_num}_model_category_map.csv")
                                if os.path.exists(potential_file):
                                    category_map_file = potential_file
                                    break
                            if category_map_file:
                                break
            
            if category_map_file and os.path.exists(category_map_file):
                try:
                    category_map_df = pd.read_csv(category_map_file)
                    item_category_map = {int(row['item_id']): int(row['category_id']) 
                                        for _, row in category_map_df.iterrows()}
                    print(f"从文件加载类别映射: {category_map_file} (包含 {len(item_category_map)} 个物品)")
                except Exception as e:
                    print(f"警告: 无法从文件加载类别映射 {category_map_file}: {e}")
                    item_category_map = None
        
        if item_category_map:
            print(f"使用类别特征: {len(set(item_category_map.values()))} 个类别")
        else:
            print("警告: 未找到类别映射，增量训练将不使用类别特征")
        
        # 检查fit方法是否支持use_multigpu参数
        import inspect
        sig = inspect.signature(recommender.fit)
        if 'use_multigpu' in sig.parameters:
            recommender.fit(train_df, full_df=full_df, use_multigpu=True, item_category_map=item_category_map)
        else:
            recommender.fit(train_df, full_df=full_df, item_category_map=item_category_map)
        return recommender

