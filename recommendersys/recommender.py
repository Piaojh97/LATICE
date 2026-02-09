"""
推荐系统主文件
专注于推荐功能，输出1-5评分，选择5位热启动用户进行推荐演示
"""

import numpy as np
import pandas as pd
import os
import torch

from . import setup_device, setup_process_name, load_recommender_class
from .config import (
    ALGORITHM_MODULE, ALGORITHM_CLASS,
    MF_CONFIG, NCF_CONFIG, DeepFM_CONFIG, DIN_CONFIG, LightGCN_CONFIG
)
from .data_loader import load_training_data


def load_watch_time_data(
    user_data_path: str = "data/merge/merged_data_1000users.csv",
    items_path: str = "data/merge/items_10k.csv",
    n_seq_users: int = 4,
    min_watch_time: float = 5.0,
    max_items_per_category: int = 3,
    max_items_per_seq: int = 50,
    cache_path: str = "recommendersys/training_data_cache.csv"
):
    """
    加载观看时长数据并转换为训练格式
    
    Args:
        user_data_path: 用户数据路径
        items_path: 物品数据路径
        n_seq_users: 使用的seq数量
        min_watch_time: 最小观看时长阈值
        max_items_per_category: 每个类别最多采样物品数（默认3）
        max_items_per_seq: 每个seq最多采样物品数（默认50）
        cache_path: 缓存文件路径（如果存在则直接加载）
    
    Returns:
        train_ratings: 训练数据DataFrame with columns [userId, movieId, label, Timestamp]
        items_df: 物品DataFrame
    """
    # 如果缓存文件存在，直接加载
    if os.path.exists(cache_path):
        try:
            from tqdm import tqdm
            print(f"检测到缓存文件，从 {cache_path} 加载...")
            # 使用tqdm显示加载进度（对于大文件）
            train_ratings = pd.read_csv(cache_path, encoding='utf-8-sig')
            items_df = pd.read_csv(items_path, encoding='utf-8-sig')
            print(f"  ✓ 加载完成，共 {len(train_ratings):,} 条交互")
            return train_ratings, items_df
        except Exception as e:
            print(f"  缓存文件加载失败: {e}，将重新生成...")
    
    # 否则生成新的训练数据
    print("开始生成训练数据...")
    train_ratings = load_training_data(
        user_data_path=user_data_path,
        items_path=items_path,
        n_seq_users=n_seq_users,
        min_watch_time=min_watch_time,
        max_items_per_category=max_items_per_category,
        max_items_per_seq=max_items_per_seq,
        save_path=cache_path
    )
    
    try:
        from tqdm import tqdm
        print("加载物品数据...")
        items_df = pd.read_csv(items_path, encoding='utf-8-sig')
        print(f"  ✓ 物品数据加载完成，共 {len(items_df):,} 个物品")
    except:
        items_df = pd.read_csv(items_path, encoding='utf-8-sig')
    
    return train_ratings, items_df




def map_to_rating(score, model_type):
    """
    将模型输出映射到1-5评分范围
    
    Args:
        score: 模型原始输出（可能是概率值0-1或logits）
        model_type: 模型类型 ('DIN', 'MF', 'LightGCN', 'NCF', 'DeepFM')
    
    Returns:
        rating: 1-5之间的评分
    """
    if model_type in ['NCF', 'DeepFM']:
        # NCF和DeepFM已经在模型内部映射到1-5，直接返回
        return max(1.0, min(5.0, score))
    elif model_type == 'DIN':
        # DIN输出sigmoid后的概率值（0-1），映射到1-5
        return score * 4.0 + 1.0
    elif model_type in ['MF', 'LightGCN']:
        # MF和LightGCN输出logits，需要先sigmoid再映射
        prob = torch.sigmoid(torch.tensor(score)).item()
        return prob * 4.0 + 1.0
    else:
        # 默认处理：假设是概率值
        return max(1.0, min(5.0, score * 4.0 + 1.0))


def predict_rating(recommender, user_id, item_id, model_type):
    """
    预测用户对物品的评分（1-5范围）
    
    Args:
        recommender: 训练好的推荐器
        user_id: 用户ID
        item_id: 物品ID
        model_type: 模型类型
    
    Returns:
        rating: 1-5之间的预测评分
    """
    raw_score = recommender.predict(user_id, item_id)
    return map_to_rating(raw_score, model_type)


def recommend_with_ratings(recommender, user_id, n_recommendations, exclude_rated, user_ratings, model_type):
    """
    获取推荐列表，并返回1-5评分的预测值
    
    Args:
        recommender: 训练好的推荐器
        user_id: 用户ID
        n_recommendations: 推荐数量
        exclude_rated: 是否排除已评分物品
        user_ratings: 用户历史评分
        model_type: 模型类型
    
    Returns:
        recommendations: [(movie_id, predicted_rating_1to5), ...]
    """
    # 获取原始推荐（可能返回概率值或logits）
    raw_recommendations = recommender.recommend(
        user_id, 
        n_recommendations=n_recommendations,
        exclude_rated=exclude_rated,
        user_ratings=user_ratings
    )
    
    # 映射到1-5评分
    recommendations = [
        (movie_id, map_to_rating(score, model_type))
        for movie_id, score in raw_recommendations
    ]
    
    return recommendations


def select_warm_users(train_df, n_users=5):
    """
    选择热启动用户（在训练集中交互数最多的用户）
    
    Args:
        train_df: 训练集DataFrame
        n_users: 选择的用户数量
    
    Returns:
        user_ids: 选中的用户ID列表
    """
    user_counts = train_df['userId'].value_counts()
    top_users = user_counts.head(n_users).index.tolist()
    return top_users


def display_user_recommendations(recommender, movies_df, all_ratings, user_id, model_type, n_recommendations=5):
    """
    紧凑输出用户的历史评分最高的5部电影和预测评分最高的5部电影
    
    Args:
        recommender: 训练好的推荐器
        movies_df: 电影信息DataFrame
        all_ratings: 全量评分数据
        user_id: 用户ID
        model_type: 模型类型
        n_recommendations: 推荐数量
    """
    print(f"\n用户 {user_id}:")
    print("-" * 100)
    
    # 获取用户的历史评分
    user_ratings = all_ratings[all_ratings['userId'] == user_id].sort_values('Rating', ascending=False)
    
    # 创建用户已评分电影的字典，方便快速查找
    user_rated_dict = dict(zip(user_ratings['movieId'], user_ratings['Rating']))
    
    # 输出历史评分最高的5部电影（带序号）
    print(f"历史评分Top-5:")
    for rank, (idx, row) in enumerate(user_ratings.head(5).iterrows(), 1):
        movie_info = movies_df[movies_df['movieId'] == row['movieId']]
        if not movie_info.empty:
            title = movie_info.iloc[0]['Title']
            genres = movie_info.iloc[0]['Genres']
            rating = row['Rating']
            print(f"  {rank}. {title} | 属性: {genres} | 评分: {rating:.1f}")
        else:
            print(f"  {rank}. 电影ID: {row['movieId']} | 评分: {row['Rating']:.1f}")
    
    # 获取推荐（不排除已评分的，以便检查是否有交互）
    recommendations = recommend_with_ratings(
        recommender, 
        user_id, 
                                               n_recommendations=n_recommendations,
        exclude_rated=False,  # 改为False，以便检查是否有交互
        user_ratings=user_ratings,
        model_type=model_type
    )
    
    # 输出预测评分最高的5部电影（带序号和交互信息）
    print(f"\n预测评分Top-5:")
    for rank, (movie_id, predicted_rating) in enumerate(recommendations, 1):
        movie_info = movies_df[movies_df['movieId'] == movie_id]
        if not movie_info.empty:
            title = movie_info.iloc[0]['Title']
            genres = movie_info.iloc[0]['Genres']
            
            # 检查是否之前与用户有过交互
            if movie_id in user_rated_dict:
                actual_rating = user_rated_dict[movie_id]
                print(f"  {rank}. {title} | 属性: {genres} | 预测评分: {predicted_rating:.2f} | [已交互] 真实评分: {actual_rating:.1f}")
            else:
                print(f"  {rank}. {title} | 属性: {genres} | 预测评分: {predicted_rating:.2f}")
        else:
            # 检查是否之前与用户有过交互
            if movie_id in user_rated_dict:
                actual_rating = user_rated_dict[movie_id]
                print(f"  {rank}. 电影ID: {movie_id} | 预测评分: {predicted_rating:.2f} | [已交互] 真实评分: {actual_rating:.1f}")
            else:
                print(f"  {rank}. 电影ID: {movie_id} | 预测评分: {predicted_rating:.2f}")


def create_recommender(RecommenderClass, device):
    """
    根据算法类型创建推荐器实例
    
    Args:
        RecommenderClass: 推荐器类
        device: 设备
    
    Returns:
        recommender: 推荐器实例
        model_type: 模型类型字符串
    """
    model_type = ALGORITHM_MODULE.split('.')[-1]
    
    if model_type == 'MF':
        recommender = RecommenderClass(
            n_latent_factors=MF_CONFIG['n_latent_factors'],
            learning_rate=MF_CONFIG['learning_rate'],
            reg_param=MF_CONFIG['reg_param'],
            n_iterations=MF_CONFIG['n_iterations'],
            device=device
        )
    elif model_type == 'NCF':
        recommender = RecommenderClass(
            embedding_dim=NCF_CONFIG['embedding_dim'],
            mlp_layers=NCF_CONFIG['mlp_layers'],
            learning_rate=NCF_CONFIG['learning_rate'],
            batch_size=NCF_CONFIG['batch_size'],
            n_epochs=NCF_CONFIG['n_epochs'],
            device=device
        )
    elif model_type == 'DeepFM':
        recommender = RecommenderClass(
            embedding_dim=DeepFM_CONFIG['embedding_dim'],
            deep_layers=DeepFM_CONFIG['deep_layers'],
            learning_rate=DeepFM_CONFIG['learning_rate'],
            batch_size=DeepFM_CONFIG['batch_size'],
            n_epochs=DeepFM_CONFIG['n_epochs'],
            drop_rate=DeepFM_CONFIG['drop_rate'],
            device=device
        )
    elif model_type == 'DIN':
        recommender = RecommenderClass(
            embedding_dim=DIN_CONFIG['embedding_dim'],
            hidden_units=DIN_CONFIG['hidden_units'],
            learning_rate=DIN_CONFIG['learning_rate'],
            batch_size=DIN_CONFIG['batch_size'],
            n_epochs=DIN_CONFIG['n_epochs'],
            max_history_len=DIN_CONFIG['max_history_len'],
            device=device
        )
    elif model_type == 'LightGCN':
        recommender = RecommenderClass(
            embedding_dim=LightGCN_CONFIG['embedding_dim'],
            n_layers=LightGCN_CONFIG['n_layers'],
            learning_rate=LightGCN_CONFIG['learning_rate'],
            reg=LightGCN_CONFIG['reg'],
            n_epochs=LightGCN_CONFIG['n_epochs'],
            batch_size=LightGCN_CONFIG['batch_size'],
            device=device
        )
    else:
        # 通用接口（默认仍然使用评分矩阵）
        recommender = RecommenderClass()
    
    return recommender, model_type


def main():
    """
    主函数 - 使用观看时长数据进行训练
    """
    print("="*100)
    print(f"电影推荐系统 - {ALGORITHM_MODULE.split('.')[-1]} ({ALGORITHM_CLASS})")
    print("="*100)
    
    # 初始化
    setup_process_name()
    device = setup_device()
    RecommenderClass = load_recommender_class()
    
    # 1. 加载数据
    print("\n使用观看时长数据训练...")
    train_df, items_df = load_watch_time_data(
        user_data_path="data/merge/merged_data_1000users.csv",
        items_path="data/merge/items_10k.csv",
        n_seq_users=4,
        min_watch_time=5.0,
        max_items_per_category=3,  # 每个类别最多3个物品
        max_items_per_seq=50,  # 每个seq最多50个物品
        cache_path="recommendersys/training_data_cache.csv"
    )
    # 为了兼容后续代码，创建假的验证集和测试集（从训练集中分割）
    # 由于是预训练，这里简单处理：使用训练集作为全量数据
    valid_df = pd.DataFrame(columns=train_df.columns)
    test_df = pd.DataFrame(columns=train_df.columns)
    full_df = train_df.copy()
    # 创建一个简单的items_df用于显示（只包含movieId列）
    movies_df = pd.DataFrame({'movieId': items_df['pid'].unique()})
    
    # 2. 创建推荐器
    print("\n" + "="*100)
    print("初始化模型")
    print("="*100)
    recommender, model_type = create_recommender(RecommenderClass, device)
    
    # 3. 训练模型
    print("\n" + "="*100)
    print("开始训练模型")
    print("="*100)
    
    # MF / LightGCN / DIN 使用原始交互数据（带时间和 label）进行二分类训练
    if model_type == 'DIN':
        recommender.fit(train_df, full_df=full_df, use_multigpu=None)  # 自动检测多GPU
    elif model_type == 'LightGCN':
        recommender.fit(train_df, full_df=full_df)
    elif model_type == 'MF':
        recommender.fit(train_df, full_df=full_df)
    else:
        raise ValueError(f"{model_type}算法不支持观看时长数据训练")
    
    print("\n" + "="*100)
    print("模型训练完成")
    print("="*100)
    
    # 4. 保存模型
    model_save_path = "recommendersys/din_model_watch_time"
    print(f"\n正在保存模型到: {model_save_path}")
    try:
        recommender.save(model_save_path, save_format='csv')
        print("模型保存完成")
    except Exception as e:
        print(f"模型保存失败: {e}")
        import traceback
        traceback.print_exc()
    
    # 5. 选择5位热启动用户（选择前5个用户）
    warm_users = train_df['userId'].unique()[:5].tolist()
    print(f"\n选择的5位热启动用户: {warm_users}")
    
    # 6. 推荐演示
    print("\n" + "="*100)
    print("推荐结果演示")
    print("="*100)
    
    all_ratings = train_df.copy()
    
    for user_id in warm_users:
        # 简化版本：只显示推荐结果
        print(f"\n用户 {user_id}:")
        print("-" * 100)
        recommendations = recommend_with_ratings(
            recommender,
            user_id,
            n_recommendations=10,
            exclude_rated=True,
            user_ratings=all_ratings[all_ratings['userId'] == user_id],
            model_type=model_type
        )
        print(f"推荐Top-10:")
        for rank, (item_id, predicted_rating) in enumerate(recommendations, 1):
            print(f"  {rank}. 物品ID: {item_id} | 预测评分: {predicted_rating:.4f}")
    
    print("\n" + "="*100)
    print("推荐系统运行完成!")
    print("="*100)


if __name__ == "__main__":
    main()
