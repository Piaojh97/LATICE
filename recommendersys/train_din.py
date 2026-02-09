"""
DIN模型训练脚本
支持使用观看时长数据进行预训练
优化了性能以支持GPU并行运行
"""

import os
import sys
import argparse
import torch

# 添加项目根目录到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

from recommendersys import setup_device, setup_process_name, load_recommender_class
from recommendersys.config import DIN_CONFIG
from recommendersys.data_loader import load_training_data
from recommendersys.recommender import load_watch_time_data
import pandas as pd


def main(args):
    """
    主训练函数
    
    Args:
        args: 命令行参数
    """
    print("="*100)
    print("DIN模型训练 - 观看时长数据预训练")
    print("="*100)
    
    # 设置进程名称
    if args.process_name:
        setup_process_name()
    
    # 设置设备
    device = setup_device(gpu_id=args.gpu)
    print(f"使用设备: {device}")
    
    # 设置随机种子以确保可重复性
    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        import numpy as np
        np.random.seed(args.seed)
        print(f"随机种子已设置为: {args.seed}")
    
    # 加载推荐器类
    RecommenderClass = load_recommender_class()
    
    # 加载训练数据
    print("\n" + "="*100)
    print("阶段 1/3: 加载训练数据")
    print("="*100)
    
    # 如果没有指定缓存路径，根据用户数据路径自动生成缓存路径
    if args.cache_path:
        cache_path = args.cache_path
    else:
        # 从用户数据路径提取文件名，生成对应的缓存路径
        import os
        user_data_basename = os.path.splitext(os.path.basename(args.user_data_path))[0]
        cache_path = f"recommendersys/training_data_cache_{user_data_basename}.csv"
    
    try:
        from tqdm import tqdm
        print("正在加载数据...")
        train_df, items_df = load_watch_time_data(
            user_data_path=args.user_data_path,
            items_path=args.items_path,
            n_seq_users=args.n_seq_users,
            min_watch_time=args.min_watch_time,
            max_items_per_category=args.max_items_per_category,
            max_items_per_seq=getattr(args, 'max_items_per_seq', 50),
            cache_path=cache_path
        )
        print(f"✓ 数据加载完成: {len(train_df):,} 条训练样本, {len(items_df):,} 个物品")
    except ImportError:
        # 如果没有tqdm，使用普通方式
        train_df, items_df = load_watch_time_data(
            user_data_path=args.user_data_path,
            items_path=args.items_path,
            n_seq_users=args.n_seq_users,
            min_watch_time=args.min_watch_time,
            max_items_per_category=args.max_items_per_category,
            max_items_per_seq=getattr(args, 'max_items_per_seq', 50),
            cache_path=cache_path
        )
        print(f"数据加载完成: {len(train_df):,} 条训练样本, {len(items_df):,} 个物品")
    
    full_df = train_df.copy()
    
    # 创建推荐器
    print("\n" + "="*100)
    print("阶段 2/3: 初始化DIN模型")
    print("="*100)
    
    batch_size = args.batch_size if args.batch_size else DIN_CONFIG['batch_size']
    n_epochs = args.n_epochs if args.n_epochs else DIN_CONFIG['n_epochs']
    
    print(f"模型配置:")
    print(f"  - Embedding维度: {DIN_CONFIG['embedding_dim']}")
    print(f"  - 隐藏层: {DIN_CONFIG['hidden_units']}")
    print(f"  - 学习率: {DIN_CONFIG['learning_rate']}")
    print(f"  - Batch大小: {batch_size}")
    print(f"  - 训练轮数: {n_epochs}")
    print(f"  - 最大历史长度: {DIN_CONFIG['max_history_len']}")
    
    recommender = RecommenderClass(
        embedding_dim=DIN_CONFIG['embedding_dim'],
        hidden_units=DIN_CONFIG['hidden_units'],
        learning_rate=DIN_CONFIG['learning_rate'],
        batch_size=batch_size,
        n_epochs=n_epochs,
        max_history_len=DIN_CONFIG['max_history_len'],
        device=device
    )
    
    print("✓ 模型初始化完成")
    
    # 训练模型
    print("\n" + "="*100)
    print("阶段 3/3: 开始训练DIN模型")
    print("="*100)
    
    # 训练模型
    # 如果指定了--single_gpu，强制使用单GPU
    # 否则，如果明确指定了use_multigpu，使用指定值；否则自动检测
    if args.single_gpu:
        use_multigpu = False
        print("已启用单GPU模式（强制禁用多GPU）")
    elif args.use_multigpu is not None:
        use_multigpu = args.use_multigpu
    else:
        use_multigpu = None  # 自动检测
    
    recommender.fit(train_df, full_df=full_df, use_multigpu=use_multigpu)
    
    print("\n" + "="*100)
    print("模型训练完成")
    print("="*100)
    
    # 保存模型
    if args.save_model:
        model_save_path = args.save_path if args.save_path else "recommendersys/din_model_watch_time"
        print(f"\n正在保存模型到: {model_save_path}...")
        try:
            from tqdm import tqdm
            recommender.save(model_save_path, save_format='csv')
            print(f"✓ 模型保存完成: {model_save_path}")
        except ImportError:
            recommender.save(model_save_path, save_format='csv')
            print(f"模型保存完成: {model_save_path}")
        except Exception as e:
            print(f"✗ 模型保存失败: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "="*100)
    print("训练流程完成!")
    print("="*100)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练DIN推荐模型（观看时长数据）")
    
    # 数据路径参数
    parser.add_argument("--user_data_path", type=str, 
                       default="data/merge/merged_data_1000users.csv",
                       help="用户数据路径")
    parser.add_argument("--items_path", type=str,
                       default="data/merge/items_10k.csv",
                       help="物品数据路径")
    parser.add_argument("--cache_path", type=str,
                       default="recommendersys/training_data_cache.csv",
                       help="训练数据缓存路径")
    
    # 数据生成参数
    parser.add_argument("--n_seq_users", type=int, default=5,
                       help="使用的seq数量（默认5，即seq0-seq4）")
    parser.add_argument("--min_watch_time", type=float, default=5.0,
                       help="最小观看时长阈值（分钟）")
    parser.add_argument("--max_items_per_category", type=int, default=3,
                       help="每个类别最多采样物品数（默认3）")
    parser.add_argument("--max_items_per_seq", type=int, default=50,
                       help="每个seq最多采样物品数（默认50）")
    
    # 训练参数
    parser.add_argument("--batch_size", type=int, default=None,
                       help="批次大小（默认使用配置文件中的值）")
    parser.add_argument("--n_epochs", type=int, default=None,
                       help="训练轮数（默认使用配置文件中的值）")
    parser.add_argument("--learning_rate", type=float, default=None,
                       help="学习率（默认使用配置文件中的值）")
    
    # 设备参数
    parser.add_argument("--use_multigpu", type=lambda x: (str(x).lower() == 'true') if x is not None else None, default=None,
                       help="是否使用多GPU（true/false，None表示自动检测）")
    parser.add_argument("--single_gpu", action="store_true",
                       help="强制使用单GPU（即使检测到多个GPU）")
    parser.add_argument("--gpu", type=int, default=None,
                       help="指定使用的GPU设备ID（0, 1, 2, 3等），默认None表示使用cuda:0")
    
    # 其他参数
    parser.add_argument("--seed", type=int, default=None,
                       help="随机种子")
    parser.add_argument("--save_model", action="store_true",
                       help="是否保存模型")
    parser.add_argument("--save_path", type=str, default=None,
                       help="模型保存路径（默认: recommendersys/din_model_watch_time）")
    parser.add_argument("--process_name", action="store_true",
                       help="是否设置进程名称")
    
    args = parser.parse_args()
    
    main(args)

