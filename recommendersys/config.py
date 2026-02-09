"""
模型配置文件
存储所有推荐算法模型的超参数配置
"""

import os

# 算法配置
ALGORITHM_MODULE = 'algorithm.DIN'
ALGORITHM_CLASS = 'DINRecommender'

# MF算法参数
MF_CONFIG = {
    'n_latent_factors': 256,      # 潜在因子数（CoLLM使用256）
    'learning_rate': 0.001,      # 学习率（CoLLM使用1e-3）
    'reg_param': 0.0001,         # 正则化参数（CoLLM使用1e-4作为weight_decay）
    'n_iterations': 200,        # 迭代次数（CoLLM使用5000，带early stopping）
}

# NCF算法参数
NCF_CONFIG = {
    'embedding_dim': 32,         # 嵌入维度
    'mlp_layers': [64, 32, 16],  # MLP层
    'learning_rate': 0.001,      # 学习率
    'batch_size': 256,           # 批次大小
    'n_epochs': 100,              # 训练轮数
}

# DeepFM算法参数
DeepFM_CONFIG = {
    'embedding_dim': 16,         # 嵌入维度
    'deep_layers': [64, 32],     # Deep层
    'learning_rate': 0.001,      # 学习率
    'batch_size': 256,           # 批次大小
    'n_epochs': 20,              # 训练轮数
    'drop_rate': 0.5,            # Dropout率
}

# DIN算法参数
DIN_CONFIG = {
    'embedding_dim': 192,        # CoLLM使用192，分成3份每份64维
    'hidden_units': [200, 80],   # 匹配CoLLM的hidden_units
    'learning_rate': 0.001,      # init_lr=1e-3 (CoLLM使用cosine调度，这里先用固定lr)
    'batch_size': 128,            # 增加到32以加速训练（在GPU内存允许的情况下）
    'n_epochs': 20,              # 减少到20个epoch以加快训练速度
    'max_history_len': 10,
}

# LightGCN算法参数
LightGCN_CONFIG = {
    'embedding_dim': 64,         # CoLLM使用64
    'n_layers': 2,               # CoLLM使用2层
    'learning_rate': 0.01,       # CoLLM使用1e-2
    'reg': 1e-4,                 # CoLLM使用1e-4作为weight_decay
    'n_epochs': 20,            # CoLLM使用5000，带early stopping
    'batch_size': 2048,          # CoLLM使用2048
}

# SASRec 算法参数
SASRec_CONFIG = {
    'hidden_units': 64,
    'maxlen': 25,
    'num_blocks': 2,
    'num_heads': 1,
    'dropout_rate': 0.2,
    'learning_rate': 0.01,
    'weight_decay': 0.01,
    'batch_size': 1024,
    'n_epochs': 50,
    'patience': 10,
    'eval_interval': 1,
}


_DEFAULT_API_KEY='sk-4spsvtattelbbkcc' 
_DEFAULT_BASE_URL='https://cloud.infini-ai.com/maas/v1'
_DEFAULT_MODEL='deepseek-v3.2'
LLM_CONFIG = {
    
    'api_key': os.getenv('LLM_API_KEY', _DEFAULT_API_KEY),
    'base_url': os.getenv('LLM_BASE_URL', _DEFAULT_BASE_URL),
    'model': os.getenv('LLM_MODEL', _DEFAULT_MODEL),
}

