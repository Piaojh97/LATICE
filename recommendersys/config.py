"""
Model configuration: hyperparameters for recommendation algorithms.
"""

import os

# Active algorithm (module and class name)
ALGORITHM_MODULE = 'algorithm.DIN'
ALGORITHM_CLASS = 'DINRecommender'

# Matrix factorization
MF_CONFIG = {
    'n_latent_factors': 256,      # latent dimension (CoLLM-style 256)
    'learning_rate': 0.001,
    'reg_param': 0.0001,
    'n_iterations': 200,
}

# NCF
NCF_CONFIG = {
    'embedding_dim': 32,
    'mlp_layers': [64, 32, 16],
    'learning_rate': 0.001,
    'batch_size': 256,
    'n_epochs': 100,
}

# DeepFM
DeepFM_CONFIG = {
    'embedding_dim': 16,
    'deep_layers': [64, 32],
    'learning_rate': 0.001,
    'batch_size': 256,
    'n_epochs': 20,
    'drop_rate': 0.5,
}

# DIN
DIN_CONFIG = {
    'embedding_dim': 192,
    'hidden_units': [200, 80],
    'learning_rate': 0.001,
    'batch_size': 128,
    'n_epochs': 20,
    'max_history_len': 10,
}

# LightGCN
LightGCN_CONFIG = {
    'embedding_dim': 64,
    'n_layers': 2,
    'learning_rate': 0.01,
    'reg': 1e-4,
    'n_epochs': 20,
    'batch_size': 2048,
}

# SASRec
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

# LLM credentials and endpoint: set only via environment variables (never commit secrets).
#   LLM_API_KEY   — required for LLM calls when use_llm / mem0 LLM features are enabled
#   LLM_BASE_URL  — optional; OpenAI-compatible API base URL (omit to use the client default)
#   LLM_MODEL     — optional; model id for your provider (placeholder default below for local docs only)
LLM_CONFIG = {
    'api_key': os.getenv('LLM_API_KEY', ''),
    'base_url': os.getenv('LLM_BASE_URL', ''),
    'model': os.getenv('LLM_MODEL', 'gpt-4o-mini'),
}
