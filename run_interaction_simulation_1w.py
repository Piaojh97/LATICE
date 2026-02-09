"""
主流程脚本：运行多轮5小时交互模拟，每轮后进行增量训练
支持大规模用户（1000+、10000+）、LLM决策、并行处理
"""

import os
import sys
import json
import pandas as pd
import numpy as np
from datetime import datetime
import argparse
from typing import Optional, List, Dict
import time

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from agent.user_agent import UserAgent
from agent.load_personas import load_personas
from interaction.interaction_simulator import InteractionSimulator
from interaction.interaction_simulator_parallel import ParallelInteractionSimulator
from interaction.incremental_training import incremental_train
from algorithm.DIN import DINRecommender
from recommendersys.config import DIN_CONFIG, LLM_CONFIG
import multiprocessing as mp
import importlib


def load_m_ratio_from_csv(m_ratio_csv_path: str) -> Dict[int, float]:
    """
    从CSV文件加载m_ratio值
    
    Args:
        m_ratio_csv_path: m_ratio CSV文件路径
    
    Returns:
        字典，键为user_id（int），值为m_ratio（float）
    """
    if not os.path.exists(m_ratio_csv_path):
        print(f"  警告: m_ratio文件不存在: {m_ratio_csv_path}，将使用默认值0.5")
        return {}
    
    try:
        df = pd.read_csv(m_ratio_csv_path, encoding='utf-8-sig')
        # 确保user_id列存在
        if 'user_id' not in df.columns:
            print(f"  警告: m_ratio文件中未找到'user_id'列，将使用默认值0.5")
            return {}
        
        # 确保m_ratio列存在
        if 'm_ratio' not in df.columns:
            print(f"  警告: m_ratio文件中未找到'm_ratio'列，将使用默认值0.5")
            return {}
        
        # 创建字典：user_id -> m_ratio
        m_ratio_dict = {}
        for _, row in df.iterrows():
            user_id = int(row['user_id'])
            m_ratio = float(row['m_ratio'])
            m_ratio_dict[user_id] = m_ratio
        
        print(f"  从 {m_ratio_csv_path} 加载了 {len(m_ratio_dict)} 个用户的m_ratio值")
        return m_ratio_dict
    except Exception as e:
        print(f"  警告: 加载m_ratio文件失败: {e}，将使用默认值0.5")
        return {}


def calculate_entropy(category_distribution: Dict[int, float]) -> float:
    """
    计算类别分布的熵值
    H = -Σ(p_i * log2(p_i))
    """
    total = sum(category_distribution.values())
    if total == 0:
        return 0.0

    # 如果只有一个类别，熵值为0（完全确定）
    if len(category_distribution) == 1:
        return 0.0

    entropy = 0.0
    for count in category_distribution.values():
        if count > 0:
            p = count / total
            if p < 1.0:  # log2(1) = 0
                entropy -= p * np.log2(p)
    return entropy


def calculate_seq0_entropy(row: pd.Series) -> float:
    """
    从 500_v2.csv 的一行数据中计算 seq0 的熵值
    seq0 的类别分布存储在 seq0_1_num 到 seq0_39_num 等列中
    """
    category_counts: Dict[int, float] = {}
    for col in row.index:
        if col.startswith("seq0_") and col.endswith("_num"):
            try:
                category = int(col.split("_")[1])
            except ValueError:
                continue
            count = row[col]
            if pd.notna(count) and count > 0:
                category_counts[category] = float(count)
    if not category_counts:
        return 0.0
    return calculate_entropy(category_counts)


def load_seq0_entropy_dict(ground_truth_file: str) -> Dict[int, float]:
    """
    从 500_v2.csv 加载每个用户 seq0 的熵值 s0
    返回: {user_id(int): s0(float)}
    """
    if not os.path.exists(ground_truth_file):
        print(f"  警告: 找不到 ground truth 文件: {ground_truth_file}")
        return {}

    print(f"\n[seq0 熵值] 从 {ground_truth_file} 加载用户 seq0 的熵值 s0 ...")
    gt_df = pd.read_csv(ground_truth_file)

    s0_dict: Dict[int, float] = {}
    for _, row in gt_df.iterrows():
        user_id_raw = row.get("user_id")
        try:
            user_id = int(user_id_raw)
        except (ValueError, TypeError):
            continue
        s0 = calculate_seq0_entropy(row)
        s0_dict[user_id] = float(s0)

    print(f"  已为 {len(s0_dict)} 个用户计算 seq0 熵值 s0")
    return s0_dict


def compute_round_entropy_from_records(interaction_records: List[Dict]) -> Dict[int, float]:
    """
    基于当前轮次的交互记录计算每个用户的观看熵值 s
    只统计 watched=True 的记录，按 item_category 计数后计算熵
    返回: {user_id(int): entropy(float)}
    """
    user_category_counts: Dict[int, Dict[int, int]] = {}

    for rec in interaction_records:
        if not rec.get("watched"):
            continue
        uid_raw = rec.get("user_id")
        cat_raw = rec.get("item_category")
        try:
            uid = int(uid_raw)
            cat = int(cat_raw)
        except (ValueError, TypeError):
            continue

        if uid not in user_category_counts:
            user_category_counts[uid] = {}
        cat_counts = user_category_counts[uid]
        cat_counts[cat] = cat_counts.get(cat, 0) + 1

    user_entropy: Dict[int, float] = {}
    for uid, cat_counts in user_category_counts.items():
        if cat_counts:
            user_entropy[uid] = float(calculate_entropy(cat_counts))
        else:
            user_entropy[uid] = 0.0

    return user_entropy


def update_m_ratio_for_round(
    user_agents: List[UserAgent],
    interaction_records: List[Dict],
    s0_dict: Dict[int, float],
    round_output_dir: str,
    round_num: int,
    update_all_users: bool = False,
) -> None:
    """
    在每一轮交互结束后，更新用户的 m_ratio = s / s0，并保存本轮所有用户的 m_ratio
    
    Args:
        user_agents: 用户Agent列表
        interaction_records: 交互记录列表
        s0_dict: 用户初始熵值 s0 字典
        round_output_dir: 输出目录
        round_num: 轮次编号
        update_all_users: 是否更新所有用户（True：更新所有用户；False：只更新 51+ 用户）
    
    保存到: {round_output_dir}/round_{round_num}_m_ratio.csv
    """
    if not interaction_records:
        print(f"\n[m_ratio 更新] 第 {round_num} 轮无交互记录，跳过 m_ratio 更新")
        return

    # 计算本轮每个用户的观看熵值 s
    user_entropy_s = compute_round_entropy_from_records(interaction_records)

    records_for_save = []
    updated_count = 0

    for agent in user_agents:
        uid_raw = getattr(agent, "user_id", None)
        try:
            uid = int(uid_raw)
        except (ValueError, TypeError):
            continue

        persona = getattr(agent, "persona", {}) or {}
        age = persona.get("age", 30)
        try:
            age_val = float(age)
        except (ValueError, TypeError):
            age_val = 30.0

        old_m_ratio = float(persona.get("m_ratio", 0.5))

        s0 = s0_dict.get(uid, None)
        s = user_entropy_s.get(uid, 0.0)

        # 根据 update_all_users 参数决定更新策略
        if update_all_users:
            # 更新所有用户（不区分年龄）
            if s0 is not None and s0 > 0:
                new_m_ratio = float(s / s0)
                persona["m_ratio"] = new_m_ratio
                agent.persona = persona
                updated_count += 1
            else:
                new_m_ratio = old_m_ratio
        else:
            # 只更新 51+ 用户（500_v2 数据集逻辑）
            if age_val >= 51 and s0 is not None and s0 > 0:
                new_m_ratio = float(s / s0)
                persona["m_ratio"] = new_m_ratio
                agent.persona = persona
                updated_count += 1
            else:
                new_m_ratio = old_m_ratio

        records_for_save.append(
            {
                "user_id": uid,
                "age": age_val,
                "s0": float(s0) if s0 is not None else np.nan,
                "s": float(s),
                "m_ratio": float(new_m_ratio),
                "round": round_num,
            }
        )

    # 保存当前轮次所有用户的 m_ratio
    try:
        m_ratio_df = pd.DataFrame(records_for_save)
        out_path = os.path.join(round_output_dir, f"round_{round_num}_m_ratio.csv")
        m_ratio_df.to_csv(out_path, index=False, encoding="utf-8-sig")
        if update_all_users:
            print(
                f"\n[m_ratio 更新] 第 {round_num} 轮已为 {updated_count} 个用户更新 m_ratio，"
                f"并保存所有 {len(records_for_save)} 个用户的 m_ratio 到: {out_path}"
            )
        else:
            print(
                f"\n[m_ratio 更新] 第 {round_num} 轮已为 {updated_count} 个 51+ 用户更新 m_ratio，"
                f"并保存所有 {len(records_for_save)} 个用户的 m_ratio 到: {out_path}"
            )
    except Exception as e:
        print(f"\n[m_ratio 更新警告] 第 {round_num} 轮保存 m_ratio 失败: {e}")


def restore_user_memories_from_history(
    user_agents: List[UserAgent],
    round_output_dir: str,
    resume_from_round: int
) -> None:
    """
    从历史交互记录中恢复用户记忆（用于断点重续）
    
    重构以下记忆：
    - _category_total_watch_time: 所有轮次的类别累计观看时长
    - _seq_watch_history: 最近3个seq的观看历史（每个轮次是一个seq）
    
    Args:
        user_agents: 用户Agent列表
        round_output_dir: 结果目录路径
        resume_from_round: 从哪个轮次恢复（读取1到resume_from_round的交互记录）
    """
    print(f"\n[断点重续] 从历史交互记录恢复用户记忆...")
    print(f"  读取轮次: 1 到 {resume_from_round}")
    
    # 创建用户ID到Agent的映射（支持多种ID格式）
    user_agent_map = {}
    for agent in user_agents:
        uid = agent.user_id
        user_agent_map[uid] = agent
        user_agent_map[str(uid)] = agent
        try:
            user_agent_map[int(uid)] = agent
        except (ValueError, TypeError):
            pass
    
    # 存储每个用户的记忆数据
    user_memories = {}  # {user_id: {'category_total_watch_time': {}, 'seq_history': []}}
    
    # 读取从第1轮到resume_from_round的所有交互记录
    for round_num in range(1, resume_from_round + 1):
        interaction_file = os.path.join(round_output_dir, f"round_{round_num}_interactions.csv")
        
        if not os.path.exists(interaction_file):
            print(f"  警告: 第 {round_num} 轮交互记录不存在: {interaction_file}")
            continue
        
        try:
            df = pd.read_csv(interaction_file, encoding='utf-8-sig')
            
            # 只处理观看过的记录（watched=True 或 watch_time > 0）
            # 检查列是否存在，如果不存在则使用默认值
            watched_condition = pd.Series([False] * len(df))
            if 'watched' in df.columns:
                watched_condition = df['watched'] == True
            
            watch_time_condition = pd.Series([False] * len(df))
            if 'watch_time' in df.columns:
                watch_time_condition = df['watch_time'] > 0
            
            watched_df = df[watched_condition | watch_time_condition].copy()
            
            if len(watched_df) == 0:
                continue
            
            # 按用户分组处理
            for user_id_raw, user_records in watched_df.groupby('user_id'):
                # 标准化用户ID（支持多种格式）
                try:
                    user_id = int(float(user_id_raw))
                except (ValueError, TypeError):
                    user_id = user_id_raw
                
                # 检查该用户是否在当前Agent列表中
                agent = None
                if user_id in user_agent_map:
                    agent = user_agent_map[user_id]
                elif str(user_id) in user_agent_map:
                    agent = user_agent_map[str(user_id)]
                else:
                    continue  # 该用户不在当前Agent列表中，跳过
                
                # 初始化用户记忆（如果还没有）
                if user_id not in user_memories:
                    user_memories[user_id] = {
                        'category_total_watch_time': {},
                        'seq_history': []
                    }
                
                # 计算当前轮次（seq）的类别观看时长
                seq_category_watch_time = {}
                for _, record in user_records.iterrows():
                    category_raw = record.get('item_category')
                    watch_time_raw = record.get('watch_time', 0)
                    
                    try:
                        category = int(float(category_raw))
                        watch_time = float(watch_time_raw)
                        
                        if watch_time > 0:
                            # 累计到总观看时长
                            user_memories[user_id]['category_total_watch_time'][category] = \
                                user_memories[user_id]['category_total_watch_time'].get(category, 0.0) + watch_time
                            
                            # 累计到当前seq的观看时长
                            seq_category_watch_time[category] = \
                                seq_category_watch_time.get(category, 0.0) + watch_time
                    except (ValueError, TypeError):
                        continue
                
                # 保存当前seq的观看历史
                if len(seq_category_watch_time) > 0:
                    seq_data = {
                        'seq_id': round_num,  # 使用轮次编号作为seq_id
                        'category_watch_time': seq_category_watch_time
                    }
                    user_memories[user_id]['seq_history'].append(seq_data)
        
        except Exception as e:
            print(f"  警告: 读取第 {round_num} 轮交互记录失败: {e}")
            continue
    
    # 将恢复的记忆应用到UserAgent
    restored_count = 0
    for user_id, memories in user_memories.items():
        agent = None
        if user_id in user_agent_map:
            agent = user_agent_map[user_id]
        elif str(user_id) in user_agent_map:
            agent = user_agent_map[str(user_id)]
        
        if agent is None:
            continue
        
        # 设置类别累计观看时长
        agent._category_total_watch_time = memories['category_total_watch_time'].copy()
        
        # 设置seq观看历史（只保留最近3个seq）
        seq_history = memories['seq_history']
        seq_history.sort(key=lambda x: x['seq_id'], reverse=True)  # 按seq_id降序排序
        agent._seq_watch_history = seq_history[:3]  # 只保留最近3个
        
        restored_count += 1
    
    print(f"  [OK] 已为 {restored_count} 个用户恢复记忆")
    if restored_count > 0:
        # 统计恢复的记忆信息
        total_categories = sum(len(m['category_total_watch_time']) for m in user_memories.values())
        total_seqs = sum(len(m['seq_history']) for m in user_memories.values())
        print(f"    恢复的类别累计观看时长记录: {total_categories} 条")
        print(f"    恢复的seq观看历史记录: {total_seqs} 条（每个用户最多3个seq）")


def add_m_ratio_to_personas(personas: List[Dict], m_ratio_dict: Dict[int, float]) -> List[Dict]:
    """
    将m_ratio值添加到personas中
    
    Args:
        personas: personas列表
        m_ratio_dict: user_id -> m_ratio 的字典
    
    Returns:
        更新后的personas列表
    """
    updated_count = 0
    for persona in personas:
        # 处理user_id可能是字符串或整数的情况
        user_id_raw = persona.get('user_id', 0)
        try:
            user_id = int(user_id_raw)
        except (ValueError, TypeError):
            # 如果无法转换为整数，跳过
            persona['m_ratio'] = 0.5
            continue
        
        if user_id in m_ratio_dict:
            persona['m_ratio'] = m_ratio_dict[user_id]
            updated_count += 1
        else:
            # 如果找不到，使用默认值0.5
            persona['m_ratio'] = 0.5
    
    if updated_count > 0:
        print(f"  为 {updated_count}/{len(personas)} 个用户添加了m_ratio值")
    else:
        print(f"  警告: 未找到匹配的m_ratio值，所有用户将使用默认值0.5")
    
    return personas


def load_recommender(model_path: str, gpu_id: Optional[int] = None) -> DINRecommender:
    """
    加载训练好的DIN推荐模型
    
    Args:
        model_path: 模型路径（基础路径，不含后缀）
        gpu_id: 指定的GPU设备ID（0, 1, 2, 3等），None表示使用默认（cuda:0）
    
    Returns:
        加载的推荐器
    """
    import torch
    if gpu_id is not None and torch.cuda.is_available():
        if gpu_id < 0 or gpu_id >= torch.cuda.device_count():
            print(f"警告: 指定的GPU {gpu_id} 无效，可用GPU数量: {torch.cuda.device_count()}")
            print(f"将使用默认GPU: cuda:0")
            device = torch.device("cuda:0")
        else:
            device = torch.device(f"cuda:{gpu_id}")
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    
    print(f"\n加载推荐模型: {model_path}")
    print(f"使用设备: {device}")
    recommender = DINRecommender(
        embedding_dim=DIN_CONFIG['embedding_dim'],
        hidden_units=DIN_CONFIG['hidden_units'],
        learning_rate=DIN_CONFIG['learning_rate'],
        batch_size=DIN_CONFIG['batch_size'],
        n_epochs=DIN_CONFIG['n_epochs'],
        max_history_len=DIN_CONFIG['max_history_len'],
        device=device
    )
    recommender.load(model_path)
    return recommender


def save_recommender(recommender: DINRecommender, model_path: str):
    """
    保存推荐模型
    
    Args:
        recommender: 推荐器
        model_path: 保存路径（基础路径，不含后缀）
    """
    print(f"\n保存推荐模型: {model_path}")
    recommender.save(model_path, save_format='csv')


def get_batch_simulator_class(batch_version: int = 0, use_all: bool = False):
    """
    根据版本号动态导入对应的 BatchInteractionSimulator 类
    
    Args:
        batch_version: 版本号（0, 1, 2, 3, 4, 5, 6, 7）
        use_all: 是否使用_all版本（去除年龄区分，所有用户都使用对应重排逻辑）
    
    Returns:
        对应的 BatchInteractionSimulator 类
    """
    if batch_version not in [0, 1, 2, 3, 4, 5, 6, 7]:
        raise ValueError(f"batch_version 必须是 0, 1, 2, 3, 4, 5, 6 或 7，当前值: {batch_version}")
    
    if use_all and batch_version in [1, 2, 3]:
        # 使用_all版本（去除年龄区分）
        module_name = f"interaction.interaction_simulator_batch{batch_version}_all"
    else:
        # 使用普通版本（有年龄区分或版本4/5的特殊逻辑）
        module_name = f"interaction.interaction_simulator_batch{batch_version}"
    
    class_name = f"BatchInteractionSimulator{batch_version}"
    
    try:
        module = importlib.import_module(module_name)
        simulator_class = getattr(module, class_name)
        return simulator_class
    except (ImportError, AttributeError) as e:
        raise ImportError(f"无法导入 {module_name}.{class_name}: {e}")


def create_mem0_config(use_mem0: bool = True) -> Optional[Dict]:
    """
    创建mem0配置
    
    Args:
        use_mem0: 是否使用mem0（默认True）
    
    Returns:
        mem0配置字典，如果不使用则返回None
    """
    if not use_mem0:
        return None
    
    # 检查是否有mem0
    try:
        from mem0 import Memory
    except ImportError:
        print("提示: mem0未安装，将使用简单的内存存储。")
        print("     如果希望使用mem0持久化记忆，请安装: pip install mem0ai")
        print("     LLM配置将从recommendersys/config.py的LLM_CONFIG读取")
        return None
    
    # 尝试创建简单的mem0配置
    # 使用Chroma作为本地向量存储（不需要外部服务）
    try:
        # 创建存储目录
        mem0_storage_dir = "./mem0_storage"
        os.makedirs(mem0_storage_dir, exist_ok=True)
        
        config = {
            "vector_store": {
                "provider": "chroma",  # 使用Chroma作为向量存储（轻量级本地存储）
                "config": {
                    "collection_name": "user_agent_memories",
                    "path": mem0_storage_dir  # 本地存储路径
                }
            }
        }
        
        # 使用recommendersys/config中的LLM配置
        # LLM_CONFIG优先级：先使用LLM_CONFIG，如果没有则尝试环境变量
        api_key = LLM_CONFIG.get('api_key') or os.getenv('LLM_API_KEY') or os.getenv('OPENAI_API_KEY')
        model = LLM_CONFIG.get('model', 'gpt-3.5-turbo')
        base_url = LLM_CONFIG.get('base_url')
        
        if api_key:
            # 使用recommendersys/config中的LLM配置
            llm_config = {
                "provider": "openai",  # mem0使用openai provider，支持自定义base_url
                "config": {
                    "model": model,
                    "temperature": 0.1,
                    "api_key": api_key,
                }
            }
            
            # 如果LLM_CONFIG中有自定义base_url，添加到config中
            # mem0的openai provider支持自定义base_url（用于自定义LLM服务）
            if base_url:
                llm_config["config"]["base_url"] = base_url
            
            config["llm"] = llm_config
            
            print(f"mem0 LLM配置（来自recommendersys/config.py）:")
            print(f"  模型: {model}")
            print(f"  API Key: {api_key[:10]}..." if len(api_key) > 10 else f"  API Key: {api_key}")
            if base_url:
                print(f"  自定义base_url: {base_url}")
        else:
            print("提示: 未找到LLM API Key，mem0将仅使用向量存储（不使用LLM功能）")
        
        # 测试配置是否有效
        try:
            test_memory = Memory.from_config(config)
            print(f"mem0配置成功，使用本地存储: {mem0_storage_dir}")
            return config
        except Exception as e:
            print(f"警告: mem0配置测试失败: {e}")
            print("      将使用简单的内存存储")
            return None
            
    except Exception as e:
        print(f"警告: 创建mem0配置失败: {e}")
        print("      将使用简单的内存存储")
        return None


def create_user_agents(personas: list, n_users: Optional[int] = None, random_seed: int = 42,
                      use_mem0: bool = True, use_llm: bool = False, rules_file: Optional[str] = None) -> list:
    """
    创建用户Agent列表
    
    Args:
        personas: personas列表
        n_users: 选择的用户数量（None表示使用所有用户）
        random_seed: 随机种子
        use_mem0: 是否使用mem0记忆系统（默认True）
    
    Returns:
        用户Agent列表
    """
    # 创建mem0配置
    mem0_config = create_mem0_config(use_mem0=use_mem0)
    if mem0_config:
        print(f"使用mem0记忆系统存储用户的类别观看时长记忆")
    else:
        print(f"使用简单的内存存储（类别观看时长仅在当前会话有效）")
    
    # 如果n_users为None或大于等于personas数量，使用所有用户
    if n_users is None or n_users >= len(personas):
        selected_personas = personas
        print(f"使用所有 {len(personas)} 个用户")
    else:
        # 如果使用个性化规则，优先选择前n_users个用户（确保有规则）
        # 否则随机选择
        if rules_file:
            try:
                from agent.llm_rules.rule_registry import get_registry
                # 如果指定了规则文件，强制重新加载
                registry = get_registry(rules_file=rules_file, force_reload=True)
                # 检查是否有规则文件
                if registry.rules:
                    # 使用前n_users个用户（确保有规则）
                    selected_personas = personas[:n_users]
                    print(f"使用前 {n_users} 个用户（确保有个性化规则）")
                else:
                    # 没有规则文件，随机选择
                    np.random.seed(random_seed)
                    selected_personas = np.random.choice(personas, size=n_users, replace=False)
                    print(f"随机选择了 {n_users} 个用户")
            except Exception as e:
                # 如果导入失败，使用前n_users个用户（更安全）
                print(f"警告: 加载规则文件失败: {e}")
                selected_personas = personas[:n_users]
                print(f"使用前 {n_users} 个用户")
        else:
            # 没有指定规则文件，随机选择
            np.random.seed(random_seed)
            selected_personas = np.random.choice(personas, size=n_users, replace=False)
            print(f"随机选择了 {n_users} 个用户（未指定规则文件）")
    
    user_agents = []
    # 从LLM_CONFIG获取LLM配置（用于LLM决策）
    llm_api_key = LLM_CONFIG.get('api_key') or os.getenv('LLM_API_KEY')
    llm_model = LLM_CONFIG.get('model', 'deepseek-chat')
    llm_base_url = LLM_CONFIG.get('base_url', 'https://api.deepseek.com')
    
    # 如果指定了规则文件，在创建UserAgent时传入
    rule_registry = None
    if rules_file:
        try:
            from agent.llm_rules.rule_registry import get_registry
            rule_registry = get_registry(rules_file=rules_file, force_reload=True)
        except Exception as e:
            print(f"警告: 无法加载规则文件 {rules_file}: {e}")
    
    for i, persona in enumerate(selected_personas):
        agent = UserAgent(
            persona, 
            random_seed=random_seed + i,
            mem0_config=mem0_config,  # 传入mem0配置（用于记忆系统）
            use_llm=use_llm,  # 是否使用LLM决策
            llm_api_key=llm_api_key,
            llm_model=llm_model,
            llm_base_url=llm_base_url,
            rule_registry=rule_registry  # 传入规则注册表
        )
        user_agents.append(agent)
    
    return user_agents


def main(args=None):
    """主函数"""
    # 解析命令行参数
    if args is None:
        parser = argparse.ArgumentParser(description='模拟用户与推荐系统交互流程')
        
        # 数据路径参数
        parser.add_argument('--personas_path', type=str, 
                           default='data/data_100users/user_personas_100users.json',
                           help='用户personas JSON文件路径（默认：data/data_100users/user_personas_100users.json）')
        parser.add_argument('--items_path', type=str,
                           default='data/merge/items_10k.csv',
                           help='物品数据CSV文件路径')
        parser.add_argument('--initial_model_path', type=str,
                           default='recommendersys/din_model_watch_time',
                           help='初始训练好的模型路径')
        
        # 用户和交互参数
        parser.add_argument('--n_users', type=int, default=None,
                           help='参与交互的用户数量（None表示使用所有用户，默认：小规模测试时建议5-10）')
        parser.add_argument('--target_watch_time', type=float, default=300.0,
                           help='每轮目标观看时长（分钟），默认300分钟（5小时）')
        parser.add_argument('--n_rounds', type=int, default=4,
                           help='总共进行的轮数，默认4轮')
        parser.add_argument('--n_recommendations_per_round', type=int, default=10,
                           help='每轮推荐的物品数量，默认10')
        
        # 训练参数
        parser.add_argument('--incremental_epochs', type=int, default=3,
                           help='增量训练的轮数，默认3轮')
        parser.add_argument('--incremental_lr', type=float, default=0.0005,
                           help='增量训练的学习率，默认0.0005')
        parser.add_argument('--reduce_params', action='store_true', default=True,
                           help='是否减小模型参数以节省时间（默认True）')
        parser.add_argument('--no_reduce_params', dest='reduce_params', action='store_false',
                           help='不减小模型参数（保持原参数）')
        parser.add_argument('--batch_size_incremental', type=int, default=64,
                           help='增量训练的批次大小，默认64')
        
        # 并行参数
        parser.add_argument('--use_parallel', action='store_true', default=False,
                           help='是否使用多进程并行处理（默认False，使用批量推荐）')
        parser.add_argument('--no_parallel', dest='use_parallel', action='store_false',
                           help='不使用多进程并行处理')
        parser.add_argument('--use_batch', action='store_true', default=True,
                           help='是否使用批量推荐（默认True，大幅提升性能）')
        parser.add_argument('--no_batch', dest='use_batch', action='store_false',
                           help='不使用批量推荐（使用逐个用户推荐）')
        parser.add_argument('--n_workers', type=int, default=64,
                           help='并行工作进程数，默认64（匹配GPU支持的64个工作进程）')
        parser.add_argument('--batch_size', type=int, default=1000,
                           help='批量推荐时的批次大小（一次处理多少个用户），默认1000')
        
        # mem0配置参数
        parser.add_argument('--use_mem0', action='store_true', default=False,
                           help='是否使用mem0记忆系统（默认False，使用简单内存存储）')
        
        # LLM决策参数
        parser.add_argument('--use_llm', action='store_true', default=False,
                           help='是否使用LLM进行决策（默认False，使用规则式决策）')
        
        # 输出参数
        parser.add_argument('--output_dir', type=str, default='interaction_results',
                           help='输出结果目录，默认interaction_results')
        
        # GPU设备参数
        parser.add_argument('--gpu', type=int, default=None,
                           help='指定使用的GPU设备ID（0, 1, 2, 3等），默认None表示使用cuda:0')
        
        # 个性化规则文件参数
        parser.add_argument('--rules_file', type=str, default=None,
                           help='个性化规则文件路径（默认: agent/llm_rules/personalized_rules.json）')
        
        # BatchInteractionSimulator版本选择参数
        parser.add_argument('--batch_version', type=int, default=0, choices=[0, 1, 2, 3, 4, 5, 6, 7],
                           help='选择BatchInteractionSimulator版本（0, 1, 2, 3, 4, 5, 6, 7），默认0')
        
        # 是否使用_all版本（去除年龄区分）
        parser.add_argument('--all', action='store_true',
                           help='使用_all版本（去除年龄区分，所有用户都使用对应的batch1/2/3重排逻辑）')
        
        # 断点重续参数
        parser.add_argument('--resume_from_round', type=int, default=None,
                           help='从指定轮次恢复运行（例如：--resume_from_round 9 表示从第9轮恢复，将运行第10轮及之后）')
        parser.add_argument('--resume_from_dir', type=str, default=None,
                           help='断点重续的结果目录路径（例如：interaction_results/simulation_20260129_174220）')
        
        args = parser.parse_args()
    
    print("="*100)
    print("模拟用户与推荐系统交互流程")
    print("="*100)
    
    # 检查是否需要从某个轮次恢复
    resume_from_round = args.resume_from_round
    resume_from_dir = args.resume_from_dir
    
    if resume_from_round is not None and resume_from_dir is not None:
        print("\n" + "="*100)
        print(f"[断点重续] 从第 {resume_from_round} 轮恢复运行")
        print("="*100)
        print(f"  结果目录: {resume_from_dir}")
        
        # 检查目录是否存在
        if not os.path.exists(resume_from_dir):
            print(f"\n[ERROR] 错误: 指定的结果目录不存在: {resume_from_dir}")
            return
        
        # 检查指定轮次的模型文件是否存在
        model_path = os.path.join(resume_from_dir, f"round_{resume_from_round}_model")
        model_file = os.path.join(resume_from_dir, f"round_{resume_from_round}_model_model.pt")
        if not os.path.exists(model_file):
            print(f"\n[ERROR] 错误: 第 {resume_from_round} 轮的模型文件不存在: {model_file}")
            print(f"  请检查 --resume_from_round 参数是否正确")
            return
        
        print(f"  将从第 {resume_from_round + 1} 轮开始运行")
        is_resume = True
    else:
        is_resume = False
        if resume_from_round is not None or resume_from_dir is not None:
            print(f"\n[WARNING] 警告: 断点重续需要同时指定 --resume_from_round 和 --resume_from_dir")
            print(f"  将按正常流程运行（创建新的输出目录）")
    
    # 如果是小规模测试且未指定n_users，自动设置为5
    if args.n_users is None:
        print("\n提示: 未指定用户数量，将使用所有用户。")
        print("      如需小规模测试，请使用 --n_users 5 或 --n_users 10")
        use_all = True
    else:
        use_all = False
    
    # 配置参数
    config = {
        'personas_path': args.personas_path,
        'items_path': args.items_path,
        'initial_model_path': args.initial_model_path,
        'n_users': args.n_users if not use_all else None,  # None表示使用所有用户
        'target_watch_time': args.target_watch_time,
        'n_rounds': args.n_rounds,
        'n_recommendations_per_round': args.n_recommendations_per_round,
        'incremental_epochs': args.incremental_epochs,
        'incremental_lr': args.incremental_lr,
        'reduce_params': args.reduce_params,
        'output_dir': args.output_dir,
        'use_parallel': args.use_parallel,
        'use_batch': getattr(args, 'use_batch', True),
        'n_workers': args.n_workers,
        'batch_size': getattr(args, 'batch_size', 1000),
        'batch_size_incremental': args.batch_size_incremental,
        'use_mem0': args.use_mem0,
        'use_llm': args.use_llm,
        'rules_file': args.rules_file,  # 添加规则文件路径
        'gpu_id': args.gpu,
        'batch_version': args.batch_version,  # 添加batch版本选择
        'use_all': getattr(args, 'all', False)  # 是否使用_all版本
    }
    
    # 简要打印关键信息（不再逐项展开全部配置）
    print("\n配置参数（简要）:")
    print(f"  用户数量: {config['n_users'] if config['n_users'] is not None else '全部用户'}")
    print(f"  交互轮数: {config['n_rounds']}")
    print(f"  目标观看时长: {config['target_watch_time']} 分钟/用户")
    print(f"  批量推荐: {'启用' if config.get('use_batch', True) else '禁用'}")
    if config.get('use_batch', True):
        print(f"  Batch版本: {config.get('batch_version', 0)}")
    print(f"  并行处理: {'启用' if config.get('use_parallel', False) else '禁用'}")
    
    # 创建输出目录或使用恢复目录
    if is_resume:
        # 使用指定的恢复目录
        round_output_dir = resume_from_dir
        print(f"\n[断点重续] 使用现有输出目录: {round_output_dir}")
        
        # 从恢复轮次的交互记录中提取用户列表（确保一致性）
        interactions_file = os.path.join(round_output_dir, f"round_{resume_from_round}_interactions.csv")
        user_ids_from_history = set()
        if os.path.exists(interactions_file):
            try:
                print(f"\n[断点重续] 从第 {resume_from_round} 轮交互记录中提取用户列表...")
                interactions_df = pd.read_csv(interactions_file, nrows=1000)  # 只读取前1000行来获取用户ID列
                if 'user_id' in interactions_df.columns:
                    # 重新读取完整文件获取所有用户ID
                    interactions_df = pd.read_csv(interactions_file, usecols=['user_id'])
                    user_ids_from_history = set(interactions_df['user_id'].unique())
                    print(f"  从交互记录中提取到 {len(user_ids_from_history)} 个用户")
                else:
                    print(f"  警告: 交互记录中未找到 'user_id' 列，将使用所有用户")
            except Exception as e:
                print(f"  警告: 读取交互记录失败: {e}，将使用所有用户")
        else:
            print(f"  警告: 交互记录文件不存在: {interactions_file}，将使用所有用户")
        
        # 检查是否有失败用户列表（第一轮可能过滤了失败用户）
        failed_users_file = os.path.join(round_output_dir, "round_1_failed_users.json")
        failed_user_ids = set()
        if os.path.exists(failed_users_file):
            try:
                with open(failed_users_file, 'r', encoding='utf-8') as f:
                    failed_user_ids = set(json.load(f))
                print(f"  从 round_1_failed_users.json 中加载了 {len(failed_user_ids)} 个失败用户（将被排除）")
            except Exception as e:
                print(f"  警告: 读取失败用户列表失败: {e}")
    else:
        # 正常流程：创建新的输出目录
        os.makedirs(config['output_dir'], exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        round_output_dir = os.path.join(config['output_dir'], f"simulation_{timestamp}")
        os.makedirs(round_output_dir, exist_ok=True)
        user_ids_from_history = set()
        failed_user_ids = set()
    
    # 1. 加载数据
    print("\n[1/7] 加载数据...")
    personas = load_personas(config['personas_path'])
    print(f"  加载了 {len(personas)} 个用户personas")
    
    # 根据 personas_path 判断数据集类型，并加载初始 m_ratio
    personas_path_norm = os.path.normpath(config['personas_path'])
    use_dynamic_m_ratio_500v2 = False
    use_dynamic_m_ratio_10000users = False
    s0_dict: Dict[int, float] = {}

    m_ratio_csv_path = None
    # 500_v2 数据集：使用指定的 500_v2 m_ratio 文件，并在后续轮次中动态更新
    if "data_500_v2" in personas_path_norm:
        m_ratio_csv_path = os.path.join(project_root, 'data', 'data_500_v2', 'm_ratio_round_10_500v2_500sim.csv')
        use_dynamic_m_ratio_500v2 = True
    # 10000users 数据集：使用指定的 10000users m_ratio 文件，并在后续轮次中动态更新
    elif "data_10000users" in personas_path_norm:
        m_ratio_csv_path = os.path.join(project_root, 'interaction_results', 'simulation_20260129_174220_1w_ver0', 'analyse', 'm_ratio_round_10.csv')
        use_dynamic_m_ratio_10000users = True

    if m_ratio_csv_path and os.path.exists(m_ratio_csv_path):
        print(f"  加载m_ratio值: {m_ratio_csv_path}")
        m_ratio_dict = load_m_ratio_from_csv(m_ratio_csv_path)
        personas = add_m_ratio_to_personas(personas, m_ratio_dict)
    else:
        print(f"  提示: m_ratio文件不存在，将使用默认值0.5")
        # 为所有personas添加默认m_ratio值
        for persona in personas:
            persona['m_ratio'] = 0.5

    # 如果是 500_v2 数据集，预先计算每个用户 seq0 的熵值 s0，供后续各轮更新 m_ratio 使用
    if use_dynamic_m_ratio_500v2:
        ground_truth_file = os.path.join(project_root, "data", "data_500_v2", "500_v2.csv")
        s0_dict = load_seq0_entropy_dict(ground_truth_file)
    # 如果是 10000users 数据集，预先计算每个用户 seq0 的熵值 s0，供后续各轮更新 m_ratio 使用
    elif use_dynamic_m_ratio_10000users:
        ground_truth_file = os.path.join(project_root, "data", "data_10000users", "sampled_users_10000.csv")
        s0_dict = load_seq0_entropy_dict(ground_truth_file)
    
    items_df = pd.read_csv(config['items_path'], encoding='utf-8-sig')
    print(f"  加载了 {len(items_df)} 个物品")
    
    # 2. 创建用户Agents
    if config.get('n_users') is None or config['n_users'] >= len(personas):
        print(f"\n[2/7] 创建所有 {len(personas)} 个用户Agents...")
    else:
        print(f"\n[2/7] 创建 {config['n_users']} 个用户Agents...")
    user_agents = create_user_agents(
        personas, 
        n_users=config.get('n_users'),
        use_mem0=config.get('use_mem0', False),
        use_llm=config.get('use_llm', False),
        rules_file=config.get('rules_file')
    )
    print(f"  创建完成，共 {len(user_agents)} 个用户Agent")

    # 记录完整用户列表（用于年龄映射、旧结果过滤等）
    all_user_agents = list(user_agents)
    
    # 如果是从断点恢复，过滤用户列表以确保一致性
    if is_resume:
        original_user_count = len(user_agents)
        if user_ids_from_history:
            # 创建用户ID的多种表示形式集合（处理类型不一致问题）
            # 同时支持字符串和整数形式的用户ID
            user_ids_from_history_normalized = set()
            for uid in user_ids_from_history:
                user_ids_from_history_normalized.add(uid)
                user_ids_from_history_normalized.add(str(uid))
                user_ids_from_history_normalized.add(int(uid) if isinstance(uid, (str, float)) and str(uid).isdigit() else uid)
            
            # 只保留在历史记录中的用户（支持多种ID格式匹配）
            filtered_agents = []
            for agent in user_agents:
                agent_id = agent.user_id
                # 尝试多种匹配方式
                if (agent_id in user_ids_from_history_normalized or
                    str(agent_id) in user_ids_from_history_normalized or
                    (isinstance(agent_id, (int, float)) and int(agent_id) in user_ids_from_history_normalized)):
                    filtered_agents.append(agent)
            
            user_agents = filtered_agents
            print(f"\n[断点重续] 根据历史记录过滤用户: {original_user_count} -> {len(user_agents)} 个用户")
            
            # 如果过滤后用户数量为0，尝试更宽松的匹配
            if len(user_agents) == 0 and original_user_count > 0:
                print(f"  警告: 严格匹配失败，尝试类型转换匹配...")
                # 重新创建用户Agent列表（因为之前被过滤空了）
                all_user_agents = create_user_agents(
                    personas, 
                    n_users=config.get('n_users'),
                    use_mem0=config.get('use_mem0', False),
                    use_llm=config.get('use_llm', False),
                    rules_file=config.get('rules_file')
                )
                
                if len(all_user_agents) > 0:
                    # 尝试将历史记录中的用户ID转换为与agent.user_id相同的类型
                    agent_sample_id = all_user_agents[0].user_id
                    target_type = type(agent_sample_id)
                    
                    # 创建转换后的用户ID集合
                    user_ids_converted = set()
                    for uid in user_ids_from_history:
                        try:
                            if target_type == str:
                                user_ids_converted.add(str(uid))
                            elif target_type == int:
                                user_ids_converted.add(int(float(uid)))
                            else:
                                user_ids_converted.add(uid)
                        except (ValueError, TypeError):
                            pass
                    
                    # 重新匹配
                    user_agents = [agent for agent in all_user_agents 
                                  if (agent.user_id in user_ids_converted or 
                                      str(agent.user_id) in user_ids_converted or
                                      (isinstance(agent.user_id, (int, float)) and int(agent.user_id) in user_ids_converted))]
                    print(f"  类型转换匹配后: {len(user_agents)} 个用户")
        
        # 排除失败用户（同样支持多种ID格式）
        if failed_user_ids:
            failed_user_ids_normalized = set()
            for uid in failed_user_ids:
                failed_user_ids_normalized.add(uid)
                failed_user_ids_normalized.add(str(uid))
                failed_user_ids_normalized.add(int(uid) if isinstance(uid, (str, float)) and str(uid).isdigit() else uid)
            
            original_filtered_count = len(user_agents)
            user_agents = [agent for agent in user_agents 
                          if agent.user_id not in failed_user_ids_normalized 
                          and str(agent.user_id) not in failed_user_ids_normalized
                          and (not isinstance(agent.user_id, (int, float)) or int(agent.user_id) not in failed_user_ids_normalized)]
            print(f"  排除失败用户后: {original_filtered_count} -> {len(user_agents)} 个用户")
        
        # 检查用户列表是否为空
        if len(user_agents) == 0:
            print(f"\n[ERROR] 错误: 断点重续后用户列表为空！")
            print(f"  可能的原因：")
            print(f"    1. 历史记录中的用户ID与当前personas中的用户ID不匹配")
            print(f"    2. 所有用户都被标记为失败用户")
            print(f"    3. 用户ID类型不一致（字符串 vs 整数）")
            print(f"\n  调试信息：")
            if user_ids_from_history:
                sample_history_ids = list(user_ids_from_history)[:5]
                print(f"    历史记录中的用户ID示例（前5个）: {sample_history_ids}")
            if len(create_user_agents(personas, n_users=config.get('n_users'), use_mem0=False, use_llm=False, rules_file=None)) > 0:
                sample_agent_ids = [agent.user_id for agent in create_user_agents(personas, n_users=min(5, len(personas)), use_mem0=False, use_llm=False, rules_file=None)]
                print(f"    当前personas中的用户ID示例（前5个）: {sample_agent_ids}")
            print(f"\n  建议：")
            print(f"    - 检查 --personas_path 是否与原始运行一致")
            print(f"    - 检查交互记录文件中的用户ID格式")
            print(f"    - 尝试不使用 --resume_from_round，从头开始运行")
            return
    
    # 为后续按年龄划分做准备（基于 personas 中的 age 字段）
    age_map: Dict[int, float] = {}
    for agent in all_user_agents:
        persona = getattr(agent, "persona", {}) or {}
        age = persona.get("age", 30)
        try:
            age_val = float(age)
        except (ValueError, TypeError):
            age_val = 30.0
        try:
            uid = int(agent.user_id)
        except (ValueError, TypeError):
            continue
        age_map[uid] = age_val

    # 如果使用 500_v2 且希望仅模拟 51+ 用户，则预先划分用户
    older_user_agents: List[UserAgent] = []
    younger_user_agents: List[UserAgent] = []
    if use_dynamic_m_ratio_500v2:
        for agent in all_user_agents:
            try:
                uid = int(agent.user_id)
            except (ValueError, TypeError):
                continue
            age_val = age_map.get(uid, 30.0)
            if age_val >= 51:
                older_user_agents.append(agent)
            else:
                younger_user_agents.append(agent)
        print(f"\n[用户划分] 51岁以下用户: {len(younger_user_agents)} 个, 51岁及以上用户: {len(older_user_agents)} 个")
        # 后续只对 older_user_agents 进行模拟
    elif use_dynamic_m_ratio_10000users:
        # 10000users 数据集：按年龄划分，只模拟 51+ 用户（与 500_v2 保持一致）
        for agent in all_user_agents:
            try:
                uid = int(agent.user_id)
            except (ValueError, TypeError):
                continue
            age_val = age_map.get(uid, 30.0)
            if age_val >= 51:
                older_user_agents.append(agent)
            else:
                younger_user_agents.append(agent)
        print(f"\n[用户划分] 51岁以下用户: {len(younger_user_agents)} 个, 51岁及以上用户: {len(older_user_agents)} 个")
        # 后续只对 older_user_agents 进行模拟
    else:
        older_user_agents = list(all_user_agents)
        younger_user_agents = []

    # 3. 加载推荐模型
    if is_resume:
        print(f"\n[3/7] 加载第 {resume_from_round} 轮的模型...")
        model_path = os.path.join(round_output_dir, f"round_{resume_from_round}_model")
    else:
        print("\n[3/7] 加载初始推荐模型...")
        model_path = config['initial_model_path']
    
    try:
        recommender = load_recommender(model_path, gpu_id=args.gpu)
        print("  模型加载成功")
        
        # 检查模型的物品数量是否与交互物品列表匹配
        model_items_count = recommender.n_items
        interaction_items_count = len(items_df)
        print(f"  模型中的物品数量: {model_items_count}")
        print(f"  交互物品列表数量: {interaction_items_count}")
        
        if model_items_count < interaction_items_count:
            print(f"\n  [WARNING] 警告: 模型的物品数量({model_items_count})少于交互物品列表({interaction_items_count})")
            print(f"  这可能导致推荐时物品不足。")
            print(f"  建议: 使用包含所有物品的训练数据重新训练模型。")
            print(f"  命令示例: python recommendersys/train_din.py --items_path {config['items_path']} --save_model --save_path {config['initial_model_path']}")
            
            # 过滤交互物品列表，只保留模型已知的物品
            model_item_ids = set(recommender.item_index_map.keys())
            items_df_filtered = items_df[items_df['pid'].isin(model_item_ids)].copy()
            original_count = len(items_df)
            items_df = items_df_filtered
            print(f"\n  已过滤交互物品列表: {original_count} -> {len(items_df)} (只保留模型已知的物品)")
            
            if len(items_df) == 0:
                print(f"\n  [ERROR] 错误: 过滤后没有可用的物品！请重新训练模型。")
                return
        elif model_items_count > interaction_items_count:
            print(f"\n  [INFO] 提示: 模型的物品数量({model_items_count})多于交互物品列表({interaction_items_count})")
            print(f"  这是正常的，推荐时将只使用交互物品列表中的物品。")
        
    except Exception as e:
        print(f"  错误: 无法加载模型: {e}")
        print("  请先训练初始模型（运行 recommendersys/train_din.py）")
        return
    
    # 4. 运行多轮交互
    all_results = []
    simulation_start_time = time.time()
    round_times = []  # 记录每轮耗时，用于估算剩余时间
    
    # 打印总体配置和估算时间
    print("\n" + "="*100)
    print("[开始模拟交互]")
    print("="*100)
    total_users = config.get('n_users') if config.get('n_users') else len(personas)
    print(f"[配置概览]")
    print(f"  用户数量: {total_users}")
    print(f"  交互轮数: {config['n_rounds']}")
    print(f"  每轮推荐数: {config['n_recommendations_per_round']}")
    print(f"  目标观看时长: {config['target_watch_time']} 分钟/用户")
    if config.get('use_parallel'):
        print(f"  并行模式: [OK] 启用 ({config.get('n_workers', 64)} 个工作进程)")
    elif config.get('use_batch'):
        batch_version = config.get('batch_version', 0)
        print(f"  批量模式: [OK] 启用 (版本: {batch_version}, 批次大小: {config.get('batch_size', 1000)})")
    else:
        print(f"  串行模式: [WARNING] 未启用并行/批量，可能较慢")
    if config.get('use_llm'):
        print(f"  LLM决策: [OK] 启用")
        print(f"    [WARNING] 注意: 使用LLM会显著增加运行时间")
        print(f"    预估: 100用户×10轮 ≈ 30分钟-2小时（并行20）")
    else:
        print(f"  LLM决策: [OFF] 未启用（使用规则式决策）")
    
    # 估算总时间（粗略估计）
    if config.get('use_llm'):
        # LLM模式下，每用户每轮大约需要调用13次LLM（10次点击+3次观看）
        llm_calls_per_user_per_round = 13
        total_llm_calls = total_users * config['n_rounds'] * llm_calls_per_user_per_round
        avg_llm_time = 2.5  # 平均每次LLM调用2.5秒
        if config.get('use_parallel'):
            workers = config.get('n_workers', 20)
            estimated_time = (total_llm_calls * avg_llm_time) / workers / 60  # 分钟
            print(f"\n[预估运行时间] {estimated_time:.1f} 分钟 ({estimated_time/60:.2f} 小时) [并行{workers}]")
        else:
            estimated_time = (total_llm_calls * avg_llm_time) / 60  # 分钟
            print(f"\n[预估运行时间] {estimated_time:.1f} 分钟 ({estimated_time/60:.2f} 小时) [串行]")
    else:
        # 规则模式下，估计每用户每轮5-10秒
        estimated_time_per_user_per_round = 7  # 秒
        if config.get('use_parallel'):
            workers = config.get('n_workers', 20)
            estimated_time = (total_users * config['n_rounds'] * estimated_time_per_user_per_round) / workers / 60
            print(f"\n[预估运行时间] {estimated_time:.1f} 分钟 [并行{workers}]")
        else:
            estimated_time = (total_users * config['n_rounds'] * estimated_time_per_user_per_round) / 60
            print(f"\n[预估运行时间] {estimated_time:.1f} 分钟 [串行]")
    
    print(f"\n开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*100)
    
    # 确定起始轮次
    if is_resume:
        start_round = resume_from_round + 1
        print(f"\n[断点重续] 将从第 {start_round} 轮开始运行")
        # 调整总轮数：如果原本要运行10轮，从第9轮恢复，那么还需要运行第10轮
        # 但这里我们保持 n_rounds 不变，只是从 start_round 开始
        # 用户需要确保 n_rounds >= start_round
        if config['n_rounds'] < start_round:
            print(f"\n[WARNING] 警告: 指定的总轮数 ({config['n_rounds']}) 小于起始轮次 ({start_round})")
            print(f"  将只运行第 {start_round} 轮")
            end_round = start_round
        else:
            end_round = config['n_rounds']
        
        # 如果未使用mem0，从历史交互记录恢复用户记忆
        if not config.get('use_mem0', False):
            # 确定要恢复记忆的用户Agent列表
            # 如果使用特殊流程（500_v2或10000users），使用older_user_agents；否则使用user_agents
            agents_to_restore = older_user_agents if (use_dynamic_m_ratio_500v2 or use_dynamic_m_ratio_10000users) else user_agents
            restore_user_memories_from_history(
                user_agents=agents_to_restore,
                round_output_dir=round_output_dir,
                resume_from_round=resume_from_round
            )
        else:
            print(f"\n[断点重续] 使用mem0记忆系统，记忆将从mem0自动加载")
    else:
        start_round = 1
        end_round = config['n_rounds']
    
    # 预定义旧模拟结果目录（仅对当前 500_v2 和 10000users 特殊流程使用）
    base_simulation_dir_500v2 = None
    base_simulation_dir_10000users = None
    if use_dynamic_m_ratio_500v2:
        base_simulation_dir_500v2 = os.path.join(
            project_root,
            "interaction_results",
            "simulation_20260203_231841_500v2_ver0"
        )
        if not os.path.exists(base_simulation_dir_500v2):
            print(f"\n[WARNING] 指定的旧模拟结果目录不存在: {base_simulation_dir_500v2}")
            print("         将无法为 51 岁以下用户读取历史交互记录，增量训练只使用新模拟的 51+ 用户交互。")
    elif use_dynamic_m_ratio_10000users:
        base_simulation_dir_10000users = os.path.join(
            project_root,
            "interaction_results",
            "simulation_20260129_174220_1w_ver0"
        )
        if not os.path.exists(base_simulation_dir_10000users):
            print(f"\n[WARNING] 指定的旧模拟结果目录不存在: {base_simulation_dir_10000users}")
            print("         将无法读取历史交互记录，增量训练只使用新模拟的用户交互。")

    for round_num in range(start_round, end_round + 1):
        round_start_time = time.time()
        print("\n" + "="*100)
        print(f"第 {round_num}/{config['n_rounds']} 轮交互")
        print("="*100)
        
        # 计算预计剩余时间
        print(f"\n[轮次进度信息]")
        print(f"  当前轮次: {round_num}/{config['n_rounds']}")
        print(f"  完成进度: {((round_num - 1) / config['n_rounds'] * 100):.1f}%")
        
        elapsed_time = time.time() - simulation_start_time
        print(f"  已用时间: {elapsed_time / 60:.1f} 分钟 ({elapsed_time / 3600:.2f} 小时)")
        
        if len(round_times) > 0:
            avg_round_time = np.mean(round_times)
            remaining_rounds = config['n_rounds'] - round_num + 1
            estimated_remaining = avg_round_time * remaining_rounds
            print(f"  平均每轮耗时: {avg_round_time / 60:.1f} 分钟")
            print(f"  预计剩余时间: {estimated_remaining / 60:.1f} 分钟 ({estimated_remaining / 3600:.2f} 小时)")
            estimated_total = elapsed_time + estimated_remaining
            print(f"  预计总时间: {estimated_total / 60:.1f} 分钟 ({estimated_total / 3600:.2f} 小时)")
        
        # 显示当前时间
        print(f"  当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # 4.1 创建交互模拟器（批量/并行/串行）
        # 如果使用 500_v2 或 10000users 特殊流程，则使用 older_user_agents（对于 10000users，这包含所有用户）
        active_user_agents = older_user_agents if (use_dynamic_m_ratio_500v2 or use_dynamic_m_ratio_10000users) else user_agents

        if config.get('use_batch', True):
            # 优先使用批量推荐（性能最佳）
            batch_version = config.get('batch_version', 0)
            use_all = config.get('use_all', False)
            if use_all:
                print(f"\n使用批量交互模拟器版本{batch_version}_all（批量推荐，批次大小: {config.get('batch_size', 1000)}，去除年龄区分）...")
            else:
                print(f"\n使用批量交互模拟器版本{batch_version}（批量推荐，批次大小: {config.get('batch_size', 1000)}）...")
            
            # 动态导入对应的BatchInteractionSimulator类
            BatchSimulatorClass = get_batch_simulator_class(batch_version, use_all=use_all)
            simulator = BatchSimulatorClass(
                recommender=recommender,
                items_df=items_df,
                user_agents=active_user_agents,
                target_watch_time=config['target_watch_time'],
                use_parallel_decision=config.get('use_parallel_decision', config.get('use_llm', False)),  # 并行决策（可独立于LLM启用）
                n_workers=config.get('n_workers', 64),
                round_num=round_num,  # 传递当前轮次编号
                output_dir=None,  # 不再保存基础推荐列表
            )
        elif config.get('use_parallel', False) and len(user_agents) > 10:
            print(f"\n使用并行交互模拟器（{config.get('n_workers', 64)} 个工作进程）...")
            simulator = ParallelInteractionSimulator(
                recommender=recommender,
                items_df=items_df,
                user_agents=active_user_agents,
                target_watch_time=config['target_watch_time'],
                n_workers=config.get('n_workers', 64)
            )
        else:
            print(f"\n使用串行交互模拟器...")
            simulator = InteractionSimulator(
                recommender=recommender,
                items_df=items_df,
                user_agents=active_user_agents,
                target_watch_time=config['target_watch_time']
            )
        
        # 4.2 模拟用户交互
        print(f"\n开始模拟交互（目标观看时长: {config['target_watch_time']} 分钟/用户）...")
        # 根据模拟器类型调用不同的方法
        # 检查是否是BatchInteractionSimulator（任何版本）
        is_batch_simulator = False
        if config.get('use_batch', True):
            # 检查类名是否包含BatchInteractionSimulator
            class_name = simulator.__class__.__name__
            if 'BatchInteractionSimulator' in class_name:
                is_batch_simulator = True
        
        if is_batch_simulator:
            interaction_records = simulator.simulate_all_users_batch(
                n_recommendations_per_round=config['n_recommendations_per_round'],
                batch_size=config.get('batch_size', 1000)
            )
        else:
            interaction_records = simulator.simulate_all_users(
                n_recommendations_per_round=config['n_recommendations_per_round']
            )
        
        # 4.2.1 第一轮交互后处理：过滤失败用户并保存失败用户列表
        # 注意：如果是断点重续，跳过这个处理（用户列表已经过滤过了）
        if round_num == 1 and not is_resume:
            # 获取失败用户列表（仅BatchInteractionSimulator支持）
            failed_user_ids = []
            # 检查是否是BatchInteractionSimulator（任何版本）
            if config.get('use_batch', True):
                class_name = simulator.__class__.__name__
                if 'BatchInteractionSimulator' in class_name and hasattr(simulator, 'failed_users'):
                    failed_user_ids = list(simulator.failed_users)
            
            if failed_user_ids:
                print(f"\n[第一轮交互结果]")
                if use_dynamic_m_ratio_500v2 or use_dynamic_m_ratio_10000users:
                    print(f"  失败用户数量(仅 51+): {len(failed_user_ids)}")
                    print(f"  成功用户数量(51+): {len(older_user_agents) - len(failed_user_ids)}")
                else:
                    print(f"  失败用户数量: {len(failed_user_ids)}")
                    print(f"  成功用户数量: {len(user_agents) - len(failed_user_ids)}")
                
                # 保存失败用户列表
                failed_users_file = os.path.join(round_output_dir, "round_1_failed_users.json")
                with open(failed_users_file, 'w', encoding='utf-8') as f:
                    json.dump(failed_user_ids, f, ensure_ascii=False, indent=2)
                print(f"  失败用户ID列表已保存到: {failed_users_file}")
                
                # 过滤掉失败的用户
                if use_dynamic_m_ratio_500v2 or use_dynamic_m_ratio_10000users:
                    original_user_count = len(older_user_agents)
                    older_user_agents = [agent for agent in older_user_agents if agent.user_id not in failed_user_ids]
                    print(f"  已过滤失败 51+ 用户: {original_user_count} -> {len(older_user_agents)} 个用户")
                    print(f"  后续交互将只对这 {len(older_user_agents)} 个 51+ 用户进行模拟（51- 用户使用历史交互）")
                else:
                    original_user_count = len(user_agents)
                    user_agents = [agent for agent in user_agents if agent.user_id not in failed_user_ids]
                    print(f"  已过滤失败用户: {original_user_count} -> {len(user_agents)} 个用户")
                    print(f"  后续交互将只使用这 {len(user_agents)} 个成功编译并交互的用户")
            else:
                print(f"\n[第一轮交互结果]")
                if use_dynamic_m_ratio_500v2 or use_dynamic_m_ratio_10000users:
                    print(f"  成功 51+ 用户数量: {len(older_user_agents)}")
                    print(f"  所有 51+ 用户均成功编译并完成第一轮交互")
                else:
                    print(f"  成功用户数量: {len(user_agents)}")
                    print(f"  所有用户均成功编译并完成第一轮交互")
        
        # 4.3 保存交互记录
        interaction_file = os.path.join(round_output_dir, f"round_{round_num}_interactions.csv")

        # 如果使用 500_v2 或 10000users 特殊流程，需要将"新模拟的用户交互"与"旧结果中的用户交互"合并
        # 用于本轮的增量训练和交互记录保存
        merged_interaction_records = interaction_records
        if use_dynamic_m_ratio_500v2 and base_simulation_dir_500v2:
            old_round_file = os.path.join(
                base_simulation_dir_500v2,
                f"round_{round_num}_interactions.csv"
            )
            if os.path.exists(old_round_file):
                try:
                    old_df = pd.read_csv(old_round_file)
                    # 依据 age_map 过滤出 51 岁以下用户的交互记录
                    def is_under_51(uid_raw):
                        try:
                            uid_int = int(uid_raw)
                        except (ValueError, TypeError):
                            return False
                        age_val = age_map.get(uid_int, 30.0)
                        return age_val < 51.0

                    old_df_under_51 = old_df[old_df["user_id"].apply(is_under_51)].copy()
                    old_records_under_51 = old_df_under_51.to_dict("records")
                    merged_interaction_records = interaction_records + old_records_under_51
                    print(
                        f"\n[交互合并] 第 {round_num} 轮: "
                        f"新模拟 51+ 交互数 = {len(interaction_records)}, "
                        f"历史 51- 交互数 = {len(old_records_under_51)}, "
                        f"合并后总交互数 = {len(merged_interaction_records)}"
                    )
                except Exception as e:
                    print(f"\n[交互合并警告] 读取旧交互记录失败 ({old_round_file}): {e}")
                    print("  本轮增量训练仅使用新模拟的 51+ 用户交互记录。")
                    merged_interaction_records = interaction_records
            else:
                print(
                    f"\n[交互合并警告] 找不到旧交互文件: {old_round_file}，"
                    f"本轮增量训练仅使用新模拟的 51+ 用户交互记录。"
                )

            # 保存"合并后的交互记录"到当前 simulation 目录
            try:
                merged_df = pd.DataFrame(merged_interaction_records)
                merged_df.to_csv(interaction_file, index=False, encoding="utf-8-sig")
                print(f"  已保存合并后的交互记录到: {interaction_file}")
            except Exception as e:
                print(f"  [保存警告] 无法保存合并交互记录到 {interaction_file}: {e}")
        elif use_dynamic_m_ratio_10000users and base_simulation_dir_10000users:
            old_round_file = os.path.join(
                base_simulation_dir_10000users,
                f"round_{round_num}_interactions.csv"
            )
            if os.path.exists(old_round_file):
                try:
                    old_df = pd.read_csv(old_round_file)
                    # 依据 age_map 过滤出 51 岁以下用户的交互记录（与 500_v2 保持一致）
                    def is_under_51(uid_raw):
                        try:
                            uid_int = int(uid_raw)
                        except (ValueError, TypeError):
                            return False
                        age_val = age_map.get(uid_int, 30.0)
                        return age_val < 51.0

                    old_df_under_51 = old_df[old_df["user_id"].apply(is_under_51)].copy()
                    old_records_under_51 = old_df_under_51.to_dict("records")
                    merged_interaction_records = interaction_records + old_records_under_51
                    print(
                        f"\n[交互合并] 第 {round_num} 轮: "
                        f"新模拟 51+ 交互数 = {len(interaction_records)}, "
                        f"历史 51- 交互数 = {len(old_records_under_51)}, "
                        f"合并后总交互数 = {len(merged_interaction_records)}"
                    )
                except Exception as e:
                    print(f"\n[交互合并警告] 读取旧交互记录失败 ({old_round_file}): {e}")
                    print("  本轮增量训练仅使用新模拟的 51+ 用户交互记录。")
                    merged_interaction_records = interaction_records
            else:
                print(
                    f"\n[交互合并警告] 找不到旧交互文件: {old_round_file}，"
                    f"本轮增量训练仅使用新模拟的 51+ 用户交互记录。"
                )

            # 保存"合并后的交互记录"到当前 simulation 目录
            try:
                merged_df = pd.DataFrame(merged_interaction_records)
                merged_df.to_csv(interaction_file, index=False, encoding="utf-8-sig")
                print(f"  已保存合并后的交互记录到: {interaction_file}")
            except Exception as e:
                print(f"  [保存警告] 无法保存合并交互记录到 {interaction_file}: {e}")
        else:
            # 原逻辑：直接保存当前模拟器产生的交互记录
            simulator.save_interactions(interaction_file)
        
        # 4.4 获取并保存交互摘要
        # 目前摘要仍基于当前模拟器的交互记录（即 51+ 用户），
        # 如需联合 51- 用户的摘要可在后续分析脚本中基于合并后的 CSV 重新计算。
        summary = simulator.get_interaction_summary()
        summary_file = os.path.join(round_output_dir, f"round_{round_num}_summary.json")
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        print(f"\n交互摘要:")
        print(f"  总交互数: {summary['total_interactions']}")
        print(f"  观看率: {summary['watch_rate']:.2%}")
        print(f"  总观看时长: {summary['total_watch_time']:.2f} 分钟")
        print(f"  平均每物品观看时长: {summary['avg_watch_time_per_item']:.2f} 分钟")
        
        # 4.5（新增）500_v2 和 10000users 数据集：在每轮结束后，基于本轮观看熵更新用户的 m_ratio = s / s0，
        # 并将所有用户当前轮次的 m_ratio 保存到结果目录，供下一轮使用
        if use_dynamic_m_ratio_500v2 and s0_dict:
            update_m_ratio_for_round(
                user_agents=older_user_agents,
                interaction_records=interaction_records,
                s0_dict=s0_dict,
                round_output_dir=round_output_dir,
                round_num=round_num,
                update_all_users=False,  # 500_v2：只更新 51+ 用户
            )
        elif use_dynamic_m_ratio_10000users and s0_dict:
            # 对于 10000users，只更新 51+ 用户的 m_ratio（与 500_v2 保持一致）
            update_m_ratio_for_round(
                user_agents=older_user_agents,
                interaction_records=interaction_records,
                s0_dict=s0_dict,
                round_output_dir=round_output_dir,
                round_num=round_num,
                update_all_users=False,  # 10000users：只更新 51+ 用户
            )
        
        # 4.6 增量训练
        if round_num < config['n_rounds']:  # 最后一轮不需要训练
            print(f"\n[开始增量训练]")
            training_start_time = time.time()
            # 如果使用了特殊流程并合并了交互记录，使用合并后的记录；否则使用原始记录
            use_merged_records = (
                (use_dynamic_m_ratio_500v2 and base_simulation_dir_500v2) or
                (use_dynamic_m_ratio_10000users and base_simulation_dir_10000users)
            )
            recommender = incremental_train(
                recommender=recommender,
                interaction_records=merged_interaction_records if use_merged_records else interaction_records,
                n_epochs=config['incremental_epochs'],
                learning_rate=config['incremental_lr'],
                batch_size=config.get('batch_size_incremental', 64),
                reduce_params=config['reduce_params']
            )
            training_time = time.time() - training_start_time
            print(f"  [OK] 增量训练完成，耗时: {training_time:.1f} 秒 ({training_time / 60:.1f} 分钟)")
            
            # 保存训练后的模型
            model_file = os.path.join(round_output_dir, f"round_{round_num}_model")
            save_recommender(recommender, model_file)
        
        # 4.7 记录本轮结果和耗时
        round_time = time.time() - round_start_time
        round_times.append(round_time)
        round_result = {
            'round': round_num,
            'summary': summary,
            'interaction_file': interaction_file,
            'summary_file': summary_file,
            'round_time': round_time
        }
        all_results.append(round_result)
        
        print(f"\n[OK] 第 {round_num} 轮完成")
        print(f"   本轮耗时: {round_time:.1f} 秒 ({round_time / 60:.2f} 分钟)")
        print(f"   当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        if len(round_times) > 1:
            # 计算速度趋势
            if len(round_times) >= 3:
                recent_avg = np.mean(round_times[-3:])
                print(f"   最近3轮平均耗时: {recent_avg / 60:.2f} 分钟")
    
    # 5. 生成最终报告
    print("\n" + "="*100)
    print("生成最终报告")
    print("="*100)
    
    # 如果是断点重续，尝试加载之前的报告并合并
    if is_resume:
        previous_report_file = os.path.join(round_output_dir, 'final_report.json')
        previous_rounds = []
        if os.path.exists(previous_report_file):
            try:
                with open(previous_report_file, 'r', encoding='utf-8') as f:
                    previous_report = json.load(f)
                    previous_rounds = previous_report.get('rounds', [])
                    print(f"  加载了之前的报告，包含 {len(previous_rounds)} 轮结果")
            except Exception as e:
                print(f"  警告: 无法加载之前的报告: {e}")
        
        # 合并结果：之前的轮次 + 新运行的轮次
        all_results = previous_rounds + all_results
        timestamp = os.path.basename(round_output_dir).replace('simulation_', '') if 'simulation_' in round_output_dir else datetime.now().strftime("%Y%m%d_%H%M%S")
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    final_report = {
        'config': config,
        'rounds': all_results,
        'timestamp': timestamp,
        'resumed_from_round': resume_from_round if is_resume else None
    }
    
    report_file = os.path.join(round_output_dir, 'final_report.json')
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(final_report, f, ensure_ascii=False, indent=2)
    
    print(f"\n最终报告已保存到: {report_file}")
    if is_resume:
        print(f"  报告包含从第 {resume_from_round} 轮恢复后的所有轮次结果")
    
    # 6. 打印总结
    total_elapsed_time = time.time() - simulation_start_time
    print("\n" + "="*100)
    print("[模拟完成]")
    print("="*100)
    print(f"\n[运行时间统计]")
    print(f"   开始时间: {datetime.fromtimestamp(simulation_start_time).strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"   结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"   总耗时: {total_elapsed_time:.1f} 秒 ({total_elapsed_time / 60:.2f} 分钟, {total_elapsed_time / 3600:.2f} 小时)")
    if len(round_times) > 0:
        print(f"   平均每轮: {np.mean(round_times):.1f} 秒 ({np.mean(round_times) / 60:.2f} 分钟)")
        print(f"   最快一轮: {np.min(round_times):.1f} 秒 ({np.min(round_times) / 60:.2f} 分钟)")
        print(f"   最慢一轮: {np.max(round_times):.1f} 秒 ({np.max(round_times) / 60:.2f} 分钟)")
    
    print(f"\n[结果目录] {round_output_dir}")
    print(f"\n[各轮统计]")
    for result in all_results:
        summary = result['summary']
        round_time = result['round_time']
        print(f"   第{result['round']}轮: 交互数={summary['total_interactions']}, "
              f"观看率={summary['watch_rate']:.2%}, "
              f"总观看时长={summary['total_watch_time']:.2f}分钟, "
              f"耗时={round_time/60:.2f}分钟")


if __name__ == "__main__":
    # Windows下multiprocessing需要这个保护
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass  # 如果已经设置过，忽略错误
    
    main()

