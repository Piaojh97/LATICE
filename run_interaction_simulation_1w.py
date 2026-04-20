"""
Main entry: multi-round user–recommender simulation with optional incremental training.

Supports large user counts (1k+ / 10k+), optional LLM decisions, and parallel batch modes.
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

# Ensure project root is on sys.path for local imports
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
    Load per-user ``m_ratio`` values from a CSV file.

    Args:
        m_ratio_csv_path: Path to a CSV that includes ``user_id`` and ``m_ratio`` columns.

    Returns:
        Mapping ``user_id (int) -> m_ratio (float)``. Empty dict if the file is missing or invalid.
    """
    if not os.path.exists(m_ratio_csv_path):
        print(f"  [warn] m_ratio file not found: {m_ratio_csv_path}; defaulting m_ratio to 0.5")
        return {}
    
    try:
        df = pd.read_csv(m_ratio_csv_path, encoding='utf-8-sig')
        if 'user_id' not in df.columns:
            print(f"  [warn] m_ratio CSV has no 'user_id' column; defaulting m_ratio to 0.5")
            return {}
        
        if 'm_ratio' not in df.columns:
            print(f"  [warn] m_ratio CSV has no 'm_ratio' column; defaulting m_ratio to 0.5")
            return {}
        
        m_ratio_dict = {}
        for _, row in df.iterrows():
            user_id = int(row['user_id'])
            m_ratio = float(row['m_ratio'])
            m_ratio_dict[user_id] = m_ratio
        
        print(f"  Loaded m_ratio for {len(m_ratio_dict)} users from {m_ratio_csv_path}")
        return m_ratio_dict
    except Exception as e:
        print(f"  [warn] Failed to read m_ratio CSV: {e}; defaulting m_ratio to 0.5")
        return {}


def calculate_entropy(category_distribution: Dict[int, float]) -> float:
    """
    Shannon entropy (base 2) of a nonnegative category mass vector.

    Treats ``category_distribution`` values as unnormalized counts; internally normalizes by their sum.
    """
    total = sum(category_distribution.values())
    if total == 0:
        return 0.0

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
    Entropy of the user's ``seq0`` category mix from one ground-truth row.

    Expects columns ``seq0_<cat>_num`` (counts per category) as in ``500_v2.csv``-style exports.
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
    Build ``{user_id: s0}`` where ``s0`` is the entropy of each user's ``seq0`` category counts.

    Returns:
        ``Dict[int, float]`` mapping user id to baseline entropy ``s0``.
    """
    if not os.path.exists(ground_truth_file):
        print(f"  [warn] Ground-truth file not found: {ground_truth_file}")
        return {}

    print(f"\n[seq0 entropy] Loading per-user seq0 entropy s0 from {ground_truth_file} …")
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

    print(f"  Computed seq0 entropy s0 for {len(s0_dict)} users")
    return s0_dict


def compute_round_entropy_from_records(interaction_records: List[Dict]) -> Dict[int, float]:
    """
    Per-user entropy ``s`` of watched categories in the current round.

    Uses only rows with ``watched`` true; counts by ``item_category`` then applies ``calculate_entropy``.
    Returns ``{user_id: entropy}``.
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
    After a simulation round, set each user's ``m_ratio = s / s0`` and write ``round_{round_num}_m_ratio.csv``.

    Args:
        user_agents: Active ``UserAgent`` instances.
        interaction_records: Rows from the simulator for this round.
        s0_dict: Baseline seq0 entropy ``s0`` per user id.
        round_output_dir: Directory for round artifacts.
        round_num: 1-based round index.
        update_all_users: If true, update every user with a valid ``s0``; if false, only users aged 51+.

    Output:
        ``{round_output_dir}/round_{round_num}_m_ratio.csv``
    """
    if not interaction_records:
        print(f"\n[m_ratio] Round {round_num}: no interaction rows; skipping m_ratio update")
        return

    # Per-user entropy s from this round's watched items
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

        if update_all_users:
            if s0 is not None and s0 > 0:
                new_m_ratio = float(s / s0)
                persona["m_ratio"] = new_m_ratio
                agent.persona = persona
                updated_count += 1
            else:
                new_m_ratio = old_m_ratio
        else:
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

    try:
        m_ratio_df = pd.DataFrame(records_for_save)
        out_path = os.path.join(round_output_dir, f"round_{round_num}_m_ratio.csv")
        m_ratio_df.to_csv(out_path, index=False, encoding="utf-8-sig")
        if update_all_users:
            print(
                f"\n[m_ratio] Round {round_num}: updated m_ratio for {updated_count} users; "
                f"wrote {len(records_for_save)} rows to {out_path}"
            )
        else:
            print(
                f"\n[m_ratio] Round {round_num}: updated m_ratio for {updated_count} users (age 51+); "
                f"wrote {len(records_for_save)} rows to {out_path}"
            )
    except Exception as e:
        print(f"\n[m_ratio] [warn] Round {round_num}: failed to save m_ratio CSV: {e}")


def restore_user_memories_from_history(
    user_agents: List[UserAgent],
    round_output_dir: str,
    resume_from_round: int
) -> None:
    """
    Rebuild lightweight watch-memory state from saved CSVs when resuming a run without mem0.

    Restores:
        - ``_category_total_watch_time``: cumulative category watch time through ``resume_from_round``
        - ``_seq_watch_history``: up to three most recent per-round category summaries (one entry per round)

    Args:
        user_agents: Agents whose state should be restored.
        round_output_dir: Run directory containing ``round_*_interactions.csv``.
        resume_from_round: Last completed round to replay (reads rounds ``1..resume_from_round``).
    """
    print(f"\n[resume] Rebuilding user memory from saved interaction CSVs …")
    print(f"  Reading rounds 1 through {resume_from_round}")
    
    # Map many possible user_id representations to the same agent
    user_agent_map = {}
    for agent in user_agents:
        uid = agent.user_id
        user_agent_map[uid] = agent
        user_agent_map[str(uid)] = agent
        try:
            user_agent_map[int(uid)] = agent
        except (ValueError, TypeError):
            pass
    
    user_memories = {}  # {user_id: {'category_total_watch_time': {}, 'seq_history': []}}
    
    # Replay each saved round up to resume_from_round
    for round_num in range(1, resume_from_round + 1):
        interaction_file = os.path.join(round_output_dir, f"round_{round_num}_interactions.csv")
        
        if not os.path.exists(interaction_file):
            print(f"  [warn] Round {round_num}: interaction file missing: {interaction_file}")
            continue
        
        try:
            df = pd.read_csv(interaction_file, encoding='utf-8-sig')
            
            # Keep rows that were actually watched (explicit flag or positive watch_time)
            watched_condition = pd.Series([False] * len(df))
            if 'watched' in df.columns:
                watched_condition = df['watched'] == True
            
            watch_time_condition = pd.Series([False] * len(df))
            if 'watch_time' in df.columns:
                watch_time_condition = df['watch_time'] > 0
            
            watched_df = df[watched_condition | watch_time_condition].copy()
            
            if len(watched_df) == 0:
                continue
            
            for user_id_raw, user_records in watched_df.groupby('user_id'):
                # Normalize user id type for lookup
                try:
                    user_id = int(float(user_id_raw))
                except (ValueError, TypeError):
                    user_id = user_id_raw
                
                agent = None
                if user_id in user_agent_map:
                    agent = user_agent_map[user_id]
                elif str(user_id) in user_agent_map:
                    agent = user_agent_map[str(user_id)]
                else:
                    continue
                
                # Lazily allocate per-user memory buckets
                if user_id not in user_memories:
                    user_memories[user_id] = {
                        'category_total_watch_time': {},
                        'seq_history': []
                    }
                
                # Per-round category watch time for this user
                seq_category_watch_time = {}
                for _, record in user_records.iterrows():
                    category_raw = record.get('item_category')
                    watch_time_raw = record.get('watch_time', 0)
                    
                    try:
                        category = int(float(category_raw))
                        watch_time = float(watch_time_raw)
                        
                        if watch_time > 0:
                            user_memories[user_id]['category_total_watch_time'][category] = \
                                user_memories[user_id]['category_total_watch_time'].get(category, 0.0) + watch_time
                            
                            seq_category_watch_time[category] = \
                                seq_category_watch_time.get(category, 0.0) + watch_time
                    except (ValueError, TypeError):
                        continue
                
                if len(seq_category_watch_time) > 0:
                    seq_data = {
                        'seq_id': round_num,  # round index doubles as synthetic seq id
                        'category_watch_time': seq_category_watch_time
                    }
                    user_memories[user_id]['seq_history'].append(seq_data)
        
        except Exception as e:
            print(f"  [warn] Failed to read round {round_num} interactions: {e}")
            continue
    
    # Write reconstructed state back onto agents
    restored_count = 0
    for user_id, memories in user_memories.items():
        agent = None
        if user_id in user_agent_map:
            agent = user_agent_map[user_id]
        elif str(user_id) in user_agent_map:
            agent = user_agent_map[str(user_id)]
        
        if agent is None:
            continue
        
        agent._category_total_watch_time = memories['category_total_watch_time'].copy()
        
        seq_history = memories['seq_history']
        seq_history.sort(key=lambda x: x['seq_id'], reverse=True)
        agent._seq_watch_history = seq_history[:3]
        
        restored_count += 1
    
    print(f"  [OK] Restored memory for {restored_count} users")
    if restored_count > 0:
        total_categories = sum(len(m['category_total_watch_time']) for m in user_memories.values())
        total_seqs = sum(len(m['seq_history']) for m in user_memories.values())
        print(f"    Category–time entries (all users, summed): {total_categories}")
        print(f"    Round snapshots recorded: {total_seqs} (kept at most 3 recent rounds per user)")


def add_m_ratio_to_personas(personas: List[Dict], m_ratio_dict: Dict[int, float]) -> List[Dict]:
    """
    Copy ``m_ratio`` from ``m_ratio_dict`` into each persona dict (in place).

    Args:
        personas: List of persona dicts, each with a ``user_id`` field when possible.
        m_ratio_dict: Mapping ``user_id -> m_ratio``.

    Returns:
        The same ``personas`` list (mutated).
    """
    updated_count = 0
    for persona in personas:
        user_id_raw = persona.get('user_id', 0)
        try:
            user_id = int(user_id_raw)
        except (ValueError, TypeError):
            persona['m_ratio'] = 0.5
            continue
        
        if user_id in m_ratio_dict:
            persona['m_ratio'] = m_ratio_dict[user_id]
            updated_count += 1
        else:
            persona['m_ratio'] = 0.5
    
    if updated_count > 0:
        print(f"  Set m_ratio from CSV for {updated_count}/{len(personas)} users")
    else:
        print(f"  [warn] No m_ratio matches; all users default to m_ratio=0.5")
    
    return personas


def load_recommender(model_path: str, gpu_id: Optional[int] = None) -> DINRecommender:
    """
    Load a trained ``DINRecommender`` checkpoint.

    Args:
        model_path: Checkpoint prefix (no file suffix; same convention as ``.save``).
        gpu_id: CUDA device index, or ``None`` for ``cuda:0`` when CUDA is available.

    Returns:
        Initialized ``DINRecommender`` with weights loaded from ``model_path``.
    """
    import torch
    if gpu_id is not None and torch.cuda.is_available():
        if gpu_id < 0 or gpu_id >= torch.cuda.device_count():
            print(f"[warn] gpu_id={gpu_id} is out of range; CUDA devices available: {torch.cuda.device_count()}")
            print(f"  Falling back to cuda:0")
            device = torch.device("cuda:0")
        else:
            device = torch.device(f"cuda:{gpu_id}")
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    
    print(f"\nLoading recommender checkpoint: {model_path}")
    print(f"Device: {device}")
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
    Persist ``recommender`` weights under ``model_path`` (CSV-backed format).

    Args:
        recommender: Fitted ``DINRecommender`` instance.
        model_path: Output prefix (no suffix).
    """
    print(f"\nSaving recommender checkpoint: {model_path}")
    recommender.save(model_path, save_format='csv')


def get_batch_simulator_class(batch_version: int = 0, use_all: bool = False):
    """
    Import ``BatchInteractionSimulator{batch_version}`` (or ``*_all``) from ``interaction``.

    Args:
        batch_version: Simulator implementation index in ``[0..7]``.
        use_all: If true and ``batch_version`` is 1–3, load the ``*_all`` variant (no age split).

    Returns:
        The batch simulator class object.
    """
    if batch_version not in [0, 1, 2, 3, 4, 5, 6, 7]:
        raise ValueError(f"batch_version must be in 0..7; got {batch_version}")
    
    if use_all and batch_version in [1, 2, 3]:
        module_name = f"interaction.interaction_simulator_batch{batch_version}_all"
    else:
        module_name = f"interaction.interaction_simulator_batch{batch_version}"
    
    class_name = f"BatchInteractionSimulator{batch_version}"
    
    try:
        module = importlib.import_module(module_name)
        simulator_class = getattr(module, class_name)
        return simulator_class
    except (ImportError, AttributeError) as e:
        raise ImportError(f"Unable to import {module_name}.{class_name}: {e}")


def create_mem0_config(use_mem0: bool = True) -> Optional[Dict]:
    """
    Build a mem0 ``Memory.from_config`` dict (Chroma + optional OpenAI-compatible LLM), or ``None``.

    Args:
        use_mem0: When false, skip initialization entirely.

    Returns:
        A config dict accepted by ``mem0.Memory.from_config``, or ``None`` if mem0 is disabled or unavailable.
    """
    if not use_mem0:
        return None
    
    try:
        from mem0 import Memory
    except ImportError:
        print("[hint] mem0 is not installed; using in-process memory only.")
        print("        For persistent vector memory: pip install mem0ai")
        print("        LLM settings (when mem0 is used) still follow ``recommendersys.config.LLM_CONFIG``.")
        return None
    
    try:
        mem0_storage_dir = "./mem0_storage"
        os.makedirs(mem0_storage_dir, exist_ok=True)
        
        config = {
            "vector_store": {
                "provider": "chroma",
                "config": {
                    "collection_name": "user_agent_memories",
                    "path": mem0_storage_dir,
                }
            }
        }
        
        # LLM: prefer explicit config, then common env vars
        api_key = LLM_CONFIG.get('api_key') or os.getenv('LLM_API_KEY') or os.getenv('OPENAI_API_KEY')
        model = LLM_CONFIG.get('model') or 'gpt-4o-mini'
        base_url = (LLM_CONFIG.get('base_url') or '').strip() or None
        
        if api_key:
            llm_config = {
                "provider": "openai",
                "config": {
                    "model": model,
                    "temperature": 0.1,
                    "api_key": api_key,
                }
            }
            
            if base_url:
                llm_config["config"]["base_url"] = base_url
            
            config["llm"] = llm_config
            
            print(f"mem0 LLM settings (from recommendersys/config.py and env):")
            print(f"  Model: {model}")
            print("  LLM API key is set")
            if base_url:
                print("  Custom base_url is set (value not logged)")
        else:
            print("[hint] No LLM API key found; mem0 will use vector storage only (no LLM calls).")
        
        try:
            test_memory = Memory.from_config(config)
            print(f"mem0 initialized; vector store path: {mem0_storage_dir}")
            return config
        except Exception as e:
            print(f"[warn] mem0 config self-test failed: {e}")
            print("      Using in-process memory instead.")
            return None
            
    except Exception as e:
        print(f"[warn] Failed to build mem0 config: {e}")
        print("      Using in-process memory instead.")
        return None


def create_user_agents(personas: list, n_users: Optional[int] = None, random_seed: int = 42,
                      use_mem0: bool = True, use_llm: bool = False, rules_file: Optional[str] = None) -> list:
    """
    Instantiate ``UserAgent`` objects from persona dicts.

    Args:
        personas: Full persona list loaded from JSON.
        n_users: Subsample size; ``None`` or ``>= len(personas)`` keeps everyone.
        random_seed: Base RNG seed (incremented per agent).
        use_mem0: When true, attempt mem0-backed episodic memory.
        use_llm: When true, enable LLM-assisted decisions inside the agent.
        rules_file: Optional path to a personalized-rules JSON registry.

    Returns:
        List of ``UserAgent`` instances.
    """
    mem0_config = create_mem0_config(use_mem0=use_mem0)
    if mem0_config:
        print(f"Using mem0 for long-horizon category watch-time memory")
    else:
        print(f"Using in-session memory only (no mem0 vector store)")
    
    if n_users is None or n_users >= len(personas):
        selected_personas = personas
        print(f"Using all {len(personas)} personas")
    else:
        if rules_file:
            try:
                from agent.llm_rules.rule_registry import get_registry
                registry = get_registry(rules_file=rules_file, force_reload=True)
                if registry.rules:
                    selected_personas = personas[:n_users]
                    print(f"Taking the first {n_users} personas (rules registry non-empty)")
                else:
                    np.random.seed(random_seed)
                    selected_personas = np.random.choice(personas, size=n_users, replace=False)
                    print(f"Randomly sampled {n_users} users (empty rules registry)")
            except Exception as e:
                print(f"[warn] Could not load rules file: {e}")
                selected_personas = personas[:n_users]
                print(f"Taking the first {n_users} personas as a fallback")
        else:
            np.random.seed(random_seed)
            selected_personas = np.random.choice(personas, size=n_users, replace=False)
            print(f"Randomly sampled {n_users} users (no rules file)")
    
    user_agents = []
    # LLM credentials for optional agent-side calls
    llm_api_key = LLM_CONFIG.get('api_key') or os.getenv('LLM_API_KEY')
    llm_model = LLM_CONFIG.get('model') or 'gpt-4o-mini'
    llm_base_url = LLM_CONFIG.get('base_url') or None
    
    rule_registry = None
    if rules_file:
        try:
            from agent.llm_rules.rule_registry import get_registry
            rule_registry = get_registry(rules_file=rules_file, force_reload=True)
        except Exception as e:
            print(f"[warn] Unable to load rules file {rules_file}: {e}")
    
    for i, persona in enumerate(selected_personas):
        agent = UserAgent(
            persona, 
            random_seed=random_seed + i,
            mem0_config=mem0_config,
            use_llm=use_llm,
            llm_api_key=llm_api_key,
            llm_model=llm_model,
            llm_base_url=llm_base_url,
            rule_registry=rule_registry,
        )
        user_agents.append(agent)
    
    return user_agents


def main(args=None):
    """CLI entry: multi-round simulation, optional resume, and incremental DIN training."""
    if args is None:
        parser = argparse.ArgumentParser(
            description="Simulate users interacting with a DIN recommender across multiple rounds."
        )
        
        parser.add_argument('--personas_path', type=str, 
                           default='data/data_100users/user_personas_100users.json',
                           help="Path to personas JSON (default: data/data_100users/user_personas_100users.json)")
        parser.add_argument('--items_path', type=str,
                           default='data/merge/items_10k.csv',
                           help="Item metadata CSV")
        parser.add_argument('--initial_model_path', type=str,
                           default='recommendersys/din_model_watch_time',
                           help="Initial DIN checkpoint prefix (matches train_din.py --save_path)")
        
        parser.add_argument('--n_users', type=int, default=None,
                           help="Number of users to simulate; omit to use every persona (for smoke tests, try 5–10)")
        parser.add_argument('--target_watch_time', type=float, default=300.0,
                           help="Per-round target watch time per user, in minutes (default: 300)")
        parser.add_argument('--n_rounds', type=int, default=4,
                           help="Total simulation rounds (default: 4)")
        parser.add_argument('--n_recommendations_per_round', type=int, default=10,
                           help="Items shown per user per round (default: 10)")
        
        parser.add_argument('--incremental_epochs', type=int, default=3,
                           help="Epochs for each incremental fine-tune (default: 3)")
        parser.add_argument('--incremental_lr', type=float, default=0.0005,
                           help="Learning rate for incremental training (default: 5e-4)")
        parser.add_argument('--reduce_params', action='store_true', default=True,
                           help="Use a lighter DIN config during incremental steps (default: on)")
        parser.add_argument('--no_reduce_params', dest='reduce_params', action='store_false',
                           help="Keep full DIN hyperparameters during incremental training")
        parser.add_argument('--batch_size_incremental', type=int, default=64,
                           help="Minibatch size for incremental training (default: 64)")
        
        parser.add_argument('--use_parallel', action='store_true', default=False,
                           help="Use multiprocess simulation (default: off; batch mode is preferred)")
        parser.add_argument('--no_parallel', dest='use_parallel', action='store_false',
                           help="Disable multiprocess simulation")
        parser.add_argument('--use_batch', action='store_true', default=True,
                           help="Use vectorized batch simulators (default: on)")
        parser.add_argument('--no_batch', dest='use_batch', action='store_false',
                           help="Disable batch mode (fall back to per-user simulation)")
        parser.add_argument('--n_workers', type=int, default=64,
                           help="Worker processes for parallel / batch decision stages (default: 64)")
        parser.add_argument('--batch_size', type=int, default=1000,
                           help="Users per forward batch when batch mode is enabled (default: 1000)")
        
        parser.add_argument('--use_mem0', action='store_true', default=False,
                           help="Enable mem0-backed memory (default: off)")
        
        parser.add_argument('--use_llm', action='store_true', default=False,
                           help="Let agents call an LLM for watch/click decisions (default: off)")
        
        parser.add_argument('--output_dir', type=str, default='interaction_results',
                           help="Directory for run folders (default: interaction_results)")
        
        parser.add_argument('--gpu', type=int, default=None,
                           help="CUDA device id for DIN inference/training (default: cuda:0 when available)")
        
        parser.add_argument('--rules_file', type=str, default=None,
                           help="Optional JSON with personalized decision rules")
        
        parser.add_argument('--batch_version', type=int, default=0, choices=[0, 1, 2, 3, 4, 5, 6, 7],
                           help="Which BatchInteractionSimulator implementation to import (default: 0)")
        
        parser.add_argument('--all', action='store_true',
                           help="Use *_all batch simulators for versions 1–3 (no age-stratified reordering)")
        
        parser.add_argument('--resume_from_round', type=int, default=None,
                           help="Last completed round to continue from (requires --resume_from_dir)")
        parser.add_argument('--resume_from_dir', type=str, default=None,
                           help="Existing simulation_* directory to append rounds into")
        
        args = parser.parse_args()
    
    print("="*100)
    print("Multi-round user–recommender interaction simulation")
    print("="*100)
    
    # Check if recovery from a certain round is required
    resume_from_round = args.resume_from_round
    resume_from_dir = args.resume_from_dir
    
    if resume_from_round is not None and resume_from_dir is not None:
        print("\n" + "="*100)
        print(f"[resume] Continuing after completed round {resume_from_round}")
        print("="*100)
        print(f"  Run directory: {resume_from_dir}")
        
        if not os.path.exists(resume_from_dir):
            print(f"\n[ERROR] Run directory does not exist: {resume_from_dir}")
            return
        
        model_path = os.path.join(resume_from_dir, f"round_{resume_from_round}_model")
        model_file = os.path.join(resume_from_dir, f"round_{resume_from_round}_model_model.pt")
        if not os.path.exists(model_file):
            print(f"\n[ERROR] Checkpoint for round {resume_from_round} not found: {model_file}")
            print(f"  Verify --resume_from_round matches a finished round in that directory.")
            return
        
        print(f"  Next simulated round will be {resume_from_round + 1}")
        is_resume = True
    else:
        is_resume = False
        if resume_from_round is not None or resume_from_dir is not None:
            print(f"\n[WARNING] Resume requires both --resume_from_round and --resume_from_dir")
            print(f"  Starting a fresh run with a new timestamped folder.")
    
    if args.n_users is None:
        print("\n[hint] --n_users not set; every persona in the JSON will be simulated.")
        print("      For quick tests, pass e.g. --n_users 5 or --n_users 10")
        use_all = True
    else:
        use_all = False
    
    # Configuration parameters
    config = {
        'personas_path': args.personas_path,
        'items_path': args.items_path,
        'initial_model_path': args.initial_model_path,
        'n_users': args.n_users if not use_all else None,  # None → use full persona list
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
        'rules_file': args.rules_file,
        'gpu_id': args.gpu,
        'batch_version': args.batch_version,
        'use_all': getattr(args, 'all', False),
    }
    
    print("\nConfiguration (summary):")
    print(f"  Users: {config['n_users'] if config['n_users'] is not None else 'all personas'}")
    print(f"  Rounds: {config['n_rounds']}")
    print(f"  Target watch time: {config['target_watch_time']} min / user / round")
    print(f"  Batch simulator: {'on' if config.get('use_batch', True) else 'off'}")
    if config.get('use_batch', True):
        print(f"  Batch version: {config.get('batch_version', 0)}")
    print(f"  Parallel (non-batch) path: {'on' if config.get('use_parallel', False) else 'off'}")
    
    # Create an output directory or use a recovery directory
    if is_resume:
        round_output_dir = resume_from_dir
        print(f"\n[resume] Reusing output directory: {round_output_dir}")
        
        interactions_file = os.path.join(round_output_dir, f"round_{resume_from_round}_interactions.csv")
        user_ids_from_history = set()
        if os.path.exists(interactions_file):
            try:
                print(f"\n[resume] Collecting user_ids from round {resume_from_round} interactions …")
                interactions_df = pd.read_csv(interactions_file, nrows=1000)
                if 'user_id' in interactions_df.columns:
                    interactions_df = pd.read_csv(interactions_file, usecols=['user_id'])
                    user_ids_from_history = set(interactions_df['user_id'].unique())
                    print(f"  Found {len(user_ids_from_history)} distinct user_ids in CSV")
                else:
                    print(f"  [warn] interactions CSV has no 'user_id' column; keeping full persona list")
            except Exception as e:
                print(f"  [warn] Could not read interactions CSV: {e}; keeping full persona list")
        else:
            print(f"  [warn] Missing interactions file: {interactions_file}; keeping full persona list")
        
        # Round-1 failures (if any) are excluded on resume as well
        failed_users_file = os.path.join(round_output_dir, "round_1_failed_users.json")
        failed_user_ids = set()
        if os.path.exists(failed_users_file):
            try:
                with open(failed_users_file, 'r', encoding='utf-8') as f:
                    failed_user_ids = set(json.load(f))
                print(f"  Loaded {len(failed_user_ids)} failed user ids from round_1_failed_users.json (excluded)")
            except Exception as e:
                print(f"  [warn] Could not read failed-user list: {e}")
    else:
        os.makedirs(config['output_dir'], exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        round_output_dir = os.path.join(config['output_dir'], f"simulation_{timestamp}")
        os.makedirs(round_output_dir, exist_ok=True)
        user_ids_from_history = set()
        failed_user_ids = set()
    
    # Step 1 — load personas, items, and optional m_ratio / s0 sidecars
    print("\n[1/7] Loading data …")
    personas = load_personas(config['personas_path'])
    print(f"  Loaded {len(personas)} personas")
    
    # Dataset-specific m_ratio seeds (500_v2 / 10k layouts)
    personas_path_norm = os.path.normpath(config['personas_path'])
    use_dynamic_m_ratio_500v2 = False
    use_dynamic_m_ratio_10000users = False
    s0_dict: Dict[int, float] = {}

    m_ratio_csv_path = None
    # data_500_v2 layout: seed m_ratio from CSV, refresh after each round from entropy ratio s/s0
    if "data_500_v2" in personas_path_norm:
        m_ratio_csv_path = os.path.join(
            project_root, 'data', 'data_500_v2', 'm_ratio_seed_placeholder.csv'
        )
        use_dynamic_m_ratio_500v2 = True
    # data_10000users layout: same dynamic m_ratio machinery with a different seed CSV
    elif "data_10000users" in personas_path_norm:
        m_ratio_csv_path = os.path.join(
            project_root,
            'interaction_results',
            'prior_run_placeholder_10k',
            'analyse',
            'm_ratio_round_10.csv',
        )
        use_dynamic_m_ratio_10000users = True

    if m_ratio_csv_path and os.path.exists(m_ratio_csv_path):
        print(f"  Loading m_ratio seed CSV: {m_ratio_csv_path}")
        m_ratio_dict = load_m_ratio_from_csv(m_ratio_csv_path)
        personas = add_m_ratio_to_personas(personas, m_ratio_dict)
    else:
        print(f"  [hint] No m_ratio CSV at expected path; personas default to m_ratio=0.5")
        for persona in personas:
            persona['m_ratio'] = 0.5

    if use_dynamic_m_ratio_500v2:
        ground_truth_file = os.path.join(project_root, "data", "data_500_v2", "500_v2.csv")
        s0_dict = load_seq0_entropy_dict(ground_truth_file)
    elif use_dynamic_m_ratio_10000users:
        ground_truth_file = os.path.join(project_root, "data", "data_10000users", "sampled_users_10000.csv")
        s0_dict = load_seq0_entropy_dict(ground_truth_file)
    
    items_df = pd.read_csv(config['items_path'], encoding='utf-8-sig')
    print(f"  Loaded {len(items_df)} items")
    
    if config.get('n_users') is None or config['n_users'] >= len(personas):
        print(f"\n[2/7] Instantiating agents for all {len(personas)} personas …")
    else:
        print(f"\n[2/7] Instantiating agents for {config['n_users']} sampled personas …")
    user_agents = create_user_agents(
        personas, 
        n_users=config.get('n_users'),
        use_mem0=config.get('use_mem0', False),
        use_llm=config.get('use_llm', False),
        rules_file=config.get('rules_file')
    )
    print(f"  Built {len(user_agents)} UserAgent instances")

    all_user_agents = list(user_agents)
    
    if is_resume:
        original_user_count = len(user_agents)
        if user_ids_from_history:
            user_ids_from_history_normalized = set()
            for uid in user_ids_from_history:
                user_ids_from_history_normalized.add(uid)
                user_ids_from_history_normalized.add(str(uid))
                user_ids_from_history_normalized.add(int(uid) if isinstance(uid, (str, float)) and str(uid).isdigit() else uid)
            
            filtered_agents = []
            for agent in user_agents:
                agent_id = agent.user_id
                if (agent_id in user_ids_from_history_normalized or
                    str(agent_id) in user_ids_from_history_normalized or
                    (isinstance(agent_id, (int, float)) and int(agent_id) in user_ids_from_history_normalized)):
                    filtered_agents.append(agent)
            
            user_agents = filtered_agents
            print(f"\n[resume] Filtered agents to CSV user_ids: {original_user_count} → {len(user_agents)}")
            
            if len(user_agents) == 0 and original_user_count > 0:
                print(f"  [warn] Strict id match failed; retrying with coerced id types …")
                all_user_agents = create_user_agents(
                    personas, 
                    n_users=config.get('n_users'),
                    use_mem0=config.get('use_mem0', False),
                    use_llm=config.get('use_llm', False),
                    rules_file=config.get('rules_file')
                )
                
                if len(all_user_agents) > 0:
                    agent_sample_id = all_user_agents[0].user_id
                    target_type = type(agent_sample_id)
                    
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
                    
                    user_agents = [agent for agent in all_user_agents 
                                  if (agent.user_id in user_ids_converted or 
                                      str(agent.user_id) in user_ids_converted or
                                      (isinstance(agent.user_id, (int, float)) and int(agent.user_id) in user_ids_converted))]
                    print(f"  After coerced-id match: {len(user_agents)} users")
        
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
            print(f"  After removing failed users: {original_filtered_count} → {len(user_agents)}")
        
        if len(user_agents) == 0:
            print(f"\n[ERROR] No agents left after resume filters.")
            print(f"  Common causes:")
            print(f"    1. Persona user_ids do not match ids stored in the interaction CSV")
            print(f"    2. Every id was listed in round_1_failed_users.json")
            print(f"    3. Mixed string/int ids between runs")
            print(f"\n  Debug hints:")
            if user_ids_from_history:
                sample_history_ids = list(user_ids_from_history)[:5]
                print(f"    Sample ids from CSV: {sample_history_ids}")
            if len(create_user_agents(personas, n_users=config.get('n_users'), use_mem0=False, use_llm=False, rules_file=None)) > 0:
                sample_agent_ids = [agent.user_id for agent in create_user_agents(personas, n_users=min(5, len(personas)), use_mem0=False, use_llm=False, rules_file=None)]
                print(f"    Sample ids from current personas: {sample_agent_ids}")
            print(f"\n  What to try:")
            print(f"    - Point --personas_path to the same file as the original run")
            print(f"    - Inspect user_id formatting inside round_*_interactions.csv")
            print(f"    - Drop --resume_from_* and start a clean directory")
            return
    
    # Age map shared by stratified datasets (51+ vs <51)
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
        print(f"\n[age split] Users under 51: {len(younger_user_agents)}; users 51+: {len(older_user_agents)}")
    elif use_dynamic_m_ratio_10000users:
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
        print(f"\n[age split] Users under 51: {len(younger_user_agents)}; users 51+: {len(older_user_agents)}")
    else:
        older_user_agents = list(all_user_agents)
        younger_user_agents = []

    if is_resume:
        print(f"\n[3/7] Loading checkpoint after round {resume_from_round} …")
        model_path = os.path.join(round_output_dir, f"round_{resume_from_round}_model")
    else:
        print("\n[3/7] Loading initial recommender checkpoint …")
        model_path = config['initial_model_path']
    
    try:
        recommender = load_recommender(model_path, gpu_id=args.gpu)
        print("  Model weights loaded")
        
        model_items_count = recommender.n_items
        interaction_items_count = len(items_df)
        print(f"  Item vocabulary in checkpoint: {model_items_count}")
        print(f"  Rows in items CSV: {interaction_items_count}")
        
        if model_items_count < interaction_items_count:
            print(f"\n  [WARNING] Checkpoint covers fewer items ({model_items_count}) than the CSV ({interaction_items_count}).")
            print(f"  Recommendations may ignore unseen pids until you retrain on the full catalog.")
            print(f"  Example: python recommendersys/train_din.py --items_path {config['items_path']} --save_model --save_path {config['initial_model_path']}")
            
            model_item_ids = set(recommender.item_index_map.keys())
            items_df_filtered = items_df[items_df['pid'].isin(model_item_ids)].copy()
            original_count = len(items_df)
            items_df = items_df_filtered
            print(f"\n  Filtered items_df to known pids: {original_count} → {len(items_df)}")
            
            if len(items_df) == 0:
                print(f"\n  [ERROR] items_df is empty after filtering; retrain the DIN checkpoint.")
                return
        elif model_items_count > interaction_items_count:
            print(f"\n  [INFO] Checkpoint has more item slots ({model_items_count}) than CSV rows ({interaction_items_count});")
            print(f"        only CSV pids participate in simulation.")
        
    except Exception as e:
        print(f"  [ERROR] Failed to load model: {e}")
        print("  Train an initial checkpoint first, e.g. ``python recommendersys/train_din.py``.")
        return
    
    all_results = []
    simulation_start_time = time.time()
    round_times = []  # wall-clock seconds per completed round (for ETA)
    
    print("\n" + "="*100)
    print("[4/7] Starting multi-round simulation")
    print("="*100)
    total_users = config.get('n_users') if config.get('n_users') else len(personas)
    print(f"[Run profile]")
    print(f"  Active users (approx.): {total_users}")
    print(f"  Rounds configured: {config['n_rounds']}")
    print(f"  Items per recommendation slate: {config['n_recommendations_per_round']}")
    print(f"  Target watch budget: {config['target_watch_time']} min / user / round")
    if config.get('use_parallel'):
        print(f"  Parallel path: on ({config.get('n_workers', 64)} workers)")
    elif config.get('use_batch'):
        batch_version = config.get('batch_version', 0)
        print(f"  Batch path: on (simulator v{batch_version}, batch_size={config.get('batch_size', 1000)})")
    else:
        print(f"  Serial path: on (no batching — expect slower throughput)")
    if config.get('use_llm'):
        print(f"  LLM decisions: on")
        print(f"    [WARNING] LLM calls dominate runtime (order-of-magnitude slower than rules).")
        print(f"    Ballpark: 100 users × 10 rounds ≈ tens of minutes to a few hours with modest parallelism.")
    else:
        print(f"  LLM decisions: off (heuristic / rule-based agent)")
    
    if config.get('use_llm'):
        llm_calls_per_user_per_round = 13
        total_llm_calls = total_users * config['n_rounds'] * llm_calls_per_user_per_round
        avg_llm_time = 2.5
        if config.get('use_parallel'):
            workers = config.get('n_workers', 20)
            estimated_time = (total_llm_calls * avg_llm_time) / workers / 60
            print(f"\n[ETA — rough] ~{estimated_time:.1f} min (~{estimated_time/60:.2f} h) assuming {workers} parallel workers")
        else:
            estimated_time = (total_llm_calls * avg_llm_time) / 60
            print(f"\n[ETA — rough] ~{estimated_time:.1f} min (~{estimated_time/60:.2f} h) serial LLM calls")
    else:
        estimated_time_per_user_per_round = 7
        if config.get('use_parallel'):
            workers = config.get('n_workers', 20)
            estimated_time = (total_users * config['n_rounds'] * estimated_time_per_user_per_round) / workers / 60
            print(f"\n[ETA — rough] ~{estimated_time:.1f} min (rule mode, {workers} workers)")
        else:
            estimated_time = (total_users * config['n_rounds'] * estimated_time_per_user_per_round) / 60
            print(f"\n[ETA — rough] ~{estimated_time:.1f} min (rule mode, serial)")
    
    print(f"\nClock: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*100)
    
    if is_resume:
        start_round = resume_from_round + 1
        print(f"\n[resume] Next simulated round index: {start_round}")
        if config['n_rounds'] < start_round:
            print(f"\n[WARNING] n_rounds ({config['n_rounds']}) < next round ({start_round}); running a single round only.")
            end_round = start_round
        else:
            end_round = config['n_rounds']
        
        if not config.get('use_mem0', False):
            agents_to_restore = older_user_agents if (use_dynamic_m_ratio_500v2 or use_dynamic_m_ratio_10000users) else user_agents
            restore_user_memories_from_history(
                user_agents=agents_to_restore,
                round_output_dir=round_output_dir,
                resume_from_round=resume_from_round
            )
        else:
            print(f"\n[resume] mem0 enabled — episodic memory is rehydrated from the vector store, not CSV replays")
    else:
        start_round = 1
        end_round = config['n_rounds']
    
    # Prior-run directories used to splice <51 y.o. history into merged training logs
    base_simulation_dir_500v2 = None
    base_simulation_dir_10000users = None
    if use_dynamic_m_ratio_500v2:
        base_simulation_dir_500v2 = os.path.join(
            project_root,
            "interaction_results",
            "prior_run_placeholder_500v2",
        )
        if not os.path.exists(base_simulation_dir_500v2):
            print(f"\n[WARNING] Prior-run folder missing: {base_simulation_dir_500v2}")
            print("         Under-51 history will be omitted; incremental training sees only fresh 51+ rows.")
    elif use_dynamic_m_ratio_10000users:
        base_simulation_dir_10000users = os.path.join(
            project_root,
            "interaction_results",
            "prior_run_placeholder_10k",
        )
        if not os.path.exists(base_simulation_dir_10000users):
            print(f"\n[WARNING] Prior-run folder missing: {base_simulation_dir_10000users}")
            print("         No historical splice; incremental training uses the current run only.")

    for round_num in range(start_round, end_round + 1):
        round_start_time = time.time()
        print("\n" + "="*100)
        print(f"Round {round_num} / {config['n_rounds']}")
        print("="*100)
        
        print(f"\n[Progress]")
        print(f"  Round: {round_num}/{config['n_rounds']}")
        print(f"  Share of scheduled rounds started: {((round_num - 1) / config['n_rounds'] * 100):.1f}%")
        
        elapsed_time = time.time() - simulation_start_time
        print(f"  Elapsed wall time: {elapsed_time / 60:.1f} min ({elapsed_time / 3600:.2f} h)")
        
        if len(round_times) > 0:
            avg_round_time = np.mean(round_times)
            remaining_rounds = config['n_rounds'] - round_num + 1
            estimated_remaining = avg_round_time * remaining_rounds
            print(f"  Mean round duration so far: {avg_round_time / 60:.1f} min")
            print(f"  ETA (remaining rounds): {estimated_remaining / 60:.1f} min ({estimated_remaining / 3600:.2f} h)")
            estimated_total = elapsed_time + estimated_remaining
            print(f"  ETA (total wall time): {estimated_total / 60:.1f} min ({estimated_total / 3600:.2f} h)")
        
        print(f"  Clock: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        active_user_agents = older_user_agents if (use_dynamic_m_ratio_500v2 or use_dynamic_m_ratio_10000users) else user_agents

        if config.get('use_batch', True):
            batch_version = config.get('batch_version', 0)
            use_all = config.get('use_all', False)
            if use_all:
                print(f"\nBatch simulator v{batch_version}_all (batch_size={config.get('batch_size', 1000)}, age-agnostic routing)")
            else:
                print(f"\nBatch simulator v{batch_version} (batch_size={config.get('batch_size', 1000)})")
            
            BatchSimulatorClass = get_batch_simulator_class(batch_version, use_all=use_all)
            simulator = BatchSimulatorClass(
                recommender=recommender,
                items_df=items_df,
                user_agents=active_user_agents,
                target_watch_time=config['target_watch_time'],
                use_parallel_decision=config.get('use_parallel_decision', config.get('use_llm', False)),
                n_workers=config.get('n_workers', 64),
                round_num=round_num,
                output_dir=None,
            )
        elif config.get('use_parallel', False) and len(user_agents) > 10:
            print(f"\nParallel simulator ({config.get('n_workers', 64)} worker processes)")
            simulator = ParallelInteractionSimulator(
                recommender=recommender,
                items_df=items_df,
                user_agents=active_user_agents,
                target_watch_time=config['target_watch_time'],
                n_workers=config.get('n_workers', 64)
            )
        else:
            print(f"\nSerial simulator (one user at a time)")
            simulator = InteractionSimulator(
                recommender=recommender,
                items_df=items_df,
                user_agents=active_user_agents,
                target_watch_time=config['target_watch_time']
            )
        
        print(f"\nSimulating interactions (target watch budget: {config['target_watch_time']} min / user) …")
        is_batch_simulator = False
        if config.get('use_batch', True):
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
        
        if round_num == 1 and not is_resume:
            failed_user_ids = []
            if config.get('use_batch', True):
                class_name = simulator.__class__.__name__
                if 'BatchInteractionSimulator' in class_name and hasattr(simulator, 'failed_users'):
                    failed_user_ids = list(simulator.failed_users)
            
            if failed_user_ids:
                print(f"\n[Round 1 health check]")
                if use_dynamic_m_ratio_500v2 or use_dynamic_m_ratio_10000users:
                    print(f"  Failed agents (51+ cohort): {len(failed_user_ids)}")
                    print(f"  Healthy agents (51+ cohort): {len(older_user_agents) - len(failed_user_ids)}")
                else:
                    print(f"  Failed agents: {len(failed_user_ids)}")
                    print(f"  Healthy agents: {len(user_agents) - len(failed_user_ids)}")
                
                failed_users_file = os.path.join(round_output_dir, "round_1_failed_users.json")
                with open(failed_users_file, 'w', encoding='utf-8') as f:
                    json.dump(failed_user_ids, f, ensure_ascii=False, indent=2)
                print(f"  Wrote failed user ids → {failed_users_file}")
                
                if use_dynamic_m_ratio_500v2 or use_dynamic_m_ratio_10000users:
                    original_user_count = len(older_user_agents)
                    older_user_agents = [agent for agent in older_user_agents if agent.user_id not in failed_user_ids]
                    print(f"  51+ cohort after drop: {original_user_count} → {len(older_user_agents)}")
                    print(f"  Later rounds simulate only these {len(older_user_agents)} 51+ users; <51 traffic comes from merged history CSVs.")
                else:
                    original_user_count = len(user_agents)
                    user_agents = [agent for agent in user_agents if agent.user_id not in failed_user_ids]
                    print(f"  Active agents after drop: {original_user_count} → {len(user_agents)}")
                    print(f"  Subsequent rounds keep only these {len(user_agents)} successfully initialized users.")
            else:
                print(f"\n[Round 1 health check]")
                if use_dynamic_m_ratio_500v2 or use_dynamic_m_ratio_10000users:
                    print(f"  Healthy 51+ agents: {len(older_user_agents)}")
                    print(f"  Every 51+ agent finished round 1 without simulator errors.")
                else:
                    print(f"  Healthy agents: {len(user_agents)}")
                    print(f"  Every agent finished round 1 without simulator errors.")
        
        interaction_file = os.path.join(round_output_dir, f"round_{round_num}_interactions.csv")

        merged_interaction_records = interaction_records
        if use_dynamic_m_ratio_500v2 and base_simulation_dir_500v2:
            old_round_file = os.path.join(
                base_simulation_dir_500v2,
                f"round_{round_num}_interactions.csv"
            )
            if os.path.exists(old_round_file):
                try:
                    old_df = pd.read_csv(old_round_file)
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
                        f"\n[merge] Round {round_num}: "
                        f"fresh 51+ rows = {len(interaction_records)}, "
                        f"prior-run <51 rows = {len(old_records_under_51)}, "
                        f"combined = {len(merged_interaction_records)}"
                    )
                except Exception as e:
                    print(f"\n[merge] [warn] Could not read prior interactions ({old_round_file}): {e}")
                    print("  Incremental training will see only the freshly simulated 51+ rows for this round.")
                    merged_interaction_records = interaction_records
            else:
                print(
                    f"\n[merge] [warn] Missing prior-run file: {old_round_file}. "
                    f"Incremental training will see only the freshly simulated 51+ rows."
                )

            try:
                merged_df = pd.DataFrame(merged_interaction_records)
                merged_df.to_csv(interaction_file, index=False, encoding="utf-8-sig")
                print(f"  Wrote merged interactions → {interaction_file}")
            except Exception as e:
                print(f"  [warn] Failed to write merged CSV {interaction_file}: {e}")
        elif use_dynamic_m_ratio_10000users and base_simulation_dir_10000users:
            old_round_file = os.path.join(
                base_simulation_dir_10000users,
                f"round_{round_num}_interactions.csv"
            )
            if os.path.exists(old_round_file):
                try:
                    old_df = pd.read_csv(old_round_file)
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
                        f"\n[merge] Round {round_num}: "
                        f"fresh 51+ rows = {len(interaction_records)}, "
                        f"prior-run <51 rows = {len(old_records_under_51)}, "
                        f"combined = {len(merged_interaction_records)}"
                    )
                except Exception as e:
                    print(f"\n[merge] [warn] Could not read prior interactions ({old_round_file}): {e}")
                    print("  Incremental training will see only the freshly simulated 51+ rows for this round.")
                    merged_interaction_records = interaction_records
            else:
                print(
                    f"\n[merge] [warn] Missing prior-run file: {old_round_file}. "
                    f"Incremental training will see only the freshly simulated 51+ rows."
                )

            try:
                merged_df = pd.DataFrame(merged_interaction_records)
                merged_df.to_csv(interaction_file, index=False, encoding="utf-8-sig")
                print(f"  Wrote merged interactions → {interaction_file}")
            except Exception as e:
                print(f"  [warn] Failed to write merged CSV {interaction_file}: {e}")
        else:
            simulator.save_interactions(interaction_file)
        
        summary = simulator.get_interaction_summary()
        summary_file = os.path.join(round_output_dir, f"round_{round_num}_summary.json")
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        print(f"\nRound summary (simulator cohort only):")
        print(f"  Total interactions: {summary['total_interactions']}")
        print(f"  Watch rate: {summary['watch_rate']:.2%}")
        print(f"  Total watch time: {summary['total_watch_time']:.2f} min")
        print(f"  Mean watch time / consumed item: {summary['avg_watch_time_per_item']:.2f} min")
        
        if use_dynamic_m_ratio_500v2 and s0_dict:
            update_m_ratio_for_round(
                user_agents=older_user_agents,
                interaction_records=interaction_records,
                s0_dict=s0_dict,
                round_output_dir=round_output_dir,
                round_num=round_num,
                update_all_users=False,
            )
        elif use_dynamic_m_ratio_10000users and s0_dict:
            update_m_ratio_for_round(
                user_agents=older_user_agents,
                interaction_records=interaction_records,
                s0_dict=s0_dict,
                round_output_dir=round_output_dir,
                round_num=round_num,
                update_all_users=False,
            )
        
        if round_num < config['n_rounds']:
            print(f"\n[Incremental fine-tune]")
            training_start_time = time.time()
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
            print(f"  [OK] Incremental update finished in {training_time:.1f} s ({training_time / 60:.1f} min)")
            
            model_file = os.path.join(round_output_dir, f"round_{round_num}_model")
            save_recommender(recommender, model_file)
        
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
        
        print(f"\n[OK] Round {round_num} finished")
        print(f"   Wall time: {round_time:.1f} s ({round_time / 60:.2f} min)")
        print(f"   Clock: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        if len(round_times) > 1:
            if len(round_times) >= 3:
                recent_avg = np.mean(round_times[-3:])
                print(f"   Rolling mean (last 3 rounds): {recent_avg / 60:.2f} min / round")
    
    print("\n" + "="*100)
    print("[5/7] Writing final_report.json")
    print("="*100)
    
    if is_resume:
        previous_report_file = os.path.join(round_output_dir, 'final_report.json')
        previous_rounds = []
        if os.path.exists(previous_report_file):
            try:
                with open(previous_report_file, 'r', encoding='utf-8') as f:
                    previous_report = json.load(f)
                    previous_rounds = previous_report.get('rounds', [])
                    print(f"  Loaded prior final_report.json ({len(previous_rounds)} completed rounds)")
            except Exception as e:
                print(f"  [warn] Could not parse existing final_report.json: {e}")
        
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
    
    print(f"\nWrote aggregated report → {report_file}")
    if is_resume:
        print(f"  Report lists every round after the resume anchor (completed round {resume_from_round}).")
    
    total_elapsed_time = time.time() - simulation_start_time
    print("\n" + "="*100)
    print("[6/7] Simulation finished")
    print("="*100)
    print(f"\n[Timing]")
    print(f"   Started: {datetime.fromtimestamp(simulation_start_time).strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"   Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"   Wall time: {total_elapsed_time:.1f} s ({total_elapsed_time / 60:.2f} min, {total_elapsed_time / 3600:.2f} h)")
    if len(round_times) > 0:
        print(f"   Mean round duration: {np.mean(round_times):.1f} s ({np.mean(round_times) / 60:.2f} min)")
        print(f"   Fastest round: {np.min(round_times):.1f} s ({np.min(round_times) / 60:.2f} min)")
        print(f"   Slowest round: {np.max(round_times):.1f} s ({np.max(round_times) / 60:.2f} min)")
    
    print(f"\nArtifacts: {round_output_dir}")
    print(f"\nPer-round metrics")
    for result in all_results:
        summary = result['summary']
        round_time = result['round_time']
        print(f"   Round {result['round']}: interactions={summary['total_interactions']}, "
              f"watch_rate={summary['watch_rate']:.2%}, "
              f"watch_minutes={summary['total_watch_time']:.2f}, "
              f"wall_minutes={round_time/60:.2f}")

    print("\n[7/7] All stages complete — review CSV/JSON logs in the run directory above.")


if __name__ == "__main__":
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    
    main()

