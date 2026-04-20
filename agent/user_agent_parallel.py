"""
Parallel click decisions for user agents using Ray and batched LLM calls.
"""

import json
import time
from typing import Dict, List, Optional, Tuple
import os

try:
    import ray
    RAY_AVAILABLE = True
except ImportError:
    RAY_AVAILABLE = False
    print("Warning: Ray is not installed; falling back to sequential processing. pip install ray")
    class FakeRay:
        def remote(self, func):
            return func
    ray = FakeRay()

try:
    from recommendersys.config import LLM_CONFIG
except ImportError:
    LLM_CONFIG = {}


@ray.remote
def llm_decide_click_remote(
    persona_text: str,
    history_text: str,
    item_id: int,
    item_category: int,
    api_key: str,
    model: str,
    base_url: Optional[str] = None,
) -> bool:
    """
    Ray task: ask the LLM whether the user would click the recommendation.

    Returns:
        True if click, False otherwise.
    """
    try:
        from openai import OpenAI

        client_kw = dict(api_key=api_key, timeout=60.0)
        if base_url:
            client_kw['base_url'] = base_url
        client = OpenAI(**client_kw)

        prompt = f"""## Task
You simulate a real user's click behavior on a recommended item. Use the persona,
watch history, and item info below to decide in a realistic way.

## Persona

{persona_text}

## Watch history

{history_text}

## Recommended item
- Item ID: {item_id}
- Category ID: {item_category}

## What to consider
1. Preference match: core vs minor vs new categories.
2. Recency: has the user watched this category a lot recently?
3. Exploration: higher exploration users try non-preferred categories more often.
4. Patience / tolerance: affects staying vs switching categories.
5. Continuity: binge same category vs switching.

## Output
Reply with exactly one token: CLICK or NO_CLICK (no other text)."""

        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a user-behavior simulator for recommender systems. "
                        "Answer with exactly CLICK or NO_CLICK, no explanations."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        )

        content = (response.choices[0].message.content or "").strip()
        upper = content.upper()
        if "NO_CLICK" in upper or "No click" in content:
            return False
        if "CLICK" in upper:
            return True
        if "Click" in content and "No click" not in content:
            return True
        return False

    except Exception as e:
        print(f"Warning: LLM decision failed: {e}")
        return False


def batch_decide_clicks_ray(
    user_agents: List,
    items: List[Dict],
    n_workers: int = 64
) -> List[bool]:
    """Batch LLM click decisions with Ray."""
    if not RAY_AVAILABLE:
        print("Warning: Ray unavailable; using sequential processing")
        return _batch_decide_clicks_sequential(user_agents, items)

    if not ray.is_initialized():
        ray.init(num_cpus=n_workers)

    api_key = LLM_CONFIG.get('api_key') or os.getenv('LLM_API_KEY')
    model = LLM_CONFIG.get('model') or 'gpt-4o-mini'
    base_url = (LLM_CONFIG.get('base_url') or '').strip() or None

    if not api_key:
        print("Warning: LLM API key not configured; using simple rules")
        return _batch_decide_clicks_sequential(user_agents, items)

    futures = []
    for user_agent, item in zip(user_agents, items):
        item_id = item.get('item_id', item.get('pid', 0))
        item_category = item.get('category_id', item.get('sv3_category', 1))

        persona_text = user_agent._format_persona_for_llm()
        history_text = user_agent._format_seq_history_for_llm()

        future = llm_decide_click_remote.remote(
            persona_text=persona_text,
            history_text=history_text,
            item_id=item_id,
            item_category=item_category,
            api_key=api_key,
            model=model,
            base_url=base_url,
        )
        futures.append(future)

    clicks = []
    completed = 0
    total = len(futures)

    while futures:
        ready, remaining = ray.wait(
            futures,
            num_returns=min(n_workers, len(futures)),
            timeout=300.0,
        )

        if ready:
            for future in ready:
                try:
                    click = ray.get(future)
                    clicks.append(click)
                    completed += 1
                except Exception:
                    clicks.append(False)
                    completed += 1

            futures = remaining

            if completed % 50 == 0 or completed == total:
                print(f"    Completed {completed}/{total} LLM decisions")
        else:
            print("    Warning: LLM batch wait timed out; using simple rules for remaining")
            for _ in remaining:
                clicks.append(False)
            break

    return clicks


def _batch_decide_clicks_sequential(user_agents: List, items: List[Dict]) -> List[bool]:
    """Sequential fallback when Ray is unavailable."""
    clicks = []
    for user_agent, item in zip(user_agents, items):
        item_id = item.get('item_id', item.get('pid', 0))
        item_category = item.get('category_id', item.get('sv3_category', 1))
        click = user_agent.decide_click(item_id, item_category)
        clicks.append(click)
    return clicks


def batch_decide_clicks_parallel_rule_based(
    user_agents: List,
    items: List[Dict],
    n_workers: int = 64
) -> List[bool]:
    """Multiprocess rule-based decisions (no LLM), for personalized rules."""
    import multiprocessing as mp

    def _decide_click_worker(args):
        """Worker: one (agent state, item) decision."""
        user_agent_data, item_id, item_category = args

        import sys
        import os
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(current_dir))
        if project_root not in sys.path:
            sys.path.insert(0, project_root)

        from agent.user_agent import UserAgent

        user_agent = UserAgent(
            persona=user_agent_data['persona'],
            random_seed=user_agent_data.get('random_seed'),
            use_llm=False,
            use_personalized_rule=user_agent_data.get('use_personalized_rule', True),
        )

        if 'state' in user_agent_data:
            state = user_agent_data['state']
            user_agent.total_watched_time = state.get('total_watched_time', 0.0)
            user_agent.watched_items = state.get('watched_items', [])
            user_agent.current_category_watch_time = state.get('current_category_watch_time', {})

        return user_agent.decide_click(item_id, item_category)

    tasks = []
    for user_agent, item in zip(user_agents, items):
        item_id = item.get('item_id', item.get('pid', 0))
        item_category = item.get('category_id', item.get('sv3_category', 1))

        user_agent_data = {
            'persona': user_agent.persona,
            'random_seed': getattr(user_agent, '_random_seed', 42),
            'use_personalized_rule': getattr(user_agent, 'use_personalized_rule', True),
            'state': {
                'total_watched_time': user_agent.total_watched_time,
                'watched_items': user_agent.watched_items,
                'current_category_watch_time': user_agent.current_category_watch_time,
            },
        }

        tasks.append((user_agent_data, item_id, item_category))

    clicks = []
    with mp.Pool(processes=n_workers) as pool:
        clicks = pool.map(_decide_click_worker, tasks)

    return clicks
