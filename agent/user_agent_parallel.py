"""
用户Agent并行决策支持
使用Ray实现LLM并行调用，支持64个任务并行运行
"""

import json
import time
from typing import Dict, List, Optional, Tuple
import os

# 尝试导入Ray
try:
    import ray
    RAY_AVAILABLE = True
except ImportError:
    RAY_AVAILABLE = False
    print("警告: Ray未安装，将使用顺序处理。安装命令: pip install ray")
    # 创建一个假的ray装饰器，避免NameError
    class FakeRay:
        def remote(self, func):
            return func
    ray = FakeRay()

# 导入LLM配置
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
    base_url: str
) -> bool:
    """
    Ray远程函数：使用LLM进行决策
    
    Args:
        persona_text: 格式化的persona文本
        history_text: 格式化的历史文本
        item_id: 物品ID
        item_category: 物品类别
        api_key: LLM API密钥
        model: LLM模型名称
        base_url: LLM API基础URL
    
    Returns:
        click: True表示点击，False表示不点击
    """
    try:
        from openai import OpenAI
        
        client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=60.0
        )
        
        # 构建决策prompt（与user_agent.py中的prompt保持一致）
        prompt = f"""## 任务说明
你是一个专业的用户行为模拟器。你的任务是模拟真实用户在推荐系统中的点击行为。请仔细分析用户的画像特征、历史观看记录和推荐内容，做出最符合用户真实行为的决策。

## 用户画像信息

{persona_text}

## 历史观看记录

{history_text}

## 推荐内容信息
- 物品ID: {item_id}
- 类别: 类别{item_category}

## 决策要求

请根据以下维度进行综合分析，判断用户是否会点击这个推荐内容：

### 1. 内容偏好匹配度
- 检查类别是否在用户的偏好类别列表中
- 核心偏好类别（占比>10%）：点击概率较高
- 次要偏好类别（占比5-10%）：点击概率中等
- 边缘偏好类别（占比<5%）：点击概率较低
- 新类别（历史中未观看过）：需要结合探索性判断

### 2. 历史观看模式
- 如果该类别在历史中频繁出现：点击概率较高
- 如果该类别在历史中偶尔出现：点击概率中等
- 如果该类别在历史中从未出现：需要结合探索性判断
- 如果用户最近观看过该类别：点击概率可能较高（连续性偏好）

### 3. 探索性特征
- 探索性高的用户（watched_search1 > 0.15）：更愿意尝试新类别，对非偏好类别也有较高点击概率
- 探索性中等的用户（watched_search1 0.05-0.15）：在偏好和探索之间平衡
- 探索性低的用户（watched_search1 < 0.05）：更倾向于只点击偏好类别

### 4. 耐心和忍耐度
- 有耐心的用户：如果最近观看过该类别，可能愿意继续观看
- 缺乏耐心的用户：如果最近观看过该类别，可能想换其他类别
- 忍耐度高的用户：更愿意尝试非偏好类别

### 5. 观看行为模式
- 如果用户倾向于连续观看同一类别：当前推荐类别与最近观看类别一致时，点击概率较高
- 如果用户倾向于频繁切换类别：当前推荐类别与最近观看类别不同时，点击概率可能较高

## 决策原则

1. 优先考虑内容偏好：如果类别在用户的核心偏好列表中，点击概率最高
2. 结合历史行为：如果用户最近频繁观看该类别，点击概率较高
3. 考虑探索性：探索性高的用户更愿意尝试新类别
4. 避免过度一致：如果用户最近一直观看同一类别，可能想换其他类别（取决于耐心指数）
5. 真实模拟：要模拟真实用户的行为，不要过于理性或过于随机

## 输出要求

请仔细分析以上所有维度，做出最符合用户真实行为的决策。

**只回答"点击"或"不点击"，不要有其他内容。**"""
        
        # 调用LLM
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": """你是一个专业的用户行为模拟器。你的任务是模拟真实用户在推荐系统中的点击行为。

核心原则：
1. 基于用户画像和历史观看记录，做出最符合用户真实行为的决策
2. 综合考虑内容偏好、历史行为、探索性特征、注意力特征等多个维度
3. 模拟真实用户的行为模式，包括偏好一致性、探索性、耐心程度等
4. 避免过于理性或过于随机，要体现真实用户的行为特点

输出要求：
- 只回答"点击"或"不点击"
- 不要添加任何解释或其他内容
- 基于综合分析做出决策，不要随意猜测"""
                },
                {"role": "user", "content": prompt}
            ]
        )
        
        content = response.choices[0].message.content.strip()
        
        # 解析响应
        if "点击" in content and "不点击" not in content:
            return True
        elif "不点击" in content:
            return False
        else:
            # 如果响应不明确，返回False
            return False
            
    except Exception as e:
        # 如果LLM调用失败，返回False
        print(f"警告: LLM决策失败: {e}")
        return False


def batch_decide_clicks_ray(
    user_agents: List,
    items: List[Dict],
    n_workers: int = 64
) -> List[bool]:
    """
    使用Ray并行调用LLM进行批量决策
    
    Args:
        user_agents: 用户Agent列表（每个item对应一个agent）
        items: 物品列表，每个元素包含item_id和category_id
        n_workers: 并行工作进程数（默认64）
    
    Returns:
        clicks: 点击决策列表
    """
    if not RAY_AVAILABLE:
        print("警告: Ray不可用，将使用顺序处理")
        return _batch_decide_clicks_sequential(user_agents, items)
    
    # 初始化Ray（如果尚未初始化）
    if not ray.is_initialized():
        ray.init(num_cpus=n_workers)
    
    # 获取LLM配置
    api_key = LLM_CONFIG.get('api_key') or os.getenv('LLM_API_KEY')
    model = LLM_CONFIG.get('model', 'deepseek-chat')
    base_url = LLM_CONFIG.get('base_url', 'https://api.deepseek.com')
    
    if not api_key:
        print("警告: 未配置LLM API密钥，将使用简单规则")
        return _batch_decide_clicks_sequential(user_agents, items)
    
    # 准备任务
    futures = []
    for user_agent, item in zip(user_agents, items):
        item_id = item.get('item_id', item.get('pid', 0))
        item_category = item.get('category_id', item.get('sv3_category', 1))
        
        # 格式化persona和历史
        persona_text = user_agent._format_persona_for_llm()
        history_text = user_agent._format_seq_history_for_llm()
        
        # 创建远程任务
        future = llm_decide_click_remote.remote(
            persona_text=persona_text,
            history_text=history_text,
            item_id=item_id,
            item_category=item_category,
            api_key=api_key,
            model=model,
            base_url=base_url
        )
        futures.append(future)
    
    # 批量获取结果
    clicks = []
    completed = 0
    total = len(futures)
    
    # 使用ray.wait分批获取，避免阻塞
    while futures:
        # 等待至少一批完成（最多n_workers个）
        ready, remaining = ray.wait(
            futures,
            num_returns=min(n_workers, len(futures)),
            timeout=300.0
        )
        
        if ready:
            for future in ready:
                try:
                    click = ray.get(future)
                    clicks.append(click)
                    completed += 1
                except Exception as e:
                    # 如果出错，使用简单规则
                    clicks.append(False)
                    completed += 1
            
            futures = remaining
            
            # 显示进度
            if completed % 50 == 0 or completed == total:
                print(f"    已完成 {completed}/{total} 个LLM决策")
        else:
            # 超时，使用简单规则
            print(f"    警告: LLM调用超时，使用简单规则")
            for _ in remaining:
                clicks.append(False)
            break
    
    return clicks


def _batch_decide_clicks_sequential(user_agents: List, items: List[Dict]) -> List[bool]:
    """
    顺序处理决策（当Ray不可用时使用）
    
    Args:
        user_agents: 用户Agent列表
        items: 物品列表
    
    Returns:
        clicks: 点击决策列表
    """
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
    """
    使用多进程并行处理规则决策（不使用LLM，适用于个性化规则决策）
    
    Args:
        user_agents: 用户Agent列表（每个item对应一个agent）
        items: 物品列表，每个元素包含item_id和category_id
        n_workers: 并行工作进程数（默认64）
    
    Returns:
        clicks: 点击决策列表
    """
    import multiprocessing as mp
    from functools import partial
    
    def _decide_click_worker(args):
        """工作进程函数：处理单个决策"""
        user_agent_data, item_id, item_category = args
        
        # 重建用户Agent（在子进程中）
        import sys
        import os
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(current_dir))
        if project_root not in sys.path:
            sys.path.insert(0, project_root)
        
        from agent.user_agent import UserAgent
        
        # 重建用户Agent
        user_agent = UserAgent(
            persona=user_agent_data['persona'],
            random_seed=user_agent_data.get('random_seed'),
            use_llm=False,  # 规则决策不使用LLM
            use_personalized_rule=user_agent_data.get('use_personalized_rule', True)
        )
        
        # 恢复用户状态（如果提供）
        if 'state' in user_agent_data:
            state = user_agent_data['state']
            user_agent.total_watched_time = state.get('total_watched_time', 0.0)
            user_agent.watched_items = state.get('watched_items', [])
            user_agent.current_category_watch_time = state.get('current_category_watch_time', {})
        
        # 执行决策
        return user_agent.decide_click(item_id, item_category)
    
    # 准备任务参数
    tasks = []
    for user_agent, item in zip(user_agents, items):
        item_id = item.get('item_id', item.get('pid', 0))
        item_category = item.get('category_id', item.get('sv3_category', 1))
        
        # 准备用户Agent数据（可序列化的）
        user_agent_data = {
            'persona': user_agent.persona,
            'random_seed': getattr(user_agent, '_random_seed', 42),
            'use_personalized_rule': getattr(user_agent, 'use_personalized_rule', True),
            'state': {
                'total_watched_time': user_agent.total_watched_time,
                'watched_items': user_agent.watched_items,
                'current_category_watch_time': user_agent.current_category_watch_time
            }
        }
        
        tasks.append((user_agent_data, item_id, item_category))
    
    # 使用进程池并行处理
    clicks = []
    with mp.Pool(processes=n_workers) as pool:
        results = pool.map(_decide_click_worker, tasks)
        clicks = results
    
    return clicks

