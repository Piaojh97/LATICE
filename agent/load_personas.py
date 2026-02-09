"""
加载用户personas的工具函数
"""

import json
from typing import List, Dict


def load_personas(personas_path: str) -> List[Dict]:
    """
    加载用户personas
    
    Args:
        personas_path: personas JSON文件路径
    
    Returns:
        personas列表
    """
    print(f"正在加载personas: {personas_path}")
    with open(personas_path, 'r', encoding='utf-8') as f:
        personas = json.load(f)
    
    # 如果personas是字典格式（以user_id为key），转换为列表
    if isinstance(personas, dict):
        personas = list(personas.values())
    
    print(f"  加载了 {len(personas)} 个用户personas")
    return personas

