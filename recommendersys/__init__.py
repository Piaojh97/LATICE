"""
初始化模块
包含设备设置、模型导入等初始化逻辑
"""

import torch
import importlib
import warnings
from typing import Optional
from .config import ALGORITHM_MODULE, ALGORITHM_CLASS

warnings.filterwarnings('ignore')


def setup_device(gpu_id: Optional[int] = None):
    """
    设置GPU设备
    
    Args:
        gpu_id: 指定的GPU设备ID（0, 1, 2, 3等），None表示使用默认（cuda:0）
    
    Returns:
        device: torch.device对象
    """
    if torch.cuda.is_available():
        if gpu_id is not None:
            # 检查指定的GPU ID是否有效
            if gpu_id < 0 or gpu_id >= torch.cuda.device_count():
                print(f"警告: 指定的GPU {gpu_id} 无效，可用GPU数量: {torch.cuda.device_count()}")
                print(f"将使用默认GPU: cuda:0")
                gpu_id = 0
            device = torch.device(f"cuda:{gpu_id}")
            print(f"使用指定的GPU设备: {device}")
            print(f"GPU名称: {torch.cuda.get_device_name(gpu_id)}")
        elif torch.cuda.device_count() > 1:
            # 使用cuda:0作为主设备，与DataParallel兼容（DataParallel使用device_ids[0]作为主设备）
            device = torch.device("cuda:0")
            print(f"检测到 {torch.cuda.device_count()} 个GPU，使用主设备: {device}")
            print(f"GPU名称: {torch.cuda.get_device_name(0)}")
        else:
            device = torch.device("cuda:0")
            print(f"使用GPU设备: {device}")
            print(f"GPU名称: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print(f"CUDA不可用，使用CPU: {device}")
    
    return device


def setup_process_name(process_name: str = "xinran_rec"):
    """
    设置进程名称
    
    Args:
        process_name: 进程名称，默认为 "xinran_rec"
    """
    try:
        import setproctitle
        setproctitle.setproctitle(process_name)
        print(f"进程名称已设置为: {process_name}")
    except ImportError:
        print("警告: setproctitle 未安装，无法设置进程名称。请运行: pip install setproctitle")


def load_recommender_class():
    """
    动态加载推荐器类
    Returns:
        RecommenderClass: 推荐器类
    """
    algorithm_module = importlib.import_module(ALGORITHM_MODULE)
    RecommenderClass = getattr(algorithm_module, ALGORITHM_CLASS)
    return RecommenderClass

