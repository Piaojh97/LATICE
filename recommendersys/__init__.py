"""
Package initialization: device setup, process title, and dynamic recommender import.
"""

import torch
import importlib
import warnings
from typing import Optional
from .config import ALGORITHM_MODULE, ALGORITHM_CLASS

warnings.filterwarnings('ignore')


def setup_device(gpu_id: Optional[int] = None):
    """
    Select the torch device (CUDA or CPU).

    Args:
        gpu_id: CUDA device index (0, 1, ...). None uses default cuda:0 when available.

    Returns:
        torch.device instance.
    """
    if torch.cuda.is_available():
        if gpu_id is not None:
            if gpu_id < 0 or gpu_id >= torch.cuda.device_count():
                print(f"Warning: GPU {gpu_id} is invalid; {torch.cuda.device_count()} device(s) available.")
                print("Using default GPU: cuda:0")
                gpu_id = 0
            device = torch.device(f"cuda:{gpu_id}")
            print(f"Using GPU device: {device}")
            print(f"GPU name: {torch.cuda.get_device_name(gpu_id)}")
        elif torch.cuda.device_count() > 1:
            device = torch.device("cuda:0")
            print(f"Found {torch.cuda.device_count()} GPU(s); using primary device: {device}")
            print(f"GPU name: {torch.cuda.get_device_name(0)}")
        else:
            device = torch.device("cuda:0")
            print(f"Using GPU device: {device}")
            print(f"GPU name: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print(f"CUDA not available; using CPU: {device}")

    return device


def setup_process_name(process_name: str = "user_rec"):
    """
    Set the process title (requires setproctitle).

    Args:
        process_name: Title to set; default is \"user_rec\".
    """
    try:
        import setproctitle
        setproctitle.setproctitle(process_name)
        print(f"Process title set to: {process_name}")
    except ImportError:
        print("Warning: setproctitle is not installed; cannot set process title. pip install setproctitle")


def load_recommender_class():
    """
    Dynamically import the recommender class from config.

    Returns:
        Recommender class object.
    """
    algorithm_module = importlib.import_module(ALGORITHM_MODULE)
    RecommenderClass = getattr(algorithm_module, ALGORITHM_CLASS)
    return RecommenderClass
