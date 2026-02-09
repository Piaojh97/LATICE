"""
使用观看时长数据训练DIN推荐系统
优化版本，支持GPU并行训练
"""

import os
import sys
import argparse

# 添加项目根目录到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

from recommendersys.recommender import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='使用观看时长数据训练DIN推荐系统')
    parser.add_argument('--use-watch-time', type=bool, default=True, 
                        help='是否使用观看时长数据（默认True）')
    args = parser.parse_args()
    
    print("="*100)
    print("DIN推荐系统训练 - 基于观看时长数据")
    print("="*100)
    
    main(use_watch_time_data=args.use_watch_time)

