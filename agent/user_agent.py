import json
import numpy as np
from typing import Dict, List, Optional, Tuple
import random
import os
import time
from collections import defaultdict, Counter

# 尝试导入mem0，如果未安装则使用简单的内存存储
try:
    from mem0 import Memory
    HAS_MEM0 = True
except ImportError:
    HAS_MEM0 = False
    print("警告: mem0未安装，将使用简单的内存存储。安装命令: pip install mem0ai")

# 尝试导入OpenAI客户端
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("警告: openai未安装，将使用简单规则决策。安装命令: pip install openai")

# 导入LLM配置
try:
    from recommendersys.config import LLM_CONFIG
except ImportError:
    try:
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from recommendersys.config import LLM_CONFIG
    except ImportError:
        LLM_CONFIG = {}
        print("警告: 无法导入LLM_CONFIG，将使用环境变量或默认值")


class UserAgent:
    """
    用户Agent类，根据persona决定是否观看推荐物品
    """
    
    def __init__(self, persona: Dict, random_seed: Optional[int] = None, 
                 mem0_config: Optional[Dict] = None,
                 llm_api_key: Optional[str] = None,
                 llm_model: Optional[str] = None,
                 llm_base_url: Optional[str] = None,
                 use_llm: bool = True,
                 use_personalized_rule: bool = True,
                 rule_registry = None):
        """
        初始化用户Agent
        """
        self.persona = persona
        self.user_id = persona['user_id']
        
        # 个性化规则支持
        self.use_personalized_rule = use_personalized_rule
        self._personalized_rule_func = None
        if self.use_personalized_rule:
            try:
                from agent.llm_rules.rule_registry import get_registry
                if rule_registry is None:
                    rule_registry = get_registry()
                self._rule_registry = rule_registry
                # 延迟编译规则（在首次调用时编译）
            except ImportError:
                self.use_personalized_rule = False
                print(f"警告: 无法导入规则注册表，将使用默认决策规则")
        
        # 获取用户年龄
        self.age = persona.get('age', 30)  # 默认30岁
        self.age_range = persona.get('age_range', '31-40')
        
        # 获取用户性别
        self.gender = persona.get('gender', '')
        
        # LLM配置
        self.use_llm = use_llm and OPENAI_AVAILABLE
        self.llm_api_key = llm_api_key or LLM_CONFIG.get('api_key') or os.getenv('OPENAI_API_KEY')
        self.llm_model = llm_model or LLM_CONFIG.get('model', 'deepseek-chat')
        self.llm_base_url = llm_base_url or LLM_CONFIG.get('base_url', 'https://api.deepseek.com')
        
        # 初始化OpenAI客户端
        self.llm_client = None
        if self.use_llm and self.llm_api_key:
            try:
                self.llm_client = OpenAI(
                    api_key=self.llm_api_key,
                    base_url=self.llm_base_url,
                    timeout=60.0
                )
            except Exception as e:
                print(f"警告: 初始化LLM客户端失败: {e}")
                self.use_llm = False
        
        # 用户特征指标（使用真实数据）
        base_patience_index = persona.get('patience_index', 0.5)
        base_tolerance_index = persona.get('tolerance_index', 0.5)
        
        # 使用真实的watched_search1作为探索指数（基础值）
        base_watched_search1 = persona.get('watched_search1', 0.1)
        if base_watched_search1 is None:
            base_watched_search1 = persona.get('exploration_bias', 0.1)
        
        # 使用真实的watch_entropy_1st
        self.watch_entropy_1st = persona.get('watch_entropy_1st', 0.5)
        if self.watch_entropy_1st is None:
            self.watch_entropy_1st = persona.get('watch_entropy', 0.5)
        
        # 使用真实的activeness
        self.activeness = persona.get('activeness', 0.5)
        
        # 使用真实的attention_span1和top10avg
        self.attention_span1 = persona.get('attention_span1', 50.0)
        self.top10avg = persona.get('top10avg', 150.0)
        
        # 根据年龄调整探索性（watched_search1）
        if self.age <= 30:
            # 年轻用户：保持或略微提升（最多提升20%）
            age_factor = 1.0 + (30 - self.age) * 0.005  # 18岁：1.06, 30岁：1.0
            self.exploration_bias = min(0.9, base_watched_search1 * age_factor)
        elif self.age <= 50:
            # 中年用户：降低探索性（降低10-30%）
            age_factor = 0.9 - (self.age - 30) * 0.01  # 31岁：0.9, 50岁：0.7
            self.exploration_bias = max(0.15, base_watched_search1 * age_factor)
        else:
            # 年长用户：显著降低探索性（降低40-60%），更容易陷入信息茧房
            age_factor = 0.6 - (self.age - 50) * 0.01  # 51岁：0.6, 70岁：0.4
            self.exploration_bias = max(0.05, base_watched_search1 * age_factor)
        
        self.base_exploration_bias = base_watched_search1
        
        # 根据年龄调整忍耐指数
        if self.age <= 30:
            # 年轻用户：更高的忍耐度（更愿意尝试新内容）
            self.tolerance_index = min(0.8, base_tolerance_index * 1.2)
        elif self.age <= 50:
            # 中年用户：中等忍耐度
            self.tolerance_index = base_tolerance_index
        else:
            # 年长用户：更低的忍耐度（更保守）
            self.tolerance_index = max(0.2, base_tolerance_index * 0.7)
        
        # 耐心指数保持原值（年龄对耐心的影响较小）
        self.patience_index = base_patience_index
        
        # 用户状态（当前轮次）
        self.total_watched_time = 0.0 
        self.watched_items = []
        self.current_category_watch_time = {} 
        self.current_seq = 0
        # 当前轮次编号（用于个性化规则）
        self.current_round = 1
        self.interaction_round = 1
        # 最近的决策选择（用于个性化规则）
        # 格式: [{'item_id': int, 'category': int, 'watched': bool, 'timestamp': float}, ...]
        self.recent_choices = []  # 存储最近的选择（例如最近10-20个）
        self.max_recent_choices = 20  # 最多保存多少个最近选择 
        
        # 初始化mem0记忆系统
        self.memory = None
        self._category_total_watch_time = {}  # 所有轮次的类别累计观看时长（从mem0加载）
        self._seq_watch_history = []
        
        if HAS_MEM0 and mem0_config is not None:
            try:
                self.memory = Memory.from_config(mem0_config)

                self._load_seq_watch_history()
            except Exception as e:
                self.memory = None
        
        # 设置随机种子
        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)
    
    def _load_category_memories(self):
        """
        从mem0加载用户的类别累计观看时长记忆
        """
        if self.memory is None:
            return
        
        try:
            # 搜索用户的类别观看记忆
            memories = self.memory.search(
                query="category watch time total duration",
                user_id=str(self.user_id),
                limit=100
            )
            
            # 解析记忆，提取类别观看时长
            for memory in memories:
                metadata = memory.get('metadata', {})
                if 'category_id' in metadata and 'total_watch_time' in metadata:
                    category_id = int(metadata['category_id'])
                    total_time = float(metadata['total_watch_time'])
                    self._category_total_watch_time[category_id] = total_time
        except Exception as e:
            print(f"警告: 加载类别记忆失败: {e}")
            self._category_total_watch_time = {}
    
    def _update_category_memory(self, category_id: int, additional_time: float):
        """
        更新mem0中某个类别的累计观看时长记忆
        """
        if self.memory is None:
            # 如果没有mem0，使用内存存储
            self._category_total_watch_time[category_id] = \
                self._category_total_watch_time.get(category_id, 0.0) + additional_time
            return
        
        try:
            # 更新累计观看时长
            current_total = self._category_total_watch_time.get(category_id, 0.0)
            new_total = current_total + additional_time
            self._category_total_watch_time[category_id] = new_total
            
            # 更新或创建mem0记忆
            memory_text = f"User has watched videos in category {category_id} for a total of {new_total:.2f} minutes across all sessions"
            
            # 尝试查找现有记忆
            try:
                memories = self.memory.search(
                    query=f"category {category_id} watch time",
                    user_id=str(self.user_id),
                    limit=10
                )
                
                # 查找匹配的记忆
                existing_memory = None
                for mem in memories:
                    if mem.get('metadata', {}).get('category_id') == category_id:
                        existing_memory = mem
                        break
                
                if existing_memory:
                    # 更新现有记忆
                    self.memory.update(
                        memory_id=existing_memory['id'],
                        data=memory_text,
                        metadata={
                            'category_id': category_id,
                            'total_watch_time': new_total,
                            'updated_at': str(int(time.time()))
                        }
                    )
                else:
                    # 创建新记忆
                    self.memory.add(
                        memory_text,
                        user_id=str(self.user_id),
                        metadata={
                            'category_id': category_id,
                            'total_watch_time': new_total,
                            'created_at': str(int(time.time()))
                        }
                    )
            except Exception as e:
                # 如果mem0操作失败，至少更新内存中的值
                self._category_total_watch_time[category_id] = new_total
                print(f"警告: 更新mem0记忆失败: {e}")
        except Exception as e:
            print(f"警告: 更新类别记忆失败: {e}")
    
    def _save_seq_watch_history(self):
        """
        保存当前seq的观看历史到mem0（只保留最近3个seq）
        """
        if self.memory is None:
            # 如果没有mem0，使用内存存储
            seq_data = {
                'seq_id': self.current_seq,
                'category_watch_time': dict(self.current_category_watch_time)
            }
            self._seq_watch_history.append(seq_data)
            # 只保留最近3个seq
            if len(self._seq_watch_history) > 3:
                self._seq_watch_history.pop(0)
            return
        
        try:
            # 保存当前seq的观看历史
            seq_data = {
                'seq_id': self.current_seq,
                'category_watch_time': dict(self.current_category_watch_time)
            }
            
            # 构建记忆文本
            category_summary = ', '.join([
                f"类别{cat_id}: {time:.1f}分钟"
                for cat_id, time in sorted(self.current_category_watch_time.items())
            ])
            memory_text = f"User watched videos in seq {self.current_seq}. Category watch time: {category_summary}"
            
            # 保存到mem0
            self.memory.add(
                memory_text,
                user_id=str(self.user_id),
                metadata={
                    'seq_id': self.current_seq,
                    'category_watch_time': json.dumps(self.current_category_watch_time),
                    'created_at': str(int(time.time()))
                }
            )
            
            # 更新内存中的历史记录
            self._seq_watch_history.append(seq_data)
            # 只保留最近3个seq
            if len(self._seq_watch_history) > 3:
                self._seq_watch_history.pop(0)
                
        except Exception as e:
            print(f"警告: 保存seq观看历史失败: {e}")
            # 至少更新内存中的记录
            seq_data = {
                'seq_id': self.current_seq,
                'category_watch_time': dict(self.current_category_watch_time)
            }
            self._seq_watch_history.append(seq_data)
            if len(self._seq_watch_history) > 3:
                self._seq_watch_history.pop(0)
    
    def _load_seq_watch_history(self):
        """
        从mem0加载过去3个seq的观看历史
        """
        if self.memory is None:
            return
        
        try:
            # 搜索用户的seq观看历史
            memories = self.memory.search(
                query="seq watch history category watch time",
                user_id=str(self.user_id),
                limit=10
            )
            
            # 解析记忆，提取seq观看历史
            seq_histories = []
            for memory in memories:
                metadata = memory.get('metadata', {})
                if 'seq_id' in metadata and 'category_watch_time' in metadata:
                    seq_id = int(metadata['seq_id'])
                    category_watch_time_str = metadata['category_watch_time']
                    try:
                        category_watch_time = json.loads(category_watch_time_str)
                        seq_histories.append({
                            'seq_id': seq_id,
                            'category_watch_time': category_watch_time
                        })
                    except:
                        continue
            
            # 按seq_id排序，取最近3个
            seq_histories.sort(key=lambda x: x['seq_id'], reverse=True)
            self._seq_watch_history = seq_histories[:3]
            
        except Exception as e:
            print(f"警告: 加载seq观看历史失败: {e}")
            self._seq_watch_history = []
    
    def get_total_category_watch_time(self, category_id: int) -> float:
        """
        获取某个类别的累计观看时长（所有轮次）
        """
        return self._category_total_watch_time.get(category_id, 0.0)
    
    def _format_persona_for_llm(self) -> str:
        """
        格式化persona用于LLM决策
        """
        text = f"用户ID: {self.user_id}\n"
        text += f"年龄: {self.age}岁 ({self.age_range})\n\n"
        
        # 用户画像描述
        if 'persona_description' in self.persona:
            text += f"用户画像: {self.persona['persona_description']}\n\n"
        
        # 内容偏好
        if 'content_preferences' in self.persona:
            prefs = self.persona['content_preferences']
            if isinstance(prefs, dict):
                if 'preferred_categories' in prefs:
                    text += "偏好类别:\n"
                    for cat_info in prefs['preferred_categories'][:5]:
                        cat_id = cat_info.get('category_id', 'N/A')
                        prop = cat_info.get('proportion', 0)
                        text += f"  类别{cat_id}: {prop*100:.1f}%\n"
                    text += "\n"
        
        # 行为特征
        if 'viewing_behavior' in self.persona:
            text += f"观看行为特征: {self.persona['viewing_behavior']}\n\n"
        
        # 探索性分析
        if 'exploration_analysis' in self.persona:
            exp_analysis = self.persona['exploration_analysis']
            if isinstance(exp_analysis, dict) and 'description' in exp_analysis:
                text += f"探索性特征: {exp_analysis['description']}\n\n"
        
        # 注意力特征
        if 'attention_analysis' in self.persona:
            att_analysis = self.persona['attention_analysis']
            if isinstance(att_analysis, dict) and 'description' in att_analysis:
                text += f"注意力特征: {att_analysis['description']}\n\n"
        
        return text
    
    def _format_seq_history_for_llm(self) -> str:
        """
        格式化过去3个seq的观看历史用于LLM决策
        """
        if len(self._seq_watch_history) == 0:
            return "历史观看记录: 无（新用户）\n"
        
        text = "过去3个时间段的观看历史:\n"
        for seq_data in self._seq_watch_history:
            seq_id = seq_data['seq_id']
            category_watch_time = seq_data['category_watch_time']
            
            if len(category_watch_time) == 0:
                continue
            
            total_time = sum(category_watch_time.values())
            text += f"  时间段{seq_id}: 总时长{total_time:.1f}分钟\n"
            
            # 按观看时长排序，显示前5个类别
            sorted_cats = sorted(
                category_watch_time.items(),
                key=lambda x: x[1],
                reverse=True
            )[:5]
            
            for cat_id, watch_time in sorted_cats:
                prop = watch_time / total_time if total_time > 0 else 0
                text += f"    类别{cat_id}: {watch_time:.1f}分钟 ({prop*100:.1f}%)\n"
        
        return text
    
    def decide_click(self, item_id: int, item_category: int) -> bool:
        """
        决定是否点击推荐物品（基于Persona指标的规则式决策）
        """
        # 直接使用规则式决策（不使用LLM）
        click_result = self._decide_click_rule_based(item_category)
        
        # 记录到最近选择中（无论是否点击都记录）
        import time
        choice_record = {
            'item_id': item_id,
            'category': item_category,
            'watched': False,  # 这里只是点击，还没观看，在decide_watch中会更新
            'clicked': click_result,
            'timestamp': time.time()
        }
        self.recent_choices.append(choice_record)
        # 保持最近选择列表不超过最大长度
        if len(self.recent_choices) > self.max_recent_choices:
            self.recent_choices = self.recent_choices[-self.max_recent_choices:]
        
        return click_result
    
    def decision_rule(self, item_category: int) -> float:
        """
        用户决策逻辑核心函数（封装决策规则）
        
        优先使用个性化规则（如果存在），否则使用默认规则。
        
        Args:
            item_category: 物品类别
        
        Returns:
            click_probability: 点击概率（0-1之间的浮点数）
        """
        # 验证watched_items格式（防止格式不一致导致的错误）
        try:
            # 在验证前，先确保watched_items是一个列表
            if not hasattr(self, 'watched_items'):
                self.watched_items = []
            elif not isinstance(self.watched_items, list):
                print(f"警告: 用户 {self.user_id} 的watched_items不是列表类型: {type(self.watched_items)}，重置为空列表")
                self.watched_items = []
            
            # 安全地验证每个元素
            if len(self.watched_items) > 0:
                self._validate_watched_items()
        except (ValueError, TypeError) as unpack_error:
            # 捕获解包错误
            error_msg = str(unpack_error)
            if "too many values to unpack" in error_msg or "not enough values to unpack" in error_msg:
                import traceback
                print(f"错误: 用户 {self.user_id} 的watched_items验证时发生解包错误: {unpack_error}")
                print(f"错误详情: {traceback.format_exc()}")
                # 强制清理watched_items，只保留格式正确的元素
                self._force_clean_watched_items()
            else:
                raise
        except Exception as e:
            import traceback
            print(f"警告: 用户 {self.user_id} 的watched_items验证失败: {e}")
            print(f"错误详情: {traceback.format_exc()}")
            # 如果验证失败，至少确保watched_items是一个列表
            if not hasattr(self, 'watched_items') or not isinstance(self.watched_items, list):
                self.watched_items = []
        
        # 如果启用个性化规则且存在，则使用个性化规则
        if self.use_personalized_rule and self._rule_registry:
            # 延迟编译规则（首次调用时）
            if self._personalized_rule_func is None:
                try:
                    self._personalized_rule_func = self._rule_registry.compile_rule(
                        str(self.user_id), self
                    )
                except Exception as compile_error:
                    # 编译失败，抛出详细错误
                    raise RuntimeError(
                        f"用户 {self.user_id} 的个性化规则编译失败: {compile_error}\n"
                        f"请检查规则代码是否存在、格式是否正确、是否有return语句。"
                    ) from compile_error
                
                # 如果编译返回None（不应该发生，因为现在会抛异常）
                if self._personalized_rule_func is None:
                    raise RuntimeError(
                        f"用户 {self.user_id} 的个性化规则编译失败：返回了None。"
                        f"请检查规则代码是否存在且可以正确编译。"
                    )
            
            # 使用个性化规则（必须使用，不允许回退）
            if self._personalized_rule_func is not None:
                try:
                    # 在执行规则前，再次验证watched_items（防止规则代码执行时出错）
                    try:
                        self._validate_watched_items()
                    except Exception as validate_error:
                        print(f"警告: 用户 {self.user_id} 在执行规则前验证watched_items失败: {validate_error}")
                    
                    result = self._personalized_rule_func(item_category)
                    # 检查返回值是否有效
                    if result is None:
                        raise ValueError(
                            f"用户 {self.user_id} 的个性化规则返回了None。"
                            f"规则代码必须返回一个0-1之间的浮点数。"
                            f"请检查规则代码是否有return语句。"
                        )
                    
                    if not isinstance(result, (int, float)):
                        raise TypeError(
                            f"用户 {self.user_id} 的个性化规则返回了无效类型: {type(result)}。"
                            f"规则代码必须返回一个0-1之间的浮点数，但返回了: {result}"
                        )
                    
                    # 确保返回值在合理范围内
                    result = float(result)
                    if 0.0 <= result <= 1.0:
                        return result
                    else:
                        # 如果超出范围，限制到[0, 1]并警告
                        result = max(0.0, min(1.0, result))
                        print(f"警告: 用户 {self.user_id} 的个性化规则返回值超出范围，已限制到[0,1]: {result}")
                        return result
                        
                except (ValueError, TypeError) as unpack_error:
                    # 捕获解包错误（"too many values to unpack"）
                    error_msg = str(unpack_error)
                    if "too many values to unpack" in error_msg or "not enough values to unpack" in error_msg:
                        import traceback
                        print(f"错误: 用户 {self.user_id} 的个性化规则执行时发生解包错误: {unpack_error}")
                        print(f"这通常是因为watched_items中的元素格式不正确。")
                        print(f"错误详情: {traceback.format_exc()}")
                        # 尝试清理watched_items并重试
                        try:
                            self._validate_watched_items()
                            # 重试一次
                            result = self._personalized_rule_func(item_category)
                            if result is None or not isinstance(result, (int, float)):
                                raise ValueError(f"规则返回了无效值: {result}")
                            result = float(result)
                            if 0.0 <= result <= 1.0:
                                return result
                            else:
                                result = max(0.0, min(1.0, result))
                                print(f"警告: 用户 {self.user_id} 的个性化规则返回值超出范围，已限制到[0,1]: {result}")
                                return result
                        except Exception as retry_error:
                            raise RuntimeError(
                                f"用户 {self.user_id} 的个性化规则执行失败（重试后）: {retry_error}\n"
                                f"原始错误: {unpack_error}\n"
                                f"规则代码必须能够正常执行并返回0-1之间的浮点数。"
                            ) from retry_error
                    else:
                        raise
                        
                except AttributeError as e:
                    # 如果是属性错误，提供更详细的提示
                    error_msg = str(e)
                    if 'current_round' in error_msg or 'interaction_round' in error_msg:
                        # 这些属性应该已经设置，如果缺失可能是初始化问题
                        if not hasattr(self, 'current_round'):
                            self.current_round = 1
                        if not hasattr(self, 'interaction_round'):
                            self.interaction_round = 1
                        # 重试一次
                        try:
                            result = self._personalized_rule_func(item_category)
                            if result is None or not isinstance(result, (int, float)):
                                raise ValueError(f"规则返回了无效值: {result}")
                            result = float(result)
                            if 0.0 <= result <= 1.0:
                                return result
                            else:
                                result = max(0.0, min(1.0, result))
                                print(f"警告: 用户 {self.user_id} 的个性化规则返回值超出范围，已限制到[0,1]: {result}")
                                return result
                        except Exception as retry_error:
                            raise RuntimeError(
                                f"用户 {self.user_id} 的个性化规则执行失败（重试后）: {retry_error}\n"
                                f"原始错误: {e}\n"
                                f"规则代码必须能够正常执行并返回0-1之间的浮点数。"
                            ) from retry_error
                    else:
                        raise RuntimeError(
                            f"用户 {self.user_id} 的个性化规则执行失败: {e}\n"
                            f"规则代码必须能够正常执行并返回0-1之间的浮点数。"
                        ) from e
                except Exception as e:
                    # 不允许回退，必须抛出错误
                    raise RuntimeError(
                        f"用户 {self.user_id} 的个性化规则执行失败: {e}\n"
                        f"规则代码必须能够正常执行并返回0-1之间的浮点数。"
                    ) from e
            else:
                # 如果规则编译失败，抛出错误（不允许回退）
                raise RuntimeError(
                    f"用户 {self.user_id} 的个性化规则编译失败或不存在。"
                    f"请确保规则代码存在且可以正确编译。"
                )
        
        # 如果没有启用个性化规则，使用默认规则
        return self._default_decision_rule(item_category)
    
    def _default_decision_rule(self, item_category: int) -> float:
        """
        决策逻辑核心函数
        """
        # 1. 获取persona中的类别偏好
        persona_prop = 0.0
        if 'content_preferences' in self.persona:
            prefs = self.persona['content_preferences']
            if isinstance(prefs, dict) and 'category_distribution' in prefs:
                persona_prop = prefs['category_distribution'].get(item_category, 0) or \
                              prefs['category_distribution'].get(str(item_category), 0)
                persona_prop = float(persona_prop)
        
        # 2. 获取历史观看偏好（当前seq的历史）
        history_prop = self._get_category_preference_from_history(item_category)
        
        # 3. 获取过去3个seq的历史偏好（从mem0加载的历史）
        seq_history_prop = self._get_category_preference_from_seq_history(item_category)
        
        # 4. 动态混合persona、当前历史、seq历史
        num_watched_items = len(self.watched_items)
        if num_watched_items < 10:
            # 前10个物品：主要依赖persona
            persona_weight = 0.6
            history_weight = 0.2
            seq_history_weight = 0.2
        elif num_watched_items < 50:
            persona_weight = 0.4
            history_weight = 0.3
            seq_history_weight = 0.3
        else:
            # 50个以上：主要依赖历史
            persona_weight = 0.2
            history_weight = 0.4
            seq_history_weight = 0.4
        
        # 混合偏好比例
        mixed_prop = persona_prop * persona_weight
        if history_prop > 0:
            mixed_prop += history_prop * history_weight
        if seq_history_prop > 0:
            mixed_prop += seq_history_prop * seq_history_weight
        
        # 5. 基础点击概率（基于偏好匹配度）
        if mixed_prop > 0.1:
            # 核心偏好类别（占比>10%）
            base_click_prob = 0.7 + min(0.2, (mixed_prop - 0.1) * 2)  # 0.7-0.9
        elif mixed_prop > 0.05:
            # 次要偏好类别（占比5-10%）
            base_click_prob = 0.5 + (mixed_prop - 0.05) * 4  # 0.5-0.7
        elif mixed_prop > 0:
            # 边缘偏好类别（占比<5%）
            base_click_prob = 0.3 + mixed_prop * 4  # 0.3-0.5
        else:
            # 新类别（未观看过）
            base_click_prob = 0.1
        
        # 6. 探索性调整
        if mixed_prop < 0.1:  # 非偏好类别
            exploration_bonus = self.exploration_bias * 0.50  # 探索指数越高，奖励越大
            
            # 根据年龄进一步调整
            if self.age <= 30:
                exploration_bonus *= 1.3
            elif self.age <= 50:
                exploration_bonus *= 1.0
            else:
                exploration_bonus *= 0.5
            
            base_click_prob = min(0.9, base_click_prob + exploration_bonus)
            
            # 如果探索指数非常低（<0.08），进一步降低点击概率（信息茧房效应）
            if self.exploration_bias < 0.08:
                base_click_prob *= 0.6  # 探索性很低时，点击非偏好类别的概率大幅降低
        
        # 7. 观看熵值调整（watch_entropy_1st）
        if self.watch_entropy_1st > 0.7:  # 高熵值用户（兴趣广泛）
            entropy_bonus = (self.watch_entropy_1st - 0.7) * 0.10  # 最多增加10%
            base_click_prob = min(0.9, base_click_prob + entropy_bonus)
        elif self.watch_entropy_1st < 0.3:  # 低熵值用户（兴趣集中，容易陷入信息茧房）
            # 低熵值且低探索性的用户，进一步降低非偏好类别的点击概率
            if mixed_prop < 0.1 and self.exploration_bias < 0.12:
                entropy_penalty = (0.3 - self.watch_entropy_1st) * 0.20  # 最多降低20%
                base_click_prob = max(0.05, base_click_prob - entropy_penalty)
        
        # 8. 活跃度调整（activeness）
        if self.activeness > 0.8:  # 高活跃度用户
            activeness_bonus = (self.activeness - 0.8) * 0.05  # 最多增加5%
            base_click_prob = min(0.9, base_click_prob + activeness_bonus)
        elif self.activeness < 0.4:  # 低活跃度用户（更保守）
            if mixed_prop < 0.1:
                activeness_penalty = (0.4 - self.activeness) * 0.10  # 最多降低10%
                base_click_prob = max(0.05, base_click_prob - activeness_penalty)
        
        # 9. 耐心指数调整（patience_index）
        # 如果最近观看过该类别，根据耐心指数决定是否继续观看
        if history_prop > 0.3:  # 最近频繁观看该类别
            if self.patience_index > 0.7:
                # 有耐心的用户：继续观看概率较高
                patience_bonus = (self.patience_index - 0.7) * 0.10  # 最多增加10%
                base_click_prob = min(0.9, base_click_prob + patience_bonus)
            elif self.patience_index < 0.3:
                # 缺乏耐心的用户：可能想换类别
                patience_penalty = (0.3 - self.patience_index) * 0.15  # 最多降低15%
                base_click_prob = max(0.1, base_click_prob - patience_penalty)
        
        # 10. 忍耐指数调整（tolerance_index）
        if mixed_prop < 0.05:  # 极低偏好类别
            if self.tolerance_index > 0.5:
                # 忍耐度高的用户：更愿意尝试非偏好类别
                tolerance_bonus = (self.tolerance_index - 0.5) * 0.10  # 最多增加10%
                base_click_prob = min(0.9, base_click_prob + tolerance_bonus)
            elif self.tolerance_index < 0.2:
                # 忍耐度低的用户：不愿意尝试非偏好类别
                tolerance_penalty = (0.2 - self.tolerance_index) * 0.15  # 最多降低15%
                base_click_prob = max(0.05, base_click_prob - tolerance_penalty)
        
        # 11. 注意力时长调整（attention_span1）
        # 注意力长的用户更愿意点击高质量内容（偏好类别）
        if mixed_prop > 0.1 and self.attention_span1 > 60:
            attention_bonus = (self.attention_span1 - 60) / 100 * 0.05  # 最多增加5%
            base_click_prob = min(0.9, base_click_prob + attention_bonus)
        
        # 12. 连续性偏好调整
        # 如果最近一直观看同一类别，可能想换类别（取决于耐心）
        if len(self.watched_items) > 20:
            recent_categories = []
            for item in self.watched_items[-10:]:
                try:
                    # 使用索引访问而不是解包
                    if isinstance(item, (tuple, list)) and len(item) == 3:
                        cat = item[1]  # 第二个元素是类别
                        recent_categories.append(cat)
                except (ValueError, TypeError, IndexError, AttributeError):
                    continue
            if len(recent_categories) > 0 and len(set(recent_categories)) == 1 and recent_categories[0] == item_category:
                # 最近10个物品都是同一类别
                if self.patience_index < 0.5:
                    # 缺乏耐心的用户：想换类别
                    base_click_prob *= 0.7
        
        # 13. 信息茧房累积效应：根据历史观看的类别集中度动态调整
        if len(self.watched_items) > 20:  # 有足够的历史数据
            n_recent = min(30, len(self.watched_items))
            recent_items = self.watched_items[-n_recent:]
            
            # 统计各类别的观看时长
            category_watch_time = defaultdict(float)
            for item in recent_items:
                try:
                    # 使用索引访问而不是解包
                    if isinstance(item, (tuple, list)) and len(item) == 3:
                        cat = item[1]  # 第二个元素是类别
                        watch_time = item[2]  # 第三个元素是观看时长
                        category_watch_time[cat] += float(watch_time)
                except (ValueError, TypeError, IndexError, AttributeError):
                    continue
            
            total_recent_time = sum(category_watch_time.values())
            if total_recent_time > 0:
                # 计算Top1类别的集中度
                sorted_categories = sorted(
                    category_watch_time.items(),
                    key=lambda x: x[1],
                    reverse=True
                )
                if len(sorted_categories) > 0:
                    top_category_time = sorted_categories[0][1]
                    top_category_concentration = top_category_time / total_recent_time
                    if top_category_concentration > 0.6 and mixed_prop < 0.1:
                        if top_category_concentration <= 0.8:
                            cocoon_penalty = (top_category_concentration - 0.6) * 1.0
                        else:
                            cocoon_penalty = 0.2 + (top_category_concentration - 0.8) * 1.5 
                        base_click_prob = max(0.05, base_click_prob * (1 - cocoon_penalty))
        
        # 14. 最终概率调整（确保在合理范围内）
        base_click_prob = max(0.05, min(0.95, base_click_prob))
        
        return base_click_prob
    
    def _decide_click_rule_based(self, item_category: int) -> bool:
        """
        基于Persona指标的规则式决策
        
        调用decision_rule获取点击概率，然后进行随机判断
        
        Args:
            item_category: 物品类别
        
        Returns:
            click: 是否点击
        """
        # 调用决策逻辑函数获取点击概率
        click_probability = self.decision_rule(item_category)
        
        # 基于概率进行随机判断
        return random.random() < click_probability
    
    def _get_category_preference_from_seq_history(self, category: int) -> float:
        """
        从过去3个seq的历史中获取类别偏好分数（0-1）
        
        Args:
            category: 类别ID
        
        Returns:
            偏好分数（0-1）
        """
        if len(self._seq_watch_history) == 0:
            return 0.0
        
        # 统计该类别在过去3个seq中的总观看时长
        total_seq_time = 0.0
        total_all_time = 0.0
        
        for seq_data in self._seq_watch_history:
            category_watch_time = seq_data['category_watch_time']
            seq_total = sum(category_watch_time.values())
            total_all_time += seq_total
            total_seq_time += category_watch_time.get(category, 0.0)
        
        if total_all_time == 0:
            return 0.0
        
        # 归一化到0-1
        preference = min(1.0, total_seq_time / total_all_time * 2)  # 乘以2以放大影响
        
        return preference
    
    def _decide_click_simple(self, item_category: int) -> bool:
        """
        简单决策规则（备用方法，保持兼容性）
        """
        return self._decide_click_rule_based(item_category)
    
    def _decide_click_from_history(self, item_category: int) -> bool:
        """
        从历史观看数据中决定是否点击（备用方法）
        """
        # 获取类别偏好分数
        category_preference = self._get_category_preference_from_history(item_category)
        
        # 如果类别在偏好类别中（偏好分数>0.5），点击概率较高
        if category_preference > 0.5:
            # 偏好分数越高，点击概率越高（50%-90%）
            click_prob = 0.5 + (category_preference - 0.5) * 0.8  # 0.5 -> 0.5, 1.0 -> 0.9
            return random.random() < click_prob
        elif category_preference > 0.3:
            # 中等偏好（30%-50%），点击概率中等（30%-50%）
            click_prob = 0.3 + (category_preference - 0.3) * 1.0  # 0.3 -> 0.3, 0.5 -> 0.5
            return random.random() < click_prob
        else:
            # 低偏好或新类别，点击概率较低（20%）
            return random.random() < 0.2
    
    def _get_category_preference_from_history(self, category: int) -> float:
        """
        从历史观看数据中获取类别偏好分数（0-1）
        
        Args:
            category: 类别ID
        
        Returns:
            偏好分数（0-1）
        """
        if len(self.watched_items) == 0:
            # 没有历史数据，返回低偏好
            return 0.2
        
        # 统计该类别在历史观看中的占比
        # 安全处理：检查每个元素是否为3元组
        category_watch_times = []
        for idx, item in enumerate(self.watched_items):
            try:
                # 首先检查是否为序列类型
                if not isinstance(item, (tuple, list)):
                    continue
                
                # 检查长度
                if len(item) != 3:
                    continue
                
                # 安全解包：使用索引访问而不是解包
                try:
                    cat = item[1]  # 第二个元素是类别
                    watch_time = item[2]  # 第三个元素是观看时长
                    if cat == category:
                        category_watch_times.append(watch_time)
                except (IndexError, TypeError) as e:
                    # 索引访问失败，跳过该元素
                    continue
            except (ValueError, TypeError, AttributeError) as e:
                # 任何其他错误，跳过该元素
                continue
        
        if len(category_watch_times) == 0:
            # 新类别，返回低偏好
            return 0.2
        
        # 计算该类别的总观看时长占比
        # 安全处理：只统计格式正确的元素
        total_watch_time = 0.0
        for item in self.watched_items:
            try:
                # 检查是否为序列类型且长度为3
                if isinstance(item, (tuple, list)) and len(item) == 3:
                    # 使用索引访问而不是解包
                    wt = item[2]  # 第三个元素是观看时长
                    total_watch_time += float(wt)
            except (ValueError, TypeError, IndexError, AttributeError):
                # 跳过格式不正确的元素
                continue
        
        category_total_time = sum(category_watch_times)
        
        if total_watch_time == 0:
            return 0.2
        
        # 归一化到0-1（假设最多占50%）
        preference = min(1.0, (category_total_time / total_watch_time) / 0.5)
        
        return preference
    
    def _validate_watched_items(self):
        """
        验证和清理watched_items，确保所有元素都是3元组格式 (item_id, category, watch_time)
        如果发现格式不正确的元素，会打印警告并移除它们
        """
        if not hasattr(self, 'watched_items') or not isinstance(self.watched_items, list):
            self.watched_items = []
            return
        
        valid_items = []
        invalid_count = 0
        for idx, item in enumerate(self.watched_items):
            try:
                # 首先检查是否为序列类型
                if not isinstance(item, (tuple, list)):
                    invalid_count += 1
                    print(f"警告: 用户 {self.user_id} 的watched_items[{idx}]不是元组或列表: {item}，类型: {type(item)}")
                    continue
                
                # 检查长度
                item_len = len(item)
                if item_len != 3:
                    invalid_count += 1
                    print(f"警告: 用户 {self.user_id} 的watched_items[{idx}]长度不正确: {item_len} (期望3)，内容: {item}")
                    continue
                
                # 使用索引访问验证（避免解包错误）
                try:
                    item_id = item[0]
                    cat = item[1]
                    watch_time = item[2]
                except (IndexError, TypeError) as access_error:
                    # 如果索引访问失败，说明元素数量不对或类型不对
                    invalid_count += 1
                    print(f"警告: 用户 {self.user_id} 的watched_items[{idx}]索引访问失败: {access_error}，内容: {item}")
                    continue
                
                # 验证元素类型，并自动转换类型
                # 尝试将 item_id 转换为整数（兼容字符串类型的 item_id）
                try:
                    item_id_int = int(item_id) if not isinstance(item_id, int) else item_id
                except (ValueError, TypeError):
                    invalid_count += 1
                    print(f"警告: 用户 {self.user_id} 的watched_items[{idx}] item_id无法转换为整数: {item_id}，类型: {type(item_id)}")
                    continue
                
                # 确保 cat 是整数
                try:
                    cat_int = int(cat) if not isinstance(cat, int) else cat
                except (ValueError, TypeError):
                    invalid_count += 1
                    print(f"警告: 用户 {self.user_id} 的watched_items[{idx}] cat无法转换为整数: {cat}，类型: {type(cat)}")
                    continue
                
                # 确保 watch_time 是数值类型
                try:
                    watch_time_num = float(watch_time) if not isinstance(watch_time, (int, float)) else watch_time
                except (ValueError, TypeError):
                    invalid_count += 1
                    print(f"警告: 用户 {self.user_id} 的watched_items[{idx}] watch_time无法转换为数值: {watch_time}，类型: {type(watch_time)}")
                    continue
                
                # 所有类型都正确，添加到有效列表
                valid_items.append((item_id_int, cat_int, watch_time_num))
            except Exception as e:
                invalid_count += 1
                print(f"警告: 用户 {self.user_id} 的watched_items[{idx}]验证失败: {item}，错误: {type(e).__name__}: {e}")
        
        if invalid_count > 0:
            print(f"警告: 用户 {self.user_id} 的watched_items中有 {invalid_count} 个格式不正确的元素，已自动清理 ({len(valid_items)} 个有效元素保留)")
            self.watched_items = valid_items
    
    def _force_clean_watched_items(self):
        """
        强制清理watched_items，只保留格式正确的3元组元素
        这个方法使用最安全的方式，避免任何解包操作
        """
        if not hasattr(self, 'watched_items') or not isinstance(self.watched_items, list):
            self.watched_items = []
            return
        
        original_count = len(self.watched_items)
        valid_items = []
        for idx, item in enumerate(self.watched_items):
            try:
                # 只检查最基本的要求：是序列类型且长度正确
                if isinstance(item, (tuple, list)) and len(item) == 3:
                    # 只使用索引访问，不进行任何解包
                    try:
                        # 尝试访问三个元素，如果成功则保留
                        _ = item[0]
                        _ = item[1]
                        _ = item[2]
                        # 如果都能访问，说明格式正确
                        valid_items.append(tuple(item))
                    except (IndexError, TypeError):
                        # 索引访问失败，跳过
                        continue
            except Exception:
                # 任何其他错误，跳过
                continue
        
        self.watched_items = valid_items
        if len(valid_items) < original_count:
            print(f"警告: 用户 {self.user_id} 的watched_items已强制清理: {original_count} -> {len(valid_items)} 个有效元素")
    
    def decide_watch(self, item_id: int, item_category: int, 
                    predicted_score: float = 0.0, item_duration: float = 5.0,
                    update_memory: bool = True) -> Tuple[bool, float]:
        """
        决定是否观看推荐物品，如果观看则返回观看时长
        """
        # 使用decide_click决定是否观看
        watch = self.decide_click(item_id, item_category)
        
        if not watch:
            return False, 0.0
        
        # 如果观看，返回完整的观看时长（默认5分钟）
        watch_time = item_duration
        
        # 更新状态（当前这一轮的临时状态）
        self.total_watched_time += watch_time
        self.watched_items.append((item_id, item_category, watch_time))
        self.current_category_watch_time[item_category] = \
            self.current_category_watch_time.get(item_category, 0.0) + watch_time
        
        # 更新最近选择中的观看状态
        # 找到最近的选择记录并更新
        if hasattr(self, 'recent_choices') and self.recent_choices:
            # 查找最近一条匹配的记录（相同的item_id和category）
            for choice in reversed(self.recent_choices):
                if choice.get('item_id') == item_id and choice.get('category') == item_category:
                    choice['watched'] = True
                    choice['watch_time'] = watch_time
                    break
        
        # 是否更新跨轮次的持久记忆（mem0）
        # 对于需要在整轮结束后再一次性更新的场景，可以将 update_memory 设为 False
        if update_memory:
            self._update_category_memory(item_category, watch_time)
        
        return True, watch_time
    
    def reset_state(self):
        """重置用户状态"""
        # 保存当前seq的观看历史
        if len(self.current_category_watch_time) > 0:
            self._save_seq_watch_history()
        
        # 重置当前状态
        self.total_watched_time = 0.0
        self.watched_items = []
        self.current_category_watch_time = {}
        self.current_seq += 1  # 递增seq编号
        # 注意：不重置recent_choices，保留跨轮次的历史选择记录
    
    def get_state_summary(self) -> Dict:
        """
        获取用户当前状态
        """
        return {
            'user_id': self.user_id,
            'total_watched_time': self.total_watched_time,
            'num_watched_items': len(self.watched_items),
            'categories_watched': len(self.current_category_watch_time),
            'category_distribution': dict(self.current_category_watch_time)
        }

