"""
个性化决策规则注册表
用于存储和调用LLM生成的个性化decision_rule函数
"""

import json
import os
from typing import Dict, Callable, Optional
import types


class RuleRegistry:
    """
    决策规则注册表
    管理所有用户的个性化决策规则
    """
    
    def __init__(self, rules_file: Optional[str] = None):
        """
        初始化规则注册表
        
        Args:
            rules_file: 规则文件路径（JSON格式）
        """
        self.rules: Dict[str, str] = {}  # user_id -> 函数体代码
        self.compiled_rules: Dict[str, Callable] = {}  # user_id -> 编译后的函数
        
        if rules_file and os.path.exists(rules_file):
            self.load_rules(rules_file)
    
    def load_rules(self, rules_file: str):
        """
        从文件加载规则
        
        Args:
            rules_file: 规则文件路径
        """
        print(f"加载规则文件: {rules_file}")
        if not os.path.exists(rules_file):
            raise FileNotFoundError(f"规则文件不存在: {rules_file}")
        with open(rules_file, 'r', encoding='utf-8') as f:
            self.rules = json.load(f)
        print(f"已加载 {len(self.rules)} 个用户的规则")
        # 验证规则文件格式
        if not isinstance(self.rules, dict):
            raise ValueError(f"规则文件格式错误: 期望字典类型，得到 {type(self.rules)}")
        # 显示前几个用户ID作为示例
        if self.rules:
            sample_ids = list(self.rules.keys())[:3]
            print(f"规则文件示例用户ID（前3个）: {sample_ids}")
    
    def save_rules(self, rules_file: str):
        """
        保存规则到文件
        
        Args:
            rules_file: 规则文件路径
        """
        with open(rules_file, 'w', encoding='utf-8') as f:
            json.dump(self.rules, f, ensure_ascii=False, indent=2)
        print(f"已保存 {len(self.rules)} 个用户的规则到: {rules_file}")
    
    def get_rule_code(self, user_id: str) -> Optional[str]:
        """
        获取用户的规则代码（字符串）
        
        Args:
            user_id: 用户ID
        
        Returns:
            函数体代码字符串，如果不存在则返回None
        """
        user_id_str = str(user_id)
        if user_id_str not in self.rules:
            # 调试信息：显示可用的用户ID范围
            if self.rules:
                available_ids = list(self.rules.keys())[:5]
                print(f"调试: 查找用户ID '{user_id_str}'，但规则文件中不存在。")
                print(f"调试: 规则文件中共有 {len(self.rules)} 个用户的规则")
                print(f"调试: 规则文件中的前5个用户ID示例: {available_ids}")
                print(f"调试: 用户ID类型检查 - 查找类型: {type(user_id_str)}, 规则文件键类型: {type(available_ids[0]) if available_ids else 'N/A'}")
            return None
        return self.rules.get(user_id_str)
    
    def _preprocess_rule_code(self, rule_code: str) -> str:
        """
        预处理规则代码，自动修复常见错误（不修改原始规则文件）
        
        主要修复：
        1. .log() 调用 -> math.log()
        2. 其他常见的方法调用错误
        
        Args:
            rule_code: 原始规则代码
        
        Returns:
            修复后的规则代码
        """
        import re
        
        # 修复 .log() 调用：将 value.log() 转换为 math.log(value)
        # 使用正则表达式匹配常见模式
        
        # 模式1: 变量名.log() 或 变量名.log(参数)
        # 例如: x.log() -> math.log(x)
        # 例如: x.log(2) -> math.log(x, 2)
        def replace_var_log(match):
            var = match.group(1)
            params = match.group(2).strip() if match.group(2) else ''
            if params:
                return f'math.log({var}, {params})'
            else:
                return f'math.log({var})'
        
        # 先处理简单的变量.log()模式（最常见）
        rule_code = re.sub(
            r'([a-zA-Z_][a-zA-Z0-9_]*)\s*\.\s*log\s*\(([^)]*)\)',
            replace_var_log,
            rule_code
        )
        
        # 模式2: (表达式).log() 或 (表达式).log(参数)
        # 例如: (a + b).log() -> math.log(a + b)
        # 注意：这个模式可能匹配到嵌套括号，需要小心处理
        # 使用更保守的方法：只匹配简单的括号表达式
        def replace_expr_log(match):
            expr = match.group(1)  # 括号内的表达式
            params = match.group(2).strip() if match.group(2) else ''
            if params:
                return f'math.log({expr}, {params})'
            else:
                return f'math.log({expr})'
        
        # 匹配 (简单表达式).log()，避免匹配复杂嵌套
        # 这个正则表达式匹配括号内不包含括号的表达式
        rule_code = re.sub(
            r'\(([^()]+)\)\s*\.\s*log\s*\(([^)]*)\)',
            replace_expr_log,
            rule_code
        )
        
        # 如果还有未修复的.log(，尝试更通用的方法
        # 查找所有剩余的 .log( 并尝试修复（作为最后的后备）
        if '.log(' in rule_code:
            # 使用更简单的方法：查找所有 .log( 并尝试向前查找表达式
            # 这是一个保守的后备方案
            lines = rule_code.split('\n')
            fixed_lines = []
            for line in lines:
                if '.log(' in line:
                    # 尝试修复：查找标识符或简单表达式后跟.log(
                    # 如果无法自动修复，保持原样（会在运行时报错，但至少不会破坏代码）
                    pass  # 保持原样，让前面的正则表达式处理
                fixed_lines.append(line)
            rule_code = '\n'.join(fixed_lines)
        
        return rule_code
    
    def compile_rule(self, user_id: str, user_agent_instance) -> Optional[Callable]:
        """
        编译用户的规则代码为可调用函数
        
        Args:
            user_id: 用户ID
            user_agent_instance: UserAgent实例（用于绑定self）
        
        Returns:
            编译后的函数，如果失败则返回None
        """
        if user_id in self.compiled_rules:
            return self.compiled_rules[user_id]
        
        rule_code = self.get_rule_code(user_id)
        if not rule_code:
            raise ValueError(
                f"用户 {user_id} 的规则代码不存在。"
                f"请确保已生成该用户的个性化规则代码。"
            )
        
        # 预处理规则代码，自动修复常见错误
        try:
            rule_code = self._preprocess_rule_code(rule_code)
        except Exception as e:
            # 如果预处理失败，使用原始代码（可能会在编译时失败）
            print(f"警告: 规则代码预处理失败: {e}，使用原始代码")
        
        try:
            # 检测规则代码是完整函数还是函数体
            # 如果第一行（去除空行后）以"def decision_rule"开始，说明是完整函数
            lines = rule_code.split('\n')
            first_non_empty_line = None
            for line in lines:
                if line.strip():
                    first_non_empty_line = line.strip()
                    break
            
            is_complete_function = first_non_empty_line and first_non_empty_line.startswith('def decision_rule')
            
            if is_complete_function:
                # 已经是完整函数，直接使用
                func_code = rule_code
            else:
                # 规则代码是函数体，需要包装成完整函数
                # 改进的缩进处理：保持代码块的相对缩进结构
                
                # 找到最小缩进（用于规范化）
                min_indent = float('inf')
                for line in lines:
                    if line.strip():  # 非空行
                        indent = len(line) - len(line.lstrip())
                        min_indent = min(min_indent, indent)
                
                # 如果所有行都没有缩进，min_indent 会是 inf，设为0
                if min_indent == float('inf'):
                    min_indent = 0
                
                # 规范化缩进：移除最小缩进，然后统一添加4个空格作为函数体基础缩进
                indented_lines = []
                for line in lines:
                    if line.strip():  # 非空行
                        # 计算当前行的缩进
                        current_indent = len(line) - len(line.lstrip())
                        # 移除最小缩进，得到相对缩进
                        relative_indent = current_indent - min_indent
                        # 添加函数体基础缩进（4个空格）+ 相对缩进
                        base_indent = '    '  # 4个空格
                        relative_indent_str = ' ' * relative_indent
                        indented_line = base_indent + relative_indent_str + line.lstrip()
                        indented_lines.append(indented_line)
                    else:
                        # 空行保持原样
                        indented_lines.append('')
                
                func_body = '\n'.join(indented_lines)
                
                # 验证代码是否有基本结构（至少有一行非空代码）
                if not func_body.strip():
                    raise ValueError(
                        f"用户 {user_id} 的规则代码为空。"
                        f"规则代码必须包含有效的Python代码。"
                    )
                
                # 创建完整的函数定义
                func_code = f"""def decision_rule(self, item_category: int) -> float:
{func_body}
"""
            
            # 创建函数命名空间（包含self的所有属性和方法）
            # 添加常用模块，确保生成的规则代码可以正常使用
            import random
            import math
            try:
                import numpy as np
            except ImportError:
                np = None
            
            namespace = {
                '__builtins__': __builtins__,
                'random': random,
                'math': math,
            }
            
            # 如果numpy可用，添加到命名空间
            if np is not None:
                namespace['np'] = np
                namespace['numpy'] = np
            
            # 确保log函数可用（兼容性处理）
            # 如果规则代码中使用了 .log()，应该使用 math.log() 或 np.log()
            # 但为了兼容性，我们可以在命名空间中添加一个辅助函数
            def safe_log(x, base=None):
                """安全的对数函数，兼容math.log和np.log"""
                if base is None:
                    if np is not None and isinstance(x, (np.ndarray, np.generic)):
                        return np.log(x)
                    return math.log(x)
                else:
                    if np is not None and isinstance(x, (np.ndarray, np.generic)):
                        return np.log(x) / np.log(base)
                    return math.log(x, base)
            
            namespace['safe_log'] = safe_log
            
            # 编译并执行代码
            code_obj = compile(func_code, f'<rule_{user_id}>', 'exec')
            exec(code_obj, namespace)
            
            # 获取函数
            func = namespace['decision_rule']
            
            # 验证函数是否有return语句（通过检查代码）
            if 'return' not in rule_code:
                raise SyntaxError(
                    f"用户 {user_id} 的规则代码缺少return语句。"
                    f"规则代码必须包含return语句，返回0-1之间的浮点数。"
                )
            
            # 测试函数是否能正常返回（使用测试值）
            try:
                test_result = func(user_agent_instance, 1)  # 测试类别1
                if test_result is None:
                    raise ValueError(
                        f"用户 {user_id} 的规则函数返回了None。"
                        f"规则代码必须返回一个0-1之间的浮点数。"
                    )
                if not isinstance(test_result, (int, float)):
                    raise TypeError(
                        f"用户 {user_id} 的规则函数返回了无效类型: {type(test_result)}。"
                        f"规则代码必须返回一个0-1之间的浮点数。"
                    )
            except Exception as test_error:
                raise RuntimeError(
                    f"用户 {user_id} 的规则函数测试失败: {test_error}\n"
                    f"规则代码必须能够正常执行并返回0-1之间的浮点数。"
                ) from test_error
            
            # 绑定到user_agent_instance
            bound_func = types.MethodType(func, user_agent_instance)
            self.compiled_rules[user_id] = bound_func
            
            return bound_func
            
        except SyntaxError as e:
            # 语法错误，抛出详细错误信息
            error_msg = f"编译用户 {user_id} 的规则失败（语法错误）: {e}"
            print(error_msg)
            import traceback
            traceback.print_exc()
            raise SyntaxError(error_msg) from e
        except Exception as e:
            # 其他错误，抛出详细错误信息
            error_msg = f"编译用户 {user_id} 的规则失败: {e}"
            print(error_msg)
            import traceback
            traceback.print_exc()
            raise RuntimeError(error_msg) from e
    
    def has_rule(self, user_id: str) -> bool:
        """
        检查用户是否有个性化规则
        
        Args:
            user_id: 用户ID
        
        Returns:
            是否存在规则
        """
        return str(user_id) in self.rules
    
    def add_rule(self, user_id: str, rule_code: str):
        """
        添加或更新规则
        
        Args:
            user_id: 用户ID
            rule_code: 函数体代码字符串
        """
        self.rules[str(user_id)] = rule_code
        # 清除已编译的规则（需要重新编译）
        if user_id in self.compiled_rules:
            del self.compiled_rules[user_id]
    
    def clear_cache(self):
        """清除编译缓存"""
        self.compiled_rules.clear()


# 全局规则注册表实例
_global_registry: Optional[RuleRegistry] = None


def get_registry(rules_file: Optional[str] = None, force_reload: bool = False) -> RuleRegistry:
    """
    获取全局规则注册表实例
    
    Args:
        rules_file: 规则文件路径（仅在首次调用时或force_reload=True时有效）
        force_reload: 是否强制重新加载规则文件
    
    Returns:
        规则注册表实例
    """
    global _global_registry
    if _global_registry is None or force_reload:
        if rules_file is None:
            default_file = os.path.join(
                os.path.dirname(__file__),
                'personalized_rules.json'
            )
            rules_file = default_file
        _global_registry = RuleRegistry(rules_file)
    return _global_registry


def load_rules(rules_file: str) -> Dict[str, str]:
    """
    从文件加载规则字典
    
    Args:
        rules_file: 规则文件路径
    
    Returns:
        规则字典
    """
    with open(rules_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_rules(rules: Dict[str, str], rules_file: str):
    """
    保存规则字典到文件
    
    Args:
        rules: 规则字典
        rules_file: 规则文件路径
    """
    with open(rules_file, 'w', encoding='utf-8') as f:
        json.dump(rules, f, ensure_ascii=False, indent=2)

