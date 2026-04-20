"""
Registry for personalized decision rules produced by an LLM.
Stores and invokes per-user `decision_rule` code.
"""

import json
import os
from typing import Dict, Callable, Optional
import types


class RuleRegistry:
    """
    Registry of decision rules.
    Manages personalized rules for all users.
    """

    def __init__(self, rules_file: Optional[str] = None):
        """
        Args:
            rules_file: Path to a JSON file of rules (optional).
        """
        self.rules: Dict[str, str] = {}  # user_id -> function body source
        self.compiled_rules: Dict[str, Callable] = {}  # user_id -> compiled callable

        if rules_file and os.path.exists(rules_file):
            self.load_rules(rules_file)

    def load_rules(self, rules_file: str):
        """
        Load rules from a JSON file.

        Args:
            rules_file: Path to the rules file.
        """
        print(f"Loading rules file: {rules_file}")
        if not os.path.exists(rules_file):
            raise FileNotFoundError(f"Rules file not found: {rules_file}")
        with open(rules_file, 'r', encoding='utf-8') as f:
            self.rules = json.load(f)
        print(f"Loaded rules for {len(self.rules)} users")
        if not isinstance(self.rules, dict):
            raise ValueError(f"Invalid rules file format: expected dict, got {type(self.rules)}")
        if self.rules:
            sample_ids = list(self.rules.keys())[:3]
            print(f"Sample user IDs in rules file (first 3): {sample_ids}")

    def save_rules(self, rules_file: str):
        """
        Save rules to a JSON file.

        Args:
            rules_file: Output path.
        """
        with open(rules_file, 'w', encoding='utf-8') as f:
            json.dump(self.rules, f, ensure_ascii=False, indent=2)
        print(f"Saved rules for {len(self.rules)} users to: {rules_file}")

    def get_rule_code(self, user_id: str) -> Optional[str]:
        """
        Return the rule source string for a user.

        Args:
            user_id: User id.

        Returns:
            Function body source, or None if missing.
        """
        user_id_str = str(user_id)
        if user_id_str not in self.rules:
            if self.rules:
                available_ids = list(self.rules.keys())[:5]
                print(f"Debug: user id '{user_id_str}' not found in rules file.")
                print(f"Debug: rules file contains {len(self.rules)} users")
                print(f"Debug: first 5 user id keys in file: {available_ids}")
                print(
                    f"Debug: key type lookup={type(user_id_str)}, "
                    f"sample key type={type(available_ids[0]) if available_ids else 'N/A'}"
                )
            return None
        return self.rules.get(user_id_str)

    def _preprocess_rule_code(self, rule_code: str) -> str:
        """
        Preprocess generated rule code to fix common mistakes (does not modify the JSON file).

        Fixes:
        1. `.log()` misuse -> `math.log()`
        2. Other common call patterns when applicable.

        Args:
            rule_code: Original rule source.

        Returns:
            Preprocessed source.
        """
        import re

        def replace_var_log(match):
            var = match.group(1)
            params = match.group(2).strip() if match.group(2) else ''
            if params:
                return f'math.log({var}, {params})'
            return f'math.log({var})'

        rule_code = re.sub(
            r'([a-zA-Z_][a-zA-Z0-9_]*)\s*\.\s*log\s*\(([^)]*)\)',
            replace_var_log,
            rule_code
        )

        def replace_expr_log(match):
            expr = match.group(1)
            params = match.group(2).strip() if match.group(2) else ''
            if params:
                return f'math.log({expr}, {params})'
            return f'math.log({expr})'

        rule_code = re.sub(
            r'\(([^()]+)\)\s*\.\s*log\s*\(([^)]*)\)',
            replace_expr_log,
            rule_code
        )

        if '.log(' in rule_code:
            lines = rule_code.split('\n')
            fixed_lines = []
            for line in lines:
                if '.log(' in line:
                    pass
                fixed_lines.append(line)
            rule_code = '\n'.join(fixed_lines)

        return rule_code

    def compile_rule(self, user_id: str, user_agent_instance) -> Optional[Callable]:
        """
        Compile a user's rule code into a bound method on the given UserAgent.

        Args:
            user_id: User id.
            user_agent_instance: UserAgent instance used as `self`.

        Returns:
            Compiled callable, or None if compilation cannot proceed (errors are raised).
        """
        if user_id in self.compiled_rules:
            return self.compiled_rules[user_id]

        rule_code = self.get_rule_code(user_id)
        if not rule_code:
            raise ValueError(
                f"No rule source for user {user_id}. "
                f"Generate personalized rule code for this user first."
            )

        try:
            rule_code = self._preprocess_rule_code(rule_code)
        except Exception as e:
            print(f"Warning: rule preprocessing failed: {e}; using original source")

        try:
            lines = rule_code.split('\n')
            first_non_empty_line = None
            for line in lines:
                if line.strip():
                    first_non_empty_line = line.strip()
                    break

            is_complete_function = first_non_empty_line and first_non_empty_line.startswith('def decision_rule')

            if is_complete_function:
                func_code = rule_code
            else:
                min_indent = float('inf')
                for line in lines:
                    if line.strip():
                        indent = len(line) - len(line.lstrip())
                        min_indent = min(min_indent, indent)

                if min_indent == float('inf'):
                    min_indent = 0

                indented_lines = []
                for line in lines:
                    if line.strip():
                        current_indent = len(line) - len(line.lstrip())
                        relative_indent = current_indent - min_indent
                        base_indent = '    '
                        relative_indent_str = ' ' * relative_indent
                        indented_line = base_indent + relative_indent_str + line.lstrip()
                        indented_lines.append(indented_line)
                    else:
                        indented_lines.append('')

                func_body = '\n'.join(indented_lines)

                if not func_body.strip():
                    raise ValueError(
                        f"Rule code for user {user_id} is empty. "
                        f"Rule code must contain valid Python."
                    )

                func_code = f"""def decision_rule(self, item_category: int) -> float:
{func_body}
"""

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

            if np is not None:
                namespace['np'] = np
                namespace['numpy'] = np

            def safe_log(x, base=None):
                """Log helper compatible with math.log / np.log."""
                if base is None:
                    if np is not None and isinstance(x, (np.ndarray, np.generic)):
                        return np.log(x)
                    return math.log(x)
                if np is not None and isinstance(x, (np.ndarray, np.generic)):
                    return np.log(x) / np.log(base)
                return math.log(x, base)

            namespace['safe_log'] = safe_log

            code_obj = compile(func_code, f'<rule_{user_id}>', 'exec')
            exec(code_obj, namespace)

            func = namespace['decision_rule']

            if 'return' not in rule_code:
                raise SyntaxError(
                    f"Rule code for user {user_id} has no return statement. "
                    f"Rules must return a float in [0, 1]."
                )

            try:
                test_result = func(user_agent_instance, 1)
                if test_result is None:
                    raise ValueError(
                        f"Rule function for user {user_id} returned None. "
                        f"Must return a float in [0, 1]."
                    )
                if not isinstance(test_result, (int, float)):
                    raise TypeError(
                        f"Rule function for user {user_id} returned invalid type {type(test_result)}. "
                        f"Must return a float in [0, 1]."
                    )
            except Exception as test_error:
                raise RuntimeError(
                    f"Rule function test failed for user {user_id}: {test_error}\n"
                    f"Rule must run and return a float in [0, 1]."
                ) from test_error

            bound_func = types.MethodType(func, user_agent_instance)
            self.compiled_rules[user_id] = bound_func

            return bound_func

        except SyntaxError as e:
            error_msg = f"Syntax error compiling rule for user {user_id}: {e}"
            print(error_msg)
            import traceback
            traceback.print_exc()
            raise SyntaxError(error_msg) from e
        except Exception as e:
            error_msg = f"Failed to compile rule for user {user_id}: {e}"
            print(error_msg)
            import traceback
            traceback.print_exc()
            raise RuntimeError(error_msg) from e

    def has_rule(self, user_id: str) -> bool:
        """Return True if a rule exists for the user."""
        return str(user_id) in self.rules

    def add_rule(self, user_id: str, rule_code: str):
        """Add or update a user's rule source."""
        self.rules[str(user_id)] = rule_code
        if user_id in self.compiled_rules:
            del self.compiled_rules[user_id]

    def clear_cache(self):
        """Drop compiled rule cache."""
        self.compiled_rules.clear()


_global_registry: Optional[RuleRegistry] = None


def get_registry(rules_file: Optional[str] = None, force_reload: bool = False) -> RuleRegistry:
    """
    Return the global RuleRegistry singleton.

    Args:
        rules_file: Path used on first load or when force_reload is True.
        force_reload: If True, reload from disk.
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
    """Load a rules dict from JSON."""
    with open(rules_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_rules(rules: Dict[str, str], rules_file: str):
    """Save a rules dict to JSON."""
    with open(rules_file, 'w', encoding='utf-8') as f:
        json.dump(rules, f, ensure_ascii=False, indent=2)
