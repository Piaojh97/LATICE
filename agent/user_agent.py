import json
import numpy as np
from typing import Dict, List, Optional, Tuple
import random
import os
import time
from collections import defaultdict, Counter

# Optional mem0; fall back to in-memory storage if missing
try:
    from mem0 import Memory
    HAS_MEM0 = True
except ImportError:
    HAS_MEM0 = False
    print("Warning: mem0 not installed; using in-memory storage only. pip install mem0ai")

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("Warning: openai not installed; using rule-based decisions only. pip install openai")

try:
    from recommendersys.config import LLM_CONFIG
except ImportError:
    try:
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from recommendersys.config import LLM_CONFIG
    except ImportError:
        LLM_CONFIG = {}
        print("Warning: could not import LLM_CONFIG; using environment variables or defaults")


class UserAgent:
    """Simulated user: decides whether to watch recommended items from persona and history."""

    def __init__(self, persona: Dict, random_seed: Optional[int] = None,
                 mem0_config: Optional[Dict] = None,
                 llm_api_key: Optional[str] = None,
                 llm_model: Optional[str] = None,
                 llm_base_url: Optional[str] = None,
                 use_llm: bool = True,
                 use_personalized_rule: bool = True,
                 rule_registry=None):
        """Create a user agent from a persona dict."""
        self.persona = persona
        self.user_id = persona['user_id']

        self.use_personalized_rule = use_personalized_rule
        self._personalized_rule_func = None
        if self.use_personalized_rule:
            try:
                from agent.llm_rules.rule_registry import get_registry
                if rule_registry is None:
                    rule_registry = get_registry()
                self._rule_registry = rule_registry
            except ImportError:
                self.use_personalized_rule = False
                print("Warning: could not import rule registry; using default decision rules")

        self.age = persona.get('age', 30)
        self.age_range = persona.get('age_range', '31-40')

        self.gender = persona.get('gender', '')

        self.use_llm = use_llm and OPENAI_AVAILABLE
        self.llm_api_key = llm_api_key or LLM_CONFIG.get('api_key') or os.getenv('OPENAI_API_KEY')
        self.llm_model = llm_model or LLM_CONFIG.get('model') or 'gpt-4o-mini'
        self.llm_base_url = (llm_base_url or LLM_CONFIG.get('base_url') or '').strip() or None

        self.llm_client = None
        if self.use_llm and self.llm_api_key:
            try:
                client_kw = dict(api_key=self.llm_api_key, timeout=60.0)
                if self.llm_base_url:
                    client_kw['base_url'] = self.llm_base_url
                self.llm_client = OpenAI(**client_kw)
            except Exception as e:
                print(f"Warning: failed to initialize LLM client: {e}")
                self.use_llm = False

        base_patience_index = persona.get('patience_index', 0.5)
        base_tolerance_index = persona.get('tolerance_index', 0.5)

        base_watched_search1 = persona.get('watched_search1', 0.1)
        if base_watched_search1 is None:
            base_watched_search1 = persona.get('exploration_bias', 0.1)

        self.watch_entropy_1st = persona.get('watch_entropy_1st', 0.5)
        if self.watch_entropy_1st is None:
            self.watch_entropy_1st = persona.get('watch_entropy', 0.5)

        self.activeness = persona.get('activeness', 0.5)

        self.attention_span1 = persona.get('attention_span1', 50.0)
        self.top10avg = persona.get('top10avg', 150.0)

        if self.age <= 30:
            age_factor = 1.0 + (30 - self.age) * 0.005
            self.exploration_bias = min(0.9, base_watched_search1 * age_factor)
        elif self.age <= 50:
            age_factor = 0.9 - (self.age - 30) * 0.01
            self.exploration_bias = max(0.15, base_watched_search1 * age_factor)
        else:
            age_factor = 0.6 - (self.age - 50) * 0.01
            self.exploration_bias = max(0.05, base_watched_search1 * age_factor)

        self.base_exploration_bias = base_watched_search1

        if self.age <= 30:
            self.tolerance_index = min(0.8, base_tolerance_index * 1.2)
        elif self.age <= 50:
            self.tolerance_index = base_tolerance_index
        else:
            self.tolerance_index = max(0.2, base_tolerance_index * 0.7)

        self.patience_index = base_patience_index

        self.total_watched_time = 0.0
        self.watched_items = []
        self.current_category_watch_time = {}
        self.current_seq = 0
        self.current_round = 1
        self.interaction_round = 1
        self.recent_choices = []
        self.max_recent_choices = 20

        self.memory = None
        self._category_total_watch_time = {}
        self._seq_watch_history = []

        if HAS_MEM0 and mem0_config is not None:
            try:
                self.memory = Memory.from_config(mem0_config)

                self._load_seq_watch_history()
            except Exception:
                self.memory = None

        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)
    
    def _load_category_memories(self):
        """Load per-category total watch time from mem0."""
        if self.memory is None:
            return

        try:
            memories = self.memory.search(
                query="category watch time total duration",
                user_id=str(self.user_id),
                limit=100
            )
            
            for memory in memories:
                metadata = memory.get('metadata', {})
                if 'category_id' in metadata and 'total_watch_time' in metadata:
                    category_id = int(metadata['category_id'])
                    total_time = float(metadata['total_watch_time'])
                    self._category_total_watch_time[category_id] = total_time
        except Exception as e:
            print(f"Warning: failed to load category memories: {e}")
            self._category_total_watch_time = {}

    def _update_category_memory(self, category_id: int, additional_time: float):
        """Update cumulative watch time for a category in mem0 (or in memory)."""
        if self.memory is None:
            self._category_total_watch_time[category_id] = \
                self._category_total_watch_time.get(category_id, 0.0) + additional_time
            return

        try:
            current_total = self._category_total_watch_time.get(category_id, 0.0)
            new_total = current_total + additional_time
            self._category_total_watch_time[category_id] = new_total

            memory_text = f"User has watched videos in category {category_id} for a total of {new_total:.2f} minutes across all sessions"

            try:
                memories = self.memory.search(
                    query=f"category {category_id} watch time",
                    user_id=str(self.user_id),
                    limit=10
                )
                
                existing_memory = None
                for mem in memories:
                    if mem.get('metadata', {}).get('category_id') == category_id:
                        existing_memory = mem
                        break
                
                if existing_memory:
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
                self._category_total_watch_time[category_id] = new_total
                print(f"Warning: mem0 update failed: {e}")
        except Exception as e:
            print(f"Warning: failed to update category memory: {e}")

    def _save_seq_watch_history(self):
        """Persist current sequence watch history to mem0; keep last 3 sequences."""
        if self.memory is None:
            seq_data = {
                'seq_id': self.current_seq,
                'category_watch_time': dict(self.current_category_watch_time)
            }
            self._seq_watch_history.append(seq_data)
            if len(self._seq_watch_history) > 3:
                self._seq_watch_history.pop(0)
            return

        try:
            seq_data = {
                'seq_id': self.current_seq,
                'category_watch_time': dict(self.current_category_watch_time)
            }

            category_summary = ', '.join([
                f"category {cat_id}: {time:.1f} min"
                for cat_id, time in sorted(self.current_category_watch_time.items())
            ])
            memory_text = f"User watched videos in seq {self.current_seq}. Category watch time: {category_summary}"

            self.memory.add(
                memory_text,
                user_id=str(self.user_id),
                metadata={
                    'seq_id': self.current_seq,
                    'category_watch_time': json.dumps(self.current_category_watch_time),
                    'created_at': str(int(time.time()))
                }
            )
            
            self._seq_watch_history.append(seq_data)
            if len(self._seq_watch_history) > 3:
                self._seq_watch_history.pop(0)

        except Exception as e:
            print(f"Warning: failed to save sequence watch history: {e}")
            seq_data = {
                'seq_id': self.current_seq,
                'category_watch_time': dict(self.current_category_watch_time)
            }
            self._seq_watch_history.append(seq_data)
            if len(self._seq_watch_history) > 3:
                self._seq_watch_history.pop(0)
    
    def _load_seq_watch_history(self):
        """Load up to the last 3 sequences of watch history from mem0."""
        if self.memory is None:
            return

        try:
            memories = self.memory.search(
                query="seq watch history category watch time",
                user_id=str(self.user_id),
                limit=10
            )
            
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
            
            seq_histories.sort(key=lambda x: x['seq_id'], reverse=True)
            self._seq_watch_history = seq_histories[:3]

        except Exception as e:
            print(f"Warning: failed to load sequence watch history: {e}")
            self._seq_watch_history = []

    def get_total_category_watch_time(self, category_id: int) -> float:
        """Total watch time for a category across all sessions."""
        return self._category_total_watch_time.get(category_id, 0.0)

    def _format_persona_for_llm(self) -> str:
        """Format persona text for LLM prompts."""
        text = f"User ID: {self.user_id}\n"
        text += f"Age: {self.age} ({self.age_range})\n\n"

        if 'persona_description' in self.persona:
            text += f"Persona: {self.persona['persona_description']}\n\n"

        if 'content_preferences' in self.persona:
            prefs = self.persona['content_preferences']
            if isinstance(prefs, dict):
                if 'preferred_categories' in prefs:
                    text += "Preferred categories:\n"
                    for cat_info in prefs['preferred_categories'][:5]:
                        cat_id = cat_info.get('category_id', 'N/A')
                        prop = cat_info.get('proportion', 0)
                        text += f"  Category {cat_id}: {prop*100:.1f}%\n"
                    text += "\n"

        if 'viewing_behavior' in self.persona:
            text += f"Viewing behavior: {self.persona['viewing_behavior']}\n\n"

        if 'exploration_analysis' in self.persona:
            exp_analysis = self.persona['exploration_analysis']
            if isinstance(exp_analysis, dict) and 'description' in exp_analysis:
                text += f"Exploration: {exp_analysis['description']}\n\n"

        if 'attention_analysis' in self.persona:
            att_analysis = self.persona['attention_analysis']
            if isinstance(att_analysis, dict) and 'description' in att_analysis:
                text += f"Attention: {att_analysis['description']}\n\n"

        return text

    def _format_seq_history_for_llm(self) -> str:
        """Format last up to 3 sequences for LLM prompts."""
        if len(self._seq_watch_history) == 0:
            return "Watch history: none (new user)\n"

        text = "Watch history (up to last 3 segments):\n"
        for seq_data in self._seq_watch_history:
            seq_id = seq_data['seq_id']
            category_watch_time = seq_data['category_watch_time']

            if len(category_watch_time) == 0:
                continue

            total_time = sum(category_watch_time.values())
            text += f"  Segment {seq_id}: total {total_time:.1f} min\n"

            sorted_cats = sorted(
                category_watch_time.items(),
                key=lambda x: x[1],
                reverse=True
            )[:5]

            for cat_id, watch_time in sorted_cats:
                prop = watch_time / total_time if total_time > 0 else 0
                text += f"    Category {cat_id}: {watch_time:.1f} min ({prop*100:.1f}%)\n"

        return text
    
    def decide_click(self, item_id: int, item_category: int) -> bool:
        """Whether to click the recommendation (rule-based from persona)."""
        click_result = self._decide_click_rule_based(item_category)

        import time
        choice_record = {
            'item_id': item_id,
            'category': item_category,
            'watched': False,
            'clicked': click_result,
            'timestamp': time.time()
        }
        self.recent_choices.append(choice_record)
        if len(self.recent_choices) > self.max_recent_choices:
            self.recent_choices = self.recent_choices[-self.max_recent_choices:]

        return click_result
    
    def decision_rule(self, item_category: int) -> float:
        """
        Core click probability: personalized rule if enabled, else default heuristic.

        Returns:
            Float in [0, 1].
        """
        try:
            if not hasattr(self, 'watched_items'):
                self.watched_items = []
            elif not isinstance(self.watched_items, list):
                print(
                    f"Warning: user {self.user_id} watched_items is not a list "
                    f"({type(self.watched_items)}); resetting"
                )
                self.watched_items = []

            if len(self.watched_items) > 0:
                self._validate_watched_items()
        except (ValueError, TypeError) as unpack_error:
            error_msg = str(unpack_error)
            if "too many values to unpack" in error_msg or "not enough values to unpack" in error_msg:
                import traceback
                print(f"Error: unpack error validating watched_items for user {self.user_id}: {unpack_error}")
                print(f"Details: {traceback.format_exc()}")
                self._force_clean_watched_items()
            else:
                raise
        except Exception as e:
            import traceback
            print(f"Warning: watched_items validation failed for user {self.user_id}: {e}")
            print(f"Details: {traceback.format_exc()}")
            if not hasattr(self, 'watched_items') or not isinstance(self.watched_items, list):
                self.watched_items = []

        if self.use_personalized_rule and self._rule_registry:
            if self._personalized_rule_func is None:
                try:
                    self._personalized_rule_func = self._rule_registry.compile_rule(
                        str(self.user_id), self
                    )
                except Exception as compile_error:
                    raise RuntimeError(
                        f"Personalized rule compile failed for user {self.user_id}: {compile_error}\n"
                        f"Ensure rule code exists, is valid Python, and returns a float in [0,1]."
                    ) from compile_error

                if self._personalized_rule_func is None:
                    raise RuntimeError(
                        f"Personalized rule compile for user {self.user_id} returned None."
                    )

            if self._personalized_rule_func is not None:
                try:
                    try:
                        self._validate_watched_items()
                    except Exception as validate_error:
                        print(
                            f"Warning: watched_items validation before rule for user {self.user_id}: "
                            f"{validate_error}"
                        )

                    result = self._personalized_rule_func(item_category)
                    if result is None:
                        raise ValueError(
                            f"Personalized rule for user {self.user_id} returned None; "
                            f"expected a float in [0,1]."
                        )

                    if not isinstance(result, (int, float)):
                        raise TypeError(
                            f"Personalized rule for user {self.user_id} returned invalid type {type(result)}: {result}"
                        )

                    result = float(result)
                    if 0.0 <= result <= 1.0:
                        return result
                    result = max(0.0, min(1.0, result))
                    print(
                        f"Warning: user {self.user_id} rule output clamped to [0,1]: {result}"
                    )
                    return result

                except (ValueError, TypeError) as unpack_error:
                    error_msg = str(unpack_error)
                    if "too many values to unpack" in error_msg or "not enough values to unpack" in error_msg:
                        import traceback
                        print(
                            f"Error: unpack in personalized rule for user {self.user_id}: {unpack_error}"
                        )
                        print("Often caused by malformed watched_items tuples.")
                        print(f"Details: {traceback.format_exc()}")
                        try:
                            self._validate_watched_items()
                            result = self._personalized_rule_func(item_category)
                            if result is None or not isinstance(result, (int, float)):
                                raise ValueError(f"Invalid rule return: {result}")
                            result = float(result)
                            if 0.0 <= result <= 1.0:
                                return result
                            result = max(0.0, min(1.0, result))
                            print(
                                f"Warning: user {self.user_id} rule output clamped to [0,1]: {result}"
                            )
                            return result
                        except Exception as retry_error:
                            raise RuntimeError(
                                f"Personalized rule failed after retry for user {self.user_id}: {retry_error}\n"
                                f"Original: {unpack_error}"
                            ) from retry_error
                    raise

                except AttributeError as e:
                    error_msg = str(e)
                    if 'current_round' in error_msg or 'interaction_round' in error_msg:
                        if not hasattr(self, 'current_round'):
                            self.current_round = 1
                        if not hasattr(self, 'interaction_round'):
                            self.interaction_round = 1
                        try:
                            result = self._personalized_rule_func(item_category)
                            if result is None or not isinstance(result, (int, float)):
                                raise ValueError(f"Invalid rule return: {result}")
                            result = float(result)
                            if 0.0 <= result <= 1.0:
                                return result
                            result = max(0.0, min(1.0, result))
                            print(
                                f"Warning: user {self.user_id} rule output clamped to [0,1]: {result}"
                            )
                            return result
                        except Exception as retry_error:
                            raise RuntimeError(
                                f"Personalized rule failed after retry for user {self.user_id}: {retry_error}\n"
                                f"Original: {e}"
                            ) from retry_error
                    raise RuntimeError(
                        f"Personalized rule failed for user {self.user_id}: {e}"
                    ) from e
                except Exception as e:
                    raise RuntimeError(
                        f"Personalized rule failed for user {self.user_id}: {e}"
                    ) from e

        return self._default_decision_rule(item_category)
    
    def _default_decision_rule(self, item_category: int) -> float:
        """Default heuristic click probability."""
        persona_prop = 0.0
        if 'content_preferences' in self.persona:
            prefs = self.persona['content_preferences']
            if isinstance(prefs, dict) and 'category_distribution' in prefs:
                persona_prop = prefs['category_distribution'].get(item_category, 0) or \
                              prefs['category_distribution'].get(str(item_category), 0)
                persona_prop = float(persona_prop)
        
        history_prop = self._get_category_preference_from_history(item_category)
        
        seq_history_prop = self._get_category_preference_from_seq_history(item_category)
        
        num_watched_items = len(self.watched_items)
        if num_watched_items < 10:
            persona_weight = 0.6
            history_weight = 0.2
            seq_history_weight = 0.2
        elif num_watched_items < 50:
            persona_weight = 0.4
            history_weight = 0.3
            seq_history_weight = 0.3
        else:
            persona_weight = 0.2
            history_weight = 0.4
            seq_history_weight = 0.4
        
        mixed_prop = persona_prop * persona_weight
        if history_prop > 0:
            mixed_prop += history_prop * history_weight
        if seq_history_prop > 0:
            mixed_prop += seq_history_prop * seq_history_weight
        
        if mixed_prop > 0.1:
            base_click_prob = 0.7 + min(0.2, (mixed_prop - 0.1) * 2)  # 0.7-0.9
        elif mixed_prop > 0.05:
            base_click_prob = 0.5 + (mixed_prop - 0.05) * 4  # 0.5-0.7
        elif mixed_prop > 0:
            base_click_prob = 0.3 + mixed_prop * 4  # 0.3-0.5
        else:
            base_click_prob = 0.1
        
        if mixed_prop < 0.1:
            exploration_bonus = self.exploration_bias * 0.50
            
            if self.age <= 30:
                exploration_bonus *= 1.3
            elif self.age <= 50:
                exploration_bonus *= 1.0
            else:
                exploration_bonus *= 0.5
            
            base_click_prob = min(0.9, base_click_prob + exploration_bonus)
            
            if self.exploration_bias < 0.08:
                base_click_prob *= 0.6

        if self.watch_entropy_1st > 0.7:
            entropy_bonus = (self.watch_entropy_1st - 0.7) * 0.10
            base_click_prob = min(0.9, base_click_prob + entropy_bonus)
        elif self.watch_entropy_1st < 0.3:
            if mixed_prop < 0.1 and self.exploration_bias < 0.12:
                entropy_penalty = (0.3 - self.watch_entropy_1st) * 0.20
                base_click_prob = max(0.05, base_click_prob - entropy_penalty)

        if self.activeness > 0.8:
            activeness_bonus = (self.activeness - 0.8) * 0.05
            base_click_prob = min(0.9, base_click_prob + activeness_bonus)
        elif self.activeness < 0.4:
            if mixed_prop < 0.1:
                activeness_penalty = (0.4 - self.activeness) * 0.10
                base_click_prob = max(0.05, base_click_prob - activeness_penalty)

        if history_prop > 0.3:
            if self.patience_index > 0.7:
                patience_bonus = (self.patience_index - 0.7) * 0.10
                base_click_prob = min(0.9, base_click_prob + patience_bonus)
            elif self.patience_index < 0.3:
                patience_penalty = (0.3 - self.patience_index) * 0.15
                base_click_prob = max(0.1, base_click_prob - patience_penalty)

        if mixed_prop < 0.05:
            if self.tolerance_index > 0.5:
                tolerance_bonus = (self.tolerance_index - 0.5) * 0.10
                base_click_prob = min(0.9, base_click_prob + tolerance_bonus)
            elif self.tolerance_index < 0.2:
                tolerance_penalty = (0.2 - self.tolerance_index) * 0.15
                base_click_prob = max(0.05, base_click_prob - tolerance_penalty)

        if mixed_prop > 0.1 and self.attention_span1 > 60:
            attention_bonus = (self.attention_span1 - 60) / 100 * 0.05
            base_click_prob = min(0.9, base_click_prob + attention_bonus)
        
        if len(self.watched_items) > 20:
            recent_categories = []
            for item in self.watched_items[-10:]:
                try:
                    if isinstance(item, (tuple, list)) and len(item) == 3:
                        cat = item[1]
                        recent_categories.append(cat)
                except (ValueError, TypeError, IndexError, AttributeError):
                    continue
            if len(recent_categories) > 0 and len(set(recent_categories)) == 1 and recent_categories[0] == item_category:
                if self.patience_index < 0.5:
                    base_click_prob *= 0.7
        
        if len(self.watched_items) > 20:
            n_recent = min(30, len(self.watched_items))
            recent_items = self.watched_items[-n_recent:]
            
            category_watch_time = defaultdict(float)
            for item in recent_items:
                try:
                    if isinstance(item, (tuple, list)) and len(item) == 3:
                        cat = item[1]
                        watch_time = item[2]
                        category_watch_time[cat] += float(watch_time)
                except (ValueError, TypeError, IndexError, AttributeError):
                    continue
            
            total_recent_time = sum(category_watch_time.values())
            if total_recent_time > 0:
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
        
        base_click_prob = max(0.05, min(0.95, base_click_prob))
        
        return base_click_prob
    
    def _decide_click_rule_based(self, item_category: int) -> bool:
        """Rule-based click: sample from decision_rule(item_category)."""
        click_probability = self.decision_rule(item_category)
        
        return random.random() < click_probability
    
    def _get_category_preference_from_seq_history(self, category: int) -> float:
        """Preference score [0,1] from last few sequences."""
        if len(self._seq_watch_history) == 0:
            return 0.0
        
        total_seq_time = 0.0
        total_all_time = 0.0
        
        for seq_data in self._seq_watch_history:
            category_watch_time = seq_data['category_watch_time']
            seq_total = sum(category_watch_time.values())
            total_all_time += seq_total
            total_seq_time += category_watch_time.get(category, 0.0)
        
        if total_all_time == 0:
            return 0.0
        
        preference = min(1.0, total_seq_time / total_all_time * 2)
        
        return preference
    
    def _decide_click_simple(self, item_category: int) -> bool:
        """Simple rule fallback."""
        return self._decide_click_rule_based(item_category)
    
    def _decide_click_from_history(self, item_category: int) -> bool:
        """History-based click fallback."""
        category_preference = self._get_category_preference_from_history(item_category)
        
        if category_preference > 0.5:
            click_prob = 0.5 + (category_preference - 0.5) * 0.8  # 0.5 -> 0.5, 1.0 -> 0.9
            return random.random() < click_prob
        elif category_preference > 0.3:
            click_prob = 0.3 + (category_preference - 0.3) * 1.0  # 0.3 -> 0.3, 0.5 -> 0.5
            return random.random() < click_prob
        else:
            return random.random() < 0.2
    
    def _get_category_preference_from_history(self, category: int) -> float:
        """History preference score in [0,1]."""
        if len(self.watched_items) == 0:
            return 0.2
        
        category_watch_times = []
        for idx, item in enumerate(self.watched_items):
            try:
                if not isinstance(item, (tuple, list)):
                    continue
                
                if len(item) != 3:
                    continue
                
                try:
                    cat = item[1]
                    watch_time = item[2]
                    if cat == category:
                        category_watch_times.append(watch_time)
                except (IndexError, TypeError) as e:
                    continue
            except (ValueError, TypeError, AttributeError) as e:
                continue
        
        if len(category_watch_times) == 0:
            return 0.2
        
        total_watch_time = 0.0
        for item in self.watched_items:
            try:
                if isinstance(item, (tuple, list)) and len(item) == 3:
                    wt = item[2]
                    total_watch_time += float(wt)
            except (ValueError, TypeError, IndexError, AttributeError):
                continue
        
        category_total_time = sum(category_watch_times)
        
        if total_watch_time == 0:
            return 0.2
        
        preference = min(1.0, (category_total_time / total_watch_time) / 0.5)
        
        return preference
    
    def _validate_watched_items(self):
        """Validate watched_items as (item_id, category, watch_time); drop invalid rows."""
        if not hasattr(self, 'watched_items') or not isinstance(self.watched_items, list):
            self.watched_items = []
            return
        
        valid_items = []
        invalid_count = 0
        for idx, item in enumerate(self.watched_items):
            try:
                if not isinstance(item, (tuple, list)):
                    invalid_count += 1
                    print(f"Warning: user {self.user_id} watched_items[{idx}] not tuple/list: {item} type={type(item)}")
                    continue
                
                item_len = len(item)
                if item_len != 3:
                    invalid_count += 1
                    print(f"Warning: user {self.user_id} watched_items[{idx}] len={item_len} (expected 3): {item}")
                    continue
                
                try:
                    item_id = item[0]
                    cat = item[1]
                    watch_time = item[2]
                except (IndexError, TypeError) as access_error:
                    invalid_count += 1
                    print(f"Warning: user {self.user_id} watched_items[{idx}] index error: {access_error} value={item}")
                    continue
                
                try:
                    item_id_int = int(item_id) if not isinstance(item_id, int) else item_id
                except (ValueError, TypeError):
                    invalid_count += 1
                    print(f"Warning: user {self.user_id} watched_items[{idx}] item_id not int: {item_id} type={type(item_id)}")
                    continue
                
                try:
                    cat_int = int(cat) if not isinstance(cat, int) else cat
                except (ValueError, TypeError):
                    invalid_count += 1
                    print(f"Warning: user {self.user_id} watched_items[{idx}] category not int: {cat} type={type(cat)}")
                    continue
                
                try:
                    watch_time_num = float(watch_time) if not isinstance(watch_time, (int, float)) else watch_time
                except (ValueError, TypeError):
                    invalid_count += 1
                    print(f"Warning: user {self.user_id} watched_items[{idx}] watch_time not numeric: {watch_time} type={type(watch_time)}")
                    continue
                
                valid_items.append((item_id_int, cat_int, watch_time_num))
            except Exception as e:
                invalid_count += 1
                print(f"Warning: user {self.user_id} watched_items[{idx}] invalid: {item} err={type(e).__name__}: {e}")
        
        if invalid_count > 0:
            print(f"Warning: user {self.user_id} removed {invalid_count} invalid watched_items; kept {len(valid_items)}")
            self.watched_items = valid_items
    
    def _force_clean_watched_items(self):
        """Force-keep only valid triples using index access."""
        if not hasattr(self, 'watched_items') or not isinstance(self.watched_items, list):
            self.watched_items = []
            return
        
        original_count = len(self.watched_items)
        valid_items = []
        for idx, item in enumerate(self.watched_items):
            try:
                if isinstance(item, (tuple, list)) and len(item) == 3:
                    try:
                        _ = item[0]
                        _ = item[1]
                        _ = item[2]
                        valid_items.append(tuple(item))
                    except (IndexError, TypeError):
                        continue
            except Exception:
                continue
        
        self.watched_items = valid_items
        if len(valid_items) < original_count:
            print(f"Warning: user {self.user_id} watched_items force-cleaned {original_count} -> {len(valid_items)}")
    
    def decide_watch(self, item_id: int, item_category: int, 
                    predicted_score: float = 0.0, item_duration: float = 5.0,
                    update_memory: bool = True) -> Tuple[bool, float]:
        """Watch decision; returns (watched, minutes)."""
        watch = self.decide_click(item_id, item_category)
        
        if not watch:
            return False, 0.0
        
        watch_time = item_duration
        
        self.total_watched_time += watch_time
        self.watched_items.append((item_id, item_category, watch_time))
        self.current_category_watch_time[item_category] = \
            self.current_category_watch_time.get(item_category, 0.0) + watch_time
        
        if hasattr(self, 'recent_choices') and self.recent_choices:
            for choice in reversed(self.recent_choices):
                if choice.get('item_id') == item_id and choice.get('category') == item_category:
                    choice['watched'] = True
                    choice['watch_time'] = watch_time
                    break
        
        if update_memory:
            self._update_category_memory(item_category, watch_time)
        
        return True, watch_time
    
    def reset_state(self):
        """Reset per-round state."""
        if len(self.current_category_watch_time) > 0:
            self._save_seq_watch_history()
        
        self.total_watched_time = 0.0
        self.watched_items = []
        self.current_category_watch_time = {}
        self.current_seq += 1
    
    def get_state_summary(self) -> Dict:
        """Current interaction summary."""
        return {
            'user_id': self.user_id,
            'total_watched_time': self.total_watched_time,
            'num_watched_items': len(self.watched_items),
            'categories_watched': len(self.current_category_watch_time),
            'category_distribution': dict(self.current_category_watch_time)
        }

