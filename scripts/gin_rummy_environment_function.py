import os
import re
import random
import requests
from typing import Optional
from collections import Counter
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Semaphore

from trl.experimental.openenv import generate_rollout_completions


# ==============================================================================
# HYBRID GIN RUMMY ENVIRONMENT FUNCTION
# ==============================================================================

CARD_VALUES = {
    'A': 1, '2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8, '9': 9,
    'T': 10, 'J': 10, 'Q': 10, 'K': 10
}

RANK_ORDER = ['A', '2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K']


def get_rank(card: str) -> str:
    return card[0]

def get_suit(card: str) -> str:
    return card[1]

def get_value(card: str) -> int:
    return CARD_VALUES[get_rank(card)]


# --- From revolver-env (base) ---
def find_potential_runs(hand: list[str], additional_card: Optional[str] = None) -> list[list[str]]:
    test_hand = hand.copy()
    if additional_card:
        test_hand.append(additional_card)
    suit_groups = {}
    for card in test_hand:
        suit = get_suit(card)
        if suit not in suit_groups:
            suit_groups[suit] = []
        suit_groups[suit].append(card)
    runs = []
    for suit, cards in suit_groups.items():
        sorted_cards = sorted(cards, key=lambda c: RANK_ORDER.index(get_rank(c)))
        i = 0
        while i < len(sorted_cards):
            run = [sorted_cards[i]]
            j = i + 1
            while j < len(sorted_cards):
                curr_idx = RANK_ORDER.index(get_rank(sorted_cards[j]))
                prev_idx = RANK_ORDER.index(get_rank(run[-1]))
                if curr_idx == prev_idx + 1:
                    run.append(sorted_cards[j])
                    j += 1
                else:
                    break
            if len(run) >= 2:
                runs.append(run)
            i = j if len(run) > 1 else i + 1
    return runs


def count_complete_runs(hand: list[str]) -> int:
    runs = find_potential_runs(hand)
    return sum(1 for run in runs if len(run) >= 3)


# --- From winner (adopted) ---
def would_complete_run(hand: list[str], card: str) -> bool:
    current_complete = sum(1 for run in find_potential_runs(hand) if len(run) >= 3)
    new_complete = sum(1 for run in find_potential_runs(hand, card) if len(run) >= 3)
    return new_complete > current_complete


def would_improve_run(hand: list[str], card: str) -> bool:
    rank = get_rank(card)
    suit = get_suit(card)
    rank_idx = RANK_ORDER.index(rank)
    for existing_card in hand:
        if get_suit(existing_card) != suit:
            continue
        existing_rank_idx = RANK_ORDER.index(get_rank(existing_card))
        if abs(rank_idx - existing_rank_idx) == 1:
            test_hand = hand + [card]
            runs = find_potential_runs(test_hand)
            for run in runs:
                if card in run and len(run) >= 3:
                    return True
    return False


def would_complete_set(hand: list[str], card: str) -> bool:
    rank = get_rank(card)
    same_rank_count = sum(1 for c in hand if get_rank(c) == rank)
    return same_rank_count >= 2


def would_improve_set(hand: list[str], card: str) -> bool:
    rank = get_rank(card)
    same_rank_count = sum(1 for c in hand if get_rank(c) == rank)
    return same_rank_count == 1


# --- NEW: Hybrid-exclusive functions ---
def calculate_discard_cost(hand: list[str], card: str) -> float:
    """Calculate the cost of discarding a card. High cost = bad discard."""
    cost = 0.0
    remaining = [c for c in hand if c != card]
    rank = get_rank(card)
    suit = get_suit(card)
    # Cost if card is part of a complete set (3+)
    same_rank = sum(1 for c in hand if get_rank(c) == rank)
    if same_rank >= 3:
        cost += 10.0
    elif same_rank == 2:
        cost += 2.0
    # Cost if card is part of a complete run
    runs_with = find_potential_runs(hand)
    runs_without = find_potential_runs(remaining)
    complete_with = sum(1 for r in runs_with if len(r) >= 3)
    complete_without = sum(1 for r in runs_without if len(r) >= 3)
    if complete_with > complete_without:
        cost += 12.0
    # Bonus for discarding high deadwood cards not in melds
    if same_rank < 2 and complete_with == complete_without:
        cost -= get_value(card) * 0.3  # negative cost = good to discard
    return cost


def calculate_draw_value(hand: list[str], card: str) -> float:
    """Calculate how valuable drawing a card would be."""
    value = 0.0
    if would_complete_set(hand, card):
        value += 10.0
    elif would_improve_set(hand, card):
        value += 2.0
    if would_complete_run(hand, card):
        value += 12.0
    elif would_improve_run(hand, card):
        value += 3.0
    # Penalty for high-value cards that don't help
    if value == 0.0:
        value -= get_value(card) * 0.2
    return value


def estimate_opponent_deadwood(discard_pile: list[str], stock_size: int) -> float:
    """Estimate opponent's deadwood based on their discard pattern."""
    if not discard_pile:
        return 40.0  # default estimate
    high_cards_discarded = sum(1 for c in discard_pile if get_value(c) == 10)
    low_cards_discarded = sum(1 for c in discard_pile if get_value(c) <= 3)
    # If opponent discards many high cards early, they're improving fast
    if high_cards_discarded >= 3:
        return 15.0
    elif high_cards_discarded >= 2:
        return 25.0
    elif low_cards_discarded >= 2:
        return 35.0
    return 30.0


@dataclass
class GameState:
    hand: list[str]
    deadwood: int
    phase: str
    knock_card: int
    upcard: str
    stock_size: int
    discard_pile: list[str]
    player_id: int

    def total_hand_value(self) -> int:
        return sum(get_value(card) for card in self.hand)

    def num_high_cards(self) -> int:
        return sum(1 for card in self.hand if get_value(card) == 10)

    def can_knock(self) -> bool:
        return self.deadwood <= self.knock_card

    def count_pairs(self) -> int:
        rank_counts = Counter(get_rank(card) for card in self.hand)
        return sum(1 for count in rank_counts.values() if count >= 2)

    def count_sets(self) -> int:
        rank_counts = Counter(get_rank(card) for card in self.hand)
        return sum(1 for count in rank_counts.values() if count >= 3)

    def count_runs(self) -> int:
        return count_complete_runs(self.hand)

    def count_potential_runs(self) -> int:
        runs = find_potential_runs(self.hand)
        return sum(1 for run in runs if len(run) == 2)


# --- Observation parsing (from revolver-env) ---
def extract_and_format_observation(obs_text):
    if 'Invalid action:' in obs_text and 'Legal Actions:' in obs_text:
        return obs_text
    state_match = re.search(r'Current State:\n(.*)', obs_text, re.DOTALL)
    if not state_match:
        return obs_text
    state_text = state_match.group(0)
    player_match = re.search(r'You are Player (\d+)', obs_text)
    player_id = int(player_match.group(1)) if player_match else 0
    current_state_text, legal_action_text = state_text.split('Legal Actions:')
    return current_state_text + f"You are Player {player_id}.\nLegal Actions:" + legal_action_text


def parse_hand_from_observation(observation: str) -> list[str]:
    player_match = re.search(r'You are Player (\d+)', observation)
    player_id = int(player_match.group(1)) if player_match else 0
    player_section_match = re.search(
        rf'Player{player_id}: Deadwood=\d+\n\+-+\+\n(.*?)\n\+-+\+',
        observation, re.DOTALL
    )
    hand = []
    if player_section_match:
        card_rows = player_section_match.group(1).strip().split('\n')
        for row in card_rows:
            cards_in_row = re.findall(r'([A2-9TJQK][shdc])', row)
            hand.extend(cards_in_row)
    return hand


def parse_discard_pile(observation: str) -> list[str]:
    discard_match = re.search(r'Discard pile: (.*?)\n', observation)
    if not discard_match:
        return []
    pile_str = discard_match.group(1).strip()
    if not pile_str:
        return []
    if ' ' in pile_str:
        return pile_str.split()
    return [pile_str[i:i+2] for i in range(0, len(pile_str), 2)]


def parse_game_state(observation: str) -> GameState:
    if 'Invalid' in observation and 'Legal Actions:' not in observation:
        raise ValueError("Invalid action response - not a game state")
    player_match = re.search(r'You are Player (\d+)', observation)
    player_id = int(player_match.group(1)) if player_match else 0
    hand = parse_hand_from_observation(observation)
    deadwood_match = re.search(r'Deadwood=(\d+)', observation)
    deadwood = int(deadwood_match.group(1)) if deadwood_match else 0
    phase_match = re.search(r'Phase: (\w+)', observation)
    phase = phase_match.group(1) if phase_match else 'Draw'
    knock_match = re.search(r'Knock card: (\d+)', observation)
    knock_card = int(knock_match.group(1)) if knock_match else 10
    upcard_match = re.search(r'Stock size: \d+\s+Upcard: (\w+)', observation)
    upcard = upcard_match.group(1) if upcard_match else 'XX'
    discard_pile = parse_discard_pile(observation)
    stock_match = re.search(r'Stock size: (\d+)', observation)
    stock_size = int(stock_match.group(1)) if stock_match else 0
    return GameState(
        hand=hand, deadwood=deadwood, phase=phase, knock_card=knock_card,
        upcard=upcard, stock_size=stock_size, discard_pile=discard_pile, player_id=player_id,
    )


# ==============================================================================
# HYBRID REWARD CALCULATOR — 15 signals + gamma discounting
# ==============================================================================
class RewardCalculator:
    def __init__(self, gamma: float = 0.97):
        self.gamma = gamma
        # R1: Deadwood
        self.deadwood_weight = 0.6
        # R2: High card
        self.high_card_penalty = -0.2
        # R3: Pairs
        self.pair_bonus = 2.0
        self.break_pair_penalty = -2.0
        # R4: Sets
        self.set_bonus = 10.0
        self.break_set_penalty = -10.0
        # R5: Runs
        self.run_bonus = 12.0
        self.break_run_penalty = -12.0
        # R6: Potential runs
        self.potential_run_bonus = 3.0
        # R7: Knock readiness (increased from 25→35)
        self.knock_ready_bonus = 35.0
        # R8/R11: Discard quality (replaces winner's simple check)
        self.bad_discard_penalty = -3.0
        self.good_discard_bonus = 1.0
        # R9/R12: Draw quality (replaces winner's simple check)
        self.missed_opportunity_penalty = -3.0
        self.useless_upcard_penalty = -3.0
        self.good_draw_bonus = 2.0
        # R10: Terminal
        self.terminal_scale = 100.0
        self.terminal_cap = 50.0
        # R11: Deadwood milestone bonuses
        self.milestone_20_bonus = 5.0
        self.milestone_10_bonus = 8.0
        self.milestone_gin_bonus = 15.0
        # R12: Stock urgency (knock when stock runs low)
        self.stock_urgency_bonus = 5.0
        self.stock_critical_bonus = 10.0
        # R13: Opponent modeling advantage bonus
        self.opponent_advantage_bonus = 3.0
        # Invalid — match winner's harsh penalty (RewardNormalizer prevents collapse)
        self.invalid_penalty = -10.0
        # Parse failure penalty (softer — not model's fault)
        self.parse_failure_penalty = -1.0

    def calculate_step_reward(self, states: list, action: str, env_reward: float) -> float:
        if len(states) < 2:
            return 0.0

        prev_state = states[-2]
        current_state = states[-1]
        reward = 0.0

        # R1: Deadwood reduction
        deadwood_change = prev_state.deadwood - current_state.deadwood
        reward += self.deadwood_weight * deadwood_change

        # R2: High card penalty
        reward += self.high_card_penalty * current_state.num_high_cards()

        # R3: Pair formation/breaking
        pair_change = current_state.count_pairs() - prev_state.count_pairs()
        if pair_change > 0:
            reward += self.pair_bonus * pair_change
        elif pair_change < 0:
            reward += self.break_pair_penalty * abs(pair_change)

        # R4: Set completion/breaking
        set_change = current_state.count_sets() - prev_state.count_sets()
        if set_change > 0:
            reward += self.set_bonus * set_change
        elif set_change < 0:
            reward += self.break_set_penalty * abs(set_change)

        # R5: Run completion/breaking
        run_change = current_state.count_runs() - prev_state.count_runs()
        if run_change > 0:
            reward += self.run_bonus * run_change
        elif run_change < 0:
            reward += self.break_run_penalty * abs(run_change)

        # R6: Potential run formation
        pot_run_change = current_state.count_potential_runs() - prev_state.count_potential_runs()
        if pot_run_change > 0:
            reward += self.potential_run_bonus * pot_run_change

        # R7: Knock readiness (first time)
        if current_state.can_knock() and not prev_state.can_knock():
            reward += self.knock_ready_bonus

        # R8/R11: Discard quality (NEW hybrid — uses calculate_discard_cost)
        if prev_state.phase == 'Discard' and len(current_state.discard_pile) > len(prev_state.discard_pile):
            newly_discarded = [c for c in current_state.discard_pile if c not in prev_state.discard_pile]
            if newly_discarded:
                discarded_card = newly_discarded[0]
                discard_cost = calculate_discard_cost(prev_state.hand, discarded_card)
                if discard_cost > 8.0:  # discarded a card in a meld!
                    reward += self.bad_discard_penalty
                elif discard_cost < -1.0:  # discarded a high-value unmelded card (good!)
                    reward += self.good_discard_bonus

        # R9/R12: Draw quality (NEW hybrid — uses calculate_draw_value)
        if prev_state.phase == 'Draw' and prev_state.upcard != 'XX':
            upcard = prev_state.upcard
            draw_val = calculate_draw_value(prev_state.hand, upcard)
            if action == '53':  # Drew from stock
                if draw_val >= 10.0:  # Missed a set/run-completing upcard!
                    reward += self.missed_opportunity_penalty
            else:  # Drew upcard
                if draw_val <= 0.0:  # Picked up useless card
                    reward += self.useless_upcard_penalty
                elif draw_val >= 5.0:
                    reward += self.good_draw_bonus

        # R10: Terminal reward
        if env_reward != 0.0:
            reward += max(min(env_reward * self.terminal_scale, self.terminal_cap), -self.terminal_cap)

        # R11: Deadwood milestone bonuses (crossing key thresholds)
        if current_state.deadwood < 20 and prev_state.deadwood >= 20:
            reward += self.milestone_20_bonus
        if current_state.deadwood < 10 and prev_state.deadwood >= 10:
            reward += self.milestone_10_bonus
        if current_state.deadwood == 0 and prev_state.deadwood > 0:
            reward += self.milestone_gin_bonus

        # R12: Stock urgency — push model to knock when stock is running low
        if current_state.stock_size < 10 and current_state.can_knock():
            reward += self.stock_urgency_bonus
        if current_state.stock_size < 5 and current_state.can_knock():
            reward += self.stock_critical_bonus  # additional on top

        # R13: Opponent modeling — reward knocking when estimated advantage is large
        if current_state.can_knock():
            est_opp = estimate_opponent_deadwood(current_state.discard_pile, current_state.stock_size)
            if est_opp - current_state.deadwood > 20:
                reward += self.opponent_advantage_bonus

        return reward

    def calculate_discounted_return(self, rewards: list[float]) -> float:
        if not rewards:
            return 0.0
        T = len(rewards)
        discounted_sum = 0.0
        for i, reward in enumerate(rewards):
            discount_factor = self.gamma ** (T - 1 - i)
            discounted_sum += discount_factor * reward
        return discounted_sum


# ==============================================================================
# ACTION PARSING 
# ==============================================================================
REASONING_TAG_PAIRS = [
    ("think", "think"), ("thinking", "thinking"), ("reasoning", "reasoning"),
    ("thought", "thought"), ("reflection", "reflection"),
]

def remove_reasoning_tags(text: str) -> str:
    cleaned = text
    for tag_name, close_name in REASONING_TAG_PAIRS:
        cleaned = re.sub(rf"<{tag_name}>.*?</{close_name}>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
        close_tag = f"</{close_name}>"
        if close_tag in cleaned:
            cleaned = cleaned.split(close_tag)[-1]
        open_match = re.search(rf"<{tag_name}>", cleaned, flags=re.IGNORECASE)
        if open_match:
            cleaned = cleaned[:open_match.start()]
    cleaned = re.sub(r"\n\s*\n\s*\n", "\n\n", cleaned)
    return cleaned.strip()


def extract_action_id(completion_text: str) -> str:
    cleaned = remove_reasoning_tags(completion_text)
    if cleaned.endswith("</s>"):
        cleaned = cleaned[:-5].strip()
    if "Action:" in cleaned:
        cleaned = cleaned.split("Action:")[-1].strip()
    match = re.search(r"-?\d+", cleaned)
    return match.group(0) if match else cleaned.strip()


# ==============================================================================
# FAILURE BUFFER — Priority replay of hard/failed games
# ==============================================================================
class FailureBuffer:
    """Stores failed game_ids and replays them with priority weighting + per-task stats."""
    def __init__(self, max_size=500):
        from collections import deque, defaultdict
        self.max_size = max_size
        self.buffer = deque(maxlen=max_size)
        self.replay_prob = 0.3  # 30% chance to replay a failed game
        self.task_stats = defaultdict(lambda: {"attempts": 0, "successes": 0})

    def add(self, game_id, reward, done, success=None):
        """Add a game result. Low rewards or unfinished games get buffered."""
        # Track per-task stats
        self.task_stats[game_id]["attempts"] += 1
        if success is None:
            success = done and reward > 0
        if success:
            self.task_stats[game_id]["successes"] += 1

        is_failure = (not done) or (reward < 0)
        if is_failure:
            # Boost priority based on per-task failure rate
            stats = self.task_stats[game_id]
            fail_rate = 1.0 - (stats["successes"] / max(stats["attempts"], 1))
            priority = max(0.1, (1.0 - (reward / 10.0)) * (0.5 + 0.5 * fail_rate))
            self.buffer.append({"game_id": game_id, "priority": priority})

    def should_replay(self):
        """Returns True if we should replay from buffer this episode."""
        if not self.buffer:
            return False
        return random.random() < self.replay_prob

    def sample(self):
        """Sample a game_id from buffer with priority weighting."""
        if not self.buffer:
            return None
        priorities = [item["priority"] for item in self.buffer]
        total = sum(priorities)
        probs = [p / total for p in priorities]
        idx = random.choices(range(len(self.buffer)), weights=probs, k=1)[0]
        return self.buffer[idx]["game_id"]

    def get_task_success_rate(self, game_id):
        stats = self.task_stats.get(game_id)
        if not stats or stats["attempts"] == 0:
            return 0.0
        return stats["successes"] / stats["attempts"]

    def get_stats_summary(self):
        total_attempts = sum(s["attempts"] for s in self.task_stats.values())
        total_successes = sum(s["successes"] for s in self.task_stats.values())
        return {
            "unique_tasks": len(self.task_stats),
            "total_attempts": total_attempts,
            "overall_success_rate": total_successes / max(total_attempts, 1),
            "buffer_size": len(self.buffer),
        }

    def __len__(self):
        return len(self.buffer)


# ==============================================================================
# REWARD NORMALIZER — Running mean/std normalization 
# ==============================================================================
class RewardNormalizer:
    """Normalizes rewards using running mean and std for consistent scaling."""
    def __init__(self):
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0  # Running variance (Welford's algorithm)

    def update(self, reward):
        """Update running stats with new reward."""
        self.count += 1
        delta = reward - self.mean
        self.mean += delta / self.count
        delta2 = reward - self.mean
        self.m2 += delta * delta2

    @property
    def std(self):
        if self.count < 2:
            return 1.0
        return max(math.sqrt(self.m2 / (self.count - 1)), 0.01)

    def normalize(self, reward):
        """Normalize reward. Only starts normalizing after 50 samples."""
        self.update(reward)
        if self.count < 50:
            return reward  # Not enough data yet, return raw
        return (reward - self.mean) / self.std


# ==============================================================================
# HYBRID CURRICULUM SCHEDULER — MCTS ramp + performance-based gating
# ==============================================================================
class CurriculumScheduler:
    def __init__(
        self,
        initial_max_turn=4,
        final_max_turn=30,
        rollouts_per_stage=1280,
        initial_hint_prob=0.5,
        final_hint_prob=0.0,
        hint_decay_optimizer_steps=100,
        warmup_rollouts=128,
        mcts_warmup_optimizer_steps=None,
        initial_mcts_sims=10,
        final_mcts_sims=25,
        progression_threshold=0.7,  # PPO: advance only if success rate > 70%
        eval_window=100,            # PPO: evaluate over last N games
    ):
        self.initial_max_turn = initial_max_turn
        self.final_max_turn = final_max_turn
        self.rollouts_per_stage = rollouts_per_stage
        self.initial_hint_prob = initial_hint_prob
        self.final_hint_prob = final_hint_prob
        self.hint_decay_optimizer_steps = hint_decay_optimizer_steps
        self.warmup_rollouts = warmup_rollouts
        self.mcts_warmup_optimizer_steps = (
            0 if mcts_warmup_optimizer_steps is None else mcts_warmup_optimizer_steps
        )
        self.initial_mcts_sims = initial_mcts_sims
        self.final_mcts_sims = final_mcts_sims
        self.total_rollouts = 0

        # Performance-based gating (PPO technique)
        self.progression_threshold = progression_threshold
        self.eval_window = eval_window
        self.recent_successes = []  # Track recent success/failure
        self._rollout_stage = 0     # Stage based on rollout count
        self._perf_stage = 0        # Stage based on performance gate

    def record_result(self, success: bool):
        """Record whether an episode was successful for performance tracking."""
        self.recent_successes.append(1 if success else 0)
        if len(self.recent_successes) > self.eval_window:
            self.recent_successes = self.recent_successes[-self.eval_window:]

    @property
    def success_rate(self):
        if not self.recent_successes:
            return 0.0
        return sum(self.recent_successes) / len(self.recent_successes)

    def get_max_turn(self):
        if self.total_rollouts < self.warmup_rollouts:
            return self.initial_max_turn
        adjusted_rollouts = self.total_rollouts - self.warmup_rollouts
        self._rollout_stage = adjusted_rollouts // self.rollouts_per_stage

        # Performance gate: can only advance if success rate > threshold
        # (or during first eval_window games when we don't have enough data)
        if len(self.recent_successes) >= self.eval_window:
            if self.success_rate >= self.progression_threshold:
                # Allow advancing, but cap at rollout-based stage
                self._perf_stage = min(self._perf_stage + 1, self._rollout_stage)
                self.recent_successes.clear()  # Reset window after advancement
                print(f"[CURRICULUM] 🎓 Performance gate PASSED! success_rate={self.success_rate:.0%} → advancing to stage {self._perf_stage}")
            else:
                # Don't advance — not ready yet
                print(f"[CURRICULUM] ⏸ Performance gate: success_rate={self.success_rate:.0%} < {self.progression_threshold:.0%}, holding stage {self._perf_stage}")
        else:
            # Not enough data yet, use rollout-based stage
            self._perf_stage = min(self._rollout_stage, self._perf_stage + 1) if self._rollout_stage > self._perf_stage else self._perf_stage

        effective_stage = min(self._perf_stage, self._rollout_stage)
        return min(self.initial_max_turn + effective_stage, self.final_max_turn)

    def get_hint_prob(self, optimizer_step=None):
        current_step = 0 if optimizer_step is None else optimizer_step
        if self.hint_decay_optimizer_steps <= 0:
            return self.final_hint_prob
        progress = min(max(current_step, 0) / self.hint_decay_optimizer_steps, 1.0)
        current_prob = self.initial_hint_prob - progress * (self.initial_hint_prob - self.final_hint_prob)
        return max(current_prob, self.final_hint_prob)

    def get_mcts_sims(self, optimizer_step=None):
        current_step = 0 if optimizer_step is None else optimizer_step
        if self.mcts_warmup_optimizer_steps <= 0:
            return self.final_mcts_sims
        progress = min(max(current_step, 0) / self.mcts_warmup_optimizer_steps, 1.0)
        return int(self.initial_mcts_sims + progress * (self.final_mcts_sims - self.initial_mcts_sims))

    def step(self, num_rollouts=1):
        self.total_rollouts += num_rollouts

    def get_status(self, optimizer_step=None):
        return {
            "total_rollouts": self.total_rollouts,
            "max_turn": self.get_max_turn(),
            "hint_prob": self.get_hint_prob(optimizer_step),
            "mcts_sims": self.get_mcts_sims(optimizer_step),
            "success_rate": f"{self.success_rate:.0%}",
            "perf_stage": self._perf_stage,
        }


# ==============================================================================
# HINT SYSTEM
# ==============================================================================
GIN_RUMMY_HINT_LAST = (
    "\n\n# Strategy Tips\n"
    "- FirstUpcard phase: PASS (action 54) unless the upcard directly completes a meld (run or set) in your hand\n"
    "- Draw phase: Draw from STOCK (action 53) in early game. Only take upcard (action 52) if it completes an existing run or set\n"
    "- Discard phase: Remove your HIGHEST deadwood card that is not part of any meld or potential meld. Prioritize discarding face cards (T/J/Q/K = 10 pts each)\n"
    "- Knock: ALWAYS knock when your deadwood \u2264 knock_card value. Don't wait for Gin if you can knock now\n"
    "- KEY: T, J, Q, K are ALL worth 10 points. Discard them first if unmelded!\n"
    "- IMPORTANT: YOU MUST PICK THE ACTION ID FROM THE LEGAL ACTIONS."
)

GIN_RUMMY_HINT_FULL = (
    "\n\n**Think short and act quickly!**\n\n# Strategy Tips\n"
    "- FirstUpcard phase: PASS (action 54) unless the upcard directly completes a meld (run or set) in your hand\n"
    "- Draw phase: Draw from STOCK (action 53) in early game. Only take upcard (action 52) if it completes an existing run or set\n"
    "- Discard phase: Remove your HIGHEST deadwood card that is not part of any meld or potential meld. Face cards (T/J/Q/K) = 10 pts each, discard first!\n"
    "- Knock: ALWAYS knock when your deadwood \u2264 knock_card value. Knock early beats waiting for Gin"
)

GIN_RUMMY_SYSTEM = (
    "You are playing gin_rummy.\n\n# Game Rules\n"
    "GIN RUMMY RULES:\n\nSETUP:\n- 52-card deck, each player receives 7-10 cards (variant dependent)\n"
    "- Goal: Form MELDS to minimize DEADWOOD (unmelded cards)\n\n"
    "MELDS (Valid Combinations):\n1. SET: 3+ cards of SAME RANK (e.g., 7\u2660 7\u2665 7\u2663)\n"
    "2. RUN: 3+ CONSECUTIVE cards of SAME SUIT (e.g., 5\u2666 6\u2666 7\u2666)\n"
    "Examples:\n- Valid runs: A\u2660-2\u2660-3\u2660, 9\u2665-10\u2665-J\u2665-Q\u2665, 10\u2663-J\u2663-Q\u2663-K\u2663\n"
    "- Invalid: K\u2660-A\u2660-2\u2660 (Ace is LOW only, not wraparound)\n\n"
    "CARD NOTATION:\n- Ranks: A(Ace), 2-9, T(10), J(Jack), Q(Queen), K(King)\n"
    "- Suits: s(spades\u2660), h(hearts\u2665), d(diamonds\u2666), c(clubs\u2663)\n"
    "- Example: 7c = 7 of clubs, Th = 10 of hearts, As = Ace of spades\n\n"
    "GAME PHASES:\n1. FirstUpcard: Choose to draw first upcard or pass (action IDs: 52=Draw upcard, 54=Pass)\n"
    "2. Draw: Choose to draw from upcard or stock pile (action IDs: 52=Draw upcard, 53=Draw stock)\n"
    "3. Discard: Choose which card to discard (action ID = card's index number, shown in Legal Actions)\n"
    "4. Layoff: After opponent knocks, add cards to their melds or pass (action IDs: card indices or 54=Pass)\n"
    "5. Knock: Declare end of hand when deadwood \u2264 knock_card value\n\n"
    "EACH TURN:\n1. DRAW phase: Pick from stock pile (53) OR discard pile upcard (52)\n"
    "2. DISCARD phase: Choose ONE card from hand to discard (use card's action ID from Legal Actions)\n\n"
    "KNOCKING:\n- When deadwood \u2264 knock_card value (8-10), you MAY knock to end hand\n"
    "- Gin: ALL cards form melds (0 deadwood) = 25-point bonus\n\n"
    "SCORING: Winner scores difference in deadwood point values.\n"
    "Card Values: A=1, 2-9=face value, T/J/Q/K=10 points each\n\n"
    "IMPORTANT: Always respond with the action ID number ONLY, never card names.\n\n\n"
    "# Output Format\nYou must respond with ONLY the action ID (a single number).\n"
    "Do NOT include descriptions or explanations.\n\n"
    "Examples:\n- For action \"0 -> roll\": respond \"0\"\n- For action \"89 -> a3\": respond \"89\""
)


# ==============================================================================
# ROLLOUT: LAST PROMPT — Hybrid
# ==============================================================================
def rollout_last_prompt_and_completion_parallelized_curriculum(
    prompts: list[str],
    trainer,
    max_turns: int = 30,
) -> dict[str, list]:

    games_to_task_id_range = {
        "goofspiel": (0, 99999999),
        "liars_dice": (100000000, 199999999),
        "leduc_poker": (200000000, 299999999),
        "gin_rummy": (300000000, 399999999),
        "othello": (400000000, 499999999),
        "backgammon": (500000000, 599999999),
        "hex": (600000000, 699999999),
        "clobber": (700000000, 799999999),
    }

    selected_game = "gin_rummy"
    fn = rollout_last_prompt_and_completion_parallelized_curriculum

    if not getattr(fn, "initialized", False):
        rank = int(os.environ.get("LOCAL_RANK", "0"))
        raw_urls = os.environ.get("ENVIRONMENT_SERVER_URLS", "")
        server_urls = [u.strip() for u in raw_urls.split(",") if u.strip()]
        if not server_urls:
            raise RuntimeError("ENVIRONMENT_SERVER_URLS is empty")

        env_pool = []
        for idx, base_url in enumerate(server_urls):
            try:
                print(f"[INIT] Initializing env on server {idx}: {base_url}")
                payload = {"task_id": games_to_task_id_range[selected_game][0], "seed": 42, "opponent": "mcts", "mcts_max_simulations": 25, "mcts_num_rollouts": 1}
                res = requests.post(f"{base_url}/reset", json=payload, timeout=300)
                res.raise_for_status()
                env_pool.append({"base_url": base_url})
                print(f"[INIT] Server {idx} ready")
            except Exception as e:
                raise RuntimeError(f"Failed to init server {base_url}: {e}")

        fn.rank = rank
        fn.env_pool = env_pool
        fn.num_servers = len(env_pool)
        fn.initialized = True
        fn.thread_pool = ThreadPoolExecutor(max_workers=len(env_pool))
        fn.generation_semaphore = Semaphore(1)
        fn.games_to_task_id_range = games_to_task_id_range
        fn.selected_game = selected_game

        rollout_warmup_rollouts = 0
        mcts_warmup_optimizer_steps = 20
        hint_decay_optimizer_steps = 100

        fn.curriculum = CurriculumScheduler(
            initial_max_turn=trainer.args.initial_max_turn,
            final_max_turn=30,
            rollouts_per_stage=trainer.args.rollouts_per_stage,
            initial_hint_prob=0.5,
            final_hint_prob=0.0,
            hint_decay_optimizer_steps=hint_decay_optimizer_steps,
            warmup_rollouts=rollout_warmup_rollouts,
            mcts_warmup_optimizer_steps=mcts_warmup_optimizer_steps,
            initial_mcts_sims=10,
            final_mcts_sims=25,
            progression_threshold=0.7,
            eval_window=100,
        )
        fn.failure_buffer = FailureBuffer(max_size=500)
        fn.reward_normalizer = RewardNormalizer()
        print(
            f"[CURRICULUM] Initialized: initial_max_turn={trainer.args.initial_max_turn}, "
            f"final_max_turn=30, rollouts_per_stage={trainer.args.rollouts_per_stage}, "
            f"mcts_sims=10->25 (progressive), hint_decay={hint_decay_optimizer_steps}, "
            f"perf_gate=70%, failure_buffer=500, reward_norm=ON"
        )

    rank = fn.rank
    env_pool = fn.env_pool
    num_servers = fn.num_servers
    curriculum = fn.curriculum
    failure_buffer = fn.failure_buffer
    reward_normalizer = fn.reward_normalizer

    tokenizer = trainer.processing_class
    TIMEOUT = 2400

    current_optimizer_step = getattr(getattr(trainer, "state", None), "global_step", 0)
    current_max_turn = curriculum.get_max_turn()
    current_hint_prob = curriculum.get_hint_prob(current_optimizer_step)
    current_mcts_sims = curriculum.get_mcts_sims(current_optimizer_step)
    print(
        f"[CURRICULUM] Rollout {curriculum.total_rollouts}, step {current_optimizer_step}: "
        f"max_turn={current_max_turn}, hint_prob={current_hint_prob:.2f}, mcts_sims={current_mcts_sims}"
    )

    def run_single_prompt(index: int, prompt: str):
        game_id = int(prompt)
        server_idx = (index + rank) % num_servers
        env_endpoint = env_pool[server_idx]["base_url"]

        invalid_count = 0
        done = False
        final_reward = 0.0
        turn_number = 0
        game_state_history: list[GameState] = []
        rewards = []
        calculator = RewardCalculator()

        use_hints = random.random() < current_hint_prob
        payload = {"task_id": game_id, "seed": random.randint(0, 2**31 - 1), "opponent": "mcts", "mcts_max_simulations": current_mcts_sims, "mcts_num_rollouts": 1}

        try:
            reset_res = requests.post(f"{env_endpoint}/reset", json=payload, timeout=TIMEOUT)
            reset_res.raise_for_status()
            result_block = reset_res.json()["result"]
            episode_id = result_block.get("episode_id", "")
            raw_observation = result_block.get("observation", "")
            formatted_observation = extract_and_format_observation(raw_observation)
            initial_game_state = parse_game_state(formatted_observation)
            game_state_history.append(initial_game_state)
        except Exception as e:
            print(f"Failed to reset environment (Game {game_id}): {e}")
            return index, None

        system_prompt = GIN_RUMMY_SYSTEM
        if use_hints:
            system_prompt += GIN_RUMMY_HINT_LAST
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": formatted_observation}]

        while not done and (turn_number < current_max_turn):
            with fn.generation_semaphore:
                rollout_outputs = generate_rollout_completions(trainer, prompts=[messages], as_chat=True)[0]

            prompt_ids = rollout_outputs.get("prompt_ids", [])
            completion_ids = rollout_outputs.get("completion_ids", [])
            logprobs = rollout_outputs.get("logprobs", [])
            completion_text = tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
            messages.append({"role": "assistant", "content": completion_text})
            action_to_send = extract_action_id(completion_text)

            try:
                formatted_observation = ""
                step_payload = {"action": action_to_send, "episode_id": episode_id}
                step_res = requests.post(f"{env_endpoint}/step", json=step_payload, timeout=TIMEOUT)
                step_res.raise_for_status()
                step_block = step_res.json()["result"]
                raw_observation = step_block.get("observation", "")
                formatted_observation = extract_and_format_observation(raw_observation)
                step_reward = step_block.get("reward", 0)
                done = step_block.get("done", False)
            except Exception as e:
                print(f"Step failed: {e}")
                step_reward = -0.01
                done = False
                invalid_count += 1

            is_invalid = False
            if "Nothing happens" in formatted_observation or "Invalid" in formatted_observation:
                invalid_count += 1
                is_invalid = True

            if done:
                final_reward = step_reward
            else:
                messages.append({"role": "user", "content": formatted_observation})

            # --- HYBRID REWARD: step-level with gamma ---
            if is_invalid:
                immediate_reward = calculator.invalid_penalty
            elif done:
                game_reward = step_reward - 0.5
                immediate_reward = max(min(game_reward * 100.0, 50.0), -50.0)
            elif not is_invalid:
                try:
                    game_state = parse_game_state(formatted_observation)
                    game_state_history.append(game_state)
                    immediate_reward = calculator.calculate_step_reward(game_state_history, action_to_send, 0.0)
                except Exception as e:
                    print(f"Failed to parse game state: {e}")
                    immediate_reward = calculator.parse_failure_penalty
            else:
                immediate_reward = 0.0

            rewards.append(immediate_reward)
            turn_number += 1

        # Gamma discounting
        train_reward = calculator.calculate_discounted_return(rewards)

        # Reward normalization (PPO technique)
        train_reward = reward_normalizer.normalize(train_reward)

        # Record success for performance-based curriculum
        is_success = done or (game_state_history and game_state_history[-1].deadwood < 10)
        curriculum.record_result(is_success)

        # Add to failure buffer for priority replay
        failure_buffer.add(game_id, train_reward, done)

        initial_dw = game_state_history[0].deadwood if game_state_history else 0
        final_dw = game_state_history[-1].deadwood if game_state_history else 0
        print(f"[ID:{game_id} Hints:{int(use_hints)} Done:{int(done)} T:{turn_number:2d} "
            f"Ret:{train_reward:6.2f} EnvR:{final_reward:5.1f} "
            f"DW:{initial_dw:2d}\u2192{final_dw:2d} Inv:{invalid_count}]")

        return index, {
            "prompt_ids": prompt_ids,
            "completion_ids": completion_ids,
            "logprobs": logprobs,
            "reward": train_reward,
            "final_score": final_reward,
        }

    results = [None] * len(prompts)
    executor = fn.thread_pool
    futures = [executor.submit(run_single_prompt, i, p) for i, p in enumerate(prompts)]

    for f in as_completed(futures):
        idx, res = f.result()
        if res is not None:
            results[idx] = res
        else:
            results[idx] = {"prompt_ids": [1], "completion_ids": [1], "logprobs": [1.0], "reward": 0.0, "final_score": 0.0}

    curriculum.step(len(prompts))
    list_results = [r for r in results if r is not None]
    finished = sum(1 for r in list_results if r["final_score"] != 0)
    avg_return = sum(r["reward"] for r in list_results) / len(list_results) if list_results else 0
    print(f"[BATCH] Finished: {finished}/{len(list_results)}, AvgReturn: {avg_return:.2f}")

    return {
        "prompt_ids": [r["prompt_ids"] for r in list_results],
        "completion_ids": [r["completion_ids"] for r in list_results],
        "logprobs": [r["logprobs"] for r in list_results],
        "env_rewards": [r["reward"] for r in list_results],
    }


# ==============================================================================
# ROLLOUT: FULL PROMPT — Hybrid
# ==============================================================================
def rollout_full_prompt_and_completion_parallelized_curriculum(
    prompts: list[str],
    trainer,
    max_turns: int = 30,
) -> dict[str, list]:
    MAX_EPISODE_TOKENS = 16384
    MAX_PROMPT_LEN = 8000  # Compromise: winner=5000, revolver=16128

    games_to_task_id_range = {
        "goofspiel": (0, 99999999),
        "liars_dice": (100000000, 199999999),
        "leduc_poker": (200000000, 299999999),
        "gin_rummy": (300000000, 399999999),
        "othello": (400000000, 499999999),
        "backgammon": (500000000, 599999999),
        "hex": (600000000, 699999999),
        "clobber": (700000000, 799999999),
    }

    selected_game = "gin_rummy"
    fn = rollout_full_prompt_and_completion_parallelized_curriculum

    if not getattr(fn, "initialized", False):
        rank = int(os.environ.get("LOCAL_RANK", "0"))
        raw_urls = os.environ.get("ENVIRONMENT_SERVER_URLS", "")
        server_urls = [u.strip() for u in raw_urls.split(",") if u.strip()]
        if not server_urls:
            raise RuntimeError("ENVIRONMENT_SERVER_URLS is empty")

        env_pool = []
        for idx, base_url in enumerate(server_urls):
            try:
                print(f"[INIT] Initializing env on server {idx}: {base_url}")
                payload = {"task_id": games_to_task_id_range[selected_game][0], "seed": 42, "opponent": "mcts", "mcts_max_simulations": 25, "mcts_num_rollouts": 1}
                res = requests.post(f"{base_url}/reset", json=payload, timeout=300)
                res.raise_for_status()
                env_pool.append({"base_url": base_url})
                print(f"[INIT] Server {idx} ready")
            except Exception as e:
                raise RuntimeError(f"Failed to init server {base_url}: {e}")

        fn.rank = rank
        fn.env_pool = env_pool
        fn.num_servers = len(env_pool)
        fn.initialized = True
        fn.thread_pool = ThreadPoolExecutor(max_workers=len(env_pool))
        fn.generation_semaphore = Semaphore(1)
        fn.games_to_task_id_range = games_to_task_id_range
        fn.selected_game = selected_game

        rollout_warmup_rollouts = 0
        mcts_warmup_optimizer_steps = 20
        hint_decay_optimizer_steps = 100

        fn.curriculum = CurriculumScheduler(
            initial_max_turn=trainer.args.initial_max_turn,
            final_max_turn=30,
            rollouts_per_stage=trainer.args.rollouts_per_stage,
            initial_hint_prob=0.5,
            final_hint_prob=0.0,
            hint_decay_optimizer_steps=hint_decay_optimizer_steps,
            warmup_rollouts=rollout_warmup_rollouts,
            mcts_warmup_optimizer_steps=mcts_warmup_optimizer_steps,
            initial_mcts_sims=10,
            final_mcts_sims=25,
        )
        print(
            f"[CURRICULUM] Initialized: initial_max_turn={trainer.args.initial_max_turn}, "
            f"final_max_turn=30, rollouts_per_stage={trainer.args.rollouts_per_stage}, "
            f"mcts_sims=10->25 (progressive), hint_decay={hint_decay_optimizer_steps}"
        )

    rank = fn.rank
    env_pool = fn.env_pool
    num_servers = fn.num_servers
    curriculum = fn.curriculum

    tokenizer = trainer.processing_class
    TIMEOUT = 2400

    current_optimizer_step = getattr(getattr(trainer, "state", None), "global_step", 0)
    current_max_turn = curriculum.get_max_turn()
    current_hint_prob = curriculum.get_hint_prob(current_optimizer_step)
    current_mcts_sims = curriculum.get_mcts_sims(current_optimizer_step)
    print(
        f"[CURRICULUM] Rollout {curriculum.total_rollouts}, step {current_optimizer_step}: "
        f"max_turn={current_max_turn}, hint_prob={current_hint_prob:.2f}, mcts_sims={current_mcts_sims}"
    )

    def run_single_prompt(index: int, prompt: str):
        game_id = int(prompt)
        server_idx = (index + rank) % num_servers
        env_endpoint = env_pool[server_idx]["base_url"]

        episode_prompt_ids: list[int] = []
        episode_completion_ids: list[int] = []
        episode_logprobs: list[float] = []
        episode_action_mask: list[int] = []
        prev_full_ids: list[int] | None = None
        invalid_count = 0
        done = False
        final_reward = 0.0
        turn_number = 0
        game_state_history: list[GameState] = []
        rewards = []
        calculator = RewardCalculator()

        use_hints = random.random() < current_hint_prob
        payload = {"task_id": game_id, "seed": random.randint(0, 2**31 - 1), "opponent": "mcts", "mcts_max_simulations": current_mcts_sims, "mcts_num_rollouts": 1}

        try:
            reset_res = requests.post(f"{env_endpoint}/reset", json=payload, timeout=TIMEOUT)
            reset_res.raise_for_status()
            result_block = reset_res.json()["result"]
            episode_id = result_block.get("episode_id", "")
            raw_observation = result_block.get("observation", "")
            formatted_observation = extract_and_format_observation(raw_observation)
            initial_game_state = parse_game_state(formatted_observation)
            game_state_history.append(initial_game_state)
        except Exception as e:
            print(f"Failed to reset environment (Game {game_id}): {e}")
            return index, None

        system_prompt = GIN_RUMMY_SYSTEM
        if use_hints:
            system_prompt += GIN_RUMMY_HINT_FULL
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": formatted_observation}]

        while not done and (turn_number < current_max_turn):
            with fn.generation_semaphore:
                rollout_outputs = generate_rollout_completions(trainer, prompts=[messages], as_chat=True)[0]

            prompt_ids = rollout_outputs.get("prompt_ids", [])
            completion_ids = rollout_outputs.get("completion_ids", [])
            logprobs = rollout_outputs.get("logprobs", [])
            completion_text = tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
            action_to_send = extract_action_id(completion_text)

            if len(prompt_ids) > MAX_PROMPT_LEN:
                print(f"Warning: Prompt exceeded {MAX_PROMPT_LEN} tokens ({len(prompt_ids)}) at turn {turn_number}, ending episode early")
                done = True
                break

            if turn_number == 0:
                episode_prompt_ids = prompt_ids
                prev_full_ids = prompt_ids.copy()
            else:
                if prev_full_ids is None:
                    prev_full_ids = prompt_ids.copy()
                # BPE mismatch handling (from winner)
                elif prompt_ids[:len(prev_full_ids)] != prev_full_ids:
                    print(
                        f"Warning: BPE mismatch at turn {turn_number} (expected prefix {len(prev_full_ids)}, "
                        f"got {len(prompt_ids)} tokens). Skipping delta mask for this turn."
                    )
                    prev_full_ids = prompt_ids.copy()
                else:
                    delta_prompt_ids = prompt_ids[len(prev_full_ids):]
                    if delta_prompt_ids:
                        episode_completion_ids.extend(delta_prompt_ids)
                        episode_logprobs.extend([0.0] * len(delta_prompt_ids))
                        episode_action_mask.extend([0] * len(delta_prompt_ids))
                    prev_full_ids = prompt_ids.copy()

            if completion_ids:
                episode_completion_ids.extend(completion_ids)
                episode_logprobs.extend(logprobs)
                episode_action_mask.extend([1] * len(completion_ids))
                if prev_full_ids is not None:
                    prev_full_ids = prev_full_ids + completion_ids
            messages.append({"role": "assistant", "content": completion_text})

            try:
                formatted_observation = ""
                step_payload = {"action": action_to_send, "episode_id": episode_id}
                step_res = requests.post(f"{env_endpoint}/step", json=step_payload, timeout=TIMEOUT)
                step_res.raise_for_status()
                step_block = step_res.json()["result"]
                raw_observation = step_block.get("observation", "")
                formatted_observation = extract_and_format_observation(raw_observation)
                step_reward = step_block.get("reward", 0)
                done = step_block.get("done", False)
            except Exception as e:
                print(f"Step failed: {e}")
                step_reward = -0.01
                done = False
                invalid_count += 1

            is_invalid = False
            if "Nothing happens" in formatted_observation or "Invalid" in formatted_observation:
                invalid_count += 1
                is_invalid = True

            if done:
                final_reward = step_reward
                messages.append({"role": "user", "content": formatted_observation})
            else:
                messages.append({"role": "user", "content": formatted_observation})

            # --- HYBRID REWARD: step-level with gamma ---
            if is_invalid:
                immediate_reward = calculator.invalid_penalty
            elif done:
                game_reward = step_reward - 0.5
                immediate_reward = max(min(game_reward * 100.0, 50.0), -50.0)
            else:
                try:
                    game_state = parse_game_state(formatted_observation)
                    game_state_history.append(game_state)
                    immediate_reward = calculator.calculate_step_reward(game_state_history, action_to_send, 0.0)
                except Exception as e:
                    print(f"Failed to parse game state: {e}")
                    immediate_reward = calculator.parse_failure_penalty

            rewards.append(immediate_reward)
            turn_number += 1

        train_reward = calculator.calculate_discounted_return(rewards)

        initial_dw = game_state_history[0].deadwood if game_state_history else 0
        final_dw = game_state_history[-1].deadwood if game_state_history else 0
        print(f"[ID:{game_id} Hints:{int(use_hints)} Done:{int(done)} T:{turn_number:2d} "
            f"Ret:{train_reward:6.2f} EnvR:{final_reward:5.1f} "
            f"DW:{initial_dw:2d}\u2192{final_dw:2d} Inv:{invalid_count}]")

        if len(episode_completion_ids) > MAX_EPISODE_TOKENS:
            print(f"Warning: Episode completion exceeded {MAX_EPISODE_TOKENS} tokens ({len(episode_completion_ids)}), truncating")
            episode_completion_ids = episode_completion_ids[:MAX_EPISODE_TOKENS]
            episode_logprobs = episode_logprobs[:MAX_EPISODE_TOKENS]
            episode_action_mask = episode_action_mask[:MAX_EPISODE_TOKENS]

        return index, {
            "prompt_ids": episode_prompt_ids,
            "completion_ids": episode_completion_ids,
            "action_mask": episode_action_mask,
            "logprobs": episode_logprobs,
            "reward": train_reward,
            "final_score": final_reward,
        }

    results = [None] * len(prompts)
    executor = fn.thread_pool
    futures = [executor.submit(run_single_prompt, i, p) for i, p in enumerate(prompts)]

    for f in as_completed(futures):
        idx, res = f.result()
        if res is not None:
            results[idx] = res
        else:
            results[idx] = {"prompt_ids": [1], "completion_ids": [1], "action_mask": [0], "logprobs": [1.0], "reward": 0.0, "final_score": 0.0}

    curriculum.step(len(prompts))
    list_results = [r for r in results if r is not None]
    finished = sum(1 for r in list_results if r["final_score"] != 0)
    avg_return = sum(r["reward"] for r in list_results) / len(list_results) if list_results else 0
    print(f"[BATCH] Finished: {finished}/{len(list_results)}, AvgReturn: {avg_return:.2f}")

    return {
        "prompt_ids": [r["prompt_ids"] for r in list_results],
        "completion_ids": [r["completion_ids"] for r in list_results],
        "action_mask": [r["action_mask"] for r in list_results],
        "logprobs": [r["logprobs"] for r in list_results],
        "env_rewards": [r["reward"] for r in list_results],
    }


def rollout_reward_func(completions, **kwargs):
    rewards = kwargs.get("env_rewards") if kwargs else None
    return [float(r) for r in rewards] if rewards is not None else [0.0] * len(completions)
