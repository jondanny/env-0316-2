import os
import re
import math
import random
import requests
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Semaphore

from trl.experimental.openenv import generate_rollout_completions


# ==============================================================================
# Liars Dice Environment Function
# Game: 2-player Liars Dice (5 dice each, 6s are WILD)
# Boss: MCTS-3000 (max_simulations=3000, n_rollouts=200)
# Token budget: ~1.1k per game (very lightweight vs gin_rummy ~168k)
# ==============================================================================


# ---- Data structures ----

@dataclass
class LiarsDiceState:
    """Parsed game state for Liars Dice."""
    my_dice: list[int]
    num_dice_per_player: int
    total_dice: int
    num_players: int
    current_bid: tuple | None      # (quantity, face) or None
    is_first_bid: bool
    player_id: int = 0

    def count_my_matching(self, face: int) -> int:
        """Count dice matching face value (including 6s as wild)."""
        return sum(1 for d in self.my_dice if d == face or d == 6)

    def expected_total(self, face: int) -> float:
        """Expected total matching dice across all players."""
        my_count = self.count_my_matching(face)
        opponent_dice = self.total_dice - self.num_dice_per_player
        opponent_expected = opponent_dice * (2.0 / 6.0)
        return my_count + opponent_expected

    def bid_probability(self, quantity: int, face: int) -> float:
        """Estimate probability a bid of (quantity, face) is true."""
        my_count = self.count_my_matching(face)
        opponent_dice = self.total_dice - self.num_dice_per_player
        needed = max(0, quantity - my_count)
        if needed == 0:
            return 1.0
        if needed > opponent_dice:
            return 0.0
        p = 2.0 / 6.0
        prob = 0.0
        for k in range(needed, opponent_dice + 1):
            c = math.comb(opponent_dice, k)
            prob += c * (p ** k) * ((1 - p) ** (opponent_dice - k))
        return prob

    def classify_bid_risk(self, quantity: int, face: int) -> str:
        expected = self.expected_total(face)
        if quantity <= expected:
            return "LOW"
        elif quantity <= expected + 1.5:
            return "MEDIUM"
        else:
            return "HIGH"

    def detect_bluff_likelihood(self) -> str:
        if not self.current_bid:
            return "UNKNOWN"
        qty, face = self.current_bid
        expected = self.expected_total(face)
        excess = qty - expected
        if excess >= 3.0:
            return "HIGH"
        elif excess >= 1.5:
            return "MEDIUM"
        else:
            return "LOW"

    def get_strongest_face(self) -> tuple:
        best_face, best_count = 1, 0
        for face in range(1, 6):
            count = self.count_my_matching(face)
            if count > best_count:
                best_count = count
                best_face = face
        return best_face, best_count


# ---- State parsing ----

def parse_liars_dice_state(observation: str) -> LiarsDiceState:
    """Parse Liars Dice observation into structured state."""
    dice_match = re.search(r'Your dice:\s*\[([^\]]+)\]', observation)
    my_dice = []
    if dice_match:
        dice_str = dice_match.group(1)
        my_dice = [int(d.strip()) for d in dice_str.split(',') if d.strip().isdigit()]

    ndpp_match = re.search(r'Number of dice per player:\s*(\d+)', observation)
    num_dice_per_player = int(ndpp_match.group(1)) if ndpp_match else len(my_dice)

    total_match = re.search(r'Total dice in game:\s*(\d+)', observation)
    total_dice = int(total_match.group(1)) if total_match else num_dice_per_player * 2

    np_match = re.search(r'Number of players:\s*(\d+)', observation)
    num_players = int(np_match.group(1)) if np_match else 2

    bid_match = re.search(r'Current bid:\s*"(\d+)-(\d+)"', observation)
    current_bid = None
    if bid_match:
        current_bid = (int(bid_match.group(1)), int(bid_match.group(2)))

    is_first_bid = current_bid is None

    player_match = re.search(r'You are Player (\d+)', observation)
    player_id = int(player_match.group(1)) if player_match else 0

    return LiarsDiceState(
        my_dice=my_dice,
        num_dice_per_player=num_dice_per_player,
        total_dice=total_dice,
        num_players=num_players,
        current_bid=current_bid,
        is_first_bid=is_first_bid,
        player_id=player_id,
    )


def compute_expected_dice(total_dice: int, face: int) -> float:
    return total_dice * (2.0 / 6.0)

def compute_guaranteed_matches(my_dice: list[int], face: int) -> int:
    return sum(1 for d in my_dice if d == face or d == 6)

def compute_bid_risk(quantity: int, expected: float) -> str:
    if quantity <= expected: return "LOW"
    elif quantity <= expected + 1.5: return "MEDIUM"
    else: return "HIGH"

def detect_bluff_pattern(current_bid_qty: int, expected: float) -> str:
    excess = current_bid_qty - expected
    if excess >= 3.0: return "HIGH"
    elif excess >= 1.5: return "MEDIUM"
    else: return "LOW"


def extract_and_format_observation(obs_text: str) -> str:
    """Format observation with probability analysis — Commit E."""
    if not obs_text:
        return ""
    if "Invalid" in obs_text and "Legal Actions:" not in obs_text:
        return obs_text
    if "Nothing happens" in obs_text:
        return obs_text
    try:
        state = parse_liars_dice_state(obs_text)
    except Exception:
        return obs_text
    if not state.my_dice:
        return obs_text
    lines = [obs_text, "", "--- Probability Analysis ---"]
    if state.current_bid:
        qty, face = state.current_bid
        guaranteed = state.count_my_matching(face)
        expected = state.expected_total(face)
        bid_prob = state.bid_probability(qty, face)
        risk = state.classify_bid_risk(qty, face)
        bluff = state.detect_bluff_likelihood()
        lines.append(f"Expected dice matching face {face}: {expected:.2f}")
        lines.append(f"Guaranteed matching dice from your hand: {guaranteed}")
        lines.append(f"Probability current bid is true: {bid_prob:.0%}")
        lines.append(f"Bid risk level: {risk}")
        lines.append(f"Opponent bluff likelihood: {bluff}")
    else:
        best_face, best_count = state.get_strongest_face()
        expected_best = state.expected_total(best_face)
        lines.append(f"Expected dice per face value: {state.total_dice * (2.0 / 6.0):.2f}")
        lines.append(f"Your strongest face: {best_face} (you have {best_count} matching including wilds)")
        lines.append(f"Expected total for face {best_face}: {expected_best:.2f}")
    return "\n".join(lines)


# ---- Reward calculator ----

class LiarsDiceRewardCalculator:
    """
    HYBRID — Enhanced Balanced Optimal V2.
    Step-level rewards + gamma discounting + capped invalid penalty.
    """
    TERMINAL_WIN = 1.5
    TERMINAL_LOSS = -0.5

    def __init__(self, gamma: float = 0.97):
        self.gamma = gamma
        self.invalid_penalty = -3.0  # Reduced from -5.0 + capped
        self.invalid_max_per_episode = 3  # cap: max 3 penalties counted

    def calculate_step_reward(self, state, action, prev_state, is_invalid=False, legal_actions_text="", invalid_count=0):
        """Balanced step rewards with moderate bluff zone — V2 stronger signals."""
        if is_invalid:
            if invalid_count <= self.invalid_max_per_episode:
                return self.invalid_penalty
            return 0.0  # cap reached
        if state is None or not isinstance(state, LiarsDiceState):
            return 0.0

        is_liar_call = False
        bid_qty, bid_face = None, None
        action_pattern = re.search(
            rf'(?:^|\n)\s*{re.escape(str(action))}\s*->\s*(.*)',
            legal_actions_text
        )
        if action_pattern:
            action_desc = action_pattern.group(1).strip().lower()
            if 'liar' in action_desc:
                is_liar_call = True
            else:
                bid_match = re.search(r'(\d+)-(\d+)', action_desc)
                if bid_match:
                    bid_qty = int(bid_match.group(1))
                    bid_face = int(bid_match.group(2))
        else:
            if str(action).strip() == "0" and state.current_bid:
                is_liar_call = True

        # Liar calls — 2x stronger magnitudes
        if is_liar_call and state.current_bid:
            bid_prob = state.bid_probability(*state.current_bid)
            if bid_prob < 0.25:
                return 0.40    # Strong call (was 0.20)
            elif bid_prob < 0.40:
                return 0.15    # Decent call (was 0.08)
            elif bid_prob > 0.70:
                return -0.25   # Bad call (was -0.15)
            return 0.0

        # First bid bonus — reward starting with strongest face
        if state.is_first_bid and bid_qty is not None and bid_face is not None:
            best_face, _ = state.get_strongest_face()
            if bid_face == best_face:
                return 0.15  # bid on your strongest face

        # Bids — 2x stronger with moderate bluff zone
        if bid_qty is not None and bid_face is not None:
            bid_prob = state.bid_probability(bid_qty, bid_face)
            if bid_prob > 0.60:
                return 0.30    # Sound bid (was 0.15)
            elif bid_prob > 0.40:
                return 0.10    # Reasonable bid (was 0.05)
            elif bid_prob < 0.15:
                return -0.15   # Overly risky bluff (was -0.08)
            # 15-40% = moderate bluff zone (no penalty)

        return 0.0

    def calculate_episode_reward(self, step_rewards, env_reward, done):
        """Episode reward with wider caps."""
        terminal = 0.0
        if done:
            if env_reward > 0.5:
                terminal = self.TERMINAL_WIN
            elif env_reward < 0.01:
                terminal = self.TERMINAL_LOSS

        step_pos = min(sum(r for r in step_rewards if r > 0), 1.0)  # was 0.6
        step_neg = max(sum(r for r in step_rewards if r < 0), -1.0)  # was -0.6

        return terminal + step_pos + step_neg

    def calculate_discounted_return(self, rewards: list[float]) -> float:
        """Apply gamma discounting — later rewards matter more."""
        if not rewards:
            return 0.0
        T = len(rewards)
        discounted_sum = 0.0
        for i, reward in enumerate(rewards):
            discount_factor = self.gamma ** (T - 1 - i)
            discounted_sum += discount_factor * reward
        return discounted_sum


# ---- Reasoning tag removal (shared) ----

REASONING_TAG_PAIRS = [
    ("think", "think"),
    ("thinking", "thinking"),
    ("reasoning", "reasoning"),
    ("thought", "thought"),
    ("reflection", "reflection"),
]

def remove_reasoning_tags(text: str) -> str:
    cleaned = text
    for tag_name, close_name in REASONING_TAG_PAIRS:
        cleaned = re.sub(
            rf"<{tag_name}>.*?</{close_name}>", "", cleaned,
            flags=re.DOTALL | re.IGNORECASE,
        )
        close_tag = f"</{close_name}>"
        if close_tag in cleaned:
            cleaned = cleaned.split(close_tag)[-1]
        open_match = re.search(rf"<{tag_name}>", cleaned, flags=re.IGNORECASE)
        if open_match:
            cleaned = cleaned[: open_match.start()]
    cleaned = re.sub(r"\n\s*\n\s*\n", "\n\n", cleaned)
    return cleaned.strip()


def extract_action_id(completion_text: str) -> str:
    """Extract a clean numeric action ID from model completion text."""
    cleaned = remove_reasoning_tags(completion_text)
    if cleaned.endswith("</s>"):
        cleaned = cleaned[:-5].strip()
    if "Action:" in cleaned:
        cleaned = cleaned.split("Action:")[-1].strip()
    match = re.search(r"-?\d+", cleaned)
    return match.group(0) if match else cleaned.strip()


# ---- Failure Buffer ----

class FailureBuffer:
    """Stores failed game_ids and replays them with priority weighting + per-task stats."""
    def __init__(self, max_size=500):
        from collections import deque, defaultdict
        self.max_size = max_size
        self.buffer = deque(maxlen=max_size)
        self.replay_prob = 0.3
        self.task_stats = defaultdict(lambda: {"attempts": 0, "successes": 0})

    def add(self, game_id, reward, done, success=None):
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
            priority = max(0.1, (1.0 - reward) * (0.5 + 0.5 * fail_rate))
            self.buffer.append({"game_id": game_id, "priority": priority})

    def should_replay(self):
        if not self.buffer:
            return False
        return random.random() < self.replay_prob

    def sample(self):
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


# ---- Reward Normalizer ----

class RewardNormalizer:
    """Normalizes rewards using running mean and std."""
    def __init__(self):
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, reward):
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
        self.update(reward)
        if self.count < 50:
            return reward
        return (reward - self.mean) / self.std


# ---- Curriculum scheduler (with performance-based gating) ----

class CurriculumScheduler:
    """Manages curriculum learning for Liars Dice training."""
    def __init__(
        self,
        initial_max_turn=3,
        final_max_turn=15,
        rollouts_per_stage=1280,
        initial_hint_prob=0.7,
        final_hint_prob=0.0,
        hint_decay_optimizer_steps=80,
        warmup_rollouts=0,
        mcts_warmup_optimizer_steps=30,
        initial_mcts_sims=100,
        final_mcts_sims=3000,
        progression_threshold=0.7,
        eval_window=100,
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
        self.progression_threshold = progression_threshold
        self.eval_window = eval_window
        self.recent_successes = []
        self._rollout_stage = 0
        self._perf_stage = 0

    def record_result(self, success: bool):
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
        if len(self.recent_successes) >= self.eval_window:
            if self.success_rate >= self.progression_threshold:
                self._perf_stage = min(self._perf_stage + 1, self._rollout_stage)
                self.recent_successes.clear()
            # else: hold stage
        else:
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


# ---- System prompt + hints ----

LIARS_DICE_SYSTEM = (
    "You are playing liars_dice.\n\n# Game Rules\n"
    "LIAR'S DICE RULES:\n\n"
    "SETUP:\n"
    "- Each player has 5 dice (6-sided: faces 1-6)\n"
    "- All players roll dice secretly \u2014 you can only see YOUR dice\n"
    "- Goal: Make bids about total dice across ALL players, or call \"Liar\" on opponent's bid\n\n"
    "ACTIONS:\n"
    "- Bid (quantity, face): Claim there are at least 'quantity' dice showing 'face' among ALL dice\n"
    "- Call Liar: Challenge the previous bid \u2014 if it was false, opponent loses; if true, YOU lose\n\n"
    "BIDDING RULES:\n"
    "- Each bid must be HIGHER than the previous bid\n"
    "- \"Higher\" means: same face + higher quantity, OR same quantity + higher face\n"
    "- Example: \"2 fours\" \u2192 can be raised to \"3 fours\" (more quantity) or \"2 fives\" (higher face)\n\n"
    "\u26a0\ufe0f WILD RULE: 6s are WILD \u2014 they count as ANY face value!\n"
    "- When counting dice for a bid, include all 6s in the count\n"
    "- Example: Bid \"3 fours\" is true if there are \u22653 dice showing EITHER 4 OR 6\n"
    "- This means each die has a 2/6 (\u224833%) chance of matching any specific bid face\n\n"
    "WINNING:\n"
    "- If you call Liar and the bid was FALSE \u2192 you WIN\n"
    "- If you call Liar and the bid was TRUE \u2192 you LOSE\n\n"
    "# Decision Framework\n"
    "Use the Probability Analysis provided with each state.\n"
    "1. Check \"Guaranteed matching dice\" \u2014 dice you KNOW match the bid.\n"
    "2. Check \"Expected dice matching\" \u2014 the statistical average.\n"
    "3. Check \"Probability current bid is true\" \u2014 key decision metric.\n"
    "4. If probability is VERY LOW (below 25%), call Liar.\n"
    "5. If probability is HIGH (above 50%), consider raising.\n"
    "6. Check \"Bid risk level\" and \"Opponent bluff likelihood\" for guidance.\n\n"
    "IMPORTANT: Always respond with the action ID number ONLY, never descriptions.\n\n"
    "# Output Format\nYou must respond with ONLY the action ID (a single number).\n"
    "Do NOT include descriptions or explanations.\n\n"
    "Examples:\n- For action \"0 -> Liar\": respond \"0\"\n"
    "- For action \"5 -> 2-3\" (bid 2 threes): respond \"5\""
)

LIARS_DICE_HINT = (
    "\n\n# Strategy Tips\n"
    "- Count YOUR dice that match the bid face (including 6s as wild)\n"
    "- With 10 total dice, each face appears on average ~3.3 times (because 6s are wild)\n"
    "- CALL LIAR when the bid quantity exceeds what's likely (probability < 30%)\n"
    "- START with a safe bid based on YOUR strongest dice\n"
    "- BLUFF conservatively \u2014 raise by 1 to pressure opponent without overcommitting\n"
    "- If opponent bids very high early, they're probably bluffing \u2192 call Liar!\n"
    "- Key math: with 5 unknown opponent dice, expect ~1.67 of each face (including wilds)\n"
    "- YOUR dice + ~1.67 expected from opponent = realistic total per face"
)

LIARS_DICE_HINT_FULL = (
    "\n\n**Count your dice and think probabilistically!**\n\n# Strategy Tips\n"
    "- Count YOUR dice matching the bid face + count YOUR 6s (wild)\n"
    "- EXPECTED matches from opponent's 5 hidden dice: ~1.67 per face value\n"
    "- SAFE bid threshold: YOUR matching dice + 1-2 extra\n"
    "- CALL LIAR when bid quantity > YOUR count + 3 (very unlikely to be true)\n"
    "- NEVER overbid: if you have 0 matching dice, don't bid more than 2-3 of that face\n"
    "- EARLY game: bid based on what you have. LATE game: call Liar on escalating bids\n"
    "- If opponent bid is > 5 of any face value, it's almost always a bluff with 10 dice total"
)


# ---- Rollout functions ----

def rollout_last_prompt_and_completion_parallelized_curriculum(
    prompts: list[str],
    trainer,
    max_turns: int = 15,
) -> dict[str, list]:
    """Parallelized rollout function for liars_dice (last-prompt mode)."""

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

    selected_game = "liars_dice"

    if not getattr(rollout_last_prompt_and_completion_parallelized_curriculum, "initialized", False):
        rank = int(os.environ.get("LOCAL_RANK", "0"))
        raw_urls = os.environ.get("ENVIRONMENT_SERVER_URLS", "")
        server_urls = [u.strip() for u in raw_urls.split(",") if u.strip()]
        if not server_urls:
            raise RuntimeError("ENVIRONMENT_SERVER_URLS is empty")

        env_pool = []
        for idx, base_url in enumerate(server_urls):
            try:
                print(f"[INIT] Initializing liars_dice env on server {idx}: {base_url}")
                payload = {"task_id": games_to_task_id_range[selected_game][0], "seed": 42, "opponent": "mcts", "mcts_max_simulations": 100, "mcts_num_rollouts": 1}
                res = requests.post(f"{base_url}/reset", json=payload, timeout=300)
                res.raise_for_status()
                env_pool.append({"base_url": base_url})
                print(f"[INIT] Server {idx} ready for liars_dice")
            except Exception as e:
                raise RuntimeError(f"Failed to init server {base_url}: {e}")

        rollout_last_prompt_and_completion_parallelized_curriculum.rank = rank
        rollout_last_prompt_and_completion_parallelized_curriculum.env_pool = env_pool
        rollout_last_prompt_and_completion_parallelized_curriculum.num_servers = len(env_pool)
        rollout_last_prompt_and_completion_parallelized_curriculum.initialized = True
        rollout_last_prompt_and_completion_parallelized_curriculum.thread_pool = ThreadPoolExecutor(max_workers=len(env_pool))
        rollout_last_prompt_and_completion_parallelized_curriculum.generation_semaphore = Semaphore(1)
        rollout_last_prompt_and_completion_parallelized_curriculum.games_to_task_id_range = games_to_task_id_range
        rollout_last_prompt_and_completion_parallelized_curriculum.selected_game = selected_game

        mcts_warmup_optimizer_steps = 30
        hint_decay_optimizer_steps = 80

        rollout_last_prompt_and_completion_parallelized_curriculum.curriculum = CurriculumScheduler(
            initial_max_turn=trainer.args.initial_max_turn,
            final_max_turn=15,
            rollouts_per_stage=trainer.args.rollouts_per_stage,
            initial_hint_prob=0.7,
            final_hint_prob=0.0,
            hint_decay_optimizer_steps=hint_decay_optimizer_steps,
            warmup_rollouts=0,
            mcts_warmup_optimizer_steps=mcts_warmup_optimizer_steps,
            initial_mcts_sims=100,
            final_mcts_sims=3000,
            progression_threshold=0.7,
            eval_window=100,
        )
        rollout_last_prompt_and_completion_parallelized_curriculum.failure_buffer = FailureBuffer(max_size=500)
        rollout_last_prompt_and_completion_parallelized_curriculum.reward_normalizer = RewardNormalizer()

        print(
            f"[CURRICULUM] Liars Dice initialized: initial_max_turn={trainer.args.initial_max_turn}, "
            f"final_max_turn=15, rollouts_per_stage={trainer.args.rollouts_per_stage}, "
            f"hint_decay={hint_decay_optimizer_steps}, mcts_sims=100->3000 (progressive), "
            f"perf_gate=70%, failure_buffer=500, reward_norm=ON"
        )

    rank = rollout_last_prompt_and_completion_parallelized_curriculum.rank
    env_pool = rollout_last_prompt_and_completion_parallelized_curriculum.env_pool
    num_servers = rollout_last_prompt_and_completion_parallelized_curriculum.num_servers
    curriculum = rollout_last_prompt_and_completion_parallelized_curriculum.curriculum
    failure_buffer = rollout_last_prompt_and_completion_parallelized_curriculum.failure_buffer
    reward_normalizer = rollout_last_prompt_and_completion_parallelized_curriculum.reward_normalizer

    tokenizer = trainer.processing_class
    TIMEOUT = 2400

    total_rollouts = curriculum.total_rollouts
    current_optimizer_step = getattr(getattr(trainer, "state", None), "global_step", 0)
    current_max_turn = curriculum.get_max_turn()
    current_hint_prob = curriculum.get_hint_prob(current_optimizer_step)
    current_mcts_sims = curriculum.get_mcts_sims(current_optimizer_step)
    print(
        f"[CURRICULUM] Rollout {total_rollouts}, step {current_optimizer_step}: "
        f"max_turn={current_max_turn}, hint_prob={current_hint_prob:.2f}, mcts_sims={current_mcts_sims}"
    )

    def run_single_prompt(index: int, prompt: str):
        game_id = int(prompt)
        server_idx = (index + rank) % num_servers
        server = env_pool[server_idx]
        env_endpoint = server["base_url"]

        invalid_count = 0
        done = False
        train_reward = 0.0
        final_reward = 0.0
        turn_number = 0
        rewards = []
        calculator = LiarsDiceRewardCalculator()

        use_hints = random.random() < current_hint_prob

        payload = {
            "task_id": game_id,
            "seed": random.randint(0, 2**31 - 1),
            "opponent": "mcts",
            "mcts_max_simulations": current_mcts_sims,
            "mcts_num_rollouts": 1,
        }

        try:
            reset_res = requests.post(f"{env_endpoint}/reset", json=payload, timeout=TIMEOUT)
            reset_res.raise_for_status()
            reset_data = reset_res.json()
            result_block = reset_data["result"]
            episode_id = result_block.get("episode_id", "")
            raw_observation = result_block.get("observation", "")
            formatted_observation = extract_and_format_observation(raw_observation)
        except Exception as e:
            print(f"Failed to reset environment (Game {game_id}): {e}")
            return index, None

        system_prompt = LIARS_DICE_SYSTEM
        if use_hints:
            system_prompt += LIARS_DICE_HINT

        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": formatted_observation}]
        prev_state = None

        while not done and (turn_number < current_max_turn):
            try:
                current_state = parse_liars_dice_state(raw_observation) if raw_observation else None
            except Exception:
                current_state = None

            with rollout_last_prompt_and_completion_parallelized_curriculum.generation_semaphore:
                rollout_outputs = generate_rollout_completions(trainer, prompts=[messages], as_chat=True)[0]

            prompt_ids = rollout_outputs.get("prompt_ids", [])
            completion_ids = rollout_outputs.get("completion_ids", [])
            logprobs = rollout_outputs.get("logprobs", [])
            completion_text = tokenizer.decode(completion_ids, skip_special_tokens=True).strip()

            messages.append({"role": "assistant", "content": completion_text})

            action_to_send = extract_action_id(completion_text)

            obs_before_action = raw_observation

            try:
                formatted_observation = ""
                step_payload = {"action": action_to_send, "episode_id": episode_id}
                step_res = requests.post(f"{env_endpoint}/step", json=step_payload, timeout=TIMEOUT)
                step_res.raise_for_status()
                step_data = step_res.json()
                step_block = step_data["result"]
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
            if "Invalid" in formatted_observation or "Nothing happens" in formatted_observation:
                invalid_count += 1
                is_invalid = True

            if done:
                final_reward = step_reward
            else:
                messages.append({"role": "user", "content": formatted_observation})

            immediate_reward = calculator.calculate_step_reward(
                current_state, action_to_send, prev_state,
                is_invalid=is_invalid, legal_actions_text=obs_before_action,
                invalid_count=invalid_count
            )
            rewards.append(immediate_reward)
            prev_state = current_state
            turn_number += 1

        episode_reward = calculator.calculate_episode_reward(rewards, final_reward, done)
        discounted = calculator.calculate_discounted_return(rewards)
        train_reward = episode_reward + discounted * 0.3  # Blend: episode + discounted

        # PPO techniques: normalize, track, buffer
        train_reward = reward_normalizer.normalize(train_reward)
        is_success = done and final_reward > 0.5  # Won the game
        curriculum.record_result(is_success)
        failure_buffer.add(game_id, train_reward, done)

        print(
            f"[LD ID:{game_id} Hints:{int(use_hints)} Done:{int(done)} T:{turn_number:2d} "
            f"Ret:{episode_reward:6.2f} EnvR:{final_reward:5.1f} Inv:{invalid_count}]"
        )

        return index, {
            "prompt_ids": prompt_ids,
            "completion_ids": completion_ids,
            "logprobs": logprobs,
            "reward": train_reward,
            "final_score": final_reward,
        }

    results = [None] * len(prompts)
    executor = rollout_last_prompt_and_completion_parallelized_curriculum.thread_pool
    futures = [executor.submit(run_single_prompt, i, p) for i, p in enumerate(prompts)]

    for f in as_completed(futures):
        idx, res = f.result()
        if res is not None:
            results[idx] = res
        else:
            results[idx] = {
                "prompt_ids": [1],
                "completion_ids": [1],
                "logprobs": [1.0],
                "reward": 0.0,
                "final_score": 0.0,
            }

    curriculum.step(len(prompts))

    list_results = [r for r in results if r is not None]
    finished = sum(1 for r in list_results if r["final_score"] != 0)
    avg_return = sum(r["reward"] for r in list_results) / len(list_results) if list_results else 0
    print(f"[LD BATCH] Finished: {finished}/{len(list_results)}, AvgReturn: {avg_return:.2f}")

    return {
        "prompt_ids": [r["prompt_ids"] for r in list_results],
        "completion_ids": [r["completion_ids"] for r in list_results],
        "logprobs": [r["logprobs"] for r in list_results],
        "env_rewards": [r["reward"] for r in list_results],
    }


def rollout_full_prompt_and_completion_parallelized_curriculum(
    prompts: list[str],
    trainer,
    max_turns: int = 15,
) -> dict[str, list]:
    """Parallelized rollout with full prompt/completion IDs and action masking for Liars Dice."""
    MAX_EPISODE_TOKENS = 4096
    MAX_PROMPT_LEN = 4096 - 256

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

    selected_game = "liars_dice"

    if not getattr(rollout_full_prompt_and_completion_parallelized_curriculum, "initialized", False):
        rank = int(os.environ.get("LOCAL_RANK", "0"))
        raw_urls = os.environ.get("ENVIRONMENT_SERVER_URLS", "")
        server_urls = [u.strip() for u in raw_urls.split(",") if u.strip()]
        if not server_urls:
            raise RuntimeError("ENVIRONMENT_SERVER_URLS is empty")

        env_pool = []
        for idx, base_url in enumerate(server_urls):
            try:
                print(f"[INIT] Initializing liars_dice env on server {idx}: {base_url}")
                payload = {"task_id": games_to_task_id_range[selected_game][0], "seed": 42, "opponent": "mcts", "mcts_max_simulations": 100, "mcts_num_rollouts": 1}
                res = requests.post(f"{base_url}/reset", json=payload, timeout=300)
                res.raise_for_status()
                env_pool.append({"base_url": base_url})
                print(f"[INIT] Server {idx} ready for liars_dice")
            except Exception as e:
                raise RuntimeError(f"Failed to init server {base_url}: {e}")

        rollout_full_prompt_and_completion_parallelized_curriculum.rank = rank
        rollout_full_prompt_and_completion_parallelized_curriculum.env_pool = env_pool
        rollout_full_prompt_and_completion_parallelized_curriculum.num_servers = len(env_pool)
        rollout_full_prompt_and_completion_parallelized_curriculum.initialized = True
        rollout_full_prompt_and_completion_parallelized_curriculum.thread_pool = ThreadPoolExecutor(max_workers=len(env_pool))
        rollout_full_prompt_and_completion_parallelized_curriculum.generation_semaphore = Semaphore(1)
        rollout_full_prompt_and_completion_parallelized_curriculum.games_to_task_id_range = games_to_task_id_range
        rollout_full_prompt_and_completion_parallelized_curriculum.selected_game = selected_game

        mcts_warmup_optimizer_steps = 30
        hint_decay_optimizer_steps = 80

        rollout_full_prompt_and_completion_parallelized_curriculum.curriculum = CurriculumScheduler(
            initial_max_turn=trainer.args.initial_max_turn,
            final_max_turn=15,
            rollouts_per_stage=trainer.args.rollouts_per_stage,
            initial_hint_prob=0.7,
            final_hint_prob=0.0,
            hint_decay_optimizer_steps=hint_decay_optimizer_steps,
            warmup_rollouts=0,
            mcts_warmup_optimizer_steps=mcts_warmup_optimizer_steps,
            initial_mcts_sims=100,
            final_mcts_sims=3000,
        )

        print(
            f"[CURRICULUM] Liars Dice FULL initialized: initial_max_turn={trainer.args.initial_max_turn}, "
            f"final_max_turn=15, mcts_sims=100->3000"
        )

    rank = rollout_full_prompt_and_completion_parallelized_curriculum.rank
    env_pool = rollout_full_prompt_and_completion_parallelized_curriculum.env_pool
    num_servers = rollout_full_prompt_and_completion_parallelized_curriculum.num_servers
    curriculum = rollout_full_prompt_and_completion_parallelized_curriculum.curriculum

    tokenizer = trainer.processing_class
    TIMEOUT = 2400

    total_rollouts = curriculum.total_rollouts
    current_optimizer_step = getattr(getattr(trainer, "state", None), "global_step", 0)
    current_max_turn = curriculum.get_max_turn()
    current_hint_prob = curriculum.get_hint_prob(current_optimizer_step)
    current_mcts_sims = curriculum.get_mcts_sims(current_optimizer_step)
    print(
        f"[CURRICULUM] Rollout {total_rollouts}, step {current_optimizer_step}: "
        f"max_turn={current_max_turn}, hint_prob={current_hint_prob:.2f}, mcts_sims={current_mcts_sims}"
    )

    def run_single_prompt(index: int, prompt: str):
        game_id = int(prompt)
        server_idx = (index + rank) % num_servers
        server = env_pool[server_idx]
        env_endpoint = server["base_url"]

        episode_prompt_ids: list[int] = []
        episode_completion_ids: list[int] = []
        episode_logprobs: list[float] = []
        episode_action_mask: list[int] = []
        prev_full_ids: list[int] | None = None
        invalid_count = 0
        done = False
        train_reward = 0.0
        final_reward = 0.0
        turn_number = 0
        rewards = []
        calculator = LiarsDiceRewardCalculator()

        use_hints = random.random() < current_hint_prob

        payload = {
            "task_id": game_id,
            "seed": random.randint(0, 2**31 - 1),
            "opponent": "mcts",
            "mcts_max_simulations": current_mcts_sims,
            "mcts_num_rollouts": 1,
        }

        try:
            reset_res = requests.post(f"{env_endpoint}/reset", json=payload, timeout=TIMEOUT)
            reset_res.raise_for_status()
            reset_data = reset_res.json()
            result_block = reset_data["result"]
            episode_id = result_block.get("episode_id", "")
            raw_observation = result_block.get("observation", "")
            formatted_observation = extract_and_format_observation(raw_observation)
        except Exception as e:
            print(f"Failed to reset environment (Game {game_id}): {e}")
            return index, None

        system_prompt = LIARS_DICE_SYSTEM
        if use_hints:
            system_prompt += LIARS_DICE_HINT_FULL

        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": formatted_observation}]
        prev_state = None

        while not done and (turn_number < current_max_turn):
            try:
                current_state = parse_liars_dice_state(raw_observation) if raw_observation else None
            except Exception:
                current_state = None

            with rollout_full_prompt_and_completion_parallelized_curriculum.generation_semaphore:
                rollout_outputs = generate_rollout_completions(trainer, prompts=[messages], as_chat=True)[0]

            prompt_ids = rollout_outputs.get("prompt_ids", [])
            completion_ids = rollout_outputs.get("completion_ids", [])
            logprobs = rollout_outputs.get("logprobs", [])
            completion_text = tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
            action_to_send = extract_action_id(completion_text)

            if len(prompt_ids) > MAX_PROMPT_LEN:
                print(f"Warning: Prompt exceeded {MAX_PROMPT_LEN} tokens ({len(prompt_ids)}) at turn {turn_number}, ending early")
                done = True
                break

            if turn_number == 0:
                episode_prompt_ids = prompt_ids
                prev_full_ids = prompt_ids.copy()
            else:
                if prev_full_ids is None:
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

            obs_before_action = raw_observation

            try:
                formatted_observation = ""
                step_payload = {"action": action_to_send, "episode_id": episode_id}
                step_res = requests.post(f"{env_endpoint}/step", json=step_payload, timeout=TIMEOUT)
                step_res.raise_for_status()
                step_data = step_res.json()
                step_block = step_data["result"]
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
            if "Invalid" in formatted_observation or "Nothing happens" in formatted_observation:
                invalid_count += 1
                is_invalid = True

            if done:
                final_reward = step_reward
            messages.append({"role": "user", "content": formatted_observation})

            immediate_reward = calculator.calculate_step_reward(
                current_state, action_to_send, prev_state,
                is_invalid=is_invalid, legal_actions_text=obs_before_action,
                invalid_count=invalid_count
            )
            rewards.append(immediate_reward)
            prev_state = current_state
            turn_number += 1

        episode_reward = calculator.calculate_episode_reward(rewards, final_reward, done)
        discounted = calculator.calculate_discounted_return(rewards)
        train_reward = episode_reward + discounted * 0.3  # Blend: episode + discounted

        print(
            f"[LD ID:{game_id} Hints:{int(use_hints)} Done:{int(done)} T:{turn_number:2d} "
            f"Ret:{episode_reward:6.2f} EnvR:{final_reward:5.1f} Inv:{invalid_count}]"
        )

        if len(episode_completion_ids) > MAX_EPISODE_TOKENS:
            print(f"Warning: Episode exceeded {MAX_EPISODE_TOKENS} tokens, truncating")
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
    executor = rollout_full_prompt_and_completion_parallelized_curriculum.thread_pool
    futures = [executor.submit(run_single_prompt, i, p) for i, p in enumerate(prompts)]

    for f in as_completed(futures):
        idx, res = f.result()
        if res is not None:
            results[idx] = res
        else:
            results[idx] = {
                "prompt_ids": [1],
                "completion_ids": [1],
                "action_mask": [0],
                "logprobs": [1.0],
                "reward": 0.0,
                "final_score": 0.0,
            }

    curriculum.step(len(prompts))

    list_results = [r for r in results if r is not None]
    finished = sum(1 for r in list_results if r["final_score"] != 0)
    avg_return = sum(r["reward"] for r in list_results) / len(list_results) if list_results else 0
    print(f"[LD BATCH] Finished: {finished}/{len(list_results)}, AvgReturn: {avg_return:.2f}")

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
