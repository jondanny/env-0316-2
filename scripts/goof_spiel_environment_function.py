import os
import re
import random
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Semaphore
from trl.experimental.openenv import generate_rollout_completions


def extract_and_format_observation(obs_text):
    """
    Extract and format observation to match evaluation format.
    Reconstructs legal actions from player hand.

    Args:
        obs_text: Raw observation text from result_block

    Returns:
        Formatted observation string matching evaluation format
    """

    # Case 1: Error message with legal actions already present
    if 'Invalid action:' in obs_text and 'Legal Actions:' in obs_text:
        # Already formatted correctly, return as-is
        return obs_text

    # Case 2: Normal observation - extract state and reconstruct legal actions

    # Extract everything after "Current State:"
    state_match = re.search(
        r'Current State:\n(.*)',
        obs_text,
        re.DOTALL
    )

    if not state_match:
        # Fallback: return original if no "Current State:" found
        return obs_text

    state_text = state_match.group(0)

    # Remove "Waiting for Player -2 to move..." if present
    state_text = re.sub(
        r'\n\nWaiting for Player -2 to move\.\.\.$',
        '',
        state_text
    )

    # Detect player ID (look for "You are Player X")
    player_match = re.search(r'You are Player (\d+)', obs_text)
    player_id = int(player_match.group(1)) if player_match else 0

    # Extract player hand to reconstruct legal actions
    hand_pattern = rf'P{player_id} hand: ([\d\s]+)'
    hand_match = re.search(hand_pattern, state_text)

    if not hand_match:
        # Can't find hand, return state without legal actions
        return state_text

    # Parse hand cards
    hand_str = hand_match.group(1).strip()
    cards = [int(card) for card in hand_str.split()]

    # Reconstruct legal actions
    # The action ID corresponds to the bid value - 1 (0-indexed)
    # But we need to map to the actual available cards
    legal_actions = []
    for i, card in enumerate(cards):
        # Action ID is the card value minus 1
        action_id = card - 1
        legal_actions.append(f"{action_id} -> [P{player_id}]Bid: {card}")

    # Format the complete observation
    formatted = state_text + "\n\nYou are Player " + str(player_id) + ".\nLegal Actions:\n"
    formatted += "\n".join(legal_actions)
    formatted += "\n\nYour choice (ID only):"

    return formatted


def extract_prize_card(obs_text):
    """
    Extract the current prize card value from observation.

    Args:
        obs_text: Observation text

    Returns:
        Prize card value (int) or None if not found
    """
    # Look for "Point card: X"
    match = re.search(r'Current point card:\s*(\d+)', obs_text)
    if match:
        return int(match.group(1))
    return None


def extract_bid_from_action(action_text, obs_text):
    """
    Extract the bid value from the action.

    Args:
        action_text: The action string (should be action ID)
        obs_text: The observation to help parse legal actions

    Returns:
        Bid card value (int) or None if cannot parse
    """
    try:
        action_id = int(action_text.strip())
        # The bid value is action_id + 1
        return action_id + 1
    except Exception:
        return None


def get_hand_cards(observation_text: str, player_id: int = 0) -> list[int]:
    """Count how many cards remain in the player's hand."""
    pattern = rf"P{player_id} hand:\s*([\d ]+)"
    match = re.search(pattern, observation_text)
    if not match:
        return []
    string_cards = match.group(1).strip().split()
    return [int(card) for card in string_cards]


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
            rf"<{tag_name}>.*?</{close_name}>",
            "",
            cleaned,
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


class CurriculumScheduler:
    """
    Manages curriculum learning parameters throughout training.
    """
    def __init__(
        self,
        initial_max_turn=1,
        final_max_turn=13,
        rollouts_per_stage=1280,
        initial_hint_prob=0.75,
        final_hint_prob=0.0,
        warmup_rollouts=128,
        mcts_warmup_optimizer_steps=30,
        initial_mcts_sims=10,
        final_mcts_sims=100,
        progression_threshold=0.7,
        eval_window=100,
    ):
        self.initial_max_turn = initial_max_turn
        self.final_max_turn = final_max_turn
        self.rollouts_per_stage = rollouts_per_stage
        self.initial_hint_prob = initial_hint_prob
        self.final_hint_prob = final_hint_prob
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
        """Calculate current max_turn with performance gating."""
        if self.total_rollouts < self.warmup_rollouts:
            return self.initial_max_turn

        adjusted_rollouts = self.total_rollouts - self.warmup_rollouts
        self._rollout_stage = adjusted_rollouts // self.rollouts_per_stage

        if len(self.recent_successes) >= self.eval_window:
            if self.success_rate >= self.progression_threshold:
                self._perf_stage = min(self._perf_stage + 1, self._rollout_stage)
                self.recent_successes.clear()
        else:
            self._perf_stage = min(self._rollout_stage, self._perf_stage + 1) if self._rollout_stage > self._perf_stage else self._perf_stage

        effective_stage = min(self._perf_stage, self._rollout_stage)
        current_max_turn = min(
            self.initial_max_turn + effective_stage,
            self.final_max_turn
        )
        return current_max_turn

    def get_hint_prob(self, optimizer_step=None):
        """Calculate current hint probability based on curriculum."""
        if self.total_rollouts < self.warmup_rollouts:
            return self.initial_hint_prob

        total_stages = self.final_max_turn - self.initial_max_turn
        total_decay_rollouts = total_stages * self.rollouts_per_stage

        adjusted_rollouts = self.total_rollouts - self.warmup_rollouts
        progress = min(adjusted_rollouts / total_decay_rollouts, 1.0)

        current_prob = self.initial_hint_prob - progress * (self.initial_hint_prob - self.final_hint_prob)
        return max(current_prob, self.final_hint_prob)

    def get_mcts_sims(self, optimizer_step=None):
        """Calculate current MCTS simulations based on progressive warmup."""
        current_step = 0 if optimizer_step is None else optimizer_step
        if self.mcts_warmup_optimizer_steps <= 0:
            return self.final_mcts_sims
        progress = min(max(current_step, 0) / self.mcts_warmup_optimizer_steps, 1.0)
        return int(self.initial_mcts_sims + progress * (self.final_mcts_sims - self.initial_mcts_sims))

    def step(self, num_rollouts=1):
        """Increment rollout counter."""
        self.total_rollouts += num_rollouts

    def get_status(self, optimizer_step=None):
        """Get current curriculum status for logging."""
        return {
            "total_rollouts": self.total_rollouts,
            "max_turn": self.get_max_turn(),
            "hint_prob": self.get_hint_prob(),
            "mcts_sims": self.get_mcts_sims(optimizer_step),
            "success_rate": f"{self.success_rate:.0%}",
            "perf_stage": self._perf_stage,
        }


def rollout_first_prompt_and_completion(prompts: list[str], trainer, max_turns: int = 30) -> dict[str, list]:
    from trl.experimental.openenv import generate_rollout_completions
    import os
    import random
    import requests
    import json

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

    selected_game = "goofspiel"

    # --- 1. Static Initialization (Once per Rank) ---
    if not getattr(rollout_first_prompt_and_completion, "initialized", False):
        rank = int(os.environ.get("LOCAL_RANK", "0"))

        raw_urls = os.environ.get("ENVIRONMENT_SERVER_URLS", "")
        server_list = [url.strip() for url in raw_urls.split(",") if url.strip()]

        if not server_list:
            base_url = ""
            print("Warning: No ENVIRONMENT_SERVER_URLS found.")
        else:
            base_url = server_list[rank % len(server_list)]

        rollout_first_prompt_and_completion.base_url = base_url

        try:
            print(f"Initializing environment on rank {rank} at {base_url}...")
            payload = {"task_id": games_to_task_id_range[selected_game][0], "seed": 42, "opponent": "random"}
            create_res = requests.post(f"{base_url}/reset", json=payload, timeout=300)
            create_res.raise_for_status()
            rollout_first_prompt_and_completion.initialized = True
            print(f"Environment initialized. Rank: {rank}.")
        except Exception as e:
            print(f"CRITICAL: Failed to create environment on rank {rank}: {e}")
            raise e

    env_endpoint = rollout_first_prompt_and_completion.base_url

    all_episode_prompt_ids: list[list[int]] = []
    all_episode_completion_ids: list[list[int]] = []
    all_episode_logprobs: list[list[float]] = []
    all_episode_rewards: list[float] = []

    tokenizer = trainer.processing_class
    TIMEOUT = 2400

    game_id = random.randint(games_to_task_id_range[selected_game][0], games_to_task_id_range[selected_game][1])

    for i, prompt in enumerate(prompts):
        episode_prompt_ids: list[int] = []
        episode_completion_ids: list[int] = []
        episode_logprobs: list[float] = []
        done = False
        solved = False
        train_reward = 0
        turn_number = 0

        payload = {"task_id": game_id, "seed": 42, "opponent": "random"}

        try:
            reset_res = requests.post(f"{env_endpoint}/reset", json=payload, timeout=TIMEOUT)
            reset_res.raise_for_status()
            reset_data = reset_res.json()
            result_block = reset_data["result"]

            episode_id = result_block.get("episode_id", "")

            current_observation = result_block.get("observation", "")
            format_instructions = 'Your output must strictly follow this format: "Thought:\nyour thoughts ONLY in text.\n\nAction:\nONLY your action ID (a single number)."'
            current_observation += format_instructions

        except Exception as e:
            print(f"Failed to reset environment (Game {game_id}): {e}")
            continue

        messages = []
        messages.append({"role": "user", "content": current_observation})

        while not done and (turn_number < max_turns):
            rollout_outputs = generate_rollout_completions(trainer, prompts=[messages], as_chat=True)[0]
            prompt_ids = rollout_outputs.get("prompt_ids", [])
            completion_ids = rollout_outputs.get("completion_ids", [])
            logprobs = rollout_outputs.get("logprobs", [])
            completion_text = tokenizer.decode(completion_ids, skip_special_tokens=True).strip()

            if turn_number == 0:
                episode_prompt_ids = prompt_ids
                episode_completion_ids = completion_ids
                episode_logprobs = logprobs

            messages.append({"role": "assistant", "content": completion_text})

            action_to_send = completion_text
            if action_to_send.endswith("</s>"):
                action_to_send = action_to_send[:-5]

            if "Action:" in action_to_send:
                action_to_send = action_to_send.split("Action:")[-1].strip()

            try:
                formatted_observation = ""
                step_payload = {"action": action_to_send, "episode_id": episode_id}
                step_res = requests.post(f"{env_endpoint}/step", json=step_payload, timeout=TIMEOUT)
                step_res.raise_for_status()
                step_data = step_res.json()
                step_block = step_data["result"]

                step_state = step_block.get("observation", "")
                step_reward = step_block.get("reward", 0)
                done = step_block.get("done", False)

                formatted_observation = step_state

            except Exception as e:
                print(f"Step failed: {e}")
                formatted_observation = "Invalid Action.\n\n" + formatted_observation
                step_reward = -0.01
                done = False

            if done:
                train_reward = step_reward
            else:
                messages.append({"role": "user", "content": formatted_observation})

            turn_number += 1

        all_episode_prompt_ids.append(episode_prompt_ids)
        all_episode_completion_ids.append(episode_completion_ids)
        all_episode_logprobs.append(episode_logprobs)
        all_episode_rewards.append(train_reward)

    return {
        "prompt_ids": all_episode_prompt_ids,
        "completion_ids": all_episode_completion_ids,
        "logprobs": all_episode_logprobs,
        "env_rewards": all_episode_rewards
    }


def rollout_last_prompt_and_completion_parallelized_curriculum(
    prompts: list[str],
    trainer,
    max_turns: int = 30,
) -> dict[str, list]:
    """
    Parallelized rollout function for game environments.
    Uses full prompt and completion IDs with action masking.
    """
    # --- Constants ---
    STRATEGY_REWARD = 1.0
    INVALID_PENALTY = -1.0  # Increased from -0.1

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

    selected_game = "goofspiel"

    # --- 1. Static Initialization (Once per Rank) ---
    if not getattr(rollout_last_prompt_and_completion_parallelized_curriculum, "initialized", False):
        rank = int(os.environ.get("LOCAL_RANK", "0"))
        raw_urls = os.environ.get("ENVIRONMENT_SERVER_URLS", "")
        server_urls = [u.strip() for u in raw_urls.split(",") if u.strip()]

        if not server_urls:
            raise RuntimeError("ENVIRONMENT_SERVER_URLS is empty")

        env_pool = []

        for idx, base_url in enumerate(server_urls):
            try:
                print(f"[INIT] Initializing env on server {idx}: {base_url}")
                payload = {"task_id": games_to_task_id_range[selected_game][0], "seed": 42, "opponent": "mcts", "mcts_max_simulations": 10, "mcts_num_rollouts": 1}
                res = requests.post(f"{base_url}/reset", json=payload, timeout=300)
                res.raise_for_status()
                env_pool.append({"base_url": base_url})
                print(f"[INIT] Server {idx} ready")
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

        # Initialize curriculum scheduler
        rollout_last_prompt_and_completion_parallelized_curriculum.curriculum = CurriculumScheduler(
            initial_max_turn=trainer.args.initial_max_turn,
            final_max_turn=13,
            rollouts_per_stage=trainer.args.rollouts_per_stage,
            initial_hint_prob=0.75,
            final_hint_prob=0.0,
            warmup_rollouts=trainer.args.rollouts_per_stage,
            mcts_warmup_optimizer_steps=30,
            initial_mcts_sims=10,
            final_mcts_sims=100,
            progression_threshold=0.7,
            eval_window=100,
        )
        rollout_last_prompt_and_completion_parallelized_curriculum.failure_buffer = FailureBuffer(max_size=500)
        rollout_last_prompt_and_completion_parallelized_curriculum.reward_normalizer = RewardNormalizer()
        print(f"[CURRICULUM] Initialized with initial_max_turn={trainer.args.initial_max_turn}, final_max_turn=13, rollouts_per_stage={trainer.args.rollouts_per_stage}, mcts_sims=10->100, perf_gate=70%, failure_buffer=500, reward_norm=ON")

    # Retrieve static variables
    rank = rollout_last_prompt_and_completion_parallelized_curriculum.rank
    env_pool = rollout_last_prompt_and_completion_parallelized_curriculum.env_pool
    num_servers = rollout_last_prompt_and_completion_parallelized_curriculum.num_servers
    games_to_task_id_range = rollout_last_prompt_and_completion_parallelized_curriculum.games_to_task_id_range
    selected_game = rollout_last_prompt_and_completion_parallelized_curriculum.selected_game
    curriculum = rollout_last_prompt_and_completion_parallelized_curriculum.curriculum
    failure_buffer = rollout_last_prompt_and_completion_parallelized_curriculum.failure_buffer
    reward_normalizer = rollout_last_prompt_and_completion_parallelized_curriculum.reward_normalizer

    tokenizer = trainer.processing_class
    TIMEOUT = 2400

    # Get current curriculum parameters
    total_rollouts = curriculum.total_rollouts
    current_max_turn = curriculum.get_max_turn()
    current_hint_prob = curriculum.get_hint_prob()
    current_optimizer_step = getattr(getattr(trainer, "state", None), "global_step", 0)
    current_mcts_sims = curriculum.get_mcts_sims(current_optimizer_step)
    print(f"[CURRICULUM] Rollout {total_rollouts}: max_turn={current_max_turn}, hint_prob={current_hint_prob:.2f}, mcts_sims={current_mcts_sims}")

    def run_single_prompt(index: int, prompt: str):
        game_id = int(prompt)

        server_idx = (index + rank) % num_servers
        server = env_pool[server_idx]
        env_endpoint = server["base_url"]
        done = False
        turn_number = 0
        target_training_turn = current_max_turn - 1

        # Determine if this episode gets hints
        use_hints = random.random() < current_hint_prob

        # --- Reset Environment (POST /reset) ---
        payload = {"task_id": game_id, "seed": random.randint(0, 2**31 - 1), "opponent": "mcts", "mcts_max_simulations": current_mcts_sims, "mcts_num_rollouts": 1}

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

        # --- Build Conversation History ---
        system_prompt = "You are playing goofspiel.\n\n# Game Rules\nGOOFSPIEL RULES:\nSetup: Each player has bid cards numbered 1 to N. A prize deck with cards 1 to N is shuffled.\nGoal: Win the most points by bidding on prize cards.\n\nEach turn:\n1. Reveal top prize card (worth its face value in points)\n2. Players simultaneously play one bid card from their hand\n3. Highest bidder wins the prize card (adds its value to score)\n4. If bids tie, prize card is discarded (no one gets points)\n\nWinning: Player with most points after all rounds wins.\n\n\n# Output Format\nYou must respond with ONLY the action ID (a single number).\nDo NOT include descriptions or explanations.\n\nExamples:\n- For action \"0 -> roll\": respond \"0\"\n- For action \"89 -> a3\": respond \"89\""

        # Add suggestion for playing strategy based on curriculum
        if use_hints:
            suggestion_prompt = "\n\nDon't think for long. Your opponent bids RANDOMLY.\nBest strategy against random opponent:\n- For HIGH prize cards (10-13): Bid your HIGHEST available card to secure these valuable points\n- For LOW prize cards (1-4): Bid your LOWEST available card (save high cards for high prizes)\n- For MEDIUM prize cards (5-9): Bid a medium card\n\nKey insight: SAVE your high cards for high prizes. Don't waste card 13 on prize 2."
            system_prompt += suggestion_prompt

        messages = [{"role": "system", "content": system_prompt}]

        # Strategy forcing for turns before target training turn
        while not done and (turn_number < target_training_turn):
            messages.append({"role": "user", "content": formatted_observation})

            hand_cards = get_hand_cards(formatted_observation)
            if len(hand_cards) <= 1:
                target_training_turn = turn_number
                break

            prize_card = extract_prize_card(formatted_observation)
            # Smart strategy forcing: bid high for high prize, low for low prize
            sorted_hand = sorted(hand_cards)
            if prize_card is not None and prize_card >= 10:
                bid_card = sorted_hand[-1]  # Highest available
            elif prize_card is not None and prize_card <= 4:
                bid_card = sorted_hand[0]   # Lowest available
            else:
                # Medium prize: pick middle card
                mid_idx = len(sorted_hand) // 2
                bid_card = sorted_hand[mid_idx]
            action_id = bid_card - 1

            messages.append({"role": "assistant", "content": str(action_id)})

            try:
                formatted_observation = ""
                step_payload = {"action": str(action_id), "episode_id": episode_id}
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

            turn_number += 1

        if done:
            print(
                f"[GT] Game {game_id} ended during strategy forcing phase at turn {turn_number}. "
                f"Returning fallback."
            )
            return index, None

        messages.append({"role": "user", "content": formatted_observation})
        prize_card = extract_prize_card(formatted_observation)

        with rollout_last_prompt_and_completion_parallelized_curriculum.generation_semaphore:
            rollout_out = generate_rollout_completions(
                trainer, prompts=[messages], as_chat=True
            )[0]

        prompt_ids = rollout_out.get("prompt_ids", [])
        completion_ids = rollout_out.get("completion_ids", [])
        logprobs = rollout_out.get("logprobs", [])
        completion_text = tokenizer.decode(
            completion_ids, skip_special_tokens=True
        ).strip()

        messages.append({"role": "assistant", "content": completion_text})

        # Parse action from model output
        action_to_send = remove_reasoning_tags(completion_text)
        if action_to_send.endswith("</s>"):
            action_to_send = action_to_send[:-5]
        if "Action:" in action_to_send:
            action_to_send = action_to_send.split("Action:")[-1].strip()

        # Check strategy adherence: smart bidding (high for high, low for low)
        bid_card = extract_bid_from_action(action_to_send, formatted_observation)
        hand_cards = get_hand_cards(formatted_observation)
        sorted_hand = sorted(hand_cards) if hand_cards else []
        strategy_followed = False
        if bid_card is not None and prize_card is not None and sorted_hand:
            if prize_card >= 10 and bid_card == sorted_hand[-1]:
                strategy_followed = True  # Bid highest for high prize
            elif prize_card <= 4 and bid_card == sorted_hand[0]:
                strategy_followed = True  # Bid lowest for low prize
            elif 5 <= prize_card <= 9:
                strategy_followed = True  # Any valid bid for medium prize is OK

        # *** FIX: Validate action using ACTION IDs (card_value - 1), not card values ***
        invalid_action = False
        try:
            action_id_parsed = int(action_to_send.strip())
            valid_action_ids = [card - 1 for card in hand_cards] if hand_cards else []
            if action_id_parsed not in valid_action_ids:
                print(f"Invalid action: {action_id_parsed} not in valid actions: {valid_action_ids}")
                invalid_action = True
        except Exception:
            invalid_action = True
            print(f"Invalid action: {action_to_send}")

        if invalid_action:
            print(f"Messages: {messages}")
            reward = INVALID_PENALTY
        elif strategy_followed:
            # Reward for following smart strategy + length scaling
            response_length = len(completion_ids)
            prompt_length = len(prompt_ids)
            len_reward_scale = max(0.2, min(5, prompt_length / response_length))
            reward = STRATEGY_REWARD * len_reward_scale
        else:
            # Valid action but not optimal strategy: small positive reward
            reward = 0.1

        print("--------------------------------")
        print(
            f"[GT] game={game_id} train_turn={target_training_turn} "
            f"strategy={strategy_followed} "
            f"reward={reward:.3f} hints={use_hints}"
        )
        print("--------------------------------")

        # PPO techniques: normalize, track, buffer
        reward = reward_normalizer.normalize(reward)
        is_success = strategy_followed and not invalid_action
        curriculum.record_result(is_success)
        failure_buffer.add(game_id, reward, not invalid_action)

        return index, {
            "prompt_ids": prompt_ids,
            "completion_ids": completion_ids,
            "logprobs": logprobs,
            "reward": reward,
            "strategy_followed": strategy_followed,
        }

    # Execute episodes in parallel
    results = [None] * len(prompts)
    executor = rollout_last_prompt_and_completion_parallelized_curriculum.thread_pool

    futures = [
        executor.submit(run_single_prompt, i, p) for i, p in enumerate(prompts)
    ]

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
                "strategy_followed": False,
            }

    # Update curriculum
    curriculum.step(len(prompts))

    # Log batch stats
    valid = [r for r in results if r is not None]
    if valid:
        avg_strat = sum(1 for r in valid if r["strategy_followed"]) / len(valid)
        avg_reward = sum(r["reward"] for r in valid) / len(valid)
        print(
            f"[GT-BATCH] Strategy: {avg_strat:.1%}, Avg Reward: {avg_reward:.3f}"
        )

    return {
        "prompt_ids": [r["prompt_ids"] for r in results],
        "completion_ids": [r["completion_ids"] for r in results],
        "logprobs": [r["logprobs"] for r in results],
        "env_rewards": [r["reward"] for r in results],
    }


def rollout_full_prompt_and_completion_parallelized_curriculum(
    prompts: list[str],
    trainer,
    max_turns: int = 30,
) -> dict[str, list]:
    """
    Parallelized rollout function for game environments.
    Uses full prompt and completion IDs with action masking.
    """
    # --- Constants for context length management ---
    MAX_EPISODE_TOKENS = 16384
    MAX_PROMPT_LEN = 4225

    # --- Reward Shaping Parameters ---
    STRATEGY_REWARD_WEIGHT = 0.5
    STEP_STRATEGY_REWARD = 0.1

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

    selected_game = "goofspiel"

    # --- 1. Static Initialization (Once per Rank) ---
    if not getattr(rollout_full_prompt_and_completion_parallelized_curriculum, "initialized", False):
        rank = int(os.environ.get("LOCAL_RANK", "0"))
        raw_urls = os.environ.get("ENVIRONMENT_SERVER_URLS", "")
        server_urls = [u.strip() for u in raw_urls.split(",") if u.strip()]

        if not server_urls:
            raise RuntimeError("ENVIRONMENT_SERVER_URLS is empty")

        env_pool = []

        for idx, base_url in enumerate(server_urls):
            try:
                print(f"[INIT] Initializing env on server {idx}: {base_url}")
                payload = {"task_id": games_to_task_id_range[selected_game][0], "seed": 42, "opponent": "mcts", "mcts_max_simulations": 10, "mcts_num_rollouts": 1}
                res = requests.post(f"{base_url}/reset", json=payload, timeout=300)
                res.raise_for_status()
                env_pool.append({"base_url": base_url})
                print(f"[INIT] Server {idx} ready")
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

        # Initialize curriculum scheduler
        rollout_full_prompt_and_completion_parallelized_curriculum.curriculum = CurriculumScheduler(
            initial_max_turn=trainer.args.initial_max_turn,
            final_max_turn=13,
            rollouts_per_stage=trainer.args.rollouts_per_stage,
            initial_hint_prob=0.75,
            final_hint_prob=0.0,
            warmup_rollouts=trainer.args.rollouts_per_stage,
            mcts_warmup_optimizer_steps=30,
            initial_mcts_sims=10,
            final_mcts_sims=100,
        )
        print(f"[CURRICULUM] Initialized with initial_max_turn={trainer.args.initial_max_turn}, final_max_turn=13, rollouts_per_stage={trainer.args.rollouts_per_stage}, mcts_sims=10->100 (progressive)")

    # Retrieve static variables
    rank = rollout_full_prompt_and_completion_parallelized_curriculum.rank
    env_pool = rollout_full_prompt_and_completion_parallelized_curriculum.env_pool
    num_servers = rollout_full_prompt_and_completion_parallelized_curriculum.num_servers
    games_to_task_id_range = rollout_full_prompt_and_completion_parallelized_curriculum.games_to_task_id_range
    selected_game = rollout_full_prompt_and_completion_parallelized_curriculum.selected_game
    curriculum = rollout_full_prompt_and_completion_parallelized_curriculum.curriculum

    tokenizer = trainer.processing_class
    TIMEOUT = 2400

    # Get current curriculum parameters
    total_rollouts = curriculum.total_rollouts
    current_max_turn = curriculum.get_max_turn()
    current_hint_prob = curriculum.get_hint_prob()
    current_optimizer_step = getattr(getattr(trainer, "state", None), "global_step", 0)
    current_mcts_sims = curriculum.get_mcts_sims(current_optimizer_step)
    print(f"[CURRICULUM] Rollout {total_rollouts}: max_turn={current_max_turn}, hint_prob={current_hint_prob:.2f}, mcts_sims={current_mcts_sims}")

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
        turn_number = 0

        # Track strategy adherence
        strategy_followed_count = 0
        total_strategy_opportunities = 0
        step_rewards = []
        all_steps_correct = True
        # Determine if this episode gets hints
        use_hints = random.random() < current_hint_prob

        # --- Reset Environment (POST /reset) ---
        payload = {"task_id": game_id, "seed": random.randint(0, 2**31 - 1), "opponent": "mcts", "mcts_max_simulations": current_mcts_sims, "mcts_num_rollouts": 1}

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

        # --- Build Conversation History ---
        system_prompt = "You are playing goofspiel.\n\n# Game Rules\nGOOFSPIEL RULES:\nSetup: Each player has bid cards numbered 1 to N. A prize deck with cards 1 to N is shuffled.\nGoal: Win the most points by bidding on prize cards.\n\nEach turn:\n1. Reveal top prize card (worth its face value in points)\n2. Players simultaneously play one bid card from their hand\n3. Highest bidder wins the prize card (adds its value to score)\n4. If bids tie, prize card is discarded (no one gets points)\n\nWinning: Player with most points after all rounds wins.\n\n\n# Output Format\nYou must respond with ONLY the action ID (a single number).\nDo NOT include descriptions or explanations.\n\nExamples:\n- For action \"0 -> roll\": respond \"0\"\n- For action \"89 -> a3\": respond \"89\""

        # Add suggestion for playing strategy based on curriculum
        if use_hints:
            suggestion_prompt = "\n\nDon't think for long. Your opponent bids RANDOMLY.\nBest strategy against random opponent:\n- For HIGH prize cards (10-13): Bid your HIGHEST available card to secure these valuable points\n- For LOW prize cards (1-4): Bid your LOWEST available card (save high cards for high prizes)\n- For MEDIUM prize cards (5-9): Bid a medium card\n\nKey insight: SAVE your high cards for high prizes. Don't waste card 13 on prize 2."
            system_prompt += suggestion_prompt

        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": formatted_observation}]

        # --- Interaction Loop ---
        while not done and (turn_number < current_max_turn):
            # Extract prize card before taking action
            prize_card = extract_prize_card(formatted_observation)

            # Generate Rollout Completion
            with rollout_full_prompt_and_completion_parallelized_curriculum.generation_semaphore:
                rollout_outputs = generate_rollout_completions(trainer, prompts=[messages], as_chat=True)[0]

            prompt_ids = rollout_outputs.get("prompt_ids", [])
            completion_ids = rollout_outputs.get("completion_ids", [])
            logprobs = rollout_outputs.get("logprobs", [])
            completion_text = tokenizer.decode(completion_ids, skip_special_tokens=True).strip()

            # Check if prompt exceeds max length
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
                elif prompt_ids[: len(prev_full_ids)] != prev_full_ids:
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

            # --- Parse Action ---
            action_to_send = completion_text
            if action_to_send.endswith("</s>"):
                action_to_send = action_to_send[:-5]

            if "Action:" in action_to_send:
                action_to_send = action_to_send.split("Action:")[-1].strip()

            # --- Check Strategy Adherence (smart bidding vs random) ---
            bid_card = extract_bid_from_action(action_to_send, formatted_observation)
            hand_cards_check = get_hand_cards(formatted_observation)
            sorted_hand_check = sorted(hand_cards_check) if hand_cards_check else []
            if bid_card is not None and sorted_hand_check:
                total_strategy_opportunities += 1
                is_smart_bid = False
                if prize_card is not None:
                    if prize_card >= 10 and bid_card == sorted_hand_check[-1]:
                        is_smart_bid = True
                    elif prize_card <= 4 and bid_card == sorted_hand_check[0]:
                        is_smart_bid = True
                    elif 5 <= prize_card <= 9:
                        is_smart_bid = True  # Any valid bid for medium prize
                if is_smart_bid and all_steps_correct:
                    strategy_followed_count += 1
                    step_reward = STEP_STRATEGY_REWARD
                    step_rewards.append(step_reward)
                else:
                    all_steps_correct = False
                    step_rewards.append(0.0)
            else:
                total_strategy_opportunities += 1
                all_steps_correct = False
                step_rewards.append(0.0)

            # --- Step Environment (POST /step) ---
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

            # Check for invalid actions in observation
            if "Nothing happens" in formatted_observation or "Invalid" in formatted_observation:
                invalid_count += 1

            if done:
                train_reward = step_reward
            else:
                messages.append({"role": "user", "content": formatted_observation})

            turn_number += 1

        # Truncate episode if completion sequence exceeds max length
        if len(episode_completion_ids) > MAX_EPISODE_TOKENS:
            print(f"Warning: Episode completion exceeded {MAX_EPISODE_TOKENS} tokens ({len(episode_completion_ids)}), truncating")
            episode_completion_ids = episode_completion_ids[:MAX_EPISODE_TOKENS]
            episode_logprobs = episode_logprobs[:MAX_EPISODE_TOKENS]
            episode_action_mask = episode_action_mask[:MAX_EPISODE_TOKENS]

        # --- Calculate Final Reward with strategy + env_reward ---
        strategy_ratio = strategy_followed_count / total_strategy_opportunities if total_strategy_opportunities > 0 else 0.0

        immediate_rewards = sum(step_rewards)

        if not done:
            shaped_reward = immediate_rewards + strategy_ratio
        else:
            # Env reward weighted MORE than strategy (70% env, 30% strategy)
            shaped_reward = (
                0.3 * strategy_ratio +
                0.7 * train_reward +
                immediate_rewards
            )

        # Apply invalid action penalty
        shaped_reward = shaped_reward - 0.05 * float(invalid_count)

        # Log in one line
        print("============")
        print(f"id: {game_id}, max_turn: {current_max_turn}, hints: {use_hints}", f"Strategy: {strategy_followed_count}/{total_strategy_opportunities} ({strategy_ratio:.2%})")
        print("============")

        return index, {
            "prompt_ids": episode_prompt_ids,
            "completion_ids": episode_completion_ids,
            "action_mask": episode_action_mask,
            "logprobs": episode_logprobs,
            "reward": shaped_reward,
            "strategy_ratio": strategy_ratio,
            "final_score": train_reward,
        }

    # --- Execute in parallel ---
    results = [None] * len(prompts)
    executor = rollout_full_prompt_and_completion_parallelized_curriculum.thread_pool

    futures = [
        executor.submit(run_single_prompt, i, p)
        for i, p in enumerate(prompts)
    ]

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
                "strategy_ratio": 0.0,
                "final_score": 0.0,
            }

    # Update curriculum after batch
    curriculum.step(len(prompts))

    list_results = [r for r in results if r is not None]

    # Log batch statistics
    avg_strategy = sum(r["strategy_ratio"] for r in list_results) / len(list_results) if list_results else 0
    avg_final = sum(r["final_score"] for r in list_results) / len(list_results) if list_results else 0
    print(f"[BATCH] Avg Strategy Adherence: {avg_strategy:.2%}, Avg Final Score: {avg_final:.3f}")

    # ---- Aggregate ----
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