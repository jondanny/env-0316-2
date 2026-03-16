from model_utility import (
    get_model_architecture,
    get_model_num_params,
    get_use_liger,
    disable_flash_attention,
    disable_action_mask,
    get_use_vllm,
    get_gradient_checkpointing,
    get_gpu_count,
)
from copy import deepcopy
from lrs_lookup import get_grpo_lr
import json

allow_find_lk_lr = False

# ==============================================================================
# GAME OVERRIDES — unified values matching tournament winner
# ==============================================================================

GAME_OVERRIDES = {
    "gin_rummy": {
        "vllm_max_model_length": 5248,
        "warmup_steps": 35,
        "min_lr_rate": 0.25,
        "periodic_save_steps": 75,
    },
    "goofspiel": {
        "vllm_max_model_length": 5248,
        "warmup_steps": 35,
        "min_lr_rate": 0.25,
        "periodic_save_steps": 75,
    },
    "liars_dice": {
        "vllm_max_model_length": 5248,
        "warmup_steps": 35,
        "min_lr_rate": 0.25,
        "periodic_save_steps": 75,
    },
}

# ---------- Per-model-size overrides for goofspiel ----------
# Values matched to tournament winner (same as base GRPO_CONFIG)
GOOFSPIEL_MODEL_OVERRIDES = {
    "2_4_b": {"vllm_gpu_memory_utilization": 0.30, "rollouts_per_stage": 1280},
    "4_5_b": {"vllm_gpu_memory_utilization": 0.35, "rollouts_per_stage": 1280},
    "5_6_b": {"vllm_gpu_memory_utilization": 0.35, "rollouts_per_stage": 1280},
    "6_9_b": {"vllm_gpu_memory_utilization": 0.35, "rollouts_per_stage": 1024},
    "9_12_b": {"vllm_gpu_memory_utilization": 0.60, "rollouts_per_stage": 1280},
}

LIARS_DICE_MODEL_OVERRIDES = {
    "2_4_b": {"vllm_gpu_memory_utilization": 0.30, "rollouts_per_stage": 1280},
    "4_5_b": {"vllm_gpu_memory_utilization": 0.35, "rollouts_per_stage": 1280},
    "5_6_b": {"vllm_gpu_memory_utilization": 0.35, "rollouts_per_stage": 1280},
    "6_9_b": {"vllm_gpu_memory_utilization": 0.35, "rollouts_per_stage": 1024},
    "9_12_b": {"vllm_gpu_memory_utilization": 0.60, "rollouts_per_stage": 1280},
}

# ==============================================================================
# BASE GRPO CONFIG (1:1 with tournament winner)
# ==============================================================================

GRPO_CONFIG = {
    "0_1_b": {
        "lr": 3e-5,
        "distributed": "ddp",
        "gpu_count": 1,
        "batch_size": 4,
        "gradient_accumulation_steps": 6,
        "vllm_gpu_memory_utilization": 0.4,
        "use_lora": True,
        "beta": 0.02,
        "num_generations": 4,
        "initial_max_turn": 1,
        "rollouts_per_stage": 1280,
    },
    "1_2_b": {
        "lr": 8e-6,
        "distributed": "ddp",
        "gpu_count": 1,
        "batch_size": 3,
        "gradient_accumulation_steps": 12,
        "vllm_gpu_memory_utilization": 0.4,
        "beta": 0.04,
        "num_generations": 4,
        "rollouts_per_stage": 1280,
    },
    "2_4_b": {
        "lr": 8e-6,
        "distributed": "ddp",
        "gpu_count": 2,
        "batch_size": 2,
        "gradient_accumulation_steps": 8,
        "vllm_gpu_memory_utilization": 0.3,
        "use_lora": True,
        "beta": 0.01,
        "num_generations": 4,
        "rollouts_per_stage": 1280,
    },
    "4_5_b": {
        "lr": 6e-6,
        "distributed": "ddp",
        "gpu_count": 2,
        "batch_size": 2,
        "gradient_accumulation_steps": 8,
        "use_lora": True,
        "vllm_gpu_memory_utilization": 0.35,
        "beta": 0.01,
        "num_generations": 4,
        "rollouts_per_stage": 1280,
    },
    "5_6_b": {
        "lr": 6e-6,
        "distributed": "ddp",
        "gpu_count": 2,
        "batch_size": 2,
        "gradient_accumulation_steps": 8,
        "use_lora": True,
        "vllm_gpu_memory_utilization": 0.35,
        "beta": 0.01,
        "num_generations": 4,
        "rollouts_per_stage": 1280,
    },
    "6_9_b": {
        "lr": 6e-6,
        "distributed": "ddp",
        "gpu_count": 4,
        "batch_size": 2,
        "gradient_accumulation_steps": 4,
        "use_lora": True,
        "vllm_gpu_memory_utilization": 0.35,
        "beta": 0.01,
        "num_generations": 4,
        "rollouts_per_stage": 1024,
    },
    "9_12_b": {
        "lr": 6e-6,
        "distributed": "ddp",
        "gpu_count": 4,
        "use_lora": True,
        "batch_size": 16,
        "vllm_gpu_memory_utilization": 0.6,
        "beta": 0.01,
    },
    "12_15_b": {
        "lr": 5e-6,
        "distributed": "ddp",
        "gpu_count": 4,
        "use_lora": True,
        "batch_size": 2,
        "vllm_gpu_memory_utilization": 0.8,
        "beta": 0.01,
    },
    "15_20_b": {
        "lr": 5e-6,
        "distributed": "ddp",
        "gpu_count": 4,
        "use_lora": True,
        "batch_size": 16,
        "vllm_gpu_memory_utilization": 0.6,
        "use_vllm": False,
        "beta": 0.01,
    },
    "20_40_b": {
        "lr": 4e-6,
        "distributed": "ddp",
        "gpu_count": 8,
        "use_lora": True,
        "batch_size": 16,
        "vllm_gpu_memory_utilization": 0.6,
        "use_vllm": False,
        "use_4bit": True,
        "beta": 0.01,
    },
    "40_80_b": {
        "lr": 3e-6,
        "distributed": "ddp",
        "gpu_count": 8,
        "use_lora": True,
        "batch_size": 2,
        "vllm_gpu_memory_utilization": 0.7,
        "use_vllm": False,
        "use_4bit": True,
        "beta": 0.01,
    },
}

for key in GRPO_CONFIG:
    GRPO_CONFIG[key]["label"] = key


def get_grpo_config(param_nums: int) -> dict:
    if param_nums < 1_000_000_000:
        return GRPO_CONFIG["0_1_b"]
    elif param_nums < 2_000_000_000:
        return GRPO_CONFIG["1_2_b"]
    elif param_nums < 4_000_000_000:
        return GRPO_CONFIG["2_4_b"]
    elif param_nums < 5_000_000_000:
        return GRPO_CONFIG["4_5_b"]
    elif param_nums < 6_000_000_000:
        return GRPO_CONFIG["5_6_b"]
    elif param_nums < 9_000_000_000:
        return GRPO_CONFIG["6_9_b"]
    elif param_nums < 12_000_000_000:
        return GRPO_CONFIG["9_12_b"]
    elif param_nums < 15_000_000_000:
        return GRPO_CONFIG["12_15_b"]
    elif param_nums < 20_000_000_000:
        return GRPO_CONFIG["15_20_b"]
    elif param_nums < 40_000_000_000:
        return GRPO_CONFIG["20_40_b"]
    elif param_nums < 80_000_000_000:
        return GRPO_CONFIG["40_80_b"]
    else:
        print(f"Model size {param_nums} is not supported")
        return {
            "lr": 4e-5,
            "distributed": "ds",
            "gpu_count": 8,
            "batch_size": 6,
            "use_lora": True,
        }


def get_run_cmd(config: dict, gpu_nums: int):
    required_keys = [
        "epoch_num",
        "batch_size",
        "learning_rate",
        "min_lr_rate",
        "use_liger",
        "optimizer",
        "vllm_gpu_memory_utilization",
        "num_generations",
        "disable_fa",
        "disable_action_mask",
        "beta",
        "environment_name",
    ]
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Required key {key} not found in config")

    start_cmd = "python"
    run_type = config["distributed"]
    detected_gpus = get_gpu_count()
    gpu_nums = detected_gpus if detected_gpus > 0 else gpu_nums
    start_cmd = f"torchrun --nproc_per_node={gpu_nums}"
    if run_type == "ds":
        start_cmd = f"deepspeed"

    # Game-specific overrides
    env_name = config.get("environment_name", "")
    if env_name in ["goofspiel", "goof_spiel"]:
        game_overrides = GAME_OVERRIDES["goofspiel"]
    elif env_name == "liars_dice":
        game_overrides = GAME_OVERRIDES["liars_dice"]
    else:
        game_overrides = GAME_OVERRIDES["gin_rummy"]

    vllm_max_model_length = game_overrides["vllm_max_model_length"]
    warmup_steps = game_overrides["warmup_steps"]

    config["_warmup_steps"] = warmup_steps
    config["_vllm_max_model_length"] = vllm_max_model_length
    config["_lr_scheduler_kwargs"] = json.dumps({"min_lr_rate": config["min_lr_rate"]})

    template = (
        start_cmd
        + """ train_grpo_env.py \\
    --request_path {request_path} \\
    --environment_name {environment_name} \\
    --bf16 True \\
    --report_to wandb \\
    --output_dir /workspace/data/trained_model \\
    --num_train_epochs {epoch_num} \\
    --per_device_train_batch_size {batch_size} \\
    --per_device_eval_batch_size {eval_batch_size} \\
    --gradient_accumulation_steps {gradient_accumulation_steps} \\
    --eval_accumulation_steps 1 \\
    --eval_strategy no \\
    --save_strategy no \\
    --logging_steps 1 \\
    --learning_rate {learning_rate} \\
    --weight_decay 0. \\
    --warmup_steps {_warmup_steps} \\
    --lr_scheduler_type cosine_with_min_lr \\
    --lr_scheduler_kwargs '{_lr_scheduler_kwargs}' \\
    --tf32 True \\
    --gradient_checkpointing {gradient_checkpointing} \\
    --optim {optimizer} \\
    --use_liger {use_liger} --num_generations {num_generations} --vllm_mode colocate --vllm_gpu_memory_utilization {vllm_gpu_memory_utilization} \\
    --disable_fa {disable_fa} \\
    --disable_action_mask {disable_action_mask} \\
    --beta {beta} \\
    --num_generations {num_generations} \\
    --loss_type dr_grpo \\
    --num_iterations 2 \\
    --do_eval False \\
    --vllm_max_model_length {_vllm_max_model_length}"""
    )

    if config.get("use_lora", False):
        template += (
            " --use_peft --lora_r 32 --lora_alpha 64 --lora_target_modules all-linear"
        )

    if config.get("use_vllm", True):
        template += " --use_vllm True"
    else:
        template += " --use_vllm False"

    if run_type == "ds":
        template = template + """ --deepspeed ds_config/zero3.json"""

    for key, value in config.items():
        template = template.replace("{" + key + "}", str(value))

    if config.get("tensor_parallel", False):
        template = template + f" --vllm_tensor_parallel_size {gpu_nums}"

    if config.get("use_4bit", False):
        template = (
            template
            + " --load_in_4bit True --use_bnb_nested_quant True --bnb_4bit_quant_type nf4"
        )

    if config.get("initial_max_turn", 2) != 2:
        template = template + f" --initial_max_turn {config.get('initial_max_turn', 2)}"
    if config.get("rollouts_per_stage", 1280) != 1280:
        template = template + f" --rollouts_per_stage {config.get('rollouts_per_stage', 1280)}"

    print(f"template: {template}", flush=True)
    return template


def get_training_json(train_info: dict) -> dict:
    model_name = train_info["model_name"]
    model_path = train_info["model_path"]
    model_architecture = get_model_architecture(model_path)
    param_nums = get_model_num_params(model_name, model_path)
    config = get_grpo_config(param_nums)
    if model_name in ["mistralai/Mistral-7B-Instruct-v0.3", "mistralai/Mistral-7B-Instruct-v0.2"]:
        config = GRPO_CONFIG["6_9_b"]
    print(f"config: {config}")

    # Get game-specific overrides
    env_name = train_info.get("dataset_type", {}).get("environment_name", "")
    if env_name in ["goofspiel", "goof_spiel"]:
        game_overrides = GAME_OVERRIDES["goofspiel"]
    elif env_name == "liars_dice":
        game_overrides = GAME_OVERRIDES["liars_dice"]
    else:
        game_overrides = GAME_OVERRIDES["gin_rummy"]

    run_config = {
        "epoch_num": 2,
        "batch_size": config["batch_size"],
        "learning_rate": config["lr"],
        "min_lr_rate": game_overrides["min_lr_rate"],
        "use_liger": False,
        "optimizer": "paged_adamw_8bit",
        "use_lora": config.get("use_lora", False),
        "disable_fa": disable_flash_attention(model_architecture, model_name),
        "disable_action_mask": disable_action_mask(model_name),
        "gpu_nums": config["gpu_count"],
        "output_dir": train_info["output_dir"],
        "request_path": train_info["request_path"],
        "distributed": config.get("distributed", "ddp"),
        "gradient_checkpointing": get_gradient_checkpointing(model_name),
        "gradient_accumulation_steps": config.get("gradient_accumulation_steps", 8),
        "vllm_gpu_memory_utilization": config.get("vllm_gpu_memory_utilization", 0.4),
        "use_vllm": get_use_vllm(model_architecture, model_name),
        "tensor_parallel": config.get("tensor_parallel", False),
        "use_4bit": config.get("use_4bit", False),
        "beta": config.get("beta", 0.01),
        "num_generations": config.get("num_generations", 4),
        "initial_max_turn": config.get("initial_max_turn", 2),
        "rollouts_per_stage": config.get("rollouts_per_stage", 1280),
        "environment_name": env_name,
    }

    if model_name == "OpenAssistant/oasst-sft-4-pythia-12b-epoch-3.5":
        run_config["use_lora"] = True

    if "starcoder" in model_name.lower():
        run_config["batch_size"] = int(run_config["batch_size"] / 1.5)

    train_request = deepcopy(train_info)
    train_request["save_before_remaining_time"] = 10
    train_request["min_steps"] = 100
    train_request["adjust_batch_size"] = False
    train_request["periodic_save_steps"] = game_overrides["periodic_save_steps"]

    total_batch_size = run_config["batch_size"] * run_config["gpu_nums"]

    run_config["eval_batch_size"] = 4
    if run_config["batch_size"] <= 4:
        run_config["eval_batch_size"] = 1

    if not config.get("use_vllm", True):
        run_config["use_vllm"] = False

    run_config["learning_rate"] *= train_info["reg_ratio"]

    run_cmd = get_run_cmd(run_config, run_config["gpu_nums"])

    return {"train_request": train_request, "run_cmd": run_cmd}
