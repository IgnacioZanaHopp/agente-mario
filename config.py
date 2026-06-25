import os
import math

import torch


def _env_float(name, default):
    value = os.getenv(name)
    if value is None:
        return default
    return float(value)


def _env_int(name, default):
    value = os.getenv(name)
    if value is None:
        return default
    return int(float(value))


def _env_bool(name, default):
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_str(name, default):
    return os.getenv(name, default)


def _level_id_from_env(env_name):
    parts = env_name.split("-")
    if len(parts) >= 4 and parts[0] == "SuperMarioBros":
        return f"{parts[1]}-{parts[2]}"
    return env_name


def _world_name_from_level(level_id):
    level_text = str(level_id).strip()
    if not level_text:
        return "Mundo desconocido"
    return f"Mundo {level_text}"


def _epsilon_decay_episodes(default, epsilon_min):
    explicit_value = os.getenv("DQN_EPSILON_DECAY_EPISODES")
    if explicit_value is not None:
        return int(float(explicit_value))

    legacy_decay = os.getenv("DQN_EPSILON_DECAY")
    if legacy_decay is None:
        return int(default)

    decay = float(legacy_decay)
    if not 0.0 < decay < 1.0:
        return int(default)

    episodes_to_min = math.log(epsilon_min / EPSILON_START) / math.log(decay)
    return max(1, min(int(episodes_to_min), EPISODES))


TRAINING_VERSION = _env_str("DQN_TRAINING_VERSION", "v16_rescue")

# Configuracion general del entorno
ENV_NAME = _env_str("DQN_ENV_NAME", "SuperMarioBros-1-1-v0")
LEVEL_ID = _env_str("DQN_LEVEL_ID", _level_id_from_env(ENV_NAME))
WORLD_NAME = _env_str("DQN_WORLD_NAME", _world_name_from_level(LEVEL_ID))
RUN_NAME = _env_str("DQN_RUN_NAME", WORLD_NAME)
FRAME_SIZE = 84
FRAME_STACK = 4
FRAME_SKIP = 4

# Entrenamiento
EPISODES = _env_int("DQN_EPISODES", 50_000)
DEFAULT_SEED = _env_int("DQN_SEED", 42)
DEFAULT_SEEDS = [42, 123, 456]
REQUIRE_CUDA_BY_DEFAULT = True
MAX_STEPS_PER_EPISODE = 5000
BATCH_SIZE = _env_int("DQN_BATCH_SIZE", 64)
REPLAY_BUFFER_SIZE = 100_000
MIN_REPLAY_SIZE = 20_000

# Entrena cada N transiciones para reducir updates sobre muestras consecutivas
# demasiado correlacionadas. Mantiene el loop simple y compatible con DQN.
TRAIN_EVERY = 4

# Hiperparametros DQN
LEARNING_RATE = _env_float("DQN_LEARNING_RATE", 5e-5)
GAMMA = _env_float("DQN_GAMMA", 0.995)
TARGET_UPDATE_FREQ = 10000

# Exploracion epsilon-greedy
EPSILON_START = 1.0
EPSILON_MIN = _env_float("DQN_EPSILON_MIN", 0.05)
EPSILON_END = EPSILON_MIN
EPSILON_DECAY_EPISODES = _epsilon_decay_episodes(EPISODES, EPSILON_MIN)

# Reward shaping v15: escala baja y sin bonuses/penalizaciones progresivas.
X_POSITION_REWARD_SCALE = _env_float("DQN_X_POSITION_REWARD_SCALE", 0.1)
LEVEL_COMPLETE_REWARD = 100.0
DEATH_PENALTY = _env_float("DQN_DEATH_PENALTY", 0.0)
TRAIN_DEATH_PENALTY = _env_float("DQN_TRAIN_DEATH_PENALTY", 6.0)
STEP_PENALTY = -0.01
REWARD_NORMALIZATION_SCALE = 10.0

X_DELTA_LOG_WINDOW = 150
STAGNATION_AVG_X_DELTA_THRESHOLD = _env_float(
    "DQN_STAGNATION_AVG_X_DELTA_THRESHOLD",
    0.5,
)
STAGNATION_MIN_STEPS = _env_int("DQN_STAGNATION_MIN_STEPS", X_DELTA_LOG_WINDOW)
STAGNATION_PENALTY = _env_float("DQN_STAGNATION_PENALTY", 4.0)
ROLLING_METRICS_WINDOW = 100

# Success retention controls. Sampling remains uniform; these only bound how
# many extra successful transitions are inserted into replay.
SUCCESS_REPLAY_REPEAT = 3
SUCCESS_LAST_TRANSITION_BOOST = 3
SUCCESS_REPLAY_MAX_RATIO = 0.05

# Simple curriculum: train first on the early segment, then switch to full level
# once recent progress is consistently past the threshold.
CURRICULUM_ENABLED = True
CURRICULUM_PHASE1_X_TARGET = _env_int("DQN_CURRICULUM_PHASE1_X_TARGET", 500)
CURRICULUM_SWITCH_AVG_MAX_X = _env_float("DQN_CURRICULUM_SWITCH_AVG_MAX_X", 400.0)

# Guardado/evaluacion de modelos v15
MODEL_CHECKPOINT_EVERY = _env_int("DQN_MODEL_CHECKPOINT_EVERY", 5000)
EVALUATION_EVERY = 1000
EVALUATION_EPISODES = 30
EVALUATION_RANDOM_START_MAX = _env_int("DQN_EVALUATION_RANDOM_START_MAX", 5)
SAVE_COMPLETED_CHECKPOINTS = _env_bool("DQN_SAVE_COMPLETED_CHECKPOINTS", False)
COMPLETED_CHECKPOINT_EVERY = _env_int("DQN_COMPLETED_CHECKPOINT_EVERY", 1000)

# Archivos de salida
RUN_TIMESTAMP = _env_str("DQN_RUN_TIMESTAMP", "manual")
RESULTS_DIR = _env_str(
    "DQN_RESULTS_DIR",
    os.path.join(
        "results",
        TRAINING_VERSION,
        LEVEL_ID,
        f"seed{DEFAULT_SEED}",
        RUN_TIMESTAMP,
    ),
)
MODELS_DIR = _env_str("DQN_MODELS_DIR", "models")
MODEL_OUTPUT_DIR = _env_str(
    "DQN_MODEL_OUTPUT_DIR",
    os.path.join(
        MODELS_DIR,
        TRAINING_VERSION,
        LEVEL_ID,
        f"seed{DEFAULT_SEED}",
        RUN_TIMESTAMP,
    ),
)
METRICS_FILE = os.path.join(RESULTS_DIR, "training_metrics.csv")
MODEL_FILE = os.path.join(MODEL_OUTPUT_DIR, "dqn_mario_latest.pth")
BEST_MAX_X_MODEL_FILE = os.path.join(MODEL_OUTPUT_DIR, "dqn_mario_best_max_x.pth")
BEST_REWARD_MODEL_FILE = os.path.join(MODEL_OUTPUT_DIR, "dqn_mario_best_reward.pth")
BEST_COMPLETED_MODEL_FILE = os.path.join(
    MODEL_OUTPUT_DIR,
    "dqn_mario_best_completed.pth",
)
BEST_EVAL_MODEL_TEMPLATE = os.path.join(
    MODEL_OUTPUT_DIR,
    "best_eval_model_seed_{seed}.pth",
)
PERIODIC_MODEL_TEMPLATE = os.path.join(
    MODEL_OUTPUT_DIR,
    "dqn_mario_episode_{episode}.pth",
)
COMPLETED_MODEL_TEMPLATE = os.path.join(
    MODEL_OUTPUT_DIR,
    "dqn_mario_completed_episode_{episode}.pth",
)

# Dispositivo: usa CUDA si esta disponible, si no CPU.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Nota: GAMMA y BATCH_SIZE ahora aceptan override por variable de entorno
# (DQN_GAMMA, DQN_BATCH_SIZE) para configurarse desde el dashboard.
