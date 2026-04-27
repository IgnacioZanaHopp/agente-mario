import os

import torch


def _env_float(name, default):
    value = os.getenv(name)
    if value is None:
        return default
    return float(value)


def _env_str(name, default):
    return os.getenv(name, default)


TRAINING_VERSION = "v8"

# Configuracion general del entorno
ENV_NAME = "SuperMarioBros-1-1-v0"
FRAME_SIZE = 84
FRAME_STACK = 4
FRAME_SKIP = 4

# Entrenamiento
EPISODES = 6000
DEFAULT_SEED = 42
REQUIRE_CUDA_BY_DEFAULT = True
MAX_STEPS_PER_EPISODE = 5000
BATCH_SIZE = 64
REPLAY_BUFFER_SIZE = 100_000
MIN_REPLAY_SIZE = 20_000

# Entrena cada N transiciones para reducir updates sobre muestras consecutivas
# demasiado correlacionadas. Mantiene el loop simple y compatible con DQN.
TRAIN_EVERY = 4

# Hiperparametros DQN
LEARNING_RATE = 5e-5
GAMMA = 0.995
TARGET_UPDATE_FREQ = 8000

# Exploracion epsilon-greedy
EPSILON_START = 1.0
EPSILON_MIN = _env_float("DQN_EPSILON_MIN", 0.20)
EPSILON_END = EPSILON_MIN
EPSILON_DECAY = _env_float("DQN_EPSILON_DECAY", 0.999)

# Reward shaping v7/v8: completar y sobrevivir en zonas avanzadas debe dominar
# sobre simplemente maximizar avance horizontal antes de morir.
X_POSITION_REWARD_SCALE = _env_float("DQN_X_POSITION_REWARD_SCALE", 0.05)
MILESTONE_REWARDS = (
    (500, 25.0),
    (1000, 50.0),
    (1500, 75.0),
    (2000, 100.0),
    (2500, 150.0),
    (3000, 250.0),
)
MILESTONE_INTERVAL = 500
MILESTONE_REWARD = 25.0
KEY_ZONE_REWARDS = ()
LEVEL_COMPLETE_REWARD = 3000.0
SURVIVAL_REWARD = 0.03
SURVIVAL_PROGRESS_WINDOW = 20
SURVIVAL_PROGRESS_MIN_DELTA = 3
DEATH_PENALTY = _env_float("DQN_DEATH_PENALTY", -50.0)
ADVANCED_DEATH_PENALTIES = (
    (1000, -100.0),
    (1500, -200.0),
    (2000, -350.0),
    (2500, -500.0),
)
STAGNATION_PENALTY = -0.05
STAGNATION_LIMIT = 20
LONG_STAGNATION_PENALTY = -0.02
X_DELTA_LOG_WINDOW = 50

# Replay v7/v8
SUCCESS_BATCH_FRACTION = 0.10
SUCCESS_OVERSAMPLE_COPIES = 8
CHECKPOINT_BATCH_FRACTION_WITH_SUCCESS = 0.20
CHECKPOINT_BATCH_FRACTION_WITHOUT_SUCCESS = 0.25
CHECKPOINT_REPLAY_MAX_EPISODES = 20
CHECKPOINT_MIN_X_POS = 2000
CHECKPOINT_HIGH_X_POS = 2500
CHECKPOINT_LOW_PROGRESS_MAX_X_POS = 1000
CHECKPOINT_LOW_PROGRESS_SURVIVAL_STEPS = 700
CHECKPOINT_MAX_STAGNATION_STEPS = 80

# Guardado de modelos v8
MODEL_CHECKPOINT_EVERY = 250

# Archivos de salida
RESULTS_DIR = _env_str("DQN_RESULTS_DIR", "results_v8")
MODELS_DIR = _env_str("DQN_MODELS_DIR", "models")
METRICS_FILE = os.path.join(RESULTS_DIR, "training_metrics.csv")
MODEL_FILE = os.path.join(MODELS_DIR, "dqn_mario_v8_latest.pth")
BEST_MAX_X_MODEL_FILE = os.path.join(MODELS_DIR, "dqn_mario_v8_best_max_x.pth")
BEST_REWARD_MODEL_FILE = os.path.join(MODELS_DIR, "dqn_mario_v8_best_reward.pth")
BEST_COMPLETED_MODEL_FILE = os.path.join(
    MODELS_DIR,
    "dqn_mario_v8_best_completed.pth",
)
PERIODIC_MODEL_TEMPLATE = os.path.join(
    MODELS_DIR,
    "dqn_mario_v8_episode_{episode}.pth",
)
COMPLETED_MODEL_TEMPLATE = os.path.join(
    MODELS_DIR,
    "dqn_mario_v8_completed_episode_{episode}.pth",
)

# Dispositivo: usa CUDA si esta disponible, si no CPU.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
