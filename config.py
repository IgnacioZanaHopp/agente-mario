import os

import torch


def _env_float(name, default):
    value = os.getenv(name)
    if value is None:
        return default
    return float(value)


def _env_str(name, default):
    return os.getenv(name, default)


TRAINING_VERSION = "v11"

# Configuracion general del entorno
ENV_NAME = "SuperMarioBros-1-1-v0"
FRAME_SIZE = 84
FRAME_STACK = 4
FRAME_SKIP = 4

# Entrenamiento
EPISODES = 25_000
DEFAULT_SEED = 42
DEFAULT_SEEDS = [42, 123, 456]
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
TARGET_UPDATE_FREQ = 10_000

# Exploracion epsilon-greedy
EPSILON_START = 1.0
EPSILON_MIN = _env_float("DQN_EPSILON_MIN", 0.05)
EPSILON_END = EPSILON_MIN
EPSILON_DECAY_EPISODES = int(_env_float("DQN_EPSILON_DECAY_EPISODES", EPISODES * 0.60))

# Reward shaping v11: escala baja y sin bonuses/penalizaciones progresivas.
X_POSITION_REWARD_SCALE = _env_float("DQN_X_POSITION_REWARD_SCALE", 0.1)
LEVEL_COMPLETE_REWARD = 100.0
DEATH_PENALTY = _env_float("DQN_DEATH_PENALTY", -50.0)
STEP_PENALTY = -0.01
REWARD_NORMALIZATION_SCALE = 10.0

X_DELTA_LOG_WINDOW = 50
ROLLING_METRICS_WINDOW = 100

# Success retention controls. Sampling remains uniform; these only bound how
# many extra successful transitions are inserted into replay.
SUCCESS_REPLAY_REPEAT = 3
SUCCESS_LAST_TRANSITION_BOOST = 3
SUCCESS_REPLAY_MAX_RATIO = 0.05

# Simple curriculum: train first on the early segment, then switch to full level
# once recent progress is consistently past the threshold.
CURRICULUM_ENABLED = True
CURRICULUM_PHASE1_X_TARGET = 500
CURRICULUM_SWITCH_AVG_MAX_X = 500.0

# Guardado/evaluacion de modelos v11
MODEL_CHECKPOINT_EVERY = 250
EVALUATION_EVERY = 1000
EVALUATION_EPISODES = 30

# Archivos de salida
RESULTS_DIR = _env_str("DQN_RESULTS_DIR", "results_v11")
MODELS_DIR = _env_str("DQN_MODELS_DIR", "models")
METRICS_FILE = os.path.join(RESULTS_DIR, "training_metrics.csv")
MODEL_FILE = os.path.join(MODELS_DIR, "dqn_mario_v11_latest.pth")
BEST_MAX_X_MODEL_FILE = os.path.join(MODELS_DIR, "dqn_mario_v11_best_max_x.pth")
BEST_REWARD_MODEL_FILE = os.path.join(MODELS_DIR, "dqn_mario_v11_best_reward.pth")
BEST_COMPLETED_MODEL_FILE = os.path.join(
    MODELS_DIR,
    "dqn_mario_v11_best_completed.pth",
)
PERIODIC_MODEL_TEMPLATE = os.path.join(
    MODELS_DIR,
    "dqn_mario_v11_episode_{episode}.pth",
)
COMPLETED_MODEL_TEMPLATE = os.path.join(
    MODELS_DIR,
    "dqn_mario_v11_completed_episode_{episode}.pth",
)

# Dispositivo: usa CUDA si esta disponible, si no CPU.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
