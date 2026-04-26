import torch


# Configuracion general del entorno
ENV_NAME = "SuperMarioBros-1-1-v0"
FRAME_SIZE = 84
FRAME_STACK = 4
FRAME_SKIP = 4

# Entrenamiento
EPISODES = 1000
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
EPSILON_MIN = 0.15
EPSILON_END = EPSILON_MIN
EPSILON_DECAY = 0.998

# Reward shaping: el avance horizontal sigue siendo la senal principal, pero
# el objetivo fuerte pasa a ser progreso estructural y completar el nivel.
X_POSITION_REWARD_SCALE = 0.10
MILESTONE_INTERVAL = 500
MILESTONE_REWARD = 25.0
KEY_ZONE_REWARDS = (
    (1000, 50.0),
    (1500, 75.0),
    (2000, 100.0),
    (2500, 125.0),
    (3000, 150.0),
)
LEVEL_COMPLETE_REWARD = 1200.0
SURVIVAL_REWARD = 0.02
SURVIVAL_PROGRESS_WINDOW = 20
SURVIVAL_PROGRESS_MIN_DELTA = 3
DEATH_PENALTY = -25.0
STAGNATION_PENALTY = -0.1
STAGNATION_LIMIT = 20
LONG_STAGNATION_PENALTY = -0.5
X_DELTA_LOG_WINDOW = 50

# Archivos de salida
RESULTS_DIR = "results"
MODELS_DIR = "models"
METRICS_FILE = "results/training_metrics.csv"
MODEL_FILE = "models/dqn_mario.pth"

# Dispositivo: usa CUDA si esta disponible, si no CPU.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
