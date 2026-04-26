import torch


# Configuracion general del entorno
ENV_NAME = "SuperMarioBros-1-1-v0"
FRAME_SIZE = 84
FRAME_STACK = 4
FRAME_SKIP = 4

# Entrenamiento
EPISODES = 500
MAX_STEPS_PER_EPISODE = 5000
BATCH_SIZE = 32
REPLAY_BUFFER_SIZE = 50_000
MIN_REPLAY_SIZE = 5_000

# Hiperparametros DQN
LEARNING_RATE = 1e-4
GAMMA = 0.99
TARGET_UPDATE_FREQ = 1000

# Exploracion epsilon-greedy
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 0.995

# Archivos de salida
RESULTS_DIR = "results"
MODELS_DIR = "models"
METRICS_FILE = "results/training_metrics.csv"
MODEL_FILE = "models/dqn_mario.pth"

# Dispositivo: usa CUDA si esta disponible, si no CPU.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
