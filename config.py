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
MIN_REPLAY_SIZE = 10_000

# Entrena cada N transiciones para reducir updates sobre muestras consecutivas
# demasiado correlacionadas. Mantiene el loop simple y compatible con DQN.
TRAIN_EVERY = 4

# Hiperparametros DQN
LEARNING_RATE = 5e-5
GAMMA = 0.995
TARGET_UPDATE_FREQ = 5000

# Exploracion epsilon-greedy
EPSILON_START = 1.0
EPSILON_END = 0.10
EPSILON_DECAY = 0.995

# Reward shaping: el avance horizontal sigue siendo la senal principal, pero
# se combina con objetivos discretos y terminos episodicos para evitar que un
# sprint corto con muerte temprana parezca una politica buena.
X_POSITION_REWARD_SCALE = 0.20
MILESTONE_INTERVAL = 250
MILESTONE_REWARD = 25.0
LEVEL_COMPLETE_REWARD = 500.0
SURVIVAL_REWARD = 0.02
DEATH_PENALTY = -50.0
EARLY_DEATH_PENALTY_SCALE = -150.0
EARLY_DEATH_STEPS = 1200
SHORT_EPISODE_STEPS = 400
SHORT_EPISODE_PENALTY = -40.0
STAGNATION_PENALTY = -0.2
STAGNATION_LIMIT = 20
LONG_STAGNATION_PENALTY = -1.0

# Archivos de salida
RESULTS_DIR = "results"
MODELS_DIR = "models"
METRICS_FILE = "results/training_metrics.csv"
MODEL_FILE = "models/dqn_mario.pth"

# Dispositivo: usa CUDA si esta disponible, si no CPU.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
