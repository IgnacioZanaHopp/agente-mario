import argparse
import os

from agent import DQNAgent
from config import MODEL_FILE
from environment import make_mario_env


def play(model_path=MODEL_FILE, episodes=3):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No se encontro el modelo en {model_path}. "
            "Entrena primero con python train.py"
        )

    env = make_mario_env(render=True)
    agent = DQNAgent(
        state_shape=env.observation_space.shape,
        num_actions=env.action_space.n,
    )
    agent.load(model_path)

    for episode in range(episodes):
        state = env.reset()
        total_reward = 0.0
        done = False

        while not done:
            action = agent.select_action(state, training=False)
            state, reward, done, info = env.step(action)
            total_reward += reward

        print(f"Episodio {episode + 1}: recompensa={total_reward:.2f}")

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualizar agente DQN entrenado")
    parser.add_argument("--model", default=MODEL_FILE)
    parser.add_argument("--episodes", type=int, default=3)
    args = parser.parse_args()

    play(model_path=args.model, episodes=args.episodes)
