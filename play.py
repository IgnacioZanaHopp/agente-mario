import argparse
import os
import random

from agent import DQNAgent
from environment import make_mario_env


DEFAULT_MODEL = (
    "models/final_reported/mundo_1_1/"
    "mundo_1_1_seed42_total30k_eps005_68pct.pth"
)


def play(model_path=DEFAULT_MODEL, episodes=3, random_start_max=5, epsilon=0.05):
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
    # Mismo criterio que la evaluacion formal: epsilon controla la exploracion.
    agent.epsilon = epsilon
    agent.epsilon_min = epsilon

    completados = 0
    for episode in range(episodes):
        state = env.reset()
        total_reward = 0.0
        done = False
        info = {}

        # Arranque aleatorio: 0..random_start_max frames de espera (NOOP), igual
        # que la evaluacion. Introduce variacion para que cada episodio sea
        # distinto y no se repita siempre la misma trayectoria determinista.
        pasos_iniciales = (
            random.randint(0, random_start_max) if random_start_max > 0 else 0
        )
        for _ in range(pasos_iniciales):
            if done:
                break
            state, reward, done, info = env.step(0)
            total_reward += reward

        while not done:
            action = agent.select_action(state, training=epsilon > 0.0)
            state, reward, done, info = env.step(action)
            total_reward += reward

        termino = bool(info.get("flag_get", False))
        max_x = int(info.get("max_x_pos", info.get("x_pos", 0)))
        if termino:
            completados += 1
        estado = "TERMINO EL NIVEL" if termino else f"no termino (max_x={max_x})"
        print(f"Episodio {episode + 1}: {estado} | recompensa={total_reward:.2f}")

    env.close()
    print(f"\nResumen: {completados}/{episodes} episodios completados.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualizar agente DQN entrenado")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument(
        "--random-start",
        dest="random_start",
        type=int,
        default=5,
        help=(
            "Maximo de frames de espera (NOOP) al inicio de cada episodio. "
            "5 es lo mismo que usa la evaluacion; 0 = siempre la misma partida."
        ),
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.05,
        help=(
            "Probabilidad de accion aleatoria durante el juego. 0.05 es lo "
            "mismo que usa la evaluacion. Con 0.0 el modelo del 1-1 se queda "
            "pegado cerca de la meta."
        ),
    )
    args = parser.parse_args()

    if args.epsilon < 0.0 or args.epsilon > 1.0:
        raise SystemExit("--epsilon debe estar entre 0.0 y 1.0")
    if args.random_start < 0:
        raise SystemExit("--random-start debe ser >= 0")

    play(
        model_path=args.model,
        episodes=args.episodes,
        random_start_max=args.random_start,
        epsilon=args.epsilon,
    )
