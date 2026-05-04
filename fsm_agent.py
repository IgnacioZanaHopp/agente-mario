import argparse
import csv
import os
import random

import numpy as np

from config import MAX_STEPS_PER_EPISODE
import environment
from environment import make_mario_env


EVAL_ENV_NAME = "SuperMarioBros-1-2-v0"
CSV_COLUMNS = ["episode", "completion_rate", "max_x", "steps"]


class FSMAgent:
    """
    Agente simple basado en reglas.

    Usa las acciones de SIMPLE_MOVEMENT envueltas por JoypadSpace.
    En esa lista, normalmente:
    0 = NOOP, 1 = derecha, 2 = derecha + A, 3 = derecha + B,
    4 = derecha + A + B, 5 = A, 6 = izquierda.
    """

    def __init__(self, jump_probability=0.08):
        self.jump_probability = jump_probability

    def select_action(self, state):
        # Camina hacia la derecha y salta ocasionalmente para superar obstaculos.
        if random.random() < self.jump_probability:
            return 4
        return 3


def set_seed(seed, env=None):
    if seed is None:
        return

    random.seed(seed)
    np.random.seed(seed)

    if env is not None:
        if hasattr(env, "seed"):
            env.seed(seed)
        if hasattr(env.action_space, "seed"):
            env.action_space.seed(seed)
        if hasattr(env.observation_space, "seed"):
            env.observation_space.seed(seed)


def build_metrics_path(output_dir, seed, episodes):
    os.makedirs(output_dir, exist_ok=True)
    seed_text = str(seed) if seed is not None else "none"
    return os.path.join(output_dir, f"fsm_seed{seed_text}_episodes{episodes}.csv")


def resolve_output_path(output, seed, episodes):
    if output.lower().endswith(".csv"):
        output_dir = os.path.dirname(output)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        return output

    return build_metrics_path(output, seed, episodes)


def run_fsm_agent(episodes=500, seed=None, output="results", render=False):
    environment.ENV_NAME = EVAL_ENV_NAME
    env = make_mario_env(render=render)
    set_seed(seed, env)
    agent = FSMAgent()
    metrics_path = resolve_output_path(output, seed, episodes)

    with open(metrics_path, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_COLUMNS)

        for episode in range(1, episodes + 1):
            state = env.reset()
            done = False
            steps = 0
            info = {}

            while not done and steps < MAX_STEPS_PER_EPISODE:
                action = agent.select_action(state)
                state, _reward, done, info = env.step(action)
                steps += 1

            completion_rate = int(info.get("flag_get", False))
            max_x = int(info.get("max_x_pos", info.get("x_pos", 0)))

            writer.writerow([episode, completion_rate, max_x, steps])
            file.flush()

            print(
                f"Episodio {episode}/{episodes} | "
                f"completion_rate={completion_rate} | "
                f"max_x={max_x} | steps={steps}"
            )

    env.close()
    print(f"Entorno evaluado: {EVAL_ENV_NAME}")
    print(f"Metricas guardadas en {metrics_path}")
    return metrics_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ejecutar baseline FSM en Super Mario Bros"
    )
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", type=str, default="results")
    args = parser.parse_args()

    run_fsm_agent(
        episodes=args.episodes,
        seed=args.seed,
        output=args.output,
        render=False,
    )
