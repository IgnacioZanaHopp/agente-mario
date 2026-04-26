import argparse
import csv
import os
import random
from collections import deque

import numpy as np
import torch

from agent import DQNAgent
from config import (
    EPISODES,
    EPSILON_RECOVERY_BOOST,
    EPSILON_RECOVERY_DROP_RATIO,
    EPSILON_RECOVERY_ENABLED,
    EPSILON_RECOVERY_MAX,
    EPSILON_RECOVERY_WINDOW,
    MAX_STEPS_PER_EPISODE,
    MIN_REPLAY_SIZE,
    MODEL_FILE,
    MODELS_DIR,
    RESULTS_DIR,
    TRAIN_EVERY,
)
from environment import make_mario_env
from fsm_agent import FSMAgent


def set_seed(seed, env=None):
    if seed is None:
        return

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if env is not None:
        env.seed(seed)
        if hasattr(env.action_space, "seed"):
            env.action_space.seed(seed)


def build_metrics_path(output_dir, agent_name, seed, episodes):
    os.makedirs(output_dir, exist_ok=True)
    seed_text = str(seed) if seed is not None else "none"
    filename = f"{agent_name}_seed{seed_text}_episodes{episodes}.csv"
    return os.path.join(output_dir, filename)


def train(episodes=EPISODES, render=False, seed=None, agent_name="dqn",
          output_dir=RESULTS_DIR):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    env = make_mario_env(render=render)
    set_seed(seed, env)
    metrics_path = build_metrics_path(output_dir, agent_name, seed, episodes)

    if agent_name == "dqn":
        agent = DQNAgent(
            state_shape=env.observation_space.shape,
            num_actions=env.action_space.n,
        )
    else:
        agent = FSMAgent()

    global_env_steps = 0
    recent_max_x = deque(maxlen=EPSILON_RECOVERY_WINDOW)
    best_recent_avg_x = 0.0

    with open(metrics_path, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "episode",
            "reward",
            "raw_reward",
            "shaped_reward",
            "episode_duration",
            "steps",
            "completed",
            "died",
            "x_pos",
            "max_x_pos",
            "survival_time",
            "death_position",
            "avg_x_delta_last_50_steps",
            "epsilon",
        ])

        for episode in range(1, episodes + 1):
            state = env.reset()
            total_shaped_reward = 0.0
            total_raw_reward = 0.0
            steps = 0
            done = False
            info = {}

            while not done and steps < MAX_STEPS_PER_EPISODE:
                if agent_name == "dqn":
                    action = agent.select_action(state, training=True)
                else:
                    action = agent.select_action(state)

                next_state, reward, done, info = env.step(action)

                if agent_name == "dqn":
                    agent.store_transition(state, action, reward, next_state, done)
                    global_env_steps += 1

                    # Entrena con menor frecuencia para bajar correlacion entre
                    # updates consecutivos y estabilizar los targets del DQN.
                    if (
                        len(agent.replay_buffer) >= MIN_REPLAY_SIZE
                        and global_env_steps % TRAIN_EVERY == 0
                    ):
                        agent.train_step()

                state = next_state
                total_shaped_reward += reward
                total_raw_reward += float(info.get("raw_reward", reward))
                steps += 1

            completed = int(info.get("flag_get", False))
            died = int(info.get("died", False))
            x_pos = int(info.get("x_pos", 0))
            max_x_pos = int(info.get("max_x_pos", x_pos))
            survival_time = int(info.get("survival_time", steps))
            death_position = int(info.get("death_position", 0))
            avg_x_delta_last_50_steps = float(
                info.get("avg_x_delta_last_50_steps", 0.0)
            )

            if agent_name == "dqn":
                recent_max_x.append(max_x_pos)
                agent.decay_epsilon()

                if (
                    EPSILON_RECOVERY_ENABLED
                    and len(recent_max_x) == recent_max_x.maxlen
                ):
                    recent_avg_x = float(np.mean(recent_max_x))
                    if recent_avg_x > best_recent_avg_x:
                        best_recent_avg_x = recent_avg_x
                    elif (
                        best_recent_avg_x > 0.0
                        and recent_avg_x < best_recent_avg_x * EPSILON_RECOVERY_DROP_RATIO
                        and completed == 0
                    ):
                        agent.epsilon = min(
                            EPSILON_RECOVERY_MAX,
                            agent.epsilon + EPSILON_RECOVERY_BOOST,
                        )

                epsilon = round(agent.epsilon, 4)
            else:
                epsilon = 0.0

            writer.writerow([
                episode,
                round(total_shaped_reward, 2),
                round(total_raw_reward, 2),
                round(total_shaped_reward, 2),
                steps,
                steps,
                completed,
                died,
                x_pos,
                max_x_pos,
                survival_time,
                death_position,
                round(avg_x_delta_last_50_steps, 3),
                epsilon,
            ])
            file.flush()

            print(
                f"Episodio {episode}/{episodes} | "
                f"reward={total_shaped_reward:.2f} | raw={total_raw_reward:.2f} | "
                f"pasos={steps} | x={x_pos} | max_x={max_x_pos} | "
                f"avg_dx50={avg_x_delta_last_50_steps:.2f} | "
                f"completado={completed} | murio={died} | epsilon={epsilon:.4f}"
            )

            if agent_name == "dqn" and episode % 10 == 0:
                agent.save(MODEL_FILE)

    if agent_name == "dqn":
        agent.save(MODEL_FILE)
        print(f"Entrenamiento terminado. Modelo guardado en {MODEL_FILE}")
    else:
        print("Ejecucion FSM terminada. No se guarda modelo.")

    env.close()
    print(f"Metricas guardadas en {metrics_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrenar o evaluar agentes en Super Mario Bros")
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--agent", choices=["dqn", "fsm"], default="dqn")
    parser.add_argument("--output", default=RESULTS_DIR)
    args = parser.parse_args()

    train(
        episodes=args.episodes,
        render=args.render,
        seed=args.seed,
        agent_name=args.agent,
        output_dir=args.output,
    )
