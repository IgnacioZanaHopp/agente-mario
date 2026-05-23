import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch

import environment
from agent import DQNAgent
from config import MAX_STEPS_PER_EPISODE
from environment import make_mario_env


OUTPUT_COLUMNS = [
    "env_name",
    "seed",
    "checkpoint_path",
    "checkpoint_name",
    "eval_episodes",
    "epsilon",
    "completion_rate",
    "completed_count",
    "avg_reward",
    "avg_steps",
    "avg_x_pos",
    "max_x_pos",
    "death_rate",
]


def set_seed(seed, env=None):
    if seed is None:
        return

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if env is not None:
        if hasattr(env, "seed"):
            env.seed(seed)
        if hasattr(env.action_space, "seed"):
            env.action_space.seed(seed)
        if hasattr(env.observation_space, "seed"):
            env.observation_space.seed(seed)


def load_checkpoint(agent, checkpoint_path, epsilon):
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=agent.device,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=agent.device)

    if not isinstance(checkpoint, dict):
        raise ValueError(f"Checkpoint invalido: {checkpoint_path}")

    if "policy_net" in checkpoint:
        policy_state = checkpoint["policy_net"]
        target_state = checkpoint.get("target_net", policy_state)
    else:
        policy_state = checkpoint.get("state_dict", checkpoint)
        target_state = policy_state

    agent.policy_net.load_state_dict(policy_state)
    agent.target_net.load_state_dict(target_state)
    agent.policy_net.eval()
    agent.target_net.eval()
    agent.epsilon = epsilon
    agent.epsilon_min = epsilon


def evaluate_one_checkpoint(checkpoint_path, env_name, seed, episodes, epsilon):
    environment.ENV_NAME = env_name
    env = make_mario_env(render=False)
    set_seed(seed, env)

    agent = DQNAgent(
        state_shape=env.observation_space.shape,
        num_actions=env.action_space.n,
    )
    load_checkpoint(agent, checkpoint_path, epsilon)

    completed_count = 0
    death_count = 0
    total_reward = 0.0
    total_steps = 0
    total_x_pos = 0
    best_x_pos = 0

    try:
        for episode in range(1, episodes + 1):
            if seed is not None:
                set_seed((int(seed) * 100_000) + episode, env)

            state = env.reset()
            done = False
            steps = 0
            episode_reward = 0.0
            info = {}

            while not done and steps < MAX_STEPS_PER_EPISODE:
                agent.epsilon = epsilon
                action = agent.select_action(state, training=epsilon > 0.0)
                state, reward, done, info = env.step(action)
                episode_reward += reward
                steps += 1

            completed = int(info.get("flag_get", False))
            died = int(info.get("died", False))
            x_pos = int(info.get("x_pos", info.get("x_position", 0)))
            max_x_pos = int(info.get("max_x_pos", x_pos))

            completed_count += completed
            death_count += died
            total_reward += episode_reward
            total_steps += steps
            total_x_pos += x_pos
            best_x_pos = max(best_x_pos, max_x_pos)
    finally:
        env.close()

    return {
        "env_name": env_name,
        "seed": seed if seed is not None else "",
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_name": checkpoint_path.name,
        "eval_episodes": episodes,
        "epsilon": epsilon,
        "completion_rate": completed_count / episodes if episodes else 0.0,
        "completed_count": completed_count,
        "avg_reward": total_reward / episodes if episodes else 0.0,
        "avg_steps": total_steps / episodes if episodes else 0.0,
        "avg_x_pos": total_x_pos / episodes if episodes else 0.0,
        "max_x_pos": best_x_pos,
        "death_rate": death_count / episodes if episodes else 0.0,
    }


def result_sort_key(row):
    completion_rate = float(row["completion_rate"])
    avg_x_pos = float(row["avg_x_pos"])
    avg_steps = float(row["avg_steps"])
    avg_reward = float(row["avg_reward"])
    steps_key = -avg_steps if completion_rate > 0.0 else 0.0
    return (completion_rate, avg_x_pos, steps_key, avg_reward)


def write_results(rows, output_csv):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluar checkpoints DQN actuales")
    parser.add_argument("--env_name", required=True)
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--epsilon", type=float, default=0.0)
    parser.add_argument("--output_csv", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.episodes <= 0:
        raise SystemExit("--episodes debe ser mayor que 0")
    if not 0.0 <= args.epsilon <= 1.0:
        raise SystemExit("--epsilon debe estar entre 0.0 y 1.0")

    model_dir = Path(args.model_dir)
    checkpoints = sorted(model_dir.rglob("*.pth"))
    if not checkpoints:
        raise SystemExit(f"No se encontraron checkpoints .pth en {model_dir}")

    output_csv = (
        Path(args.output_csv)
        if args.output_csv
        else Path(args.results_dir) / "checkpoint_evaluation.csv"
    )

    rows = []
    for checkpoint_path in checkpoints:
        print(f"Evaluando checkpoint: {checkpoint_path}")
        try:
            rows.append(
                evaluate_one_checkpoint(
                    checkpoint_path=checkpoint_path,
                    env_name=args.env_name,
                    seed=args.seed,
                    episodes=args.episodes,
                    epsilon=args.epsilon,
                )
            )
        except Exception as exc:
            print(f"WARNING: fallo evaluando {checkpoint_path}: {exc}")

    if not rows:
        raise SystemExit("Ningun checkpoint pudo evaluarse correctamente")

    rows = sorted(rows, key=result_sort_key, reverse=True)
    write_results(rows, output_csv)

    best = rows[0]
    print("Mejor checkpoint:")
    print(f"- checkpoint: {best['checkpoint_path']}")
    print(f"- completion_rate: {float(best['completion_rate']):.4f}")
    print(f"- avg_x_pos: {float(best['avg_x_pos']):.2f}")
    print(f"- avg_reward: {float(best['avg_reward']):.2f}")
    print(f"- CSV: {output_csv}")


if __name__ == "__main__":
    main()
