import argparse
import csv
import random
from pathlib import Path


EVAL_ENV_NAME = "SuperMarioBros-1-2-v0"
CSV_COLUMNS = ["episode", "seed", "completion_rate", "max_x", "steps"]
np = None
torch = None
environment = None
DQNAgent = None
make_mario_env = None
MAX_STEPS_PER_EPISODE = None


def load_runtime_dependencies():
    global np, torch, environment, DQNAgent, make_mario_env, MAX_STEPS_PER_EPISODE

    if torch is not None:
        return

    import numpy as np_module
    import torch as torch_module
    import environment as environment_module
    from agent import DQNAgent as DQNAgentClass
    from config import MAX_STEPS_PER_EPISODE as max_steps
    from environment import make_mario_env as make_mario_env_function

    np = np_module
    torch = torch_module
    environment = environment_module
    DQNAgent = DQNAgentClass
    make_mario_env = make_mario_env_function
    MAX_STEPS_PER_EPISODE = max_steps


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


def parse_seed_list(seed_text):
    if not seed_text:
        return []
    return [int(seed.strip()) for seed in seed_text.split(",") if seed.strip()]


def load_weights(agent, model_path, epsilon):
    try:
        checkpoint = torch.load(
            model_path,
            map_location=agent.device,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(model_path, map_location=agent.device)

    if not isinstance(checkpoint, dict):
        raise ValueError("El archivo de modelo debe contener un state_dict o checkpoint.")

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


def make_eval_env():
    environment.ENV_NAME = EVAL_ENV_NAME
    return make_mario_env(render=False)


def evaluate(
    model_path,
    episodes,
    output,
    seed=None,
    seeds=None,
    random_start_max=5,
    epsilon=0.05,
):
    load_runtime_dependencies()
    eval_seeds = list(seeds or [])
    if not eval_seeds:
        eval_seeds = [seed]

    env = make_eval_env()
    set_seed(eval_seeds[0], env)

    agent = DQNAgent(
        state_shape=env.observation_space.shape,
        num_actions=env.action_space.n,
    )
    load_weights(agent, model_path, epsilon)

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with output_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
            writer.writeheader()

            for eval_seed in eval_seeds:
                rng = random.Random(eval_seed if eval_seed is not None else 0)

                for episode in range(1, episodes + 1):
                    if eval_seed is not None:
                        set_seed((eval_seed * 100_000) + episode, env)

                    state = env.reset()
                    done = False
                    steps = 0
                    completion_rate = 0
                    max_x = 0
                    random_start_steps = (
                        rng.randint(0, random_start_max)
                        if random_start_max > 0
                        else 0
                    )

                    for _ in range(random_start_steps):
                        if done or steps >= MAX_STEPS_PER_EPISODE:
                            break
                        state, _reward, done, info = env.step(0)
                        steps += 1
                        completion_rate = int(info.get("flag_get", False))
                        max_x = int(info.get("max_x_pos", info.get("x_pos", 0)))

                    while not done and steps < MAX_STEPS_PER_EPISODE:
                        agent.epsilon = epsilon
                        action = agent.select_action(state, training=epsilon > 0.0)
                        state, _reward, done, info = env.step(action)
                        steps += 1
                        completion_rate = int(info.get("flag_get", False))
                        max_x = int(info.get("max_x_pos", info.get("x_pos", 0)))

                    writer.writerow(
                        {
                            "episode": episode,
                            "seed": eval_seed if eval_seed is not None else "",
                            "completion_rate": completion_rate,
                            "max_x": max_x,
                            "steps": steps,
                        }
                    )
                    csv_file.flush()
    finally:
        env.close()

    print(f"Evaluación terminada en {EVAL_ENV_NAME}")
    print(f"Modelo: {model_path}")
    print(f"Épsilon de evaluación: {epsilon}")
    print(f"CSV guardado en: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluación de DQN sin entrenamiento adicional en SuperMarioBros-1-2-v0"
    )
    parser.add_argument("--model_path", required=True, help="Ruta al archivo .pt")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--output", default="results_eval_1_2.csv")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--seeds", type=str, default=None)
    parser.add_argument("--random_start_max", type=int, default=5)
    parser.add_argument("--epsilon", type=float, default=0.05)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.episodes <= 0:
        raise SystemExit("--episodes debe ser mayor que 0")
    if args.epsilon < 0.0 or args.epsilon > 1.0:
        raise SystemExit("--epsilon debe estar entre 0.0 y 1.0")

    evaluate(
        model_path=args.model_path,
        episodes=args.episodes,
        output=args.output,
        seed=args.seed,
        seeds=parse_seed_list(args.seeds),
        random_start_max=args.random_start_max,
        epsilon=args.epsilon,
    )
