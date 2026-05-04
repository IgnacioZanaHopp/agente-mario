import argparse
import csv
import random
from pathlib import Path


EVAL_ENV_NAME = "SuperMarioBros-1-2-v0"
CSV_COLUMNS = ["episode", "completion_rate", "max_x", "steps"]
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


def load_weights(agent, model_path):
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
    agent.epsilon = 0.0
    agent.epsilon_min = 0.0


def make_eval_env():
    environment.ENV_NAME = EVAL_ENV_NAME
    return make_mario_env(render=False)


def evaluate(model_path, episodes, output, seed=None):
    load_runtime_dependencies()
    set_seed(seed)

    env = make_eval_env()
    set_seed(seed, env)

    agent = DQNAgent(
        state_shape=env.observation_space.shape,
        num_actions=env.action_space.n,
    )
    load_weights(agent, model_path)

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with output_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
            writer.writeheader()

            for episode in range(1, episodes + 1):
                state = env.reset()
                done = False
                steps = 0
                completion_rate = 0
                max_x = 0

                while not done and steps < MAX_STEPS_PER_EPISODE:
                    agent.epsilon = 0.0
                    action = agent.select_action(state, training=False)
                    state, _reward, done, info = env.step(action)
                    steps += 1
                    completion_rate = int(info.get("flag_get", False))
                    max_x = int(info.get("max_x_pos", info.get("x_pos", 0)))

                writer.writerow(
                    {
                        "episode": episode,
                        "completion_rate": completion_rate,
                        "max_x": max_x,
                        "steps": steps,
                    }
                )
                csv_file.flush()
    finally:
        env.close()

    print(f"Evaluacion terminada en {EVAL_ENV_NAME}")
    print(f"Modelo: {model_path}")
    print(f"CSV guardado en: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluacion zero-shot de DQN en SuperMarioBros-1-2-v0"
    )
    parser.add_argument("--model_path", required=True, help="Ruta al archivo .pt")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--output", default="results_eval_1_2.csv")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.episodes <= 0:
        raise SystemExit("--episodes debe ser mayor que 0")

    evaluate(
        model_path=args.model_path,
        episodes=args.episodes,
        output=args.output,
        seed=args.seed,
    )
