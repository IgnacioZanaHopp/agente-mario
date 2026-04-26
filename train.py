import argparse
import csv
import os
import random
import time

import numpy as np
import torch

from agent import DQNAgent
from config import (
    DEVICE,
    EPISODES,
    MAX_STEPS_PER_EPISODE,
    MIN_REPLAY_SIZE,
    MODEL_FILE,
    MODELS_DIR,
    RESULTS_DIR,
    TRAIN_EVERY,
)
from environment import make_mario_env
from fsm_agent import FSMAgent


SUCCESS_BATCH_FRACTION = 0.20
SUCCESS_OVERSAMPLE_COPIES = 8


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


def format_duration(seconds):
    total_seconds = int(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def format_cuda_memory(num_bytes):
    return f"{num_bytes / (1024 ** 2):.2f} MB"


def print_cuda_startup_diagnostics(device, require_cuda=False):
    cuda_available = torch.cuda.is_available()
    print("Diagnostico CUDA inicial")
    print(f"- torch.__version__: {torch.__version__}")
    print(f"- torch.cuda.is_available(): {cuda_available}")

    if cuda_available:
        current_device = torch.cuda.current_device()
        print(f"- GPU: {torch.cuda.get_device_name(current_device)}")
        print(
            "- memoria GPU asignada: "
            f"{format_cuda_memory(torch.cuda.memory_allocated(current_device))}"
        )
        print(
            "- memoria GPU reservada: "
            f"{format_cuda_memory(torch.cuda.memory_reserved(current_device))}"
        )
    else:
        print("- GPU: no disponible")

    print(f"- device seleccionado: {device}")

    if require_cuda and not cuda_available:
        raise RuntimeError(
            "CUDA requerido, pero no está disponible. Revisa instalación de "
            "PyTorch con CUDA o el entorno virtual."
        )


def run_device_smoke_test(device, require_cuda=False):
    tensor = torch.ones((2, 2), device=device)
    result = tensor * 2.0
    print(f"Smoke test device tensor: {result.device}")

    if require_cuda and result.device.type != "cuda":
        raise RuntimeError(
            "CUDA requerido, pero el smoke test no se ejecuto en CUDA."
        )


def print_cuda_episode_diagnostics(agent, episode):
    device = getattr(agent, "device", torch.device(DEVICE))
    gpu_active = device.type == "cuda" and torch.cuda.is_available()
    print(f"Diagnostico GPU episodio {episode}")
    print(f"- device agente: {device}")
    print(f"- GPU activa: {'sí' if gpu_active else 'no'}")

    if gpu_active:
        current_device = torch.cuda.current_device()
        print(
            "- memoria GPU asignada: "
            f"{format_cuda_memory(torch.cuda.memory_allocated(current_device))}"
        )
        print(
            "- memoria GPU reservada: "
            f"{format_cuda_memory(torch.cuda.memory_reserved(current_device))}"
        )


class SuccessReplaySampler:
    """
    Mezcla muestras exitosas dentro del batch normal sin cambiar DQNAgent.

    El agente sigue llamando a replay_buffer.sample(batch_size), pero este
    wrapper inyecta un porcentaje fijo desde success_buffer cuando ya existe
    al menos una trayectoria completada.
    """

    def __init__(self, replay_buffer, success_fraction=SUCCESS_BATCH_FRACTION):
        self.replay_buffer = replay_buffer
        self.original_sample = replay_buffer.sample
        self.success_fraction = success_fraction
        self.success_buffer = []
        self.success_transitions = []
        self.success_transition_episode_by_key = {}
        self.success_episode_reuse_counts = {}
        self.success_sample_reuse_count = 0
        self.success_batches_with_success_count = 0
        self.last_batch_success_samples = 0

    def install(self):
        self.replay_buffer.sample = self.sample

    def add_success_episode(self, episode, transitions):
        if not transitions:
            return 0

        stored_transitions = list(transitions)
        self.success_buffer.append({
            "episode": episode,
            "transitions": stored_transitions,
        })
        self.success_episode_reuse_counts.setdefault(episode, 0)
        self.success_transitions.extend(
            (episode, transition) for transition in stored_transitions
        )
        for transition in stored_transitions:
            self.success_transition_episode_by_key[
                self._transition_key(transition)
            ] = episode
        return len(stored_transitions)

    def oversample_into_replay(self, transitions, copies=SUCCESS_OVERSAMPLE_COPIES):
        inserted = 0
        for _ in range(copies):
            for state, action, reward, next_state, done in transitions:
                self.replay_buffer.push(state, action, reward, next_state, done)
                inserted += 1
        return inserted

    def sample(self, batch_size):
        success_count = self._success_sample_count(batch_size)
        if success_count == 0:
            self.last_batch_success_samples = 0
            return self.original_sample(batch_size)

        main_count = batch_size - success_count
        main_batch = []
        if main_count > 0:
            main_batch = random.sample(self.replay_buffer.buffer, main_count)

        main_success_count = self._count_main_replay_successes(main_batch)

        success_choices = random.choices(self.success_transitions, k=success_count)
        success_batch = []
        for episode, transition in success_choices:
            self.success_episode_reuse_counts[episode] += 1
            success_batch.append(transition)

        batch = main_batch + success_batch
        random.shuffle(batch)

        batch_success_count = success_count + main_success_count
        self.last_batch_success_samples = batch_success_count
        self.success_sample_reuse_count += batch_success_count
        if batch_success_count > 0:
            self.success_batches_with_success_count += 1

        return self._to_tensors(batch)

    def _success_sample_count(self, batch_size):
        if not self.success_transitions:
            return 0

        success_count = int(round(batch_size * self.success_fraction))
        success_count = max(1, success_count)
        return min(batch_size, success_count)

    def _to_tensors(self, batch):
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.tensor(np.array(states), dtype=torch.float32),
            torch.tensor(actions, dtype=torch.long),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(np.array(next_states), dtype=torch.float32),
            torch.tensor(dones, dtype=torch.float32),
        )

    def _count_main_replay_successes(self, transitions):
        count = 0
        for transition in transitions:
            episode = self.success_transition_episode_by_key.get(
                self._transition_key(transition)
            )
            if episode is not None:
                self.success_episode_reuse_counts[episode] += 1
                count += 1
        return count

    def _transition_key(self, transition):
        state, action, reward, next_state, done = transition
        return (id(state), action, float(reward), id(next_state), bool(done))

    def latest_success_episode(self):
        if not self.success_buffer:
            return 0
        return self.success_buffer[-1]["episode"]

    def reuse_count_for_episode(self, episode):
        return self.success_episode_reuse_counts.get(episode, 0)


def train(episodes=EPISODES, render=False, seed=None, agent_name="dqn",
          output_dir=RESULTS_DIR, require_cuda=False):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    training_start_time = time.perf_counter()
    selected_device = torch.device(DEVICE)
    print_cuda_startup_diagnostics(selected_device, require_cuda=require_cuda)

    env = make_mario_env(render=render)
    set_seed(seed, env)
    metrics_path = build_metrics_path(output_dir, agent_name, seed, episodes)

    if agent_name == "dqn":
        agent = DQNAgent(
            state_shape=env.observation_space.shape,
            num_actions=env.action_space.n,
        )
        success_sampler = SuccessReplaySampler(agent.replay_buffer)
        success_sampler.install()
        selected_device = agent.device
    else:
        agent = FSMAgent()
        success_sampler = None

    run_device_smoke_test(selected_device, require_cuda=require_cuda)
    global_env_steps = 0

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
            "batch_included_success",
            "success_batches_in_episode",
            "success_samples_reused_episode",
            "success_samples_reused_total",
            "success_buffer_episodes",
            "success_buffer_transitions",
            "last_success_episode",
            "last_success_episode_reuse_count",
            "success_oversampled_transitions",
            "episode_duration_seconds",
            "elapsed_training_time_seconds",
        ])

        for episode in range(1, episodes + 1):
            episode_start_time = time.perf_counter()
            state = env.reset()
            total_shaped_reward = 0.0
            total_raw_reward = 0.0
            steps = 0
            done = False
            info = {}
            episode_transitions = []
            success_reuse_before = 0
            success_batches_before = 0

            if agent_name == "dqn":
                success_reuse_before = success_sampler.success_sample_reuse_count
                success_batches_before = (
                    success_sampler.success_batches_with_success_count
                )

            while not done and steps < MAX_STEPS_PER_EPISODE:
                if agent_name == "dqn":
                    action = agent.select_action(state, training=True)
                else:
                    action = agent.select_action(state)

                next_state, reward, done, info = env.step(action)

                if agent_name == "dqn":
                    transition = (state, action, reward, next_state, done)
                    agent.store_transition(*transition)
                    episode_transitions.append(transition)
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
            episode_end_time = time.perf_counter()
            episode_duration_seconds = episode_end_time - episode_start_time
            elapsed_training_time_seconds = episode_end_time - training_start_time
            success_oversampled_transitions = 0

            if agent_name == "dqn" and completed:
                saved_success_transitions = success_sampler.add_success_episode(
                    episode,
                    episode_transitions,
                )
                success_oversampled_transitions = (
                    success_sampler.oversample_into_replay(episode_transitions)
                )
                print(
                    f"Trayectoria exitosa guardada | episodio={episode} | "
                    f"transiciones={saved_success_transitions} | "
                    f"reinserciones={success_oversampled_transitions}"
                )

            if agent_name == "dqn":
                agent.decay_epsilon()
                epsilon = round(agent.epsilon, 4)
                success_samples_reused_episode = (
                    success_sampler.success_sample_reuse_count
                    - success_reuse_before
                )
                success_batches_in_episode = (
                    success_sampler.success_batches_with_success_count
                    - success_batches_before
                )
                batch_included_success = int(success_batches_in_episode > 0)
                success_buffer_episodes = len(success_sampler.success_buffer)
                success_buffer_transitions = len(success_sampler.success_transitions)
                last_success_episode = success_sampler.latest_success_episode()
                last_success_episode_reuse_count = (
                    success_sampler.reuse_count_for_episode(last_success_episode)
                )
            else:
                epsilon = 0.0
                batch_included_success = 0
                success_batches_in_episode = 0
                success_samples_reused_episode = 0
                success_buffer_episodes = 0
                success_buffer_transitions = 0
                last_success_episode = 0
                last_success_episode_reuse_count = 0

            if agent_name != "dqn":
                success_reused_total = 0
            else:
                success_reused_total = success_sampler.success_sample_reuse_count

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
                batch_included_success,
                success_batches_in_episode,
                success_samples_reused_episode,
                success_reused_total,
                success_buffer_episodes,
                success_buffer_transitions,
                last_success_episode,
                last_success_episode_reuse_count,
                success_oversampled_transitions,
                round(episode_duration_seconds, 3),
                round(elapsed_training_time_seconds, 3),
            ])
            file.flush()

            print(
                f"Episodio {episode}/{episodes} | "
                f"reward={total_shaped_reward:.2f} | raw={total_raw_reward:.2f} | "
                f"pasos={steps} | x={x_pos} | max_x={max_x_pos} | "
                f"avg_dx50={avg_x_delta_last_50_steps:.2f} | "
                f"completado={completed} | murio={died} | epsilon={epsilon:.4f} | "
                f"success_batches={success_batches_in_episode} | "
                f"success_reuse_ep={success_samples_reused_episode} | "
                f"success_buffer={success_buffer_episodes}/{success_buffer_transitions} | "
                f"tiempo_ep={episode_duration_seconds:.2f}s | "
                f"tiempo_total={format_duration(elapsed_training_time_seconds)}"
            )

            if agent_name == "dqn" and episode % 10 == 0:
                print_cuda_episode_diagnostics(agent, episode)
                agent.save(MODEL_FILE)

    if agent_name == "dqn":
        agent.save(MODEL_FILE)
        print(f"Entrenamiento terminado. Modelo guardado en {MODEL_FILE}")
    else:
        print("Ejecucion FSM terminada. No se guarda modelo.")

    env.close()
    total_training_time_seconds = time.perf_counter() - training_start_time
    print(
        "Tiempo total de entrenamiento: "
        f"{format_duration(total_training_time_seconds)} "
        f"({total_training_time_seconds:.2f}s)"
    )
    print(f"Metricas guardadas en {metrics_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrenar o evaluar agentes en Super Mario Bros")
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--agent", choices=["dqn", "fsm"], default="dqn")
    parser.add_argument("--output", default=RESULTS_DIR)
    parser.add_argument("--require_cuda", action="store_true")
    args = parser.parse_args()

    train(
        episodes=args.episodes,
        render=args.render,
        seed=args.seed,
        agent_name=args.agent,
        output_dir=args.output,
        require_cuda=args.require_cuda,
    )
