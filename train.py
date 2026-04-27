import argparse
import csv
import os
import random
import time

import numpy as np
import torch

from agent import DQNAgent
from config import (
    BEST_COMPLETED_MODEL_FILE,
    BEST_MAX_X_MODEL_FILE,
    BEST_REWARD_MODEL_FILE,
    CHECKPOINT_BATCH_FRACTION_WITH_SUCCESS,
    CHECKPOINT_BATCH_FRACTION_WITHOUT_SUCCESS,
    CHECKPOINT_HIGH_X_POS,
    CHECKPOINT_LOW_PROGRESS_MAX_X_POS,
    CHECKPOINT_LOW_PROGRESS_SURVIVAL_STEPS,
    CHECKPOINT_MAX_STAGNATION_STEPS,
    CHECKPOINT_MIN_X_POS,
    CHECKPOINT_REPLAY_MAX_EPISODES,
    COMPLETED_MODEL_TEMPLATE,
    DEVICE,
    DEFAULT_SEED,
    EPISODES,
    MAX_STEPS_PER_EPISODE,
    MIN_REPLAY_SIZE,
    MODEL_FILE,
    MODEL_CHECKPOINT_EVERY,
    MODELS_DIR,
    PERIODIC_MODEL_TEMPLATE,
    REQUIRE_CUDA_BY_DEFAULT,
    RESULTS_DIR,
    SUCCESS_BATCH_FRACTION,
    SUCCESS_OVERSAMPLE_COPIES,
    TRAIN_EVERY,
    TRAINING_VERSION,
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
    Mezcla replay normal, checkpoint replay y success replay sin cambiar DQNAgent.

    El agente sigue llamando a replay_buffer.sample(batch_size). Este wrapper
    decide si una parte del batch viene de trayectorias prometedoras o exitosas.
    """

    def __init__(
        self,
        replay_buffer,
        success_fraction=SUCCESS_BATCH_FRACTION,
        checkpoint_fraction_with_success=CHECKPOINT_BATCH_FRACTION_WITH_SUCCESS,
        checkpoint_fraction_without_success=(
            CHECKPOINT_BATCH_FRACTION_WITHOUT_SUCCESS
        ),
        max_checkpoint_episodes=CHECKPOINT_REPLAY_MAX_EPISODES,
    ):
        self.replay_buffer = replay_buffer
        self.original_sample = replay_buffer.sample
        self.success_fraction = success_fraction
        self.checkpoint_fraction_with_success = checkpoint_fraction_with_success
        self.checkpoint_fraction_without_success = (
            checkpoint_fraction_without_success
        )
        self.max_checkpoint_episodes = max_checkpoint_episodes

        self.success_buffer = []
        self.success_transitions = []
        self.success_transition_episode_by_key = {}
        self.success_episode_reuse_counts = {}
        self.success_sample_reuse_count = 0
        self.success_batches_with_success_count = 0
        self.last_batch_success_samples = 0

        self.checkpoint_replay_buffer = []
        self.checkpoint_transitions = []
        self.checkpoint_transition_episode_by_key = {}
        self.checkpoint_episode_reuse_counts = {}
        self.checkpoint_sample_reuse_count = 0
        self.checkpoint_batches_with_checkpoint_count = 0
        self.last_batch_checkpoint_samples = 0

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

    def add_checkpoint_episode(self, episode, transitions, max_x_pos):
        if not transitions:
            return 0

        self.checkpoint_replay_buffer.append({
            "episode": episode,
            "max_x_pos": max_x_pos,
            "transitions": list(transitions),
        })
        self.checkpoint_episode_reuse_counts.setdefault(episode, 0)

        while len(self.checkpoint_replay_buffer) > self.max_checkpoint_episodes:
            self.checkpoint_replay_buffer.pop(0)

        self._rebuild_checkpoint_index()
        return len(transitions)

    def oversample_into_replay(self, transitions, copies=SUCCESS_OVERSAMPLE_COPIES):
        inserted = 0
        for _ in range(copies):
            for state, action, reward, next_state, done in transitions:
                self.replay_buffer.push(state, action, reward, next_state, done)
                inserted += 1
        return inserted

    def sample(self, batch_size):
        success_count, checkpoint_count = self._priority_sample_counts(batch_size)
        if success_count == 0 and checkpoint_count == 0:
            self.last_batch_success_samples = 0
            self.last_batch_checkpoint_samples = 0
            return self.original_sample(batch_size)

        main_count = batch_size - success_count - checkpoint_count
        main_batch = []
        if main_count > 0:
            main_batch = random.sample(self.replay_buffer.buffer, main_count)

        main_success_count = self._count_successes_in_main_replay(main_batch)
        main_checkpoint_count = self._count_checkpoints_in_main_replay(main_batch)
        success_batch = self._sample_success_transitions(success_count)
        checkpoint_batch = self._sample_checkpoint_transitions(checkpoint_count)

        batch = main_batch + checkpoint_batch + success_batch
        random.shuffle(batch)

        batch_success_count = success_count + main_success_count
        batch_checkpoint_count = checkpoint_count + main_checkpoint_count
        self.last_batch_success_samples = batch_success_count
        self.last_batch_checkpoint_samples = batch_checkpoint_count
        self.success_sample_reuse_count += batch_success_count
        self.checkpoint_sample_reuse_count += batch_checkpoint_count

        if batch_success_count > 0:
            self.success_batches_with_success_count += 1
        if batch_checkpoint_count > 0:
            self.checkpoint_batches_with_checkpoint_count += 1

        return self._to_tensors(batch)

    def _priority_sample_counts(self, batch_size):
        success_count = 0
        checkpoint_count = 0

        if self.success_transitions:
            success_count = max(1, int(round(batch_size * self.success_fraction)))

        if self.checkpoint_transitions:
            checkpoint_fraction = self.checkpoint_fraction_without_success
            if success_count > 0:
                checkpoint_fraction = self.checkpoint_fraction_with_success
            checkpoint_count = max(1, int(round(batch_size * checkpoint_fraction)))

        if success_count + checkpoint_count > batch_size:
            overflow = success_count + checkpoint_count - batch_size
            checkpoint_reduction = min(checkpoint_count, overflow)
            checkpoint_count -= checkpoint_reduction
            overflow -= checkpoint_reduction
            success_count = max(0, success_count - overflow)

        return success_count, checkpoint_count

    def _sample_success_transitions(self, sample_count):
        if sample_count <= 0:
            return []

        choices = random.choices(self.success_transitions, k=sample_count)
        batch = []
        for episode, transition in choices:
            self.success_episode_reuse_counts[episode] += 1
            batch.append(transition)
        return batch

    def _sample_checkpoint_transitions(self, sample_count):
        if sample_count <= 0:
            return []

        choices = random.choices(self.checkpoint_transitions, k=sample_count)
        batch = []
        for episode, _max_x_pos, transition in choices:
            self.checkpoint_episode_reuse_counts[episode] += 1
            batch.append(transition)
        return batch

    def _to_tensors(self, batch):
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.tensor(np.array(states), dtype=torch.float32),
            torch.tensor(actions, dtype=torch.long),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(np.array(next_states), dtype=torch.float32),
            torch.tensor(dones, dtype=torch.float32),
        )

    def _count_successes_in_main_replay(self, transitions):
        count = 0
        for transition in transitions:
            episode = self.success_transition_episode_by_key.get(
                self._transition_key(transition)
            )
            if episode is not None:
                self.success_episode_reuse_counts[episode] += 1
                count += 1
        return count

    def _count_checkpoints_in_main_replay(self, transitions):
        count = 0
        for transition in transitions:
            episode = self.checkpoint_transition_episode_by_key.get(
                self._transition_key(transition)
            )
            if episode is not None:
                self.checkpoint_episode_reuse_counts[episode] += 1
                count += 1
        return count

    def _rebuild_checkpoint_index(self):
        self.checkpoint_transitions = []
        self.checkpoint_transition_episode_by_key = {}

        for episode_data in self.checkpoint_replay_buffer:
            episode = episode_data["episode"]
            max_x_pos = episode_data["max_x_pos"]
            for transition in episode_data["transitions"]:
                self.checkpoint_transitions.append(
                    (episode, max_x_pos, transition)
                )
                self.checkpoint_transition_episode_by_key[
                    self._transition_key(transition)
                ] = episode

    def _transition_key(self, transition):
        state, action, reward, next_state, done = transition
        return (id(state), action, float(reward), id(next_state), bool(done))

    def latest_success_episode(self):
        if not self.success_buffer:
            return 0
        return self.success_buffer[-1]["episode"]

    def reuse_count_for_episode(self, episode):
        return self.success_episode_reuse_counts.get(episode, 0)

    def latest_checkpoint_episode(self):
        if not self.checkpoint_replay_buffer:
            return 0
        return self.checkpoint_replay_buffer[-1]["episode"]

    def latest_checkpoint_max_x_pos(self):
        if not self.checkpoint_replay_buffer:
            return 0
        return self.checkpoint_replay_buffer[-1]["max_x_pos"]


def should_store_checkpoint_episode(
    completed,
    max_x_pos,
    total_shaped_reward,
    avg_x_delta_last_50_steps,
    survival_time,
    stagnation_steps,
):
    if avg_x_delta_last_50_steps <= 0:
        return False

    low_progress_survival = (
        survival_time >= CHECKPOINT_LOW_PROGRESS_SURVIVAL_STEPS
        and max_x_pos < CHECKPOINT_LOW_PROGRESS_MAX_X_POS
    )
    if low_progress_survival:
        return False

    if not completed and stagnation_steps >= CHECKPOINT_MAX_STAGNATION_STEPS:
        return False

    return (
        bool(completed)
        or (max_x_pos >= CHECKPOINT_MIN_X_POS and total_shaped_reward > 0)
        or max_x_pos >= CHECKPOINT_HIGH_X_POS
    )


def maybe_save_best_models(
    agent,
    episode,
    completed,
    max_x_pos,
    total_shaped_reward,
    best_metrics,
):
    if max_x_pos > best_metrics["max_x_pos"]:
        best_metrics["max_x_pos"] = max_x_pos
        agent.save(BEST_MAX_X_MODEL_FILE)
        print(
            f"Checkpoint best max_x | episodio={episode} | "
            f"max_x={max_x_pos} | archivo={BEST_MAX_X_MODEL_FILE}"
        )

    if total_shaped_reward > best_metrics["shaped_reward"]:
        best_metrics["shaped_reward"] = total_shaped_reward
        agent.save(BEST_REWARD_MODEL_FILE)
        print(
            f"Nuevo best shaped_reward | episodio={episode} | "
            f"reward={total_shaped_reward:.2f} | archivo={BEST_REWARD_MODEL_FILE}"
        )

    if completed:
        completed_checkpoint_path = COMPLETED_MODEL_TEMPLATE.format(episode=episode)
        agent.save(completed_checkpoint_path)
        print(
            f"Checkpoint completed | episodio={episode} | "
            f"archivo={completed_checkpoint_path}"
        )

        if total_shaped_reward > best_metrics["completed_reward"]:
            best_metrics["completed_reward"] = total_shaped_reward
            agent.save(BEST_COMPLETED_MODEL_FILE)
            print(
                f"Nuevo best completed | episodio={episode} | "
                f"reward={total_shaped_reward:.2f} | "
                f"archivo={BEST_COMPLETED_MODEL_FILE}"
            )


def print_episode_block_summary(start_episode, end_episode, deaths, completions,
                                completed_episodes):
    print(f"===== RESUMEN EPISODIOS {start_episode}-{end_episode} =====")
    print(f"Muertes: {deaths}")
    print(f"Completados: {completions}")
    print(f"Episodios completados: {completed_episodes}")
    print("====================================")


def train(
    episodes=EPISODES,
    render=False,
    seed=DEFAULT_SEED,
    agent_name="dqn",
    output_dir=RESULTS_DIR,
    require_cuda=REQUIRE_CUDA_BY_DEFAULT,
):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    training_start_time = time.perf_counter()
    selected_device = torch.device(DEVICE)
    print(f"Entrenamiento {TRAINING_VERSION}")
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
    best_metrics = {
        "max_x_pos": -1,
        "shaped_reward": float("-inf"),
        "completed_reward": float("-inf"),
    }
    block_start_episode = 1
    block_deaths = 0
    block_completions = 0
    block_completed_episodes = []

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
            "batch_included_checkpoint",
            "checkpoint_batches_in_episode",
            "checkpoint_samples_reused_episode",
            "checkpoint_samples_reused_total",
            "checkpoint_buffer_episodes",
            "checkpoint_buffer_transitions",
            "last_checkpoint_episode",
            "last_checkpoint_max_x_pos",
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
            checkpoint_reuse_before = 0
            checkpoint_batches_before = 0

            if agent_name == "dqn":
                success_reuse_before = success_sampler.success_sample_reuse_count
                success_batches_before = (
                    success_sampler.success_batches_with_success_count
                )
                checkpoint_reuse_before = (
                    success_sampler.checkpoint_sample_reuse_count
                )
                checkpoint_batches_before = (
                    success_sampler.checkpoint_batches_with_checkpoint_count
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
            block_deaths += died
            block_completions += completed
            if completed:
                block_completed_episodes.append(episode)

            x_pos = int(info.get("x_pos", info.get("x_position", 0)))
            max_x_pos = int(info.get("max_x_pos", x_pos))
            survival_time = int(info.get("survival_time", steps))
            death_position = int(info.get("death_position", 0))
            avg_x_delta_last_50_steps = float(
                info.get("avg_x_delta_last_50_steps", 0.0)
            )
            stagnation_steps = int(info.get("stagnation_steps", 0))
            episode_end_time = time.perf_counter()
            episode_duration_seconds = episode_end_time - episode_start_time
            elapsed_training_time_seconds = episode_end_time - training_start_time
            success_oversampled_transitions = 0
            checkpoint_saved_transitions = 0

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

            if agent_name == "dqn" and should_store_checkpoint_episode(
                completed=completed,
                max_x_pos=max_x_pos,
                total_shaped_reward=total_shaped_reward,
                avg_x_delta_last_50_steps=avg_x_delta_last_50_steps,
                survival_time=survival_time,
                stagnation_steps=stagnation_steps,
            ):
                checkpoint_saved_transitions = (
                    success_sampler.add_checkpoint_episode(
                        episode,
                        episode_transitions,
                        max_x_pos,
                    )
                )
                print(
                    f"Checkpoint replay guardado | episodio={episode} | "
                    f"max_x={max_x_pos} | "
                    f"transiciones={checkpoint_saved_transitions}"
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
                checkpoint_samples_reused_episode = (
                    success_sampler.checkpoint_sample_reuse_count
                    - checkpoint_reuse_before
                )
                checkpoint_batches_in_episode = (
                    success_sampler.checkpoint_batches_with_checkpoint_count
                    - checkpoint_batches_before
                )
                batch_included_checkpoint = int(checkpoint_batches_in_episode > 0)
                checkpoint_buffer_episodes = len(
                    success_sampler.checkpoint_replay_buffer
                )
                checkpoint_buffer_transitions = len(
                    success_sampler.checkpoint_transitions
                )
                last_checkpoint_episode = (
                    success_sampler.latest_checkpoint_episode()
                )
                last_checkpoint_max_x_pos = (
                    success_sampler.latest_checkpoint_max_x_pos()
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
                batch_included_checkpoint = 0
                checkpoint_batches_in_episode = 0
                checkpoint_samples_reused_episode = 0
                checkpoint_buffer_episodes = 0
                checkpoint_buffer_transitions = 0
                last_checkpoint_episode = 0
                last_checkpoint_max_x_pos = 0

            if agent_name != "dqn":
                success_reused_total = 0
                checkpoint_reused_total = 0
            else:
                success_reused_total = success_sampler.success_sample_reuse_count
                checkpoint_reused_total = (
                    success_sampler.checkpoint_sample_reuse_count
                )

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
                batch_included_checkpoint,
                checkpoint_batches_in_episode,
                checkpoint_samples_reused_episode,
                checkpoint_reused_total,
                checkpoint_buffer_episodes,
                checkpoint_buffer_transitions,
                last_checkpoint_episode,
                last_checkpoint_max_x_pos,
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
                f"checkpoint_batches={checkpoint_batches_in_episode} | "
                f"checkpoint_reuse_ep={checkpoint_samples_reused_episode} | "
                f"checkpoint_buffer={checkpoint_buffer_episodes}/{checkpoint_buffer_transitions} | "
                f"tiempo_ep={episode_duration_seconds:.2f}s | "
                f"tiempo_total={format_duration(elapsed_training_time_seconds)}"
            )

            if agent_name == "dqn":
                maybe_save_best_models(
                    agent=agent,
                    episode=episode,
                    completed=completed,
                    max_x_pos=max_x_pos,
                    total_shaped_reward=total_shaped_reward,
                    best_metrics=best_metrics,
                )

                if (
                    MODEL_CHECKPOINT_EVERY > 0
                    and episode % MODEL_CHECKPOINT_EVERY == 0
                ):
                    checkpoint_path = PERIODIC_MODEL_TEMPLATE.format(
                        episode=episode
                    )
                    agent.save(checkpoint_path)
                    print(f"Checkpoint periodico guardado en {checkpoint_path}")

            if agent_name == "dqn" and episode % 10 == 0:
                print_cuda_episode_diagnostics(agent, episode)
                agent.save(MODEL_FILE)

            if episode % 1000 == 0:
                print_episode_block_summary(
                    block_start_episode,
                    episode,
                    block_deaths,
                    block_completions,
                    block_completed_episodes,
                )
                block_start_episode = episode + 1
                block_deaths = 0
                block_completions = 0
                block_completed_episodes = []

        if block_start_episode <= episodes:
            print_episode_block_summary(
                block_start_episode,
                episodes,
                block_deaths,
                block_completions,
                block_completed_episodes,
            )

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
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--agent", choices=["dqn", "fsm"], default="dqn")
    parser.add_argument("--output", type=str, default="results_v8")
    parser.add_argument(
        "--require_cuda",
        action="store_true",
        default=REQUIRE_CUDA_BY_DEFAULT,
    )
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)

    train(
        episodes=args.episodes,
        render=args.render,
        seed=args.seed,
        agent_name=args.agent,
        output_dir=args.output,
        require_cuda=args.require_cuda,
    )
