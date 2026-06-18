import argparse
import csv
import json
import os
import random
import time
from collections import deque
from datetime import datetime, timezone

import numpy as np
import torch

import config as config_module
from agent import DQNAgent
from config import (
    BEST_COMPLETED_MODEL_FILE,
    BEST_EVAL_MODEL_TEMPLATE,
    BEST_MAX_X_MODEL_FILE,
    BEST_REWARD_MODEL_FILE,
    COMPLETED_CHECKPOINT_EVERY,
    COMPLETED_MODEL_TEMPLATE,
    CURRICULUM_ENABLED,
    CURRICULUM_PHASE1_X_TARGET,
    CURRICULUM_SWITCH_AVG_MAX_X,
    DEVICE,
    DEFAULT_SEED,
    DEFAULT_SEEDS,
    EPISODES,
    EVALUATION_EPISODES,
    EVALUATION_EVERY,
    EVALUATION_RANDOM_START_MAX,
    MAX_STEPS_PER_EPISODE,
    MIN_REPLAY_SIZE,
    MODEL_CHECKPOINT_EVERY,
    MODEL_FILE,
    MODEL_OUTPUT_DIR,
    MODELS_DIR,
    PERIODIC_MODEL_TEMPLATE,
    REQUIRE_CUDA_BY_DEFAULT,
    RESULTS_DIR,
    ROLLING_METRICS_WINDOW,
    RUN_NAME,
    SAVE_COMPLETED_CHECKPOINTS,
    STAGNATION_AVG_X_DELTA_THRESHOLD,
    STAGNATION_MIN_STEPS,
    STAGNATION_PENALTY,
    SUCCESS_LAST_TRANSITION_BOOST,
    SUCCESS_REPLAY_MAX_RATIO,
    SUCCESS_REPLAY_REPEAT,
    TRAIN_DEATH_PENALTY,
    TRAIN_EVERY,
    TRAINING_VERSION,
    WORLD_NAME,
)
from environment import make_mario_env
from fsm_agent import FSMAgent


def set_seed(seed, env=None):
    if seed is None:
        return

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if env is not None:
        if hasattr(env, "seed"):
            env.seed(seed)
        if hasattr(env.action_space, "seed"):
            env.action_space.seed(seed)
        if hasattr(env.observation_space, "seed"):
            env.observation_space.seed(seed)


def build_metrics_path(output_dir, agent_name, seed, episodes):
    os.makedirs(output_dir, exist_ok=True)
    seed_text = str(seed) if seed is not None else "none"
    filename = f"{agent_name}_seed{seed_text}_episodes{episodes}.csv"
    return os.path.join(output_dir, filename)


def build_evaluation_path(output_dir, agent_name, seed, episodes):
    os.makedirs(output_dir, exist_ok=True)
    seed_text = str(seed) if seed is not None else "none"
    filename = f"{agent_name}_seed{seed_text}_episodes{episodes}_eval.csv"
    return os.path.join(output_dir, filename)


def ensure_new_file(path):
    if os.path.exists(path):
        raise FileExistsError(
            f"No se sobrescribe archivo existente: {path}. "
            "Usa un results_dir nuevo con version/mundo/seed/timestamp."
        )


def ensure_model_dir_is_new(model_output_dir):
    if not os.path.isdir(model_output_dir):
        return
    existing_checkpoints = [
        name for name in os.listdir(model_output_dir) if name.lower().endswith(".pth")
    ]
    if existing_checkpoints:
        raise FileExistsError(
            f"No se sobrescribe directorio de modelos con .pth existentes: "
            f"{model_output_dir}. Usa DQN_MODEL_OUTPUT_DIR nuevo."
        )


def load_resume_weights(agent, checkpoint_path):
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=agent.device,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=agent.device)

    if not isinstance(checkpoint, dict):
        raise ValueError(
            "El checkpoint debe contener un state_dict o un diccionario de "
            f"checkpoint: {checkpoint_path}"
        )

    if "policy_net" in checkpoint:
        policy_state = checkpoint["policy_net"]
        target_state = checkpoint.get("target_net", policy_state)
        checkpoint_type = "full_agent_checkpoint"
    else:
        policy_state = checkpoint.get("state_dict", checkpoint)
        target_state = policy_state
        checkpoint_type = "policy_state_dict"

    agent.policy_net.load_state_dict(policy_state)
    agent.target_net.load_state_dict(target_state)
    agent.target_net.eval()

    return {
        "checkpoint_type": checkpoint_type,
        "loaded_policy": True,
        "loaded_target": True,
        "restored_replay_buffer": False,
        "restored_optimizer": False,
    }


def parse_seed_list(seed_text):
    if not seed_text:
        return list(DEFAULT_SEEDS)
    return [int(seed.strip()) for seed in seed_text.split(",") if seed.strip()]


def rolling_mean(values):
    return sum(values) / len(values) if values else 0.0


def remaining_success_insertions(replay_buffer, max_ratio=SUCCESS_REPLAY_MAX_RATIO):
    stats = replay_buffer.success_stats()
    total = stats["total_transitions"]
    success = stats["success_transitions"]

    if total <= 0:
        return 0

    if total >= replay_buffer.capacity:
        return max(0, int(replay_buffer.capacity * max_ratio) - success)

    allowed = ((max_ratio * total) - success) / (1.0 - max_ratio)
    return max(0, int(allowed))


def success_replay_repeat(replay_buffer, transition_count):
    if transition_count <= 0:
        return 0

    stats = replay_buffer.success_stats()
    if stats["success_ratio"] >= SUCCESS_REPLAY_MAX_RATIO:
        return 0

    allowed_insertions = remaining_success_insertions(replay_buffer)
    return min(SUCCESS_REPLAY_REPEAT, allowed_insertions // transition_count)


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

    if completed and SAVE_COMPLETED_CHECKPOINTS:
        completed_checkpoint_path = COMPLETED_MODEL_TEMPLATE.format(episode=episode)
        if episode % COMPLETED_CHECKPOINT_EVERY == 0:
            agent.save(completed_checkpoint_path)
            print(
                f"Checkpoint completed | episodio={episode} | "
                f"archivo={completed_checkpoint_path}"
            )

    if completed:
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


def evaluate_agent(
    env,
    agent,
    episodes=30,
    base_seed=None,
    random_start_max=EVALUATION_RANDOM_START_MAX,
):
    episodes = max(30, episodes)
    previous_epsilon = getattr(agent, "epsilon", 0.0)
    agent.epsilon = 0.0
    eval_rng = random.Random(base_seed if base_seed is not None else 0)

    completions = 0
    total_max_x = 0
    total_reward = 0.0

    try:
        for eval_episode in range(episodes):
            if base_seed is not None:
                eval_seed = (int(base_seed) * 100_000) + eval_episode + 1
                set_seed(eval_seed, env)

            state = env.reset()
            done = False
            steps = 0
            episode_reward = 0.0
            info = {}
            random_start_steps = (
                eval_rng.randint(0, random_start_max)
                if random_start_max > 0
                else 0
            )

            for _ in range(random_start_steps):
                if done or steps >= MAX_STEPS_PER_EPISODE:
                    break
                state, reward, done, info = env.step(0)
                episode_reward += reward
                steps += 1

            while not done and steps < MAX_STEPS_PER_EPISODE:
                action = agent.select_action(state, training=False)
                next_state, reward, done, info = env.step(action)
                state = next_state
                episode_reward += reward
                steps += 1

            completions += int(info.get("flag_get", False))
            total_max_x += int(info.get("max_x_pos", info.get("x_pos", 0)))
            total_reward += episode_reward
    finally:
        agent.epsilon = previous_epsilon

    completion_rate = completions / episodes if episodes else 0.0
    avg_max_x = total_max_x / episodes if episodes else 0.0
    avg_reward = total_reward / episodes if episodes else 0.0
    return completion_rate, avg_max_x, avg_reward


def train(
    episodes=EPISODES,
    render=False,
    seed=DEFAULT_SEED,
    agent_name="dqn",
    output_dir=RESULTS_DIR,
    require_cuda=REQUIRE_CUDA_BY_DEFAULT,
    resume_from=None,
    resume_episode_offset=0,
):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    if agent_name == "dqn":
        ensure_model_dir_is_new(MODEL_OUTPUT_DIR)
    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
    training_start_time = time.perf_counter()
    start_time_iso = datetime.now(timezone.utc).isoformat()
    selected_device = torch.device(DEVICE)
    print(f"Entrenamiento {RUN_NAME} ({TRAINING_VERSION})")
    print_cuda_startup_diagnostics(selected_device, require_cuda=require_cuda)

    env = make_mario_env(render=render)
    set_seed(seed, env)
    metrics_path = build_metrics_path(output_dir, agent_name, seed, episodes)
    evaluation_path = build_evaluation_path(output_dir, agent_name, seed, episodes)
    ensure_new_file(metrics_path)
    ensure_new_file(evaluation_path)

    if agent_name == "dqn":
        agent = DQNAgent(
            state_shape=env.observation_space.shape,
            num_actions=env.action_space.n,
        )
        selected_device = agent.device
    else:
        agent = FSMAgent()

    resume_metadata = {
        "resumed": False,
        "resume_from": "",
        "previous_checkpoint_path": "",
        "resume_episode_offset": int(resume_episode_offset),
        "resume_note": "",
    }
    if resume_from:
        if agent_name != "dqn":
            raise ValueError("--resume_from solo esta soportado para agent=dqn")
        resume_path = os.path.abspath(resume_from)
        if not os.path.exists(resume_path):
            raise FileNotFoundError(f"No existe checkpoint resume_from: {resume_path}")
        loaded_metadata = load_resume_weights(agent, resume_path)
        resume_metadata.update(loaded_metadata)
        resume_metadata.update(
            {
                "resumed": True,
                "resume_from": resume_path,
                "previous_checkpoint_path": resume_path,
                "resume_note": (
                    "Continuacion desde pesos de red. Replay buffer nuevo; "
                    "optimizer nuevo; no se restaura memoria de experiencia."
                ),
            }
        )
        print("Reanudacion desde checkpoint activada")
        print(f"- checkpoint: {resume_path}")
        print("- se cargaron pesos policy/target")
        print("- replay buffer nuevo: si")
        print("- optimizer nuevo: si")
        print(
            "- resume_episode_offset usado para epsilon: "
            f"{int(resume_episode_offset)}"
        )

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
    recent_completions = deque(maxlen=ROLLING_METRICS_WINDOW)
    recent_max_x = deque(maxlen=ROLLING_METRICS_WINDOW)
    curriculum_phase = 1 if CURRICULUM_ENABLED else 2
    last_train_diagnostics = {
        "loss": 0.0,
        "loss_ma_100": 0.0,
        "mean_q": 0.0,
        "mean_abs_q": 0.0,
    }
    best_completion_rate = 0.0
    best_avg_max_x = 0.0
    best_eval_model_path = None

    with open(metrics_path, mode="w", newline="", encoding="utf-8") as file, open(
        evaluation_path,
        mode="w",
        newline="",
        encoding="utf-8",
    ) as eval_file:
        writer = csv.writer(file)
        eval_writer = csv.writer(eval_file)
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
            "best_x_ever_seen",
            "global_max_updates_episode",
            "completion_rate",
            "avg_max_x",
            "survival_time",
            "death_position",
            "avg_x_delta_recent_steps",
            "epsilon",
            "loss",
            "loss_ma_100",
            "mean_q",
            "mean_abs_q",
            "total_transitions",
            "success_transitions",
            "success_ratio",
            "success_buffer_episodes",
            "success_buffer_transitions",
            "success_ratio_in_buffer",
            "curriculum_phase",
            "episode_duration_seconds",
            "elapsed_training_time_seconds",
        ])
        eval_writer.writerow([
            "episode",
            "seed",
            "completion_rate",
            "avg_max_x",
            "avg_reward",
        ])

        for episode in range(1, episodes + 1):
            episode_start_time = time.perf_counter()
            episode_curriculum_phase = curriculum_phase
            state = env.reset()
            total_shaped_reward = 0.0
            total_raw_reward = 0.0
            steps = 0
            done = False
            info = {}
            episode_transitions = []

            while not done and steps < MAX_STEPS_PER_EPISODE:
                if agent_name == "dqn":
                    action = agent.select_action(state, training=True)
                else:
                    action = agent.select_action(state)

                next_state, reward, done, info = env.step(action)
                if agent_name == "dqn" and info.get("died", False):
                    reward -= TRAIN_DEATH_PENALTY

                current_episode_steps = steps + 1
                avg_x_delta_recent_steps = float(
                    info.get(
                        "avg_x_delta_recent_steps",
                        info.get("avg_x_delta_last_50_steps", 0.0),
                    )
                )
                if (
                    agent_name == "dqn"
                    and not done
                    and current_episode_steps >= STAGNATION_MIN_STEPS
                    and avg_x_delta_recent_steps
                    < STAGNATION_AVG_X_DELTA_THRESHOLD
                ):
                    done = True
                    reward -= STAGNATION_PENALTY
                    info["stagnation_done"] = True
                    info["stagnation_penalty"] = STAGNATION_PENALTY

                if (
                    agent_name == "dqn"
                    and curriculum_phase == 1
                    and not done
                    and int(info.get("max_x_pos", info.get("x_pos", 0)))
                    >= CURRICULUM_PHASE1_X_TARGET
                ):
                    done = True
                    info["curriculum_done"] = True

                if agent_name == "dqn":
                    transition = (state, action, reward, next_state, done)
                    agent.store_transition(*transition)
                    episode_transitions.append(transition)
                    global_env_steps += 1
                    agent.decay_epsilon(episode + int(resume_episode_offset))

                    # Entrena con menor frecuencia para bajar correlacion entre
                    # updates consecutivos y estabilizar los targets del DQN.
                    if (
                        len(agent.replay_buffer) >= MIN_REPLAY_SIZE
                        and global_env_steps % TRAIN_EVERY == 0
                    ):
                        train_diagnostics = agent.train_step()
                        if train_diagnostics is not None:
                            last_train_diagnostics = train_diagnostics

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
            best_x_ever_seen = int(info.get("best_x_ever_seen", max_x_pos))
            global_max_updates_episode = int(
                info.get("global_max_updates_episode", 0)
            )
            recent_completions.append(completed)
            recent_max_x.append(max_x_pos)
            rolling_completion_rate = rolling_mean(recent_completions)
            rolling_avg_max_x = rolling_mean(recent_max_x)
            if (
                curriculum_phase == 1
                and len(recent_max_x) == ROLLING_METRICS_WINDOW
                and rolling_avg_max_x >= CURRICULUM_SWITCH_AVG_MAX_X
            ):
                curriculum_phase = 2
                print(
                    "Curriculum phase 2 activado | "
                    f"episodio={episode} | avg_max_x_{ROLLING_METRICS_WINDOW}="
                    f"{rolling_avg_max_x:.1f}"
                )
            survival_time = int(info.get("survival_time", steps))
            death_position = int(info.get("death_position", 0))
            avg_x_delta_recent_steps = float(
                info.get(
                    "avg_x_delta_recent_steps",
                    info.get("avg_x_delta_last_50_steps", 0.0),
                )
            )
            episode_end_time = time.perf_counter()
            episode_duration_seconds = episode_end_time - episode_start_time
            elapsed_training_time_seconds = episode_end_time - training_start_time

            if agent_name == "dqn" and completed:
                saved_success_transitions = agent.replay_buffer.mark_success_episode(
                    episode,
                    episode_transitions,
                )
                repeat = success_replay_repeat(
                    agent.replay_buffer,
                    len(episode_transitions),
                )
                if repeat > 0:
                    agent.replay_buffer.add_episode(
                        episode_transitions,
                        repeat=repeat,
                        success_episode=episode,
                    )
                terminal_boosts = 0
                if episode_transitions:
                    last_transition = episode_transitions[-1]
                    terminal_boosts = min(
                        SUCCESS_LAST_TRANSITION_BOOST,
                        remaining_success_insertions(agent.replay_buffer),
                    )
                    for _ in range(terminal_boosts):
                        agent.replay_buffer.add(
                            last_transition,
                            success_episode=episode,
                        )
                print(
                    f"Trayectoria exitosa retenida en replay | episodio={episode} | "
                    f"transiciones={saved_success_transitions} | "
                    f"repeat={repeat} | terminal_boosts={terminal_boosts}"
                )

            if agent_name == "dqn":
                epsilon = round(agent.epsilon, 4)
                replay_success_stats = agent.replay_buffer.success_stats()
                total_transitions = replay_success_stats["total_transitions"]
                success_transitions = replay_success_stats["success_transitions"]
                success_ratio = replay_success_stats["success_ratio"]
                success_buffer_episodes = (
                    replay_success_stats["success_episodes_in_buffer"]
                )
                success_buffer_transitions = (
                    replay_success_stats["success_transitions_in_buffer"]
                )
                success_ratio_in_buffer = (
                    replay_success_stats["success_ratio_in_buffer"]
                )
                loss = float(last_train_diagnostics["loss"])
                loss_ma_100 = float(last_train_diagnostics["loss_ma_100"])
                mean_q = float(last_train_diagnostics["mean_q"])
                mean_abs_q = float(last_train_diagnostics["mean_abs_q"])
                if success_ratio_in_buffer > SUCCESS_REPLAY_MAX_RATIO:
                    print(
                        "WARNING: success replay ratio above target | "
                        f"ratio={success_ratio_in_buffer:.6f}"
                    )
            else:
                epsilon = 0.0
                loss = 0.0
                loss_ma_100 = 0.0
                mean_q = 0.0
                mean_abs_q = 0.0
                total_transitions = 0
                success_transitions = 0
                success_ratio = 0.0
                success_buffer_episodes = 0
                success_buffer_transitions = 0
                success_ratio_in_buffer = 0.0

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
                best_x_ever_seen,
                global_max_updates_episode,
                round(rolling_completion_rate, 6),
                round(rolling_avg_max_x, 2),
                survival_time,
                death_position,
                round(avg_x_delta_recent_steps, 3),
                epsilon,
                round(loss, 6),
                round(loss_ma_100, 6),
                round(mean_q, 6),
                round(mean_abs_q, 6),
                total_transitions,
                success_transitions,
                round(success_ratio, 6),
                success_buffer_episodes,
                success_buffer_transitions,
                round(success_ratio_in_buffer, 6),
                episode_curriculum_phase,
                round(episode_duration_seconds, 3),
                round(elapsed_training_time_seconds, 3),
            ])
            file.flush()

            print(
                f"Episodio {episode}/{episodes} | "
                f"reward={total_shaped_reward:.2f} | raw={total_raw_reward:.2f} | "
                f"pasos={steps} | x={x_pos} | max_x={max_x_pos} | "
                f"best_x={best_x_ever_seen} | global_updates={global_max_updates_episode} | "
                f"roll_max_x={rolling_avg_max_x:.1f} | "
                f"avg_dx_recent={avg_x_delta_recent_steps:.2f} | "
                f"completado={completed} | murio={died} | epsilon={epsilon:.4f} | "
                f"loss_ma100={loss_ma_100:.4f} | mean_q={mean_q:.2f} | "
                f"success_buffer={success_buffer_episodes}/{success_buffer_transitions} | "
                f"success_ratio={success_ratio_in_buffer:.6f} | "
                f"curriculum_phase={episode_curriculum_phase} | "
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
                        episode=episode,
                    )
                    agent.save(checkpoint_path)
                    print(f"Checkpoint periodico guardado en {checkpoint_path}")

            if agent_name == "dqn" and episode % 10 == 0:
                print_cuda_episode_diagnostics(agent, episode)
                agent.save(MODEL_FILE)

            if (
                agent_name == "dqn"
                and EVALUATION_EVERY > 0
                and episode % EVALUATION_EVERY == 0
            ):
                completion_rate, avg_max_x, avg_reward = evaluate_agent(
                    env,
                    agent,
                    episodes=EVALUATION_EPISODES,
                    base_seed=seed,
                )
                if (
                    completion_rate > best_completion_rate
                    or (
                        completion_rate == best_completion_rate
                        and avg_max_x > best_avg_max_x
                    )
                ):
                    best_completion_rate = completion_rate
                    best_avg_max_x = avg_max_x
                    best_eval_model_path = BEST_EVAL_MODEL_TEMPLATE.format(
                        seed=seed,
                    )
                    os.makedirs(os.path.dirname(best_eval_model_path), exist_ok=True)
                    torch.save(
                        agent.policy_net.state_dict(),
                        best_eval_model_path,
                    )
                    print("\n[!] NUEVO MEJOR MODELO GUARDADO. Pausa de seguridad I/O...\n")
                    time.sleep(2)
                print(
                    f"Evaluacion episodio={episode} | "
                    f"completion_rate={completion_rate:.3f} | "
                    f"avg_max_x={avg_max_x:.1f} | "
                    f"avg_reward={avg_reward:.2f}"
                )
                eval_writer.writerow([
                    episode,
                    seed,
                    round(completion_rate, 6),
                    round(avg_max_x, 2),
                    round(avg_reward, 4),
                ])
                eval_file.flush()

            if episode % 1000 == 0:
                print(f"success_ratio_in_buffer = {success_ratio_in_buffer:.6f}")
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
    manifest_path = os.path.join(output_dir, "manifest.json")
    manifest = {
        "env_name": getattr(config_module, "ENV_NAME", ""),
        "level_id": getattr(config_module, "LEVEL_ID", ""),
        "world_name": getattr(config_module, "WORLD_NAME", ""),
        "run_name": getattr(config_module, "RUN_NAME", ""),
        "training_version": getattr(config_module, "TRAINING_VERSION", ""),
        "seed": seed,
        "episodes": episodes,
        "agent_name": agent_name,
        "results_dir": output_dir,
        "metrics_csv": metrics_path,
        "evaluation_csv": evaluation_path,
        "model_output_dir": MODEL_OUTPUT_DIR,
        "model_file": MODEL_FILE if agent_name == "dqn" else "",
        "best_checkpoint": best_eval_model_path or "",
        "best_completion_rate": best_completion_rate,
        "best_avg_max_x": best_avg_max_x,
        "resumed": resume_metadata["resumed"],
        "resume_from": resume_metadata["resume_from"],
        "previous_checkpoint_path": resume_metadata["previous_checkpoint_path"],
        "resume_episode_offset": resume_metadata["resume_episode_offset"],
        "resume_metadata": resume_metadata,
        "source_config_file": os.path.abspath(config_module.__file__),
        "start_time": start_time_iso,
        "end_time": datetime.now(timezone.utc).isoformat(),
        "elapsed_training_time_seconds": total_training_time_seconds,
        "hyperparameters": {
            "learning_rate": getattr(config_module, "LEARNING_RATE", None),
            "gamma": getattr(config_module, "GAMMA", None),
            "batch_size": getattr(config_module, "BATCH_SIZE", None),
            "replay_buffer_size": getattr(config_module, "REPLAY_BUFFER_SIZE", None),
            "min_replay_size": getattr(config_module, "MIN_REPLAY_SIZE", None),
            "train_every": getattr(config_module, "TRAIN_EVERY", None),
            "target_update_freq": getattr(config_module, "TARGET_UPDATE_FREQ", None),
            "epsilon_start": getattr(config_module, "EPSILON_START", None),
            "epsilon_min": getattr(config_module, "EPSILON_MIN", None),
            "epsilon_decay_episodes": getattr(
                config_module,
                "EPSILON_DECAY_EPISODES",
                None,
            ),
            "x_position_reward_scale": getattr(
                config_module,
                "X_POSITION_REWARD_SCALE",
                None,
            ),
            "level_complete_reward": getattr(
                config_module,
                "LEVEL_COMPLETE_REWARD",
                None,
            ),
            "death_penalty": getattr(config_module, "DEATH_PENALTY", None),
            "train_death_penalty": getattr(
                config_module,
                "TRAIN_DEATH_PENALTY",
                None,
            ),
            "stagnation_penalty": getattr(
                config_module,
                "STAGNATION_PENALTY",
                None,
            ),
            "stagnation_min_steps": getattr(
                config_module,
                "STAGNATION_MIN_STEPS",
                None,
            ),
            "curriculum_enabled": getattr(config_module, "CURRICULUM_ENABLED", None),
            "curriculum_phase1_x_target": getattr(
                config_module,
                "CURRICULUM_PHASE1_X_TARGET",
                None,
            ),
            "curriculum_switch_avg_max_x": getattr(
                config_module,
                "CURRICULUM_SWITCH_AVG_MAX_X",
                None,
            ),
            "success_replay_max_ratio": getattr(
                config_module,
                "SUCCESS_REPLAY_MAX_RATIO",
                None,
            ),
        },
    }
    with open(manifest_path, "w", encoding="utf-8") as manifest_file:
        json.dump(manifest, manifest_file, indent=2, sort_keys=True)
        manifest_file.write("\n")
    print(
        "Tiempo total de entrenamiento: "
        f"{format_duration(total_training_time_seconds)} "
        f"({total_training_time_seconds:.2f}s)"
    )
    print(f"Metricas guardadas en {metrics_path}")
    print(f"Evaluaciones guardadas en {evaluation_path}")
    print(f"Manifest guardado en {manifest_path}")
    return metrics_path


def validate_training_run(csv_path):
    with open(csv_path, mode="r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError(f"No hay datos en {csv_path}")

    max_x_values = [float(row.get("max_x_pos", 0) or 0) for row in rows]
    completed_values = [int(float(row.get("completed", 0) or 0)) for row in rows]
    rewards = [float(row.get("reward", 0) or 0) for row in rows]

    window = min(ROLLING_METRICS_WINDOW, len(rows))
    first_window_max_x = rolling_mean(max_x_values[:window])
    last_window_max_x = rolling_mean(max_x_values[-window:])
    completion_rate = sum(completed_values) / len(completed_values)
    recent_completion_rate = sum(completed_values[-window:]) / window
    avg_reward = rolling_mean(rewards)
    max_x_gain = last_window_max_x - first_window_max_x

    if recent_completion_rate > 0.0 and last_window_max_x >= 2500:
        classification = "Converged"
    elif max_x_gain >= 100.0 or last_window_max_x >= 1.15 * max(first_window_max_x, 1.0):
        classification = "Improving"
    else:
        classification = "Random"

    print("Agent classification:")
    print(f"- {classification}")
    print(f"completion_rate={completion_rate:.4f}")
    print(f"recent_completion_rate={recent_completion_rate:.4f}")
    print(f"avg_max_x_first_{window}={first_window_max_x:.1f}")
    print(f"avg_max_x_last_{window}={last_window_max_x:.1f}")
    print(f"avg_reward={avg_reward:.2f}")

    return {
        "classification": classification,
        "completion_rate": completion_rate,
        "recent_completion_rate": recent_completion_rate,
        "avg_max_x_first_window": first_window_max_x,
        "avg_max_x_last_window": last_window_max_x,
        "avg_reward": avg_reward,
    }


def run_multi_seed(
    seeds,
    episodes=EPISODES,
    render=False,
    agent_name="dqn",
    output_dir=RESULTS_DIR,
    require_cuda=REQUIRE_CUDA_BY_DEFAULT,
):
    metrics_paths = []
    for seed in seeds:
        metrics_paths.append(
            train(
                episodes=episodes,
                render=render,
                seed=seed,
                agent_name=agent_name,
                output_dir=output_dir,
                require_cuda=require_cuda,
            )
        )
    return metrics_paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrenar o evaluar agentes en Super Mario Bros")
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--seeds", type=str, default=None)
    parser.add_argument("--agent", choices=["dqn", "fsm"], default="dqn")
    parser.add_argument("--output", type=str, default=RESULTS_DIR)
    parser.add_argument("--validate_csv", type=str, default=None)
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Checkpoint .pth desde el que se cargan pesos policy/target.",
    )
    parser.add_argument(
        "--resume_episode_offset",
        type=int,
        default=0,
        help=(
            "Episodios previos usados para continuar el calendario de epsilon. "
            "--episodes sigue significando episodios adicionales de esta etapa."
        ),
    )
    parser.add_argument(
        "--require_cuda",
        action="store_true",
        default=REQUIRE_CUDA_BY_DEFAULT,
    )
    parser.add_argument(
        "--no-require-cuda",
        dest="require_cuda",
        action="store_false",
        help="Permite ejecutar pruebas locales aunque CUDA no este disponible.",
    )
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)

    if args.validate_csv:
        validate_training_run(args.validate_csv)
    elif args.seeds:
        if args.resume_from:
            raise SystemExit("--resume_from no se permite junto con --seeds")
        run_multi_seed(
            seeds=parse_seed_list(args.seeds),
            episodes=args.episodes,
            render=args.render,
            agent_name=args.agent,
            output_dir=args.output,
            require_cuda=args.require_cuda,
        )
    else:
        train(
            episodes=args.episodes,
            render=args.render,
            seed=args.seed,
            agent_name=args.agent,
            output_dir=args.output,
            require_cuda=args.require_cuda,
            resume_from=args.resume_from,
            resume_episode_offset=args.resume_episode_offset,
        )
