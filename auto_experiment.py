import argparse
import csv
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


EXPERIMENTS = [
    {
        "name": "baseline_v8",
        "X_POSITION_REWARD_SCALE": 0.05,
        "DEATH_PENALTY": -50.0,
        "EPSILON_DECAY": 0.999,
        "EPSILON_MIN": 0.20,
    },
    {
        "name": "higher_progress_reward",
        "X_POSITION_REWARD_SCALE": 0.07,
        "DEATH_PENALTY": -50.0,
        "EPSILON_DECAY": 0.9992,
        "EPSILON_MIN": 0.15,
    },
    {
        "name": "stronger_death_penalty",
        "X_POSITION_REWARD_SCALE": 0.05,
        "DEATH_PENALTY": -80.0,
        "EPSILON_DECAY": 0.9995,
        "EPSILON_MIN": 0.10,
    },
]


SUMMARY_COLUMNS = [
    "run_id",
    "name",
    "status",
    "episodes",
    "reward_mean",
    "reward_mean_last_30_percent",
    "max_x_pos_mean_last_30_percent",
    "best_max_x_pos",
    "completions",
    "completion_rate",
    "deaths",
    "death_rate",
    "final_epsilon",
    "agent_state",
    "reward_baseline_eligible",
    "is_best",
    "metrics_csv",
    "config_path",
    "log_path",
    "returncode",
    "started_at",
    "finished_at",
]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def format_float(value, digits=6):
    if value is None:
        return ""
    return f"{float(value):.{digits}f}"


def read_float(row, key, default=0.0):
    value = row.get(key)
    if value in (None, ""):
        return default
    return float(value)


def read_int(row, key, default=0):
    value = row.get(key)
    if value in (None, ""):
        return default
    return int(float(value))


def mean(values):
    if not values:
        return 0.0
    return sum(values) / len(values)


def classify_agent_state(metrics):
    if metrics["episodes"] == 0:
        return "sin_datos"
    if metrics["completions"] > 0:
        return "completa_nivel"
    if metrics["max_x_pos_mean_last_30_percent"] >= 2500:
        return "avanza_muy_lejos"
    if metrics["max_x_pos_mean_last_30_percent"] >= 1500:
        return "avanza"
    if metrics["death_rate"] >= 0.95 and metrics["max_x_pos_mean_last_30_percent"] < 1000:
        return "muere_temprano"
    return "explorando"


def analyze_metrics_csv(metrics_csv):
    with metrics_csv.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    episodes = len(rows)
    window_size = max(1, math.ceil(episodes * 0.30)) if episodes else 0
    last_window = rows[-window_size:] if window_size else []

    rewards = [read_float(row, "reward") for row in rows]
    last_rewards = [read_float(row, "reward") for row in last_window]
    last_max_x = [read_float(row, "max_x_pos") for row in last_window]
    completions = sum(read_int(row, "completed") for row in rows)
    deaths = sum(read_int(row, "died") for row in rows)
    final_epsilon = read_float(rows[-1], "epsilon") if rows else 0.0
    best_max_x_pos = max((read_float(row, "max_x_pos") for row in rows), default=0.0)

    metrics = {
        "episodes": episodes,
        "reward_mean": mean(rewards),
        "reward_mean_last_30_percent": mean(last_rewards),
        "max_x_pos_mean_last_30_percent": mean(last_max_x),
        "best_max_x_pos": best_max_x_pos,
        "completions": completions,
        "completion_rate": completions / episodes if episodes else 0.0,
        "deaths": deaths,
        "death_rate": deaths / episodes if episodes else 0.0,
        "final_epsilon": final_epsilon,
    }
    metrics["agent_state"] = classify_agent_state(metrics)
    return metrics


def next_run_number(experiments_dir):
    highest = 0
    for path in experiments_dir.glob("run_[0-9][0-9][0-9]"):
        try:
            highest = max(highest, int(path.name.split("_", 1)[1]))
        except ValueError:
            continue
    return highest + 1


def reserve_run_dir(experiments_dir, run_number):
    while True:
        run_dir = experiments_dir / f"run_{run_number:03d}"
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            return run_dir
        except FileExistsError:
            run_number += 1


def git_value(project_root, args):
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=project_root,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def git_state(project_root):
    return {
        "commit": git_value(project_root, ["rev-parse", "HEAD"]),
        "status_short": git_value(project_root, ["status", "--short"]),
    }


def build_env(base_env, experiment, run_dir):
    env = base_env.copy()
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "DQN_X_POSITION_REWARD_SCALE": str(experiment["X_POSITION_REWARD_SCALE"]),
            "DQN_DEATH_PENALTY": str(experiment["DEATH_PENALTY"]),
            "DQN_EPSILON_DECAY": str(experiment["EPSILON_DECAY"]),
            "DQN_EPSILON_MIN": str(experiment["EPSILON_MIN"]),
            "DQN_RESULTS_DIR": str(run_dir),
            "DQN_MODELS_DIR": str(run_dir / "models"),
        }
    )
    return env


def expected_metrics_csv(run_dir, seed, episodes):
    return run_dir / f"dqn_seed{seed}_episodes{episodes}.csv"


def find_metrics_csv(run_dir, seed, episodes):
    expected = expected_metrics_csv(run_dir, seed, episodes)
    if expected.exists():
        return expected

    matches = sorted(run_dir.glob("dqn_seed*_episodes*.csv"))
    if len(matches) == 1:
        return matches[0]
    if matches:
        return matches[-1]
    return expected


def write_json(path, data):
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, sort_keys=True)
        file.write("\n")


def run_experiment(project_root, run_dir, run_id, experiment, episodes, seed, require_cuda):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "models").mkdir(exist_ok=True)

    display_command = [
        "python",
        "train.py",
        "--episodes",
        str(episodes),
        "--seed",
        str(seed),
    ]
    if require_cuda:
        display_command.append("--require_cuda")
    display_command.extend(["--output", str(run_dir)])

    command = [sys.executable, *display_command[1:]]
    env = build_env(os.environ, experiment, run_dir)
    started_at = utc_now()

    config_path = run_dir / "config.json"
    log_path = run_dir / "console.log"
    summary_path = run_dir / "summary.json"
    metrics_csv = find_metrics_csv(run_dir, seed, episodes)

    config = {
        "run_id": run_id,
        "name": experiment["name"],
        "experiment": experiment,
        "episodes": episodes,
        "seed": seed,
        "require_cuda": require_cuda,
        "command": display_command,
        "env_overrides": {
            key: env[key]
            for key in sorted(env)
            if key.startswith("DQN_") or key == "PYTHONUNBUFFERED"
        },
        "project_root": str(project_root),
        "run_dir": str(run_dir),
        "git": git_state(project_root),
        "started_at": started_at,
    }
    write_json(config_path, config)

    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write(f"Command: {' '.join(display_command)}\n")
        log_file.write(f"Started at: {started_at}\n\n")
        log_file.flush()

        process = subprocess.Popen(
            command,
            cwd=project_root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        assert process.stdout is not None
        for line in process.stdout:
            print(f"[{run_id}] {line}", end="")
            log_file.write(line)

        returncode = process.wait()
        finished_at = utc_now()
        log_file.write(f"\nFinished at: {finished_at}\n")
        log_file.write(f"Return code: {returncode}\n")

    metrics_exists = metrics_csv.exists()
    status = "completed" if returncode == 0 and metrics_exists else "failed"
    summary = {
        "run_id": run_id,
        "name": experiment["name"],
        "status": status,
        "returncode": returncode,
        "config_path": str(config_path),
        "log_path": str(log_path),
        "metrics_csv": str(metrics_csv),
        "started_at": started_at,
        "finished_at": finished_at,
        "experiment": experiment,
    }

    if status == "completed":
        summary.update(analyze_metrics_csv(metrics_csv))
    else:
        if returncode == 0 and not metrics_exists:
            summary["error"] = "train.py termino sin generar CSV de metricas"
        summary.update(
            {
                "episodes": 0,
                "reward_mean": 0.0,
                "reward_mean_last_30_percent": 0.0,
                "max_x_pos_mean_last_30_percent": 0.0,
                "best_max_x_pos": 0.0,
                "completions": 0,
                "completion_rate": 0.0,
                "deaths": 0,
                "death_rate": 0.0,
                "final_epsilon": 0.0,
                "agent_state": "fallo_entrenamiento",
            }
        )

    write_json(summary_path, summary)
    return summary


def load_run_summaries(experiments_dir):
    summaries = []
    for path in sorted(experiments_dir.glob("run_[0-9][0-9][0-9]/summary.json")):
        with path.open(encoding="utf-8") as file:
            summaries.append(json.load(file))
    return summaries


def select_best_summary(summaries):
    completed = [summary for summary in summaries if summary.get("status") == "completed"]
    if not completed:
        return None

    baseline_reward = completed[0].get("reward_mean", 0.0)

    def reward_eligible(summary):
        reward_mean = summary.get("reward_mean", 0.0)
        return reward_mean >= 0.0 or reward_mean >= baseline_reward

    def score(summary):
        return (
            1 if reward_eligible(summary) else 0,
            summary.get("max_x_pos_mean_last_30_percent", 0.0),
            summary.get("completions", 0),
            -summary.get("death_rate", 1.0),
            summary.get("reward_mean", 0.0),
        )

    return max(completed, key=score)


def write_summary_csv(experiments_dir, summaries, best):
    baseline_reward = None
    for summary in summaries:
        if summary.get("status") == "completed":
            baseline_reward = summary.get("reward_mean", 0.0)
            break

    best_run_id = best.get("run_id") if best else None
    summary_csv = experiments_dir / "summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()

        for summary in summaries:
            reward_mean = summary.get("reward_mean")
            reward_eligible = False
            if baseline_reward is not None and reward_mean is not None:
                reward_eligible = reward_mean >= 0.0 or reward_mean >= baseline_reward

            row = {
                "run_id": summary.get("run_id", ""),
                "name": summary.get("name", ""),
                "status": summary.get("status", ""),
                "episodes": summary.get("episodes", 0),
                "reward_mean": format_float(summary.get("reward_mean")),
                "reward_mean_last_30_percent": format_float(
                    summary.get("reward_mean_last_30_percent")
                ),
                "max_x_pos_mean_last_30_percent": format_float(
                    summary.get("max_x_pos_mean_last_30_percent")
                ),
                "best_max_x_pos": format_float(summary.get("best_max_x_pos")),
                "completions": summary.get("completions", 0),
                "completion_rate": format_float(summary.get("completion_rate")),
                "deaths": summary.get("deaths", 0),
                "death_rate": format_float(summary.get("death_rate")),
                "final_epsilon": format_float(summary.get("final_epsilon")),
                "agent_state": summary.get("agent_state", ""),
                "reward_baseline_eligible": int(reward_eligible),
                "is_best": int(summary.get("run_id") == best_run_id),
                "metrics_csv": summary.get("metrics_csv", ""),
                "config_path": summary.get("config_path", ""),
                "log_path": summary.get("log_path", ""),
                "returncode": summary.get("returncode", ""),
                "started_at": summary.get("started_at", ""),
                "finished_at": summary.get("finished_at", ""),
            }
            writer.writerow(row)

    if best:
        write_json(experiments_dir / "best_experiment.json", best)
    return summary_csv


def parse_args():
    parser = argparse.ArgumentParser(
        description="Ejecuta experimentos controlados de hiperparametros DQN."
    )
    parser.add_argument("--episodes", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=Path("experiments"),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    experiments_dir = args.experiments_dir
    if not experiments_dir.is_absolute():
        experiments_dir = project_root / experiments_dir

    require_cuda = True
    next_number = next_run_number(experiments_dir) if experiments_dir.exists() else 1

    if args.dry_run:
        print("Plan de experimentos:")
        for offset, experiment in enumerate(EXPERIMENTS):
            run_id = f"run_{next_number + offset:03d}"
            print(f"- {run_id}: {experiment}")
        return 0

    experiments_dir.mkdir(parents=True, exist_ok=True)

    for experiment in EXPERIMENTS:
        run_dir = reserve_run_dir(experiments_dir, next_number)
        run_id = run_dir.name
        next_number = int(run_id.split("_", 1)[1]) + 1

        print(f"===== Iniciando {run_id}: {experiment['name']} =====")
        summary = run_experiment(
            project_root=project_root,
            run_dir=run_dir,
            run_id=run_id,
            experiment=experiment,
            episodes=args.episodes,
            seed=args.seed,
            require_cuda=require_cuda,
        )
        if summary["status"] != "completed" and not args.continue_on_error:
            all_summaries = load_run_summaries(experiments_dir)
            best = select_best_summary(all_summaries)
            write_summary_csv(experiments_dir, all_summaries, best)
            print(
                f"{run_id} fallo con codigo {summary['returncode']}. "
                "Se detiene la cola de experimentos."
            )
            return summary["returncode"] or 1

    all_summaries = load_run_summaries(experiments_dir)
    best = select_best_summary(all_summaries)
    summary_csv = write_summary_csv(experiments_dir, all_summaries, best)

    print(f"Resumen final guardado en {summary_csv}")
    if best:
        print(
            "Mejor experimento: "
            f"{best['run_id']} ({best['name']}) | "
            f"max_x_ult_30={best['max_x_pos_mean_last_30_percent']:.2f} | "
            f"completaciones={best['completions']} | "
            f"death_rate={best['death_rate']:.4f} | "
            f"reward_mean={best['reward_mean']:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
