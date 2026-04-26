import argparse
import csv
import os

from config import METRICS_FILE, RESULTS_DIR

matplotlib_config_dir = os.path.join(RESULTS_DIR, ".matplotlib")
os.makedirs(matplotlib_config_dir, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", matplotlib_config_dir)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def moving_average(values, window=20):
    if not values:
        return []

    averages = []
    for index in range(len(values)):
        start = max(0, index - window + 1)
        window_values = values[start:index + 1]
        averages.append(sum(window_values) / len(window_values))
    return averages


def completion_rate(values):
    rates = []
    completed_count = 0

    for index, value in enumerate(values, start=1):
        completed_count += int(value)
        rates.append(completed_count / index)

    return rates


def build_label(csv_path):
    filename = os.path.basename(csv_path)
    return os.path.splitext(filename)[0]


def read_metrics(csv_path):
    episodes = []
    rewards = []
    completed = []

    with open(csv_path, mode="r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            episodes.append(int(row["episode"]))
            rewards.append(float(row["reward"]))
            completed.append(int(row["completed"]))

    return {
        "label": build_label(csv_path),
        "episodes": episodes,
        "rewards": rewards,
        "completed": completed,
    }


def plot_rewards(runs):
    plt.figure(figsize=(10, 5))

    for run in runs:
        plt.plot(
            run["episodes"],
            run["rewards"],
            label=run["label"],
            alpha=0.65,
        )

    plt.xlabel("Episodio")
    plt.ylabel("Recompensa")
    plt.title("Recompensa por episodio")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_path = os.path.join(RESULTS_DIR, "comparison_rewards.png")
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Grafico guardado en {output_path}")


def plot_moving_average(runs, window):
    plt.figure(figsize=(10, 5))

    for run in runs:
        reward_ma = moving_average(run["rewards"], window=window)
        plt.plot(
            run["episodes"],
            reward_ma,
            label=run["label"],
            linewidth=2,
        )

    plt.xlabel("Episodio")
    plt.ylabel("Recompensa promedio")
    plt.title(f"Media movil de recompensa ({window})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_path = os.path.join(RESULTS_DIR, "comparison_moving_average.png")
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Grafico guardado en {output_path}")


def plot_completion_rate(runs):
    plt.figure(figsize=(10, 5))

    for run in runs:
        rates = completion_rate(run["completed"])
        plt.plot(
            run["episodes"],
            rates,
            label=run["label"],
            linewidth=2,
        )

    plt.xlabel("Episodio")
    plt.ylabel("Tasa de completacion")
    plt.title("Tasa acumulada de completacion")
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_path = os.path.join(RESULTS_DIR, "comparison_completion_rate.png")
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Grafico guardado en {output_path}")


def plot_results(csv_paths=None, window=20):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if csv_paths is None:
        csv_paths = [METRICS_FILE]

    runs = [read_metrics(csv_path) for csv_path in csv_paths]

    plot_rewards(runs)
    plot_moving_average(runs, window)
    plot_completion_rate(runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Comparar metricas de entrenamiento")
    parser.add_argument(
        "csv_paths",
        nargs="*",
        default=[METRICS_FILE],
        help="Rutas de archivos CSV a comparar",
    )
    parser.add_argument("--window", type=int, default=20)
    args = parser.parse_args()

    plot_results(csv_paths=args.csv_paths, window=args.window)
