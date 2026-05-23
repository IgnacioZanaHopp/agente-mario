import argparse
import csv
from pathlib import Path


SUMMARY_COLUMNS = [
    "csv_path",
    "csv_type",
    "total_episodes",
    "total_completions",
    "global_completion_rate",
    "completion_rate_last_100",
    "completion_rate_last_500",
    "completion_rate_last_1000",
    "avg_reward_last_100",
    "avg_reward_last_1000",
    "avg_max_x_last_100",
    "avg_max_x_last_1000",
    "death_rate_last_1000",
    "first_completion_episode",
    "best_window_100_completion_rate",
    "best_window_500_completion_rate",
    "best_window_1000_completion_rate",
]


def read_float(value, default=0.0):
    try:
        if value in (None, ""):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def read_int(value, default=0):
    return int(read_float(value, default))


def mean(values):
    return sum(values) / len(values) if values else None


def rate(values):
    return mean(values)


def format_optional(value):
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.6f}"


def normalize_columns(row):
    return {str(key).strip().lower(): value for key, value in row.items()}


def find_column(columns, candidates):
    for candidate in candidates:
        if candidate in columns:
            return candidate
    return None


def rolling_best_rate(values, window):
    if not values or len(values) < window:
        return None

    current = sum(values[:window])
    best = current
    for index in range(window, len(values)):
        current += values[index] - values[index - window]
        if current > best:
            best = current
    return best / window


def tail_rate(values, window):
    if not values:
        return None
    actual_window = min(window, len(values))
    return rate(values[-actual_window:])


def tail_mean(values, window):
    if not values:
        return None
    actual_window = min(window, len(values))
    return mean(values[-actual_window:])


def classify_csv(columns):
    if "avg_max_x" in columns and "completion_rate" in columns and "reward" not in columns:
        return "evaluation"
    if "max_x" in columns and "completion_rate" in columns and "reward" not in columns:
        return "evaluation"
    return "training"


def analyze_csv(csv_path):
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        rows = [normalize_columns(row) for row in reader]

    if not rows:
        return None

    columns = set(rows[0].keys())
    csv_type = classify_csv(columns)
    episode_col = find_column(columns, ["episode"])
    completed_col = find_column(columns, ["completed", "completion_rate"])
    reward_col = find_column(columns, ["reward", "shaped_reward", "avg_reward"])
    max_x_col = find_column(columns, ["max_x_pos", "max_x", "avg_max_x", "x_pos"])
    died_col = find_column(columns, ["died"])

    if episode_col is None:
        return None

    episodes = [read_int(row.get(episode_col)) for row in rows]
    completions = []
    if completed_col is not None:
        completions = [1 if read_float(row.get(completed_col)) > 0 else 0 for row in rows]

    rewards = []
    if reward_col is not None:
        rewards = [read_float(row.get(reward_col)) for row in rows]

    max_x_values = []
    if max_x_col is not None:
        max_x_values = [read_float(row.get(max_x_col)) for row in rows]

    deaths = []
    if died_col is not None:
        deaths = [1 if read_float(row.get(died_col)) > 0 else 0 for row in rows]

    first_completion_episode = None
    if completions:
        for episode, completed in zip(episodes, completions):
            if completed:
                first_completion_episode = episode
                break

    total_episodes = len(rows)
    total_completions = sum(completions) if completions else 0

    return {
        "csv_path": str(csv_path),
        "csv_type": csv_type,
        "total_episodes": total_episodes,
        "total_completions": total_completions,
        "global_completion_rate": rate(completions) if completions else None,
        "completion_rate_last_100": tail_rate(completions, 100) if completions else None,
        "completion_rate_last_500": tail_rate(completions, 500) if completions else None,
        "completion_rate_last_1000": tail_rate(completions, 1000) if completions else None,
        "avg_reward_last_100": tail_mean(rewards, 100) if rewards else None,
        "avg_reward_last_1000": tail_mean(rewards, 1000) if rewards else None,
        "avg_max_x_last_100": tail_mean(max_x_values, 100) if max_x_values else None,
        "avg_max_x_last_1000": tail_mean(max_x_values, 1000) if max_x_values else None,
        "death_rate_last_1000": tail_rate(deaths, 1000) if deaths else None,
        "first_completion_episode": first_completion_episode,
        "best_window_100_completion_rate": rolling_best_rate(completions, 100)
        if completions
        else None,
        "best_window_500_completion_rate": rolling_best_rate(completions, 500)
        if completions
        else None,
        "best_window_1000_completion_rate": rolling_best_rate(completions, 1000)
        if completions
        else None,
    }


def ranking_key(row):
    return (
        read_float(row.get("best_window_1000_completion_rate")),
        read_float(row.get("completion_rate_last_1000")),
        read_float(row.get("best_window_500_completion_rate")),
        read_float(row.get("avg_max_x_last_1000")),
    )


def discover_csvs(root, include_backups=False):
    root = Path(root)
    for path in root.rglob("*.csv"):
        if not include_backups and "backups" in path.parts:
            continue
        yield path


def write_summary(rows, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    column: format_optional(row.get(column))
                    if column not in {"csv_path", "csv_type"}
                    else row.get(column, "")
                    for column in SUMMARY_COLUMNS
                }
            )


def print_ranking(rows, limit=15):
    ranked = sorted(rows, key=ranking_key, reverse=True)
    print("Ranking mejores CSVs historicos")
    for index, row in enumerate(ranked[:limit], start=1):
        print(
            f"{index}. {row['csv_path']} | "
            f"type={row['csv_type']} | "
            f"best1000={format_optional(row.get('best_window_1000_completion_rate'))} | "
            f"last1000={format_optional(row.get('completion_rate_last_1000'))} | "
            f"best500={format_optional(row.get('best_window_500_completion_rate'))} | "
            f"avg_x_last1000={format_optional(row.get('avg_max_x_last_1000'))}"
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Analizar CSVs historicos DQN Mario")
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", default="analysis/historical_csv_summary.csv")
    parser.add_argument("--include_backups", action="store_true")
    parser.add_argument("--ranking_limit", type=int, default=15)
    return parser.parse_args()


def main():
    args = parse_args()
    summaries = []
    for csv_path in discover_csvs(args.root, include_backups=args.include_backups):
        try:
            summary = analyze_csv(csv_path)
        except Exception as exc:
            print(f"WARNING: no se pudo analizar {csv_path}: {exc}")
            continue
        if summary is not None:
            summaries.append(summary)

    output_path = Path(args.output)
    write_summary(summaries, output_path)
    print(f"Resumen guardado en: {output_path}")
    print_ranking(summaries, limit=args.ranking_limit)


if __name__ == "__main__":
    main()
