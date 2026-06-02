#!/usr/bin/env python
"""Read-only diagnosis for the active World 1-2 training CSV.

The script only reads the metrics CSV and writes summary artifacts under
analysis/. It is safe to run while training is appending rows: malformed or
partial rows at the end are ignored.
"""

import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_METRICS_GLOB = (
    "results_v18_rebuild_v14_25k/1-2/seed42/*/dqn_seed42_episodes*.csv"
)
DEFAULT_OUTPUT_CSV = "analysis/one_two_current_diagnosis.csv"
DEFAULT_OUTPUT_MD = "analysis/one_two_current_diagnosis.md"
THRESHOLDS = (500, 700, 900, 1200)


def parse_int(value, default=0):
    try:
        if value in (None, ""):
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def parse_float(value, default=0.0):
    try:
        if value in (None, ""):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def find_latest_metrics(project_root, pattern):
    candidates = []
    for path in project_root.glob(pattern):
        if path.name.endswith("_eval.csv"):
            continue
        if path.is_file():
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError(f"No metrics CSV matched: {pattern}")
    return max(candidates, key=lambda item: item.stat().st_mtime)


def load_rows(csv_path):
    rows = []
    with csv_path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            episode = parse_int(row.get("episode"), default=-1)
            if episode <= 0:
                continue
            # Active training can leave a partial final row. Require the core
            # columns used below to be parseable before accepting it.
            if "max_x_pos" not in row or "completed" not in row:
                continue
            row["_episode"] = episode
            row["_max_x_pos"] = parse_int(row.get("max_x_pos"))
            row["_completed"] = parse_int(row.get("completed"))
            row["_death_position"] = parse_int(row.get("death_position"))
            row["_died"] = parse_int(row.get("died"))
            row["_epsilon"] = parse_float(row.get("epsilon"))
            row["_curriculum_phase"] = parse_int(row.get("curriculum_phase"))
            row["_best_x_ever_seen"] = parse_int(row.get("best_x_ever_seen"))
            row["_avg_x_delta_recent_steps"] = parse_float(
                row.get("avg_x_delta_recent_steps")
            )
            rows.append(row)
    if not rows:
        raise ValueError(f"No valid episode rows found in {csv_path}")
    rows.sort(key=lambda row: row["_episode"])
    return rows


def tail(rows, window):
    return rows[-min(window, len(rows)) :]


def previous_window(rows, window):
    if len(rows) <= window:
        return []
    end = len(rows) - window
    start = max(0, end - window)
    return rows[start:end]


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def completion_rate(rows):
    return mean(row["_completed"] for row in rows)


def avg_max_x(rows):
    return mean(row["_max_x_pos"] for row in rows)


def bucket_death_position(position):
    if position <= 0:
        return "none"
    if position < 500:
        return "1-499"
    if position < 700:
        return "500-699"
    if position < 900:
        return "700-899"
    if position < 1200:
        return "900-1199"
    return "1200+"


def format_counter(counter):
    if not counter:
        return ""
    return "; ".join(f"{key}:{value}" for key, value in counter.items())


def phase_ranges(rows):
    ranges = []
    start_episode = rows[0]["_episode"]
    current_phase = rows[0]["_curriculum_phase"]
    previous_episode = start_episode

    for row in rows[1:]:
        phase = row["_curriculum_phase"]
        episode = row["_episode"]
        if phase != current_phase:
            ranges.append((current_phase, start_episode, previous_episode))
            start_episode = episode
            current_phase = phase
        previous_episode = episode

    ranges.append((current_phase, start_episode, previous_episode))
    return ranges


def format_phase_ranges(ranges):
    return "; ".join(
        f"phase{phase}:{start}-{end}" if start != end else f"phase{phase}:{start}"
        for phase, start, end in ranges
    )


def classify_progress(rows, best_episode, best_x):
    last_episode = rows[-1]["_episode"]
    episodes_since_best = last_episode - best_episode
    last_500 = tail(rows, 500)
    prev_500 = previous_window(rows, 500)
    last_100 = tail(rows, 100)
    prev_100 = previous_window(rows, 100)

    avg_500_delta = avg_max_x(last_500) - avg_max_x(prev_500) if prev_500 else 0.0
    avg_100_delta = avg_max_x(last_100) - avg_max_x(prev_100) if prev_100 else 0.0
    recent_completion = completion_rate(last_500)

    if recent_completion > 0.0:
        return "progressing_completion_seen", avg_100_delta, avg_500_delta
    if episodes_since_best <= min(500, max(50, len(rows) // 10)):
        return "progressing_recent_best_x", avg_100_delta, avg_500_delta
    if avg_500_delta >= 50.0:
        return "progressing_avg_max_x_rising", avg_100_delta, avg_500_delta
    if best_x <= 700 and avg_500_delta < 25.0 and recent_completion == 0.0:
        return "stagnating_near_early_1_2", avg_100_delta, avg_500_delta
    return "unclear_slow_or_noisy", avg_100_delta, avg_500_delta


def build_summary(csv_path, rows):
    last = rows[-1]
    best_row = max(rows, key=lambda row: row["_max_x_pos"])
    best_x = max(max(row["_max_x_pos"] for row in rows), last["_best_x_ever_seen"])
    best_episode = best_row["_episode"]
    status, avg_100_delta, avg_500_delta = classify_progress(
        rows,
        best_episode=best_episode,
        best_x=best_x,
    )

    death_rows = [
        row for row in rows if row["_died"] and row["_death_position"] > 0
    ]
    death_buckets = Counter(
        bucket_death_position(row["_death_position"]) for row in death_rows
    )
    death_top = Counter(row["_death_position"] for row in death_rows).most_common(10)
    phase_counts = Counter(row["_curriculum_phase"] for row in rows)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_csv": str(csv_path),
        "last_episode": last["_episode"],
        "row_count": len(rows),
        "best_x_ever_seen": best_x,
        "best_x_episode": best_episode,
        "episodes_since_best_x": last["_episode"] - best_episode,
        "current_epsilon": last["_epsilon"],
        "current_curriculum_phase": last["_curriculum_phase"],
        "curriculum_phase_counts": format_counter(dict(sorted(phase_counts.items()))),
        "curriculum_phase_ranges": format_phase_ranges(phase_ranges(rows)),
        "death_count": len(death_rows),
        "death_position_buckets": format_counter(death_buckets),
        "death_position_top10": "; ".join(
            f"{position}:{count}" for position, count in death_top
        ),
        "progress_status": status,
        "avg_max_x_delta_last100_vs_prev100": round(avg_100_delta, 3),
        "avg_max_x_delta_last500_vs_prev500": round(avg_500_delta, 3),
        "last_avg_x_delta_recent_steps": last["_avg_x_delta_recent_steps"],
    }

    for window in (100, 500, 1000):
        sample = tail(rows, window)
        summary[f"avg_max_x_last_{window}"] = round(avg_max_x(sample), 3)
        summary[f"completion_last_{window}"] = round(completion_rate(sample), 6)
        summary[f"rows_last_{window}"] = len(sample)

    for threshold in THRESHOLDS:
        count = sum(1 for row in rows if row["_max_x_pos"] >= threshold)
        summary[f"episodes_max_x_ge_{threshold}"] = count
        summary[f"episodes_max_x_ge_{threshold}_pct"] = round(count / len(rows), 6)

    return summary


def write_summary_csv(summary, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)


def write_summary_md(summary, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Diagnostico actual de World 1-2",
        "",
        f"- CSV fuente: `{summary['source_csv']}`",
        f"- Generado UTC: `{summary['generated_at_utc']}`",
        f"- Ultimo episodio registrado: {summary['last_episode']}",
        f"- Best x ever seen: {summary['best_x_ever_seen']} "
        f"(episodio {summary['best_x_episode']}; "
        f"{summary['episodes_since_best_x']} episodios desde entonces)",
        f"- Epsilon actual: {summary['current_epsilon']:.4f}",
        f"- Fase actual de curriculum: {summary['current_curriculum_phase']}",
        f"- Estado de progreso: `{summary['progress_status']}`",
        "",
        "## Ventanas moviles",
        "",
        "| ventana | avg_max_x | completion | filas |",
        "| --- | ---: | ---: | ---: |",
    ]
    for window in (100, 500, 1000):
        lines.append(
            f"| last {window} | {summary[f'avg_max_x_last_{window}']:.3f} | "
            f"{summary[f'completion_last_{window}']:.6f} | "
            f"{summary[f'rows_last_{window}']} |"
        )

    lines.extend(
        [
            "",
            "## Cruces de umbral",
            "",
        "| umbral | episodios >= umbral | proporcion |",
            "| --- | ---: | ---: |",
        ]
    )
    for threshold in THRESHOLDS:
        lines.append(
            f"| x >= {threshold} | {summary[f'episodes_max_x_ge_{threshold}']} | "
            f"{summary[f'episodes_max_x_ge_{threshold}_pct']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Posiciones de muerte",
            "",
            f"- Muertes con posicion registrada: {summary['death_count']}",
            f"- Buckets: {summary['death_position_buckets'] or 'none'}",
            f"- Top posiciones exactas: {summary['death_position_top10'] or 'none'}",
            "",
            "## Curriculum",
            "",
            f"- Conteo por fase: {summary['curriculum_phase_counts']}",
            f"- Rangos por fase: {summary['curriculum_phase_ranges']}",
            "",
            "## Tendencia",
            "",
            "- avg_max_x last100 vs previous100 delta: "
            f"{summary['avg_max_x_delta_last100_vs_prev100']:.3f}",
            "- avg_max_x last500 vs previous500 delta: "
            f"{summary['avg_max_x_delta_last500_vs_prev500']:.3f}",
            "- Ultimo avg_x_delta_recent_steps: "
            f"{summary['last_avg_x_delta_recent_steps']:.3f}",
        ]
    )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Diagnose current SuperMarioBros-1-2 seed42 training CSV"
    )
    parser.add_argument("--metrics", default="")
    parser.add_argument("--metrics_glob", default=DEFAULT_METRICS_GLOB)
    parser.add_argument("--output_csv", default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--output_md", default=DEFAULT_OUTPUT_MD)
    return parser.parse_args()


def main():
    args = parse_args()
    project_root = Path.cwd()
    if args.metrics:
        csv_path = Path(args.metrics)
    else:
        csv_path = find_latest_metrics(project_root, args.metrics_glob)
    if not csv_path.is_absolute():
        csv_path = project_root / csv_path

    rows = load_rows(csv_path)
    summary = build_summary(csv_path, rows)
    write_summary_csv(summary, project_root / args.output_csv)
    write_summary_md(summary, project_root / args.output_md)

    print(f"Wrote {args.output_csv}")
    print(f"Wrote {args.output_md}")
    print(
        "status={status} last_episode={episode} best_x={best_x} epsilon={epsilon:.4f}".format(
            status=summary["progress_status"],
            episode=summary["last_episode"],
            best_x=summary["best_x_ever_seen"],
            epsilon=summary["current_epsilon"],
        )
    )


if __name__ == "__main__":
    main()
