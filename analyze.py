from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

try:
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise SystemExit(
        "Falta una dependencia. Instala las dependencias con: "
        "pip install -r requirements.txt"
    ) from exc


ESSENTIAL_COLUMNS = ("episode", "reward", "max_x_pos")
NUMERIC_COLUMNS = (
    "episode",
    "reward",
    "raw_reward",
    "shaped_reward",
    "steps",
    "episode_duration",
    "x_pos",
    "x_position",
    "max_x_pos",
    "survival_time",
    "avg_x_delta_recent_steps",
    "avg_x_delta_last_50_steps",
)
BOOL_COLUMNS = ("completed", "died")


def load_data(csv_path: str | Path) -> pd.DataFrame:
    """Load one training CSV and normalize known schema variants."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo CSV: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"El CSV esta vacio: {path}")

    df.columns = [str(column).strip().lower() for column in df.columns]
    warnings: list[str] = []

    if "x_pos" not in df.columns and "x_position" in df.columns:
        df = df.rename(columns={"x_position": "x_pos"})
    elif "x_pos" in df.columns and "x_position" in df.columns:
        df["x_pos"] = df["x_pos"].fillna(df["x_position"])

    if "max_x_pos" not in df.columns and "x_pos" in df.columns:
        df["max_x_pos"] = df["x_pos"]
        warnings.append("No se encontro max_x_pos; se uso x_pos como aproximacion.")
    if "x_pos" not in df.columns and "max_x_pos" in df.columns:
        df["x_pos"] = df["max_x_pos"]
        warnings.append("No se encontro x_pos/x_position; se uso max_x_pos como x_pos.")

    if (
        "avg_x_delta_recent_steps" not in df.columns
        and "avg_x_delta_last_50_steps" in df.columns
    ):
        df["avg_x_delta_recent_steps"] = df["avg_x_delta_last_50_steps"]
    if (
        "avg_x_delta_last_50_steps" not in df.columns
        and "avg_x_delta_recent_steps" in df.columns
    ):
        df["avg_x_delta_last_50_steps"] = df["avg_x_delta_recent_steps"]

    if "steps" not in df.columns:
        if "episode_duration" in df.columns:
            df["steps"] = df["episode_duration"]
            warnings.append("No se encontro steps; se uso episode_duration.")
        elif "survival_time" in df.columns:
            df["steps"] = df["survival_time"]
            warnings.append("No se encontro steps; se uso survival_time.")
        else:
            df["steps"] = np.nan
            warnings.append("No se encontro steps; las metricas de pasos altos quedan en 0.")

    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    for column in BOOL_COLUMNS:
        if column in df.columns:
            df[column] = _to_bool_series(df[column])
        else:
            df[column] = False
            warnings.append(f"No se encontro {column}; se asume False.")

    missing = [column for column in ESSENTIAL_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(
            "Faltan columnas esenciales en el CSV: " + ", ".join(missing)
        )

    before_drop = len(df)
    df = df.dropna(subset=["episode", "reward", "max_x_pos"]).copy()
    dropped = before_drop - len(df)
    if dropped:
        warnings.append(f"Se descartaron {dropped} filas sin episode/reward/max_x_pos.")
    if df.empty:
        raise ValueError("No quedaron filas validas despues de limpiar el CSV.")

    df = df.sort_values("episode").reset_index(drop=True)
    df.attrs["source_path"] = str(path)
    df.attrs["warnings"] = warnings
    return df


def compute_metrics(df: pd.DataFrame, last_percentage: float = 0.3) -> dict[str, Any]:
    """Compute global metrics and metrics over the last percentage window."""
    last_df = analyze_last_window(df, percentage=last_percentage)
    high_step_count = int((df["steps"].fillna(0) > 1000).sum())

    return {
        "total_episodes": int(len(df)),
        "last_window_percentage": float(last_percentage),
        "last_window_episodes": int(len(last_df)),
        "reward_mean_total": _safe_mean(df["reward"]),
        "reward_mean_last_window": _safe_mean(last_df["reward"]),
        "max_x_pos_max": _safe_max(df["max_x_pos"]),
        "max_x_pos_mean_last_window": _safe_mean(last_df["max_x_pos"]),
        "max_x_pos_median": _safe_median(df["max_x_pos"]),
        "completion_rate_pct": float(df["completed"].mean() * 100.0),
        "death_rate_pct": float(df["died"].mean() * 100.0),
        "total_completions": int(df["completed"].sum()),
        "high_step_episodes": high_step_count,
    }


def analyze_blocks(df: pd.DataFrame, block_size: int = 100) -> pd.DataFrame:
    """Aggregate training metrics by episode blocks."""
    if block_size <= 0:
        raise ValueError("block_size debe ser mayor que 0.")

    work = df.copy()
    first_episode = int(work["episode"].min())
    work["_block_id"] = ((work["episode"] - first_episode) // block_size).astype(int) + 1

    blocks = (
        work.groupby("_block_id", as_index=False)
        .agg(
            start_episode=("episode", "min"),
            end_episode=("episode", "max"),
            episodes=("episode", "count"),
            reward_mean=("reward", "mean"),
            max_x_pos_mean=("max_x_pos", "mean"),
            completions=("completed", "sum"),
            deaths=("died", "sum"),
        )
        .rename(columns={"_block_id": "block"})
    )

    blocks["start_episode"] = blocks["start_episode"].astype(int)
    blocks["end_episode"] = blocks["end_episode"].astype(int)
    blocks["episodes"] = blocks["episodes"].astype(int)
    blocks["completions"] = blocks["completions"].astype(int)
    blocks["deaths"] = blocks["deaths"].astype(int)
    return blocks


def detect_agent_state(
    df: pd.DataFrame,
    metrics: dict[str, Any],
    blocks: pd.DataFrame,
    last_percentage: float = 0.3,
) -> dict[str, Any]:
    """Classify the agent state using progress, reward and completions."""
    last_df = analyze_last_window(df, percentage=last_percentage)
    first_df = df.head(len(last_df))

    first_reward = _safe_mean(first_df["reward"])
    last_reward = _safe_mean(last_df["reward"])
    first_x = _safe_mean(first_df["max_x_pos"])
    last_x = _safe_mean(last_df["max_x_pos"])
    x_delta = last_x - first_x
    reward_delta = last_reward - first_reward

    x_values = blocks["max_x_pos_mean"].to_numpy(dtype=float)
    reward_values = blocks["reward_mean"].to_numpy(dtype=float)
    x_slope = _normalized_slope(x_values)
    reward_slope = _normalized_slope(reward_values)

    last_completion_rate = float(last_df["completed"].mean())
    total_completions = metrics["total_completions"]
    max_consecutive_completions = _max_consecutive_true(df["completed"])

    no_progress = (
        metrics["max_x_pos_max"] < 500
        or (x_delta <= max(50.0, abs(first_x) * 0.05) and x_slope < 0.02)
    )
    very_low_reward = last_reward < -1000 and reward_delta <= 0
    sustained_completions = (
        total_completions >= 3
        and (last_completion_rate >= 0.05 or max_consecutive_completions >= 3)
    )
    isolated_completions = total_completions > 0 and not sustained_completions
    improving_x = x_delta > max(100.0, abs(first_x) * 0.15) or x_slope >= 0.05
    improving_reward = reward_delta > max(50.0, abs(first_reward) * 0.10) or reward_slope >= 0.05

    reasons: list[str] = []
    if very_low_reward and no_progress and total_completions == 0:
        state = "colapsado"
        reasons.append("reward reciente muy bajo y sin progreso espacial sostenido")
    elif sustained_completions:
        state = "convergente"
        reasons.append("hay completaciones repetidas o una tasa reciente consistente")
    elif isolated_completions:
        state = "inestable"
        reasons.append("hay completaciones, pero aparecen de forma aislada")
    elif improving_x or (improving_reward and not no_progress):
        state = "aprendiendo"
        reasons.append("max_x_pos o reward mejoran en la ventana reciente")
    else:
        state = "estancado"
        reasons.append("max_x_pos no muestra una mejora clara entre inicio y final")

    if improving_reward:
        reasons.append("el reward mejora respecto al inicio")
    if improving_x:
        reasons.append("el progreso horizontal mejora respecto al inicio")
    if total_completions == 0:
        reasons.append("no hay completaciones registradas")
    if metrics["death_rate_pct"] > 80:
        reasons.append("la tasa de muerte es alta")

    interpretation = _build_interpretation(
        state=state,
        improving_reward=improving_reward,
        improving_x=improving_x,
        isolated_completions=isolated_completions,
        sustained_completions=sustained_completions,
        death_rate_pct=metrics["death_rate_pct"],
    )

    return {
        "state": state,
        "interpretation": interpretation,
        "reasons": reasons,
        "first_reward_mean": first_reward,
        "last_reward_mean": last_reward,
        "reward_delta": reward_delta,
        "first_max_x_pos_mean": first_x,
        "last_max_x_pos_mean": last_x,
        "max_x_pos_delta": x_delta,
        "block_max_x_pos_trend": x_slope,
        "block_reward_trend": reward_slope,
        "last_completion_rate_pct": last_completion_rate * 100.0,
        "max_consecutive_completions": max_consecutive_completions,
    }


def plot_metrics(
    df: pd.DataFrame,
    blocks: pd.DataFrame,
    window: int = 100,
    output_path: str | Path | None = None,
    show: bool = True,
) -> Path | None:
    """Plot reward, max_x_pos, completions by block and deaths by block."""
    if window <= 0:
        raise ValueError("window debe ser mayor que 0.")

    episodes = df["episode"]
    reward_ma = df["reward"].rolling(window=window, min_periods=1).mean()
    max_x_ma = df["max_x_pos"].rolling(window=window, min_periods=1).mean()

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Analisis de entrenamiento DQN Mario", fontsize=14)

    axes[0, 0].plot(episodes, df["reward"], alpha=0.25, label="reward")
    axes[0, 0].plot(episodes, reward_ma, linewidth=2, label=f"media movil {window}")
    axes[0, 0].set_title("Reward por episodio")
    axes[0, 0].set_xlabel("Episodio")
    axes[0, 0].set_ylabel("Reward")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.25)

    axes[0, 1].plot(episodes, df["max_x_pos"], alpha=0.25, label="max_x_pos")
    axes[0, 1].plot(episodes, max_x_ma, linewidth=2, label=f"media movil {window}")
    axes[0, 1].set_title("Max x_pos por episodio")
    axes[0, 1].set_xlabel("Episodio")
    axes[0, 1].set_ylabel("max_x_pos")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.25)

    block_ids = blocks["block"]
    axes[1, 0].bar(block_ids, blocks["completions"], color="#2f7ed8")
    axes[1, 0].set_title("Completaciones por bloque")
    axes[1, 0].set_xlabel("Bloque")
    axes[1, 0].set_ylabel("Completaciones")
    axes[1, 0].grid(True, axis="y", alpha=0.25)

    axes[1, 1].bar(block_ids, blocks["deaths"], color="#d84a3a")
    axes[1, 1].set_title("Muertes por bloque")
    axes[1, 1].set_xlabel("Bloque")
    axes[1, 1].set_ylabel("Muertes")
    axes[1, 1].grid(True, axis="y", alpha=0.25)

    fig.tight_layout()

    saved_path = None
    if output_path is not None:
        saved_path = Path(output_path)
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(saved_path, dpi=150)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return saved_path


def compare_runs(
    run_a: str | Path,
    run_b: str | Path,
    last_percentage: float = 0.3,
) -> dict[str, Any]:
    """Compare two CSV runs and report whether run_a improves over run_b."""
    df_a = load_data(run_a)
    df_b = load_data(run_b)
    metrics_a = compute_metrics(df_a, last_percentage=last_percentage)
    metrics_b = compute_metrics(df_b, last_percentage=last_percentage)

    comparisons = [
        _compare_metric(
            "reward promedio",
            metrics_a["reward_mean_total"],
            metrics_b["reward_mean_total"],
            higher_is_better=True,
        ),
        _compare_metric(
            "max_x_pos maximo",
            metrics_a["max_x_pos_max"],
            metrics_b["max_x_pos_max"],
            higher_is_better=True,
        ),
        _compare_metric(
            "completaciones",
            metrics_a["total_completions"],
            metrics_b["total_completions"],
            higher_is_better=True,
        ),
        _compare_metric(
            "tasa de muerte",
            metrics_a["death_rate_pct"],
            metrics_b["death_rate_pct"],
            higher_is_better=False,
        ),
    ]

    score = sum(item["score"] for item in comparisons)
    label_a = _run_label(run_a)
    label_b = _run_label(run_b)
    if score > 0:
        verdict = "mejora"
    elif score < 0:
        verdict = "empeora"
    else:
        verdict = "queda mixto o similar"

    summary = f"run_a ({label_a}) {verdict} respecto a run_b ({label_b})."
    return {
        "run_a": str(run_a),
        "run_b": str(run_b),
        "label_a": label_a,
        "label_b": label_b,
        "metrics_a": metrics_a,
        "metrics_b": metrics_b,
        "comparisons": comparisons,
        "score": score,
        "verdict": verdict,
        "summary": summary,
        "warnings_a": df_a.attrs.get("warnings", []),
        "warnings_b": df_b.attrs.get("warnings", []),
    }


def generate_report(
    output_path: str | Path,
    source_path: str | Path | None = None,
    metrics: dict[str, Any] | None = None,
    blocks: pd.DataFrame | None = None,
    state_info: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
    comparison: dict[str, Any] | None = None,
) -> Path:
    """Write a text report for one run or a comparison between two runs."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if comparison is not None:
        text = _format_comparison_report(comparison)
    else:
        if source_path is None or metrics is None or blocks is None or state_info is None:
            raise ValueError("Faltan datos para generar el reporte del run.")
        text = _format_single_run_report(
            source_path=source_path,
            metrics=metrics,
            blocks=blocks,
            state_info=state_info,
            warnings=warnings or [],
        )

    path.write_text(text, encoding="utf-8")
    return path


def analyze_last_window(df: pd.DataFrame, percentage: float = 0.3) -> pd.DataFrame:
    """Return the last percentage of episodes, with at least one row."""
    if not 0 < percentage <= 1:
        raise ValueError("percentage debe estar entre 0 y 1.")

    window_size = max(1, int(np.ceil(len(df) * percentage)))
    return df.tail(window_size).copy()


def _to_bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() == series.notna().sum():
        return numeric.fillna(0).astype(float) != 0

    normalized = series.astype(str).str.strip().str.lower()
    true_values = {"1", "true", "t", "yes", "y", "si", "completed", "success"}
    false_values = {"0", "false", "f", "no", "n", "nan", "none", ""}
    parsed = normalized.map(
        lambda value: True
        if value in true_values
        else False
        if value in false_values
        else np.nan
    )
    return parsed.fillna(False).astype(bool)


def _safe_mean(series: pd.Series) -> float:
    return float(series.dropna().mean()) if series.dropna().size else 0.0


def _safe_median(series: pd.Series) -> float:
    return float(series.dropna().median()) if series.dropna().size else 0.0


def _safe_max(series: pd.Series) -> float:
    return float(series.dropna().max()) if series.dropna().size else 0.0


def _normalized_slope(values: np.ndarray) -> float:
    clean = values[np.isfinite(values)]
    if clean.size < 2:
        return 0.0
    x = np.arange(clean.size, dtype=float)
    slope = float(np.polyfit(x, clean, 1)[0])
    scale = max(abs(float(np.nanmean(clean))), 1.0)
    return slope / scale


def _max_consecutive_true(series: pd.Series) -> int:
    best = 0
    current = 0
    for value in series.astype(bool):
        if value:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def _build_interpretation(
    state: str,
    improving_reward: bool,
    improving_x: bool,
    isolated_completions: bool,
    sustained_completions: bool,
    death_rate_pct: float,
) -> str:
    if state == "colapsado":
        return (
            "El agente parece colapsado: el reward reciente es muy bajo y no hay "
            "avance horizontal suficiente. Conviene revisar shaping, epsilon y "
            "estabilidad del replay."
        )
    if state == "estancado":
        return (
            "El agente esta estancado: no se observa mejora clara en max_x_pos. "
            "Puede estar repitiendo una politica local que sobrevive pero no avanza."
        )
    if state == "convergente" or sustained_completions:
        return (
            "El agente muestra comportamiento convergente: hay completaciones "
            "repetidas y una senal de estabilidad en la politica."
        )
    if state == "inestable" or isolated_completions:
        if improving_reward and not improving_x:
            return (
                "El agente mejora en reward, pero no en estabilidad espacial. "
                "Existen completaciones aisladas, lo que indica que la politica "
                "aun no converge."
            )
        return (
            "El agente es inestable: existen completaciones aisladas, pero no "
            "aparecen con suficiente frecuencia como para hablar de convergencia."
        )
    if improving_reward and improving_x:
        return (
            "El agente esta aprendiendo: mejoran reward y max_x_pos, aunque todavia "
            "hay que validar si esa mejora se traduce en completaciones frecuentes."
        )
    if improving_reward:
        return (
            "El agente muestra mejora en reward, pero el progreso espacial todavia "
            "no es contundente. La politica podria estar optimizando supervivencia "
            "sin resolver el nivel."
        )
    if improving_x:
        return (
            "El agente muestra mejora progresiva en max_x_pos, pero el reward no "
            "acompana con la misma claridad."
        )
    if death_rate_pct > 80:
        return (
            "El agente mantiene una tasa de muerte alta y no muestra una mejora "
            "robusta. El entrenamiento parece fragil."
        )
    return "El agente muestra senales mixtas sin una tendencia dominante clara."


def _compare_metric(
    name: str,
    value_a: float,
    value_b: float,
    higher_is_better: bool,
) -> dict[str, Any]:
    diff = float(value_a - value_b)
    tolerance = max(1e-9, abs(value_b) * 0.001)
    if abs(diff) <= tolerance:
        direction = "similar"
        score = 0
    else:
        improved = diff > 0 if higher_is_better else diff < 0
        direction = "mejora" if improved else "empeora"
        score = 1 if improved else -1
    return {
        "metric": name,
        "run_a": float(value_a),
        "run_b": float(value_b),
        "diff": diff,
        "direction": direction,
        "score": score,
    }


def _run_label(path: str | Path) -> str:
    source = Path(path)
    if source.parent.name and str(source.parent) != ".":
        return f"{source.parent.name}/{source.stem}"
    return source.stem


def _format_number(value: float) -> str:
    if isinstance(value, (int, np.integer)):
        return str(value)
    if abs(float(value)) >= 1000:
        return f"{float(value):,.2f}"
    return f"{float(value):.3f}"


def _format_metrics(metrics: dict[str, Any]) -> str:
    last_pct = int(round(metrics["last_window_percentage"] * 100))
    lines = [
        f"episodios totales: {metrics['total_episodes']}",
        f"reward promedio total: {_format_number(metrics['reward_mean_total'])}",
        f"reward promedio ultimo {last_pct}%: {_format_number(metrics['reward_mean_last_window'])}",
        f"max_x_pos maximo: {_format_number(metrics['max_x_pos_max'])}",
        f"max_x_pos promedio ultimo {last_pct}%: {_format_number(metrics['max_x_pos_mean_last_window'])}",
        f"mediana max_x_pos: {_format_number(metrics['max_x_pos_median'])}",
        f"tasa de completacion: {_format_number(metrics['completion_rate_pct'])}%",
        f"tasa de muerte: {_format_number(metrics['death_rate_pct'])}%",
        f"completaciones totales: {metrics['total_completions']}",
        f"episodios con pasos > 1000: {metrics['high_step_episodes']}",
    ]
    return "\n".join(lines)


def _format_block_table(blocks: pd.DataFrame, max_rows: int = 20) -> str:
    columns = [
        "block",
        "start_episode",
        "end_episode",
        "reward_mean",
        "max_x_pos_mean",
        "completions",
        "deaths",
    ]
    table = blocks[columns].copy()
    if len(table) > max_rows:
        head = table.head(max_rows // 2)
        tail = table.tail(max_rows // 2)
        table = pd.concat([head, tail], ignore_index=True)
    return table.to_string(index=False, float_format=lambda value: f"{value:.2f}")


def _format_single_run_report(
    source_path: str | Path,
    metrics: dict[str, Any],
    blocks: pd.DataFrame,
    state_info: dict[str, Any],
    warnings: list[str],
) -> str:
    lines = [
        "ANALISIS DQN SUPER MARIO BROS",
        f"archivo: {source_path}",
        "",
        "METRICAS",
        _format_metrics(metrics),
        "",
        "ESTADO DEL AGENTE",
        f"clasificacion: {state_info['state']}",
        f"interpretacion: {state_info['interpretation']}",
        "",
        "SENALES DETECTADAS",
    ]
    lines.extend(f"- {reason}" for reason in state_info["reasons"])
    lines.extend(
        [
            "",
            "TENDENCIAS",
            f"reward inicio: {_format_number(state_info['first_reward_mean'])}",
            f"reward final: {_format_number(state_info['last_reward_mean'])}",
            f"delta reward: {_format_number(state_info['reward_delta'])}",
            f"max_x_pos inicio: {_format_number(state_info['first_max_x_pos_mean'])}",
            f"max_x_pos final: {_format_number(state_info['last_max_x_pos_mean'])}",
            f"delta max_x_pos: {_format_number(state_info['max_x_pos_delta'])}",
            f"completacion ultimo bloque temporal: {_format_number(state_info['last_completion_rate_pct'])}%",
            f"racha maxima de completaciones: {state_info['max_consecutive_completions']}",
            "",
            "BLOQUES",
            _format_block_table(blocks),
        ]
    )

    if warnings:
        lines.extend(["", "ADVERTENCIAS"])
        lines.extend(f"- {warning}" for warning in warnings)

    return "\n".join(lines) + "\n"


def _format_comparison_report(comparison: dict[str, Any]) -> str:
    lines = [
        "COMPARACION DE RUNS DQN SUPER MARIO BROS",
        f"run_a: {comparison['run_a']}",
        f"run_b: {comparison['run_b']}",
        "",
        "RESUMEN",
        comparison["summary"],
        "",
        "METRICAS RUN_A",
        _format_metrics(comparison["metrics_a"]),
        "",
        "METRICAS RUN_B",
        _format_metrics(comparison["metrics_b"]),
        "",
        "DIFERENCIAS",
    ]
    for item in comparison["comparisons"]:
        lines.append(
            f"- {item['metric']}: run_a={_format_number(item['run_a'])}, "
            f"run_b={_format_number(item['run_b'])}, "
            f"diff={_format_number(item['diff'])}, {item['direction']}"
        )

    if comparison["warnings_a"] or comparison["warnings_b"]:
        lines.extend(["", "ADVERTENCIAS"])
        lines.extend(f"- run_a: {warning}" for warning in comparison["warnings_a"])
        lines.extend(f"- run_b: {warning}" for warning in comparison["warnings_b"])

    return "\n".join(lines) + "\n"


def _print_single_run(
    source_path: Path,
    metrics: dict[str, Any],
    blocks: pd.DataFrame,
    state_info: dict[str, Any],
    warnings: list[str],
) -> None:
    print(f"\nArchivo: {source_path}")
    print("\nMetricas clave")
    print(_format_metrics(metrics))
    print("\nEstado del agente")
    print(f"{state_info['state']}: {state_info['interpretation']}")
    print("\nAnalisis por bloques")
    print(_format_block_table(blocks))
    if warnings:
        print("\nAdvertencias")
        for warning in warnings:
            print(f"- {warning}")


def _print_comparison(comparison: dict[str, Any]) -> None:
    print("\nComparacion")
    print(comparison["summary"])
    print("\nDiferencias")
    for item in comparison["comparisons"]:
        print(
            f"- {item['metric']}: run_a={_format_number(item['run_a'])}, "
            f"run_b={_format_number(item['run_b'])}, "
            f"diff={_format_number(item['diff'])}, {item['direction']}"
        )


def _default_report_path(file_path: str | Path, output_dir: str | Path | None) -> Path:
    source = Path(file_path)
    directory = Path(output_dir) if output_dir is not None else source.parent
    return directory / f"{source.stem}_analysis.txt"


def _default_plot_path(file_path: str | Path, output_dir: str | Path | None) -> Path:
    source = Path(file_path)
    directory = Path(output_dir) if output_dir is not None else source.parent
    return directory / f"{source.stem}_analysis.png"


def _default_comparison_report_path(
    run_a: str | Path,
    run_b: str | Path,
    output_dir: str | Path | None,
) -> Path:
    source_a = Path(run_a)
    source_b = Path(run_b)
    directory = Path(output_dir) if output_dir is not None else source_a.parent
    return directory / f"{source_a.stem}_vs_{source_b.stem}_comparison.txt"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analiza CSVs de entrenamiento DQN en Super Mario Bros."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--file", help="CSV de entrenamiento a analizar.")
    mode.add_argument(
        "--compare",
        nargs=2,
        metavar=("RUN_A", "RUN_B"),
        help="Compara dos CSVs: run_a contra run_b.",
    )
    parser.add_argument("--block-size", type=int, default=100, help="Tamano de bloque.")
    parser.add_argument(
        "--window",
        type=int,
        default=100,
        help="Ventana de media movil para los graficos.",
    )
    parser.add_argument(
        "--last-percentage",
        type=float,
        default=0.3,
        help="Porcentaje final usado para metricas recientes.",
    )
    parser.add_argument(
        "--output-dir",
        help="Directorio opcional para guardar reportes y graficos.",
    )
    parser.add_argument("--report", help="Ruta exacta para guardar el reporte .txt.")
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="No muestra graficos en pantalla.",
    )
    parser.add_argument(
        "--no-save-plot",
        action="store_true",
        help="No guarda el grafico en PNG.",
    )
    args = parser.parse_args()

    if args.file:
        source_path = Path(args.file)
        df = load_data(source_path)
        metrics = compute_metrics(df, last_percentage=args.last_percentage)
        blocks = analyze_blocks(df, block_size=args.block_size)
        state_info = detect_agent_state(
            df,
            metrics,
            blocks,
            last_percentage=args.last_percentage,
        )

        report_path = Path(args.report) if args.report else _default_report_path(
            source_path,
            args.output_dir,
        )
        generate_report(
            output_path=report_path,
            source_path=source_path,
            metrics=metrics,
            blocks=blocks,
            state_info=state_info,
            warnings=df.attrs.get("warnings", []),
        )

        _print_single_run(
            source_path=source_path,
            metrics=metrics,
            blocks=blocks,
            state_info=state_info,
            warnings=df.attrs.get("warnings", []),
        )
        print(f"\nReporte guardado en: {report_path}")

        plot_path = None
        if not args.no_save_plot:
            plot_path = _default_plot_path(source_path, args.output_dir)
        saved_plot = plot_metrics(
            df,
            blocks,
            window=args.window,
            output_path=plot_path,
            show=not args.no_show,
        )
        if saved_plot:
            print(f"Grafico guardado en: {saved_plot}")
        return

    run_a, run_b = args.compare
    comparison = compare_runs(run_a, run_b, last_percentage=args.last_percentage)
    report_path = Path(args.report) if args.report else _default_comparison_report_path(
        run_a,
        run_b,
        args.output_dir,
    )
    generate_report(output_path=report_path, comparison=comparison)
    _print_comparison(comparison)
    print(f"\nReporte guardado en: {report_path}")


if __name__ == "__main__":
    main()
