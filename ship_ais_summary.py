"""Write WAV-level AIS matching counts and a static distance violin plot."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def matched_wav_distances(summary: pd.DataFrame) -> pd.DataFrame:
    """Keep the closest match per distinct WAV, without counting duplicate TOMLs."""
    columns = ["wav_path", "distance_m"]
    if summary.empty or not {"matched", "wav_path", "distance_m"}.issubset(summary.columns):
        return pd.DataFrame(columns=columns)
    rows = summary.loc[summary["matched"].fillna(False).astype(bool), columns].copy()
    rows = rows.dropna(subset=["wav_path"])
    rows["wav_path"] = rows["wav_path"].map(lambda value: str(Path(value).resolve()))
    rows["distance_m"] = pd.to_numeric(rows["distance_m"], errors="coerce")
    rows = rows.loc[np.isfinite(rows["distance_m"]) & rows["distance_m"].ge(0)]
    return rows.sort_values("distance_m", kind="stable").drop_duplicates("wav_path").reset_index(drop=True)


def _write_violin(distances: np.ndarray, target: Path, within_1km: int) -> None:
    figure = Figure(figsize=(6.5, 6), dpi=180)
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    axes.set_title("Closest vessel distance", loc="left", fontsize=15, fontweight="bold", pad=18)
    axes.set_ylabel("Distance to vessel (km)")
    axes.set_xticks([1])
    axes.set_xticklabels(["AIS-matched WAVs"])
    axes.set_xlim(0.45, 1.55)
    axes.set_axisbelow(True)
    axes.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    axes.spines[["top", "right"]].set_visible(False)
    values = distances / 1000.0
    if len(values) >= 2 and not np.allclose(values, values[0]):
        violin = axes.violinplot(values, positions=[1], widths=0.65, showmedians=True,
                                 showextrema=True, points=150)
        for body in violin["bodies"]:
            body.set_facecolor("#238b8e")
            body.set_edgecolor("#146568")
            body.set_alpha(0.22)
            body.set_zorder(1)
        for name in ("cmedians", "cbars", "cmins", "cmaxes"):
            violin[name].set_color("#146568")
            violin[name].set_alpha(0.55)
            violin[name].set_zorder(2)
    elif len(values):
        # A single/constant value has no estimable KDE; show the measured distance.
        axes.hlines(values[0], 0.8, 1.2, color="#146568", linewidth=2, alpha=0.5, zorder=2)
    else:
        axes.text(0.5, 0.45, "No AIS-matched distances", transform=axes.transAxes,
                  ha="center", va="center", color="#64748b", fontsize=12)
    if len(values):
        jitter = np.random.default_rng(0).uniform(-0.12, 0.12, size=len(values))
        axes.scatter(1 + jitter, values, s=14, color="#146568", alpha=0.65,
                     edgecolors="white", linewidths=0.25, zorder=3, label="Individual WAVs")
    axes.axhline(1.0, color="#b85c25", linestyle="--", linewidth=1.5, label="1 km", zorder=2)
    axes.set_ylim(0, max(1.2, float(np.max(values)) * 1.1) if len(values) else 1.2)
    axes.legend(loc="upper right", frameon=False)
    figure.text(0.13, 0.035, f"Matched WAVs: {len(values):,}     Within 1 km: {within_1km:,}",
                fontsize=10, color="#334155")
    figure.subplots_adjust(left=0.14, right=0.95, bottom=0.15, top=0.88)
    figure.savefig(target, facecolor="white")
    figure.clear()


def write_overview_reports(
    summary: pd.DataFrame, wav_files: list[Path], output_root: str | Path,
) -> dict[str, int]:
    """Count distinct WAVs and save a TXT overview and a PNG violin plot."""
    folder = Path(output_root)
    folder.mkdir(parents=True, exist_ok=True)
    all_wavs = {str(Path(path).resolve()) for path in wav_files}
    matched = matched_wav_distances(summary)
    matched = matched.loc[matched["wav_path"].isin(all_wavs)]
    distances = matched["distance_m"].to_numpy(dtype=float)
    within_1km = int(np.count_nonzero(distances <= 1000.0))
    counts = {
        "total_wav_files": len(all_wavs),
        "matched_wav_files": len(matched),
        "within_1km_wav_files": within_1km,
    }
    updated_count = 0
    if {"toml_updated", "toml_file"}.issubset(summary.columns):
        updated = summary["toml_updated"].fillna(False).astype(bool)
        updated_count = summary.loc[updated, "toml_file"].nunique()
    text = (
        f"Total WAV files: {counts['total_wav_files']}\n"
        f"AIS-matched WAV files: {counts['matched_wav_files']}\n"
        f"Unmatched or skipped WAV files: {len(all_wavs) - len(matched)}\n"
        f"Matched WAV files within 1 km (<= 1000 m): {within_1km}\n"
        f"Matched WAV files beyond 1 km: {len(matched) - within_1km}\n"
        f"Updated TOML files: {updated_count}\n\n"
        "Counting unit: distinct WAV file paths under device/date/ship folders.\n"
        "Total WAV count includes files with missing or unreadable TOMLs.\n"
        "Duplicate TOML matches for one WAV use its smallest vessel distance.\n"
        "Distance includes horizontal separation and recording depth.\n"
    )
    (folder / "ais_match_overview.txt").write_text(text, encoding="utf-8")
    _write_violin(distances, folder / "distance_violin.png", within_1km)
    return counts
