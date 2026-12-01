"""Plot matched vessel routes and closest-approach positions in longitude/latitude."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator


@dataclass
class RouteGeometry:
    segments: np.ndarray
    observations: np.ndarray


def _near_longitude(longitudes, reference: float):
    return reference + (np.asarray(longitudes) - reference + 180) % 360 - 180


def route_geometry(
    rows: pd.DataFrame, match: dict, max_gap_seconds: float,
    reference_longitude: float | None = None,
) -> RouteGeometry:
    """Clip short AIS segments to the audio interval, preserving long data gaps."""
    reference = float(match["recording_longitude"]) if reference_longitude is None else reference_longitude
    times = pd.to_datetime(rows["dt_pos_utc"], utc=True).array.asi8
    start = pd.Timestamp(match["clip_start_time_utc"]).value
    end = pd.Timestamp(match["clip_end_time_utc"]).value
    first = max(0, int(np.searchsorted(times, start, side="left")) - 1)
    last = min(len(times), int(np.searchsorted(times, end, side="right")) + 1)
    times = times[first:last]
    lats = rows["latitude"].to_numpy(dtype=float)[first:last]
    lons = rows["longitude"].to_numpy(dtype=float)[first:last]
    inside = (times >= start) & (times <= end)
    observations = np.column_stack((_near_longitude(lons[inside], reference), lats[inside]))
    segments = []
    for k in range(len(times) - 1):
        t0, t1 = int(times[k]), int(times[k + 1])
        gap = t1 - t0
        if gap <= 0 or gap / 1e9 > max_gap_seconds or t1 < start or t0 > end:
            continue
        lower, upper = max(0.0, (start - t0) / gap), min(1.0, (end - t0) / gap)
        delta_lon = (lons[k + 1] - lons[k] + 180) % 360 - 180
        lon0 = float(_near_longitude(lons[k], reference))
        delta_lat = lats[k + 1] - lats[k]
        segments.append([
            [lon0 + lower * delta_lon, lats[k] + lower * delta_lat],
            [lon0 + upper * delta_lon, lats[k] + upper * delta_lat],
        ])
    return RouteGeometry(np.asarray(segments, dtype=float).reshape(-1, 2, 2), observations)


def _figure():
    figure = Figure(figsize=(7.5, 6.8), dpi=170)
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    axes.set_xlabel("Longitude (degrees)")
    axes.set_ylabel("Latitude (degrees)")
    axes.grid(color="#e5e7eb", linewidth=0.8)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    axes.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{(value + 180) % 360 - 180:.4f}"))
    axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.4f}"))
    axes.xaxis.set_major_locator(MaxNLocator(nbins=5))
    axes.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axes.tick_params(labelsize=9)
    figure.subplots_adjust(left=0.15, right=0.96, top=0.83, bottom=0.25)
    return figure, axes


def _set_limits(axes, points: list[np.ndarray]) -> None:
    coordinates = np.concatenate([part.reshape(-1, 2) for part in points if part.size], axis=0) if points else np.empty((0, 2))
    if not len(coordinates):
        return
    low, high = coordinates.min(axis=0), coordinates.max(axis=0)
    padding = np.maximum((high - low) * 0.12, 0.001)
    span = high - low + 2 * padding
    cosine = max(float(np.cos(np.radians(coordinates[:, 1].mean()))), 0.05)
    box = axes.get_position()
    width, height = axes.figure.get_size_inches()
    ratio = box.width * width / (box.height * height)
    # Expand the shorter dimension to fill the map without distorting distances.
    if span[0] * cosine / span[1] > ratio:
        span[1] = span[0] * cosine / ratio
    else:
        span[0] = span[1] * ratio / cosine
    center = (low + high) / 2
    axes.set_xlim(center[0] - span[0] / 2, center[0] + span[0] / 2)
    axes.set_ylim(center[1] - span[1] / 2, center[1] + span[1] / 2)
    axes.set_aspect(1 / cosine)


def _add_route(axes, geometry: RouteGeometry, alpha: float = 1.0, observations: bool = True):
    if len(geometry.segments):
        axes.add_collection(LineCollection(geometry.segments, colors="#238b8e", linewidths=1.7,
                                          alpha=alpha, zorder=2))
    if observations and len(geometry.observations):
        axes.scatter(*geometry.observations.T, color="#238b8e", s=16, alpha=0.8,
                     edgecolors="white", linewidths=0.3, zorder=3)


def _legend(axes, observations=False):
    handles = [Line2D([], [], color="#238b8e", label="Vessel route"),
               Line2D([], [], marker="*", linestyle="none", color="#25324a", markersize=11, label="Recorder"),
               Line2D([], [], marker="X", linestyle="none", color="#c34732", markersize=8, label="Closest approach")]
    if observations:
        handles.append(Line2D([], [], marker="o", linestyle="none", color="#238b8e", markersize=4, label="Observed AIS"))
    axes.legend(handles=handles, loc="best", fontsize=9, framealpha=0.9)


def _write_single_route(match: dict, geometry: RouteGeometry, target: Path) -> None:
    figure, axes = _figure()
    _add_route(axes, geometry)
    recorder = np.array([float(match["recording_longitude"]), float(match["recording_latitude"])])
    closest = np.array([float(_near_longitude(match["vessel_longitude"], recorder[0])), float(match["vessel_latitude"])])
    axes.plot([recorder[0], closest[0]], [recorder[1], closest[1]], color="#64748b",
              linestyle="--", linewidth=1.1, zorder=2)
    axes.scatter(*recorder, marker="*", s=180, color="#25324a", edgecolors="white", linewidths=0.7, zorder=5)
    axes.scatter(*closest, marker="X", s=100, color="#c34732", edgecolors="white", linewidths=0.7, zorder=6)
    _set_limits(axes, [geometry.segments, geometry.observations, recorder[None, :], closest[None, :]])
    _legend(axes, observations=True)
    figure.text(0.15, 0.95, "Vessel route and closest approach", fontsize=14, fontweight="bold")
    source = Path(match["toml_file"])
    figure.text(0.15, 0.91, f"MMSI {int(match['mmsi'])} | {source.parent.parent.name}/{source.parent.name}", fontsize=10, color="#475569")
    start = pd.Timestamp(match["clip_start_time_utc"]).strftime("%Y-%m-%d %H:%M:%S")
    end = pd.Timestamp(match["clip_end_time_utc"]).strftime("%Y-%m-%d %H:%M:%S")
    when = pd.Timestamp(match["closest_time_utc"]).strftime("%Y-%m-%d %H:%M:%S")
    figure.text(0.15, 0.05, f"Clip: {start} - {end} UTC\nClosest: {when} UTC\nDistance: {float(match['distance_m']):,.2f} m (including recording depth)",
                fontsize=9, color="#334155", linespacing=1.5)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, facecolor="white")
    figure.clear()


def write_route_plots(
    summary: pd.DataFrame, tracks: dict[int, pd.DataFrame], output_root: str | Path,
    *, max_gap_seconds: float = 300.0, progress: Callable[[str], None] | None = None,
) -> list[str | None]:
    """Write one route plot per matched TOML and one combined overview map."""
    folder = Path(output_root)
    folder.mkdir(parents=True, exist_ok=True)
    paths = [None] * len(summary)
    figure, axes = _figure()
    extent_points = []
    count = 0
    matched_rows = summary.loc[summary["matched"].fillna(False).astype(bool)] if "matched" in summary else summary.iloc[:0]
    recorder_points = set()
    for number, (position, row) in enumerate(matched_rows.iterrows(), start=1):
        match = row.to_dict()
        if progress:
            progress(f"[3/3 ROUTES] Plotting {number}/{len(matched_rows)}: {match['toml_file']}")
        geometry = route_geometry(tracks[int(match["mmsi"])], match, max_gap_seconds)
        source = Path(match["toml_file"])
        target = folder / "routes" / source.parent.parent.name / source.parent.name / f"{source.stem}_route.png"
        _write_single_route(match, geometry, target)
        paths[summary.index.get_loc(position)] = str(target.resolve())
        _add_route(axes, geometry, alpha=0.3, observations=False)
        recorder = np.array([float(match["recording_longitude"]), float(match["recording_latitude"])])
        closest = np.array([float(_near_longitude(match["vessel_longitude"], recorder[0])), float(match["vessel_latitude"])])
        recorder_points.add(tuple(recorder))
        axes.scatter(*closest, marker="X", color="#c34732", s=22, alpha=0.7, zorder=4)
        extent_points.extend([geometry.segments, geometry.observations, closest[None, :]])
        count += 1
    if recorder_points:
        recorders = np.array(sorted(recorder_points))
        axes.scatter(*recorders.T, marker="*", s=150, color="#25324a", edgecolors="white", linewidths=0.5, zorder=5)
        extent_points.append(recorders)
        _set_limits(axes, extent_points)
        _legend(axes)
    else:
        axes.text(0.5, 0.5, "No AIS-matched routes", transform=axes.transAxes, ha="center", color="#64748b")
    figure.text(0.15, 0.95, "Vessel routes and closest approaches", fontsize=14, fontweight="bold")
    figure.text(0.15, 0.08, f"Matched recordings: {count:,}\nRoutes are clipped to audio intervals; long AIS gaps are not joined.",
                fontsize=9, color="#334155", linespacing=1.5)
    figure.savefig(folder / "vessel_routes_overview.png", facecolor="white")
    figure.clear()
    return paths
