from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy.signal import spectrogram, welch

from .config import DEFAULT_CONFIG
from .decisions import ChannelAnnotation, Decision, write_decision
from .exports import sha256_file
from .step01_preprocess import _build_raw, _filter
from .xdf_io import EEGStream, load_eeg_cache, load_eeg_stream, nearest_timestamp_index


# The original operator workflow used continuously scrolling time windows. This
# release uses reproducible static excerpts instead: windows are selected from
# EOG activity alone and are identical for every ICA component. This keeps the
# review portable without using the component being judged to cherry-pick data.
STATIC_ICA_REVIEW_NOTE = (
    "Portable static replacement for the original scrolling-window review. "
    "Excerpts are selected from EOG activity only; ICA/EOG correlation is "
    "descriptive and no component is removed automatically."
)
ICA_REVIEW_WINDOW_S = 12.0
ICA_REVIEW_WINDOW_COUNT = 3


def _spectrogram_figure(data: np.ndarray, timestamps: np.ndarray, sfreq: float, label: str):
    freqs, times, power = spectrogram(
        data,
        fs=sfreq,
        window="hann",
        nperseg=max(2, int(round(2.5 * sfreq))),
        noverlap=max(1, int(round(1.0 * sfreq))),
        scaling="density",
        mode="psd",
    )
    mask = (freqs >= 2) & (freqs <= 40)
    fig, axis = plt.subplots(figsize=(15, 5))
    mesh = axis.pcolormesh(
        timestamps[0] + times,
        freqs[mask],
        10 * np.log10(np.maximum(power[mask], np.finfo(float).tiny)),
        shading="auto",
        cmap="magma",
        rasterized=True,
    )
    axis.set_title(label)
    axis.set_xlabel("Absolute LSL time [s]")
    axis.set_ylabel("Frequency [Hz]")
    fig.colorbar(mesh, ax=axis, label="PSD [dB]")
    fig.tight_layout()
    return fig, axis


def _save(fig, output_dir: Path, stem: str) -> None:
    fig.savefig(output_dir / f"{stem}.png", dpi=180, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.svg", bbox_inches="tight")


def _parse_channels(text: str, available: list[str]) -> list[str]:
    tokens = [value.strip() for value in text.split(",") if value.strip()]
    selected = []
    for token in tokens:
        if token in available:
            selected.append(token)
        elif token.isdigit() and 1 <= int(token) <= len(available):
            selected.append(available[int(token) - 1])
        else:
            raise ValueError(f"Unknown EEG channel selection: {token}")
    return list(dict.fromkeys(selected))


def _parse_optional_timestamp(text: str, timestamps: np.ndarray, label: str) -> float | None:
    value = text.strip()
    if not value:
        return None
    try:
        requested = float(value)
    except ValueError as error:
        raise ValueError(f"{label} must be a numeric LSL timestamp or empty.") from error
    if not np.isfinite(requested) or requested < timestamps[0] or requested > timestamps[-1]:
        raise ValueError(
            f"{label} must lie within the recording LSL range "
            f"[{timestamps[0]:.9f}, {timestamps[-1]:.9f}]."
        )
    return requested


def _robust_standardize(values: np.ndarray) -> np.ndarray:
    """Center and scale one signal without letting a few peaks set the scale."""
    values = np.asarray(values, dtype=float)
    median = float(np.nanmedian(values))
    mad = float(np.nanmedian(np.abs(values - median)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale <= np.finfo(float).eps:
        scale = float(np.nanstd(values))
    if not np.isfinite(scale) or scale <= np.finfo(float).eps:
        return np.zeros_like(values)
    return (values - median) / scale


def _eog_correlations(sources: np.ndarray, eog: np.ndarray) -> np.ndarray:
    """Return full-record Pearson r for each ICA source versus the EOG."""
    eog = np.asarray(eog, dtype=float)
    correlations = np.full(sources.shape[0], np.nan, dtype=float)
    for index, source in enumerate(np.asarray(sources, dtype=float)):
        valid = np.isfinite(source) & np.isfinite(eog)
        if valid.sum() < 2 or np.std(source[valid]) == 0 or np.std(eog[valid]) == 0:
            continue
        correlations[index] = float(np.corrcoef(source[valid], eog[valid])[0, 1])
    return correlations


def _select_eog_windows(
    eog: np.ndarray,
    sfreq: float,
    window_s: float = ICA_REVIEW_WINDOW_S,
    count: int = ICA_REVIEW_WINDOW_COUNT,
    timestamps: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Select separated high-activity EOG windows that do not cross time gaps."""
    n_samples = int(eog.size)
    if n_samples == 0 or count < 1:
        return []
    window = min(n_samples, max(2, int(round(window_s * sfreq))))
    if window >= n_samples:
        return [(0, n_samples)]
    standardized = np.nan_to_num(_robust_standardize(eog), nan=0.0)
    squared = standardized * standardized
    cumulative = np.r_[0.0, np.cumsum(squared)]
    hop = max(1, window // 4)
    starts = np.arange(0, n_samples - window + 1, hop, dtype=int)
    if starts[-1] != n_samples - window:
        starts = np.r_[starts, n_samples - window]
    scores = (cumulative[starts + window] - cumulative[starts]) / window
    if timestamps is not None:
        timestamps = np.asarray(timestamps, dtype=float)
        if timestamps.shape != (n_samples,):
            raise ValueError("EOG-review timestamps must match the EOG sample count.")
        bad_edges = (np.diff(timestamps) <= 0) | (np.diff(timestamps) > DEFAULT_CONFIG.gap_threshold_s)
        bad_cumulative = np.r_[0, np.cumsum(bad_edges)]
        crosses_gap = (bad_cumulative[starts + window - 1] - bad_cumulative[starts]) > 0
        scores[crosses_gap] = -np.inf
    selected: list[tuple[int, int]] = []
    for candidate_index in np.argsort(scores)[::-1]:
        if not np.isfinite(scores[candidate_index]):
            continue
        candidate = starts[candidate_index]
        start, stop = int(candidate), int(candidate + window)
        margin = window // 2
        if all(
            stop + margin <= old_start or start >= old_stop + margin
            for old_start, old_stop in selected
        ):
            selected.append((start, stop))
            if len(selected) == count:
                break
    return sorted(selected)


def _write_ica_eog_review(
    sources: np.ndarray,
    eog: np.ndarray,
    eog_name: str,
    timestamps: np.ndarray,
    sfreq: float,
    output_dir: Path,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    correlations = _eog_correlations(sources, eog)
    windows = _select_eog_windows(eog, sfreq, timestamps=timestamps)

    fig, axis = plt.subplots(figsize=(8, max(3.2, 0.65 * sources.shape[0] + 1.7)))
    positions = np.arange(sources.shape[0])
    colors = ["#2563eb" if value >= 0 else "#d97706" for value in np.nan_to_num(correlations)]
    axis.barh(positions, np.nan_to_num(correlations), color=colors, alpha=0.9)
    axis.axvline(0, color="#374151", lw=0.8)
    axis.set_xlim(-1, 1)
    axis.set_yticks(positions, [f"IC{index}" for index in positions])
    axis.invert_yaxis()
    axis.set_xlabel(f"Pearson r with {eog_name} (full retained recording)")
    axis.set_title("ICA component correlation with EOG")
    axis.grid(axis="x", alpha=0.2)
    for position, value in zip(positions, correlations):
        label = "NA" if not np.isfinite(value) else f"{value:+.3f}"
        if not np.isfinite(value):
            x, alignment = 0.025, "left"
        elif value > 0.9:
            x, alignment = value - 0.025, "right"
        elif value < -0.9:
            x, alignment = value + 0.025, "left"
        else:
            x = value + (0.025 if value >= 0 else -0.025)
            alignment = "left" if value >= 0 else "right"
        axis.text(x, position, label, va="center", ha=alignment, fontsize=8)
    _save(fig, output_dir, "ica_eog_correlation")
    plt.close(fig)

    if windows:
        source_z = np.vstack([_robust_standardize(source) for source in sources])
        eog_z = _robust_standardize(eog)
        fig, axes = plt.subplots(
            sources.shape[0], len(windows),
            figsize=(5.0 * len(windows), 2.2 * sources.shape[0]),
            squeeze=False,
            sharey="row",
        )
        for component in range(sources.shape[0]):
            for column, (start, stop) in enumerate(windows):
                axis = axes[component, column]
                time = timestamps[start:stop]
                axis.plot(time, eog_z[start:stop], color="#d97706", lw=1.0, label=eog_name)
                axis.plot(time, source_z[component, start:stop], color="#2563eb", lw=0.9, label=f"IC{component}")
                axis.axhline(0, color="#9ca3af", lw=0.5)
                axis.grid(alpha=0.15)
                axis.ticklabel_format(axis="x", style="plain", useOffset=False)
                if component == 0:
                    axis.set_title(f"EOG-selected window {column + 1}\nLSL {time[0]:.3f}-{time[-1]:.3f} s")
                if column == 0:
                    axis.set_ylabel(f"IC{component}\nrobust z-score")
                if component == sources.shape[0] - 1:
                    axis.set_xlabel("Absolute LSL time [s]")
        axes[0, 0].legend(frameon=False, fontsize=8, loc="upper right")
        fig.suptitle("ICA sources overlaid with EOG in high-EOG-activity windows", y=1.01)
        fig.text(0.5, -0.005, STATIC_ICA_REVIEW_NOTE, ha="center", va="top", fontsize=8, color="#4b5563")
        fig.tight_layout()
        _save(fig, output_dir, "ica_eog_alignment_windows")
        plt.close(fig)

    with (output_dir / "ica_eog_correlations.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["component_zero_based", "pearson_r_with_eog", "abs_r"])
        writer.writeheader()
        for index, value in enumerate(correlations):
            writer.writerow(
                {
                    "component_zero_based": index,
                    "pearson_r_with_eog": "" if not np.isfinite(value) else f"{value:.12g}",
                    "abs_r": "" if not np.isfinite(value) else f"{abs(value):.12g}",
                }
            )
    return correlations, windows


def _ica_preview(
    raw: mne.io.BaseRaw,
    output_dir: Path,
    interactive: bool,
    timestamps: np.ndarray | None = None,
) -> tuple[int, list[int]]:
    eeg_names = raw.copy().pick("eeg").ch_names
    eeg = raw.copy().pick(eeg_names)
    ica = mne.preprocessing.ICA(
        n_components=len(eeg_names),
        method=DEFAULT_CONFIG.ica_method,
        random_state=DEFAULT_CONFIG.ica_random_state,
        max_iter=DEFAULT_CONFIG.ica_max_iter,
    )
    ica.fit(eeg, reject_by_annotation=True, verbose=False)
    sources = ica.get_sources(eeg).get_data()
    n_components = int(ica.n_components_)
    eog_names = raw.copy().pick("eog").ch_names
    if not eog_names:
        raise RuntimeError("ICA review requires an EOG channel.")
    eog_name = eog_names[0]
    eog = raw.get_data(picks=[eog_name])[0]
    if timestamps is None:
        timestamps = raw.times
    timestamps = np.asarray(timestamps, dtype=float)
    if timestamps.shape != (raw.n_times,):
        raise ValueError("ICA-review timestamps must contain exactly one value per retained sample.")
    correlations, windows = _write_ica_eog_review(
        sources, eog, eog_name, timestamps, float(raw.info["sfreq"]), output_dir
    )
    fig, axes = plt.subplots(n_components, 2, figsize=(13, 2.5 * n_components), squeeze=False)
    preview_samples = min(sources.shape[1], int(round(60 * raw.info["sfreq"])))
    for index in range(n_components):
        axes[index, 0].plot(np.arange(preview_samples) / raw.info["sfreq"], sources[index, :preview_samples], lw=0.6)
        axes[index, 0].set_ylabel(f"IC{index}")
        freqs, power = welch(sources[index], fs=raw.info["sfreq"], nperseg=int(round(2 * raw.info["sfreq"])))
        mask = (freqs >= 2) & (freqs <= 40)
        axes[index, 1].plot(freqs[mask], 10 * np.log10(np.maximum(power[mask], np.finfo(float).tiny)), lw=0.8)
    axes[-1, 0].set_xlabel("First 60 s [s]")
    axes[-1, 1].set_xlabel("Frequency [Hz]")
    fig.tight_layout()
    _save(fig, output_dir, "ica_component_review")
    selected: list[int] = []
    if interactive:
        print(f"Inspect ICA components in: {output_dir / 'ica_component_review.png'}")
        print(f"Inspect ICA/EOG correlations in: {output_dir / 'ica_eog_correlation.png'}")
        if windows:
            print(f"Inspect ICA/EOG time alignment in: {output_dir / 'ica_eog_alignment_windows.png'}")
        text = input("ICA components to subtract (zero-based, comma-separated; Enter=none): ").strip()
        if text:
            selected = sorted({int(value.strip()) for value in text.split(",") if value.strip()})
            if any(value < 0 or value >= n_components for value in selected):
                raise ValueError(f"ICA selection must be between 0 and {n_components - 1}.")
    metadata = {
        "eog_channel": eog_name,
        "correlation": "Pearson r over the full retained filtered recording",
        "component_indices_are_zero_based": True,
        "correlations": [None if not np.isfinite(value) else float(value) for value in correlations],
        "selected_components_zero_based": selected,
        "static_windows": [
            {
                "start_sample": start,
                "stop_sample_exclusive": stop,
                "start_lsl_s": float(timestamps[start]),
                "stop_lsl_s": float(timestamps[stop - 1]),
            }
            for start, stop in windows
        ],
        "window_selection": (
            "highest mean squared robust-z EOG activity; non-overlapping with a half-window "
            "separation; no corrected-LSL gaps; independent of ICA sources"
        ),
        "review_note": STATIC_ICA_REVIEW_NOTE,
    }
    (output_dir / "ica_eog_review.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    plt.close(fig)
    return n_components, selected


def _review_stream(
    stream: EEGStream,
    recording_id: str,
    output_dir: Path,
    interactive: bool,
    source_xdf_sha256: str | None,
) -> Path:
    """Collect manual decisions for one already-cleaned EEG stream."""
    output_dir.mkdir(parents=True, exist_ok=True)
    raw, _ = _build_raw(stream, DEFAULT_CONFIG.eog_channel_index)
    filtered = _filter(raw, DEFAULT_CONFIG)
    eeg_names = filtered.copy().pick("eeg").ch_names
    eeg_data = filtered.get_data(picks=eeg_names)
    sfreq = float(filtered.info["sfreq"])

    hard_cut = None
    hard_cut_requested = None
    hard_cut_index = None
    combined = np.nanmedian(eeg_data, axis=0)
    fig, _ = _spectrogram_figure(combined, stream.timestamps, sfreq, "Combined EEG: global hardcut review")
    _save(fig, output_dir, f"{recording_id}_review_spectrogram_combined")
    plt.close(fig)
    if interactive:
        combined_path = output_dir / f"{recording_id}_review_spectrogram_combined.png"
        print(f"Inspect the combined spectrogram in: {combined_path}")
        hard_cut_requested = _parse_optional_timestamp(
            input("Global hardcut LSL timestamp (Enter=none): "),
            stream.timestamps,
            "Global hardcut",
        )
        if hard_cut_requested is not None:
            hard_cut_index = nearest_timestamp_index(stream.timestamps, hard_cut_requested)
            hard_cut = float(stream.timestamps[hard_cut_index])

    channel_annotations: list[ChannelAnnotation] = []
    for index, channel in enumerate(eeg_names):
        fig, _ = _spectrogram_figure(eeg_data[index], stream.timestamps, sfreq, f"{channel}: BAD-to-end review")
        _save(fig, output_dir, f"{recording_id}_review_spectrogram_{channel}")
        plt.close(fig)
        if interactive:
            channel_path = output_dir / f"{recording_id}_review_spectrogram_{channel}.png"
            print(f"Inspect {channel} in: {channel_path}")
            requested_start = _parse_optional_timestamp(
                input(f"{channel} BAD-to-end start LSL timestamp (Enter=none): "),
                stream.timestamps,
                f"{channel} annotation start",
            )
            if requested_start is not None:
                start_index = nearest_timestamp_index(stream.timestamps, requested_start)
                stop_index = hard_cut_index if hard_cut_index is not None else stream.timestamps.size - 1
                if start_index >= stop_index:
                    raise ValueError(
                        f"The BAD interval for {channel} starts at or after the retained recording end."
                    )
                channel_annotations.append(
                    ChannelAnnotation(
                        channel=channel,
                        start_lsl_s=float(stream.timestamps[start_index]),
                        stop_lsl_s=float(stream.timestamps[stop_index]),
                        description=f"BAD_manual_{channel}",
                    )
                )

    excluded = []
    if interactive:
        text = input(f"Whole EEG channels to exclude ({', '.join(eeg_names)}; Enter=none): ").strip()
        excluded = _parse_channels(text, eeg_names) if text else []
    review_raw = filtered.copy()
    if hard_cut_index is not None:
        review_raw.crop(tmin=0, tmax=hard_cut_index / sfreq, include_tmax=True)
    if excluded:
        review_raw.drop_channels(excluded)
    review_timestamps = stream.timestamps[: review_raw.n_times]
    n_components, selected_components = _ica_preview(
        review_raw, output_dir, interactive, review_timestamps
    )
    expected_kept = int(review_raw.n_times)

    decision = Decision(
        recording_id=str(recording_id),
        hard_cut_lsl_s=hard_cut,
        expected_input_samples=int(stream.timestamps.size),
        source_xdf_sha256=source_xdf_sha256,
        expected_kept_samples=expected_kept,
        excluded_eeg_channels=tuple(excluded),
        ica_components=tuple(selected_components),
        ica_n_components=n_components,
        exclusion_intervals_lsl_s=(),
        channel_annotations=tuple(channel_annotations),
        analysis_intervals=(),
    )
    return write_decision(
        output_dir / f"{recording_id}_decisions.json",
        decision,
        review_status="complete" if interactive else "requires_manual_review",
        review_metadata={
            "interactive": bool(interactive),
            "hard_cut_requested_lsl_s": hard_cut_requested,
            "hard_cut_mapped_sample_index": hard_cut_index,
            "hard_cut_mapped_lsl_s": hard_cut,
            "ica_component_indices_are_zero_based": True,
        },
    )


def review_xdf(xdf_path: Path, recording_id: str, output_dir: Path, interactive: bool = True) -> Path:
    """Review a raw XDF and write one portable decision file."""
    stream, _ = load_eeg_stream(xdf_path)
    return _review_stream(stream, recording_id, output_dir, interactive, sha256_file(xdf_path))


def review_cache(cache_dir: Path, recording_id: str, output_dir: Path, interactive: bool = True) -> Path:
    """Review an extracted cache so a one-command workflow loads XDF only once."""
    stream, _, metadata = load_eeg_cache(cache_dir, recording_id)
    return _review_stream(
        stream,
        recording_id,
        output_dir,
        interactive,
        metadata.get("source_xdf_sha256"),
    )
