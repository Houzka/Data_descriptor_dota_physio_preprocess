from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy.stats import trim_mean

from .config import PIPELINE_VERSION, ProcessingConfig
from .decisions import Decision

BANDS = {
    "delta": (2.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "low_gamma": (30.0, 40.0),
}


def _epoch_psd(
    data: np.ndarray,
    timestamps: np.ndarray,
    sfreq: float,
    config: ProcessingConfig,
) -> tuple[np.ndarray, np.ndarray, float]:
    nperseg = int(round(config.psd_epoch_s * sfreq))
    step = max(1, int(round(nperseg * (1.0 - config.psd_overlap))))
    dt = np.diff(timestamps)
    breaks = np.flatnonzero((dt <= 0) | (dt > config.gap_threshold_s)) + 1
    boundaries = np.r_[0, breaks, timestamps.size]
    rows = []
    possible = 0
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        length = int(stop - start)
        if length < nperseg:
            continue
        possible += 1 + (length - nperseg) // step
        for index in range(int(start), int(stop) - nperseg + 1, step):
            epoch = data[:, index : index + nperseg]
            power, freqs = mne.time_frequency.psd_array_welch(
                epoch,
                sfreq=sfreq,
                fmin=config.psd_fmin,
                fmax=config.psd_fmax,
                n_fft=nperseg,
                n_per_seg=nperseg,
                n_overlap=nperseg // 2,
                average="mean",
                verbose=False,
            )
            rows.append(power)
    if not rows:
        return np.empty(0), np.empty((0, data.shape[0], 0)), 0.0
    coverage = 100.0 * len(rows) / max(possible, 1)
    return freqs, np.stack(rows), coverage


def _channel_aware_block_psd(
    data: np.ndarray,
    timestamps: np.ndarray,
    channel_names: list[str],
    sfreq: float,
    config: ProcessingConfig,
    bad_intervals_abs: dict[str, list[tuple[float, float]]],
) -> tuple[np.ndarray, list[np.ndarray], dict]:
    """Reproduce script-03 epoching while rejecting BAD spans per channel."""
    win_n = int(max(32, round(config.psd_epoch_s * sfreq)))
    step_n = int(max(1, round(win_n * (1.0 - config.psd_overlap))))
    n_per_seg = int(min(2048, max(64, win_n)))
    n_per_seg = int(2 ** int(np.floor(np.log2(float(n_per_seg)))))
    n_overlap = n_per_seg // 2

    dt = np.diff(timestamps)
    breaks = np.flatnonzero((dt <= 0) | (dt > config.gap_threshold_s)) + 1
    boundaries = np.r_[0, breaks, timestamps.size]
    epochs_by_channel: list[list[np.ndarray]] = [[] for _ in channel_names]
    rejected = {channel: 0 for channel in channel_names}
    valid_duration_s = 0.0

    def overlaps(start: float, stop: float, intervals: list[tuple[float, float]]) -> bool:
        return any(left < stop and right > start for left, right in intervals)

    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        length = int(stop - start)
        if length < 2:
            continue
        valid_duration_s += max(0.0, float(timestamps[stop - 1] - timestamps[start]))
        if length < win_n:
            continue
        for index in range(int(start), int(stop) - win_n + 1, step_n):
            epoch_start = float(timestamps[index])
            epoch_stop = float(timestamps[index + win_n - 1])
            for channel_index, channel in enumerate(channel_names):
                if overlaps(epoch_start, epoch_stop, bad_intervals_abs.get(channel, [])):
                    rejected[channel] += 1
                    continue
                epochs_by_channel[channel_index].append(data[channel_index, index : index + win_n])

    freqs: np.ndarray | None = None
    powers: list[np.ndarray] = []
    for epochs in epochs_by_channel:
        if len(epochs) < config.psd_min_epochs:
            powers.append(np.empty((0, 0), dtype=float))
            continue
        power, channel_freqs = mne.time_frequency.psd_array_welch(
            np.asarray(epochs, dtype=float),
            sfreq=sfreq,
            fmin=config.psd_fmin,
            fmax=config.psd_fmax,
            n_fft=n_per_seg,
            n_per_seg=n_per_seg,
            n_overlap=n_overlap,
            average="mean",
            verbose=False,
        )
        freqs = np.asarray(channel_freqs, dtype=float)
        powers.append(np.asarray(power, dtype=float))

    diagnostics = {
        "coverage_pct": 100.0 * valid_duration_s / max(float(timestamps[-1] - timestamps[0]), 1e-12),
        "n_runs": int(len(boundaries) - 1),
        "n_epochs_by_channel": {
            channel: int(len(epochs_by_channel[index])) for index, channel in enumerate(channel_names)
        },
        "n_epochs_rejected_by_bad_annotations_by_channel": rejected,
        "n_epochs_rejected_by_bad_annotations": int(sum(rejected.values())),
    }
    return (np.asarray(freqs) if freqs is not None else np.empty(0)), powers, diagnostics


def _summary_curve(epoch_psd: np.ndarray) -> np.ndarray:
    return np.nanmedian(epoch_psd, axis=0)


def _save_figure(fig: plt.Figure, png: Path, svg: Path) -> None:
    fig.tight_layout()
    fig.savefig(png, dpi=180, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)


def _psd_compare(
    pre: mne.io.BaseRaw,
    post: mne.io.BaseRaw,
    timestamps: np.ndarray,
    qc_dir: Path,
    pid: str,
    config: ProcessingConfig,
) -> None:
    eeg_names = [name for name in post.ch_names if post.get_channel_types(picks=[name])[0] == "eeg"]
    pre_data = pre.get_data(picks=eeg_names)
    post_data = post.get_data(picks=eeg_names)
    freqs, pre_epochs, _ = _epoch_psd(pre_data, timestamps, float(pre.info["sfreq"]), config)
    _, post_epochs, _ = _epoch_psd(post_data, timestamps, float(post.info["sfreq"]), config)
    if not freqs.size:
        return
    pre_curve = 10.0 * np.log10(np.maximum(_summary_curve(pre_epochs), np.finfo(float).tiny))
    post_curve = 10.0 * np.log10(np.maximum(_summary_curve(post_epochs), np.finfo(float).tiny))
    ncols = 2
    nrows = int(np.ceil(len(eeg_names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 3.5 * nrows), sharex=True, squeeze=False)
    for index, channel in enumerate(eeg_names):
        axis = axes.ravel()[index]
        axis.plot(freqs, pre_curve[index], color="#2563eb", lw=1.3, label="Pre-ICA filtered")
        axis.plot(freqs, post_curve[index], color="#dc2626", lw=1.3, label="Post-ICA")
        axis.set_title(channel)
        axis.set_ylabel("PSD [dB V^2/Hz]")
        axis.grid(alpha=0.2)
        axis.legend(frameon=False, fontsize=8)
    for axis in axes.ravel()[len(eeg_names) :]:
        axis.set_visible(False)
    for axis in axes[-1]:
        axis.set_xlabel("Frequency [Hz]")
    _save_figure(
        fig,
        qc_dir / f"{pid}_psd_compare_filtered_manual_ica.png",
        qc_dir / f"{pid}_psd_compare_filtered_manual_ica.svg",
    )


def _write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _cut_qc(decision: Decision, qc_dir: Path) -> None:
    output = qc_dir / "cut_interval_qc"
    output.mkdir(parents=True, exist_ok=True)
    annotation_rows = [
        {
            "recording_id": decision.recording_id,
            "target": item.channel,
            "description": item.description,
            "start_abs": item.start_lsl_s,
            "stop_abs": item.stop_lsl_s,
            "duration_s": item.stop_lsl_s - item.start_lsl_s,
        }
        for item in decision.channel_annotations
    ]
    _write_csv(
        output / "channel_specific_cut_summary.csv",
        annotation_rows,
        ["recording_id", "target", "description", "start_abs", "stop_abs", "duration_s"],
    )
    if annotation_rows:
        _write_csv(output / f"{decision.recording_id}_channel_specific_cut_annotations.csv", annotation_rows)
    interval_rows = [dict(row) for row in decision.analysis_intervals]
    fields = sorted({key for row in interval_rows for key in row}) if interval_rows else []
    _write_csv(output / "manual_interval_status_rows.csv", interval_rows, fields)
    summary = {
        "recording_id": decision.recording_id,
        "pipeline_version": PIPELINE_VERSION,
        "hard_cut_lsl_s": decision.hard_cut_lsl_s,
        "expected_input_samples": decision.expected_input_samples,
        "expected_kept_samples": decision.expected_kept_samples,
        "excluded_eeg_channels": list(decision.excluded_eeg_channels),
        "global_exclusion_intervals_lsl_s": list(decision.exclusion_intervals_lsl_s),
        "channel_specific_annotations": annotation_rows,
        "analysis_intervals": interval_rows,
    }
    (output / "cut_interval_qc_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )


def _valid_interval(row: dict) -> tuple[float, float] | None:
    if str(row.get("status", "ok")) != "ok":
        return None
    start = row.get("effective_start_abs", row.get("start_abs"))
    stop = row.get("effective_stop_abs", row.get("stop_abs"))
    try:
        start_f, stop_f = float(start), float(stop)
    except (TypeError, ValueError):
        return None
    return (start_f, stop_f) if stop_f > start_f else None


def _block_qc(
    pre: mne.io.BaseRaw,
    post: mne.io.BaseRaw,
    timestamps: np.ndarray,
    decision: Decision,
    qc_dir: Path,
    config: ProcessingConfig,
) -> None:
    output = qc_dir / "psd_block_qc"
    output.mkdir(parents=True, exist_ok=True)
    # Block figures were part of the exploratory pipeline but are intentionally
    # omitted from the release: they add no information when analysis intervals
    # are absent and the numerical table is the reproducible artifact when they
    # are present. Remove exact legacy figure names on a QC rerun.
    for stem in (
        "overlay_psd",
        "overlay_psd_median",
        "overlay_stage_mean",
        "overlay_stage_median",
    ):
        for suffix in (".png", ".svg"):
            (output / f"{stem}{suffix}").unlink(missing_ok=True)
    common_eeg = [name for name in post.ch_names if name in pre.ch_names and name.startswith("EEG")]
    summary_rows: list[dict] = []
    for block_index, interval_row in enumerate(decision.analysis_intervals, start=1):
        interval = _valid_interval(interval_row)
        if interval is None:
            continue
        start_abs, stop_abs = interval
        lo = int(np.searchsorted(timestamps, start_abs, side="left"))
        hi = int(np.searchsorted(timestamps, stop_abs, side="right"))
        if hi - lo < 2:
            continue
        block_ts = timestamps[lo:hi]
        label = str(interval_row.get("key") or interval_row.get("label") or f"block_{block_index}")
        kind = str(interval_row.get("kind") or ("game" if "game" in label.lower() else "relax"))
        for variant, raw in (("pre_ica", pre), ("post_ica", post)):
            data = raw.get_data(picks=common_eeg, start=lo, stop=hi)
            bad_intervals = {}
            if variant == "post_ica":
                for annotation in decision.channel_annotations:
                    bad_intervals.setdefault(annotation.channel, []).append(
                        (annotation.start_lsl_s, annotation.stop_lsl_s)
                    )
            freqs, powers_by_channel, diagnostics = _channel_aware_block_psd(
                data,
                block_ts,
                common_eeg,
                float(raw.info["sfreq"]),
                config,
                bad_intervals,
            )
            n_epochs_by_channel = diagnostics["n_epochs_by_channel"]
            row = {
                "recording_id": decision.recording_id,
                "block": label,
                "kind": kind,
                "variant": variant,
                "start_lsl_s": start_abs,
                "stop_lsl_s": stop_abs,
                "duration_s": stop_abs - start_abs,
                "n_epochs": int(max(n_epochs_by_channel.values(), default=0)),
                "n_epochs_by_channel": json.dumps(n_epochs_by_channel, sort_keys=True),
                "n_epochs_rejected_by_bad_annotations": diagnostics[
                    "n_epochs_rejected_by_bad_annotations"
                ],
                "n_epochs_rejected_by_bad_annotations_by_channel": json.dumps(
                    diagnostics["n_epochs_rejected_by_bad_annotations_by_channel"], sort_keys=True
                ),
                "coverage_pct": diagnostics["coverage_pct"],
                "status": "ok" if freqs.size else "insufficient_data",
            }
            if freqs.size:
                for band, (low, high) in BANDS.items():
                    mask = (freqs >= low) & (freqs < high if high < config.psd_fmax else freqs <= high)
                    channel_values = []
                    for channel_index, channel in enumerate(common_eeg):
                        channel_power = powers_by_channel[channel_index]
                        values = (
                            np.trapz(channel_power[:, mask], freqs[mask], axis=-1)
                            if channel_power.ndim == 2 and channel_power.shape[0]
                            else np.empty(0)
                        )
                        values = values[np.isfinite(values)]
                        trimmed_linear = float(trim_mean(values, 0.10)) if values.size else float("nan")
                        trimmed_db = (
                            float(10.0 * np.log10(max(trimmed_linear, np.finfo(float).tiny)))
                            if np.isfinite(trimmed_linear)
                            else float("nan")
                        )
                        row[f"{channel}_{band}_trimmed10_v2"] = trimmed_linear
                        row[f"{channel}_{band}_trimmed10_db"] = trimmed_db
                        channel_values.append(trimmed_linear)
                    finite_channels = np.asarray(channel_values, dtype=float)
                    finite_channels = finite_channels[np.isfinite(finite_channels)]
                    across_channels = float(np.mean(finite_channels)) if finite_channels.size else float("nan")
                    row[f"{band}_trimmed10_db"] = (
                        float(10.0 * np.log10(max(across_channels, np.finfo(float).tiny)))
                        if np.isfinite(across_channels)
                        else float("nan")
                    )
            summary_rows.append(row)
    fields = sorted({key for row in summary_rows for key in row}) if summary_rows else [
        "recording_id",
        "block",
        "kind",
        "variant",
        "start_lsl_s",
        "stop_lsl_s",
        "duration_s",
        "status",
    ]
    _write_csv(output / "blocks_summary.csv", summary_rows, fields)
    run_meta = {
        "script_id": "publication_ready_psd_block_qc",
        "pipeline_version": PIPELINE_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "recording_id": decision.recording_id,
        "settings": {
            "fmin": config.psd_fmin,
            "fmax": config.psd_fmax,
            "epoch_length_s": config.psd_epoch_s,
            "epoch_overlap": config.psd_overlap,
            "gap_threshold_s": config.gap_threshold_s,
            "minimum_epochs_per_channel": config.psd_min_epochs,
            "welch_implementation": "mne.time_frequency.psd_array_welch",
            "welch_window": "hamming (MNE-Python default)",
            "bandpower_trim_percent": config.psd_trim_percent,
        },
        "n_summary_rows": len(summary_rows),
        "status": "complete" if decision.analysis_intervals else "not_applicable_no_analysis_intervals",
        "figures_generated": False,
    }
    (output / "run_meta.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")

def build_all_qc(
    pre: mne.io.BaseRaw,
    post: mne.io.BaseRaw,
    timestamps: np.ndarray,
    decision: Decision,
    qc_dir: Path,
    config: ProcessingConfig,
) -> None:
    _psd_compare(pre, post, timestamps, qc_dir, decision.recording_id, config)
    _cut_qc(decision, qc_dir)
    _block_qc(pre, post, timestamps, decision, qc_dir, config)


def write_qc_readme(path: Path, pid: str) -> None:
    path.write_text(
        f"""# EEG QC: Participant {pid}

This directory was generated together with the recording-level EEG output.

- `{pid}_psd_compare_filtered_manual_ica.*`: pre-ICA versus post-ICA PSD.
- `cut_interval_qc/`: hardcut, interval, and channel-specific annotation audit.
- `psd_block_qc/`: optional gap-aware block summaries. If no analysis intervals
  were supplied, `run_meta.json` marks this output as not applicable and no
  block figures are generated.

QC artifacts document preprocessing but do not replace the FIF data or LSL sidecars.
""",
        encoding="utf-8",
    )


def build_qc_from_outputs(
    output_root: Path,
    decision: Decision,
    config: ProcessingConfig,
) -> Path:
    pid = decision.recording_id
    eeg_root = output_root / "participants" / pid / "preprocessed" / "eeg"
    data_dir = eeg_root / "data"
    qc_dir = eeg_root / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)
    pre = mne.io.read_raw_fif(data_dir / f"{pid}_prefiltered_raw.fif", preload=True, verbose=False)
    post = mne.io.read_raw_fif(data_dir / f"{pid}_manual_ica_removed_raw.fif", preload=True, verbose=False)
    timestamps = np.load(data_dir / f"{pid}_manual_ica_removed_lsl_timestamps.npy", allow_pickle=False)
    build_all_qc(pre, post, timestamps, decision, qc_dir, config)
    write_qc_readme(qc_dir / "README.md", pid)
    return qc_dir
