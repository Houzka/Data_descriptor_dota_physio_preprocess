from __future__ import annotations

import json
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import mne
import numpy as np

from .config import DEFAULT_CONFIG, PIPELINE_VERSION, ProcessingConfig
from .decisions import ChannelAnnotation, Decision, validate_decision
from .exports import sha256_file, write_annotation_csv, write_lsl_sidecars, write_provenance
from .xdf_io import EEGStream, extract_eeg_cache, load_eeg_cache, load_eeg_stream, nearest_timestamp_index


def _json_default(value):
    """Convert NumPy diagnostics to stable JSON-native values."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _unit_scale(samples: np.ndarray) -> tuple[float, str]:
    median_abs = float(np.nanmedian(np.abs(samples))) if samples.size else 0.0
    p99_abs = float(np.nanpercentile(np.abs(samples), 99)) if samples.size else 0.0
    if median_abs > 1e-2 or p99_abs > 1.0:
        return 1e-6, "microvolts"
    return 1.0, "volts"


def _build_raw(stream: EEGStream, eog_channel_index: int) -> tuple[mne.io.BaseRaw, dict]:
    timestamps = stream.timestamps
    samples = stream.samples
    if samples.shape[1] < 5:
        raise RuntimeError(f"Expected at least five EEG/EOG columns; found {samples.shape[1]}.")
    samples = samples[:, :5]
    scale, source_unit = _unit_scale(samples)
    data_v = samples * scale
    dt = np.diff(timestamps)
    positive = dt[np.isfinite(dt) & (dt > 0)]
    if positive.size == 0:
        raise RuntimeError("Cannot infer sampling rate from LSL timestamps.")
    sfreq = float(1.0 / np.median(positive))
    names = [f"EEG{i + 1}" for i in range(5)]
    types = ["eeg"] * 5
    names[eog_channel_index] = f"EOG(ch{eog_channel_index + 1})"
    types[eog_channel_index] = "eog"
    info = mne.create_info(names, sfreq=sfreq, ch_types=types)
    raw = mne.io.RawArray(data_v.T, info, first_samp=0, verbose=False)
    try:
        raw.set_meas_date(datetime.fromtimestamp(float(timestamps[0]), tz=timezone.utc))
    except (OverflowError, OSError, ValueError):
        pass
    diagnostic = {
        "n_samples": int(timestamps.size),
        "sfreq_eff_median": sfreq,
        "dt_ref_median": float(np.median(positive)),
        "dt_min": float(np.min(dt)),
        "dt_max": float(np.max(dt)),
        "n_large_gaps": int(np.sum(dt > DEFAULT_CONFIG.gap_threshold_s)),
        "source_unit": source_unit,
        "scale_to_volts": scale,
    }
    return raw, diagnostic


def _filter(raw: mne.io.BaseRaw, config: ProcessingConfig) -> mne.io.BaseRaw:
    filtered = raw.copy()
    filtered.notch_filter(freqs=[config.notch_hz], picks="eeg", verbose=False)
    filtered.filter(l_freq=config.l_freq, h_freq=config.h_freq, picks=["eeg", "eog"], verbose=False)
    return filtered


def _subset_raw(raw: mne.io.BaseRaw, keep: np.ndarray) -> mne.io.BaseRaw:
    data = raw.get_data()[:, keep]
    return mne.io.RawArray(data, raw.info.copy(), first_samp=0, verbose=False)


def _apply_temporal_decisions(
    raw_unfiltered: mne.io.BaseRaw,
    raw_filtered: mne.io.BaseRaw,
    timestamps: np.ndarray,
    decision: Decision,
) -> tuple[mne.io.BaseRaw, mne.io.BaseRaw, np.ndarray, dict]:
    n = min(raw_unfiltered.n_times, raw_filtered.n_times, timestamps.size)
    timestamps = np.asarray(timestamps[:n], dtype=float)
    keep = np.ones(n, dtype=bool)
    cut_index = None
    if decision.hard_cut_lsl_s is not None:
        cut_index = nearest_timestamp_index(timestamps, decision.hard_cut_lsl_s)
        keep[cut_index + 1 :] = False
    excluded_ranges = []
    for start, stop in decision.exclusion_intervals_lsl_s:
        lo = nearest_timestamp_index(timestamps, min(start, stop))
        hi = nearest_timestamp_index(timestamps, max(start, stop))
        keep[lo : hi + 1] = False
        excluded_ranges.append([lo, hi])
    kept = int(keep.sum())
    if kept != decision.expected_kept_samples:
        raise RuntimeError(
            f"Decision/sample mismatch for recording {decision.recording_id}: "
            f"expected {decision.expected_kept_samples} retained samples, obtained {kept}. "
            "Confirm that the decision file was created from this XDF."
        )
    return (
        _subset_raw(raw_unfiltered, keep),
        _subset_raw(raw_filtered, keep),
        timestamps[keep],
        {
            "applied": bool(decision.hard_cut_lsl_s is not None or excluded_ranges),
            "hard_cut_lsl_s": decision.hard_cut_lsl_s,
            "hard_cut_sample_idx": cut_index,
            "exclusion_sample_ranges": excluded_ranges,
            "total_samples": n,
            "kept_samples": kept,
            "dropped_samples": int(n - kept),
        },
    )


def _fit_and_apply_ica(
    raw_filtered: mne.io.BaseRaw,
    decision: Decision,
    config: ProcessingConfig,
) -> tuple[mne.io.BaseRaw, dict]:
    working = raw_filtered.copy()
    if decision.excluded_eeg_channels:
        missing = sorted(set(decision.excluded_eeg_channels) - set(working.ch_names))
        if missing:
            raise RuntimeError(f"Decision file excludes unknown channels: {missing}")
        working.drop_channels(list(decision.excluded_eeg_channels))
    eeg_names = working.copy().pick("eeg").ch_names
    if not eeg_names:
        raise RuntimeError("No EEG channels remain for ICA.")
    n_components = decision.ica_n_components or len(eeg_names)
    if n_components > len(eeg_names):
        raise RuntimeError(f"ICA requests {n_components} components for {len(eeg_names)} EEG channels.")
    eeg = working.copy().pick(eeg_names)
    ica = mne.preprocessing.ICA(
        n_components=n_components,
        method=config.ica_method,
        random_state=config.ica_random_state,
        max_iter=config.ica_max_iter,
    )
    ica.fit(eeg, reject_by_annotation=True, verbose=False)
    before = eeg.get_data()
    ica.exclude = list(decision.ica_components)
    if decision.ica_components:
        ica.apply(eeg, verbose=False)
    after = eeg.get_data()
    output = working.copy()
    picks = mne.pick_channels(output.ch_names, eeg_names, ordered=True)
    output._data[picks, :] = after
    removal = []
    for index, channel in enumerate(eeg_names):
        pre_rms = float(np.sqrt(np.mean(before[index] ** 2)))
        post_rms = float(np.sqrt(np.mean(after[index] ** 2)))
        removed_rms = float(np.sqrt(np.mean((before[index] - after[index]) ** 2)))
        removal.append(
            {
                "channel": channel,
                "pre_rms_uv": pre_rms * 1e6,
                "post_rms_uv": post_rms * 1e6,
                "removed_rms_uv": removed_rms * 1e6,
                "removed_pct_of_pre_rms": 100.0 * removed_rms / pre_rms if pre_rms else None,
            }
        )
    return output, {
        "method": config.ica_method,
        "random_state": config.ica_random_state,
        "max_iter": config.ica_max_iter,
        "eeg_targets": eeg_names,
        "n_components_fit": int(ica.n_components_),
        "selected_components_zero_based": list(decision.ica_components),
        "n_iter": int(ica.n_iter_),
        "removal_per_channel": removal,
    }


def _annotation_records(
    annotations: tuple[ChannelAnnotation, ...], timestamps: np.ndarray, sfreq: float
) -> list[dict]:
    records = []
    for number, item in enumerate(annotations, start=1):
        start_idx = nearest_timestamp_index(timestamps, item.start_lsl_s)
        stop_idx = nearest_timestamp_index(timestamps, item.stop_lsl_s)
        if stop_idx <= start_idx:
            continue
        records.append(
            {
                "id": f"channel_cut_{item.channel}_{number:03d}",
                "target": item.channel,
                "description": item.description,
                "start_abs": float(timestamps[start_idx]),
                "stop_abs": float(timestamps[stop_idx]),
                "start_s": float(start_idx / sfreq),
                "stop_s": float(stop_idx / sfreq),
                "start_sample_idx": start_idx,
                "stop_sample_idx": stop_idx,
                "duration_s": float(timestamps[stop_idx] - timestamps[start_idx]),
                "duration_mne_s": float((stop_idx - start_idx) / sfreq),
                "source": "manual_decision_file",
            }
        )
    return records


def _attach_annotations(raw: mne.io.BaseRaw, records: list[dict]) -> None:
    if not records:
        return
    annotations = mne.Annotations(
        onset=[row["start_s"] + float(raw.first_time) for row in records],
        duration=[row["duration_mne_s"] for row in records],
        description=[row["description"] for row in records],
        orig_time=raw.info["meas_date"],
        ch_names=[[row["target"]] for row in records],
    )
    raw.set_annotations(raw.annotations + annotations)


def reproduce(
    xdf_path: Path | None,
    output_root: Path,
    decision: Decision,
    config: ProcessingConfig = DEFAULT_CONFIG,
    *,
    cache_dir: Path | None = None,
    overwrite: bool = False,
    create_qc: bool = True,
) -> Path:
    from .step03_qc import build_all_qc, write_qc_readme

    pid = decision.recording_id
    eeg_root = output_root / "participants" / pid / "preprocessed" / "eeg"
    data_dir = eeg_root / "data"
    provenance_dir = eeg_root / "provenance"
    qc_dir = eeg_root / "qc"
    for directory in (data_dir, provenance_dir, qc_dir):
        directory.mkdir(parents=True, exist_ok=True)
    context_path = data_dir / f"{pid}_ica_compare_context.json"
    if context_path.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {context_path}. Pass --overwrite to replace it.")

    cache_metadata: dict = {}
    if cache_dir is not None and (cache_dir / "metadata.json").exists():
        print(f"[{pid}] Loading stage-01 EEG cache: {cache_dir}", flush=True)
        stream, interpolated_nonfinite, cache_metadata = load_eeg_cache(cache_dir, pid)
    elif cache_dir is not None:
        if xdf_path is None:
            raise FileNotFoundError(f"Cache does not exist and no XDF was supplied: {cache_dir}")
        print(f"[{pid}] Extracting EEG from complete XDF container (one-time stage)...", flush=True)
        extract_eeg_cache(xdf_path, cache_dir, pid)
        stream, interpolated_nonfinite, cache_metadata = load_eeg_cache(cache_dir, pid)
    else:
        if xdf_path is None:
            raise ValueError("Either xdf_path or cache_dir must be supplied.")
        print(f"[{pid}] Loading EEG stream from XDF...", flush=True)
        stream, interpolated_nonfinite = load_eeg_stream(xdf_path)
    if stream.timestamps.size != decision.expected_input_samples:
        raise RuntimeError(
            f"Input sample mismatch for recording {pid}: decision file expects "
            f"{decision.expected_input_samples}, XDF produced {stream.timestamps.size} after timestamp cleanup."
        )
    input_sha256 = cache_metadata.get("source_xdf_sha256")
    if cache_metadata and xdf_path is not None:
        supplied_xdf_sha256 = sha256_file(xdf_path)
        if input_sha256 != supplied_xdf_sha256:
            raise RuntimeError(
                f"Extraction cache mismatch for recording {pid}: --xdf and --cache-dir refer to different inputs."
            )
    if input_sha256 is None and xdf_path is not None:
        input_sha256 = sha256_file(xdf_path)
    if decision.source_xdf_sha256 is not None and input_sha256 != decision.source_xdf_sha256:
        raise RuntimeError(
            f"Input hash mismatch for recording {pid}: the decision file belongs to a different XDF."
        )
    print(f"[{pid}] Building MNE Raw ({stream.timestamps.size:,} samples)...", flush=True)
    raw_unfiltered, timebase = _build_raw(stream, config.eog_channel_index)
    available_eeg_channels = tuple(raw_unfiltered.copy().pick("eeg").ch_names)
    validate_decision(decision, available_eeg_channels)
    print(f"[{pid}] Applying {config.notch_hz:g} Hz notch and {config.l_freq:g}-{config.h_freq:g} Hz band-pass...", flush=True)
    raw_filtered_full = _filter(raw_unfiltered, config)
    raw_unfiltered, raw_filtered, timestamps, cut_diag = _apply_temporal_decisions(
        raw_unfiltered, raw_filtered_full, stream.timestamps, decision
    )
    del raw_filtered_full
    pre_ica = raw_filtered.copy()
    if decision.excluded_eeg_channels:
        pre_ica.drop_channels(list(decision.excluded_eeg_channels))
    print(f"[{pid}] Fitting Infomax ICA and replaying selected components...", flush=True)
    post_ica, ica_diag = _fit_and_apply_ica(raw_filtered, decision, config)
    annotation_records = _annotation_records(decision.channel_annotations, timestamps, post_ica.info["sfreq"])
    _attach_annotations(post_ica, annotation_records)

    pre_path = data_dir / f"{pid}_prefiltered_raw.fif"
    post_path = data_dir / f"{pid}_manual_ica_removed_raw.fif"
    print(f"[{pid}] Writing FIF and LSL sidecars...", flush=True)
    pre_ica.save(pre_path, overwrite=True, verbose=False)
    post_ica.save(post_path, overwrite=True, verbose=False)
    sidecars = write_lsl_sidecars(data_dir, pid, timestamps, post_ica)
    annotation_path = data_dir / f"{pid}_channel_specific_cut_annotations.csv"
    write_annotation_csv(annotation_path, pid, annotation_records)

    context = {
        "pipeline": "publication_ready_xdf_to_eeg",
        "pipeline_version": PIPELINE_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "recording_id": pid,
        "participant_id": pid,
        "input": {
            "xdf_file": xdf_path.name if xdf_path is not None else cache_metadata.get("source_xdf_name", f"{pid}.xdf"),
            "xdf_sha256": input_sha256,
            "extraction_cache_format": cache_metadata.get("cache_format_version"),
            "stream_name": stream.stream_name,
            "stream_type": stream.stream_type,
            "nominal_srate": stream.nominal_srate,
            "dropped_nonincreasing_timestamps": stream.dropped_nonincreasing,
            "interpolated_nonfinite_values": interpolated_nonfinite,
        },
        "settings": asdict(config),
        "timebase_diagnostics": timebase,
        "cut_diagnostics": cut_diag,
        "excluded_eeg_channels": list(decision.excluded_eeg_channels),
        "ica": ica_diag,
        "channel_specific_annotations": {
            "n_records": len(annotation_records),
            "records": annotation_records,
        },
        "analysis_intervals": list(decision.analysis_intervals),
        "outputs": {
            "prefiltered_fif": f"participants/{pid}/preprocessed/eeg/data/{pre_path.name}",
            "manual_ica_removed_fif": f"participants/{pid}/preprocessed/eeg/data/{post_path.name}",
            "lsl_timestamps_csv": f"participants/{pid}/preprocessed/eeg/data/{sidecars['csv'].name}",
            "lsl_timestamps_npy": f"participants/{pid}/preprocessed/eeg/data/{sidecars['npy'].name}",
            "lsl_bundle_npz": f"participants/{pid}/preprocessed/eeg/data/{sidecars['npz'].name}",
            "channel_annotations_csv": (
                f"participants/{pid}/preprocessed/eeg/data/{annotation_path.name}" if annotation_records else None
            ),
        },
        "software": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "mne": mne.__version__,
            "numpy": np.__version__,
        },
    }
    context_path.write_text(
        json.dumps(context, indent=2, ensure_ascii=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    write_provenance(provenance_dir / "README.md", pid, context)
    if create_qc:
        print(f"[{pid}] Building preprocessing and block-level QC...", flush=True)
        build_all_qc(pre_ica, post_ica, timestamps, decision, qc_dir, config)
    write_qc_readme(qc_dir / "README.md", pid)
    return eeg_root
