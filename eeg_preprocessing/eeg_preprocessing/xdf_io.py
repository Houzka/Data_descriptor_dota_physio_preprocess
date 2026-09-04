from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pyxdf


@dataclass(frozen=True)
class EEGStream:
    timestamps: np.ndarray
    samples: np.ndarray
    stream_name: str
    stream_type: str
    nominal_srate: float
    dropped_nonincreasing: int


def _sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _text(value) -> str:
    if isinstance(value, list):
        return _text(value[0]) if value else ""
    return str(value)


def _fill_nonfinite(samples: np.ndarray) -> tuple[np.ndarray, int]:
    output = np.asarray(samples, dtype=float).copy()
    if output.ndim == 1:
        output = output[:, None]
    count = 0
    for column in range(output.shape[1]):
        values = output[:, column]
        bad = ~np.isfinite(values)
        count += int(bad.sum())
        if not bad.any():
            continue
        good = ~bad
        if good.any():
            values[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(good), values[good])
        else:
            values[:] = 0.0
        output[:, column] = values
    return output, count


def nearest_timestamp_index(timestamps: np.ndarray, value: float) -> int:
    index = int(np.searchsorted(timestamps, value, side="left"))
    if index <= 0:
        return 0
    if index >= timestamps.size:
        return int(timestamps.size - 1)
    return index if abs(timestamps[index] - value) < abs(timestamps[index - 1] - value) else index - 1


def load_eeg_stream(path: Path) -> tuple[EEGStream, int]:
    """Load the longest XDF stream whose declared type is EEG.

    pyxdf defaults are intentional because the published preprocessing used its
    default clock synchronization and clock-reset handling.
    """
    # Loading all streams is intentional. In pyxdf 1.16.8, selecting only EEG
    # changes clock synchronization for at least recording 56. The historical
    # pipeline loaded the complete container before choosing the EEG stream.
    streams, _ = pyxdf.load_xdf(str(path))
    candidates = []
    for stream in streams:
        info = stream.get("info", {})
        if _text(info.get("type", "")).upper() == "EEG":
            candidates.append(stream)
    if not candidates:
        raise RuntimeError(f"No stream with type=EEG found in {path}.")
    stream = max(candidates, key=lambda item: len(item.get("time_stamps", [])))
    timestamps = np.asarray(stream.get("time_stamps", []), dtype=float).reshape(-1)
    samples, nonfinite_count = _fill_nonfinite(np.asarray(stream.get("time_series", []), dtype=float))
    n = min(timestamps.size, samples.shape[0])
    timestamps = timestamps[:n]
    samples = samples[:n]
    if n < 2:
        raise RuntimeError(f"EEG stream in {path} has fewer than two aligned samples.")
    keep = np.r_[True, np.diff(timestamps) > 0.0]
    dropped = int((~keep).sum())
    timestamps = timestamps[keep]
    samples = samples[keep]
    info = stream.get("info", {})
    try:
        nominal = float(_text(info.get("nominal_srate", 0.0)))
    except ValueError:
        nominal = 0.0
    return (
        EEGStream(
            timestamps=timestamps,
            samples=samples,
            stream_name=_text(info.get("name", "")),
            stream_type=_text(info.get("type", "")),
            nominal_srate=nominal,
            dropped_nonincreasing=dropped,
        ),
        nonfinite_count,
    )


def extract_eeg_cache(xdf_path: Path, cache_dir: Path, recording_id: str) -> Path:
    """Run the expensive XDF import once and persist an exact stage-01 checkpoint."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    stream, nonfinite_count = load_eeg_stream(xdf_path)
    np.save(cache_dir / "timestamps.npy", np.asarray(stream.timestamps, dtype=np.float64))
    np.save(cache_dir / "samples.npy", np.asarray(stream.samples, dtype=np.float64))
    stat = xdf_path.stat()
    metadata = {
        "cache_format_version": "1.0.0",
        "recording_id": str(recording_id),
        "source_xdf_name": xdf_path.name,
        "source_xdf_size_bytes": int(stat.st_size),
        "source_xdf_mtime_ns": int(stat.st_mtime_ns),
        "source_xdf_sha256": _sha256(xdf_path),
        "stream_name": stream.stream_name,
        "stream_type": stream.stream_type,
        "nominal_srate": stream.nominal_srate,
        "n_samples": int(stream.timestamps.size),
        "n_channels": int(stream.samples.shape[1]),
        "dropped_nonincreasing": int(stream.dropped_nonincreasing),
        "interpolated_nonfinite_values": int(nonfinite_count),
        "pyxdf_load_mode": "complete_container_then_longest_type_EEG",
    }
    path = cache_dir / "metadata.json"
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return path


def load_eeg_cache(cache_dir: Path, recording_id: str | None = None) -> tuple[EEGStream, int, dict]:
    metadata_path = cache_dir / "metadata.json"
    timestamps_path = cache_dir / "timestamps.npy"
    samples_path = cache_dir / "samples.npy"
    for path in (metadata_path, timestamps_path, samples_path):
        if not path.exists():
            raise FileNotFoundError(f"Incomplete EEG extraction cache: missing {path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("cache_format_version") != "1.0.0":
        raise ValueError(f"Unsupported EEG cache version in {metadata_path}")
    cached_recording_id = metadata.get("recording_id", metadata.get("participant_id"))
    if recording_id is not None and str(cached_recording_id) != str(recording_id):
        raise ValueError(
            f"Cache recording {cached_recording_id} does not match requested {recording_id}."
        )
    timestamps = np.load(timestamps_path, mmap_mode="r", allow_pickle=False)
    samples = np.load(samples_path, mmap_mode="r", allow_pickle=False)
    if timestamps.shape[0] != samples.shape[0] or timestamps.shape[0] != int(metadata["n_samples"]):
        raise RuntimeError("EEG cache arrays do not match metadata sample count.")
    stream = EEGStream(
        timestamps=timestamps,
        samples=samples,
        stream_name=str(metadata.get("stream_name", "")),
        stream_type=str(metadata.get("stream_type", "EEG")),
        nominal_srate=float(metadata.get("nominal_srate", 0.0)),
        dropped_nonincreasing=int(metadata.get("dropped_nonincreasing", 0)),
    )
    return stream, int(metadata.get("interpolated_nonfinite_values", 0)), metadata
