from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .config import PIPELINE_VERSION

if TYPE_CHECKING:
    import mne


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_annotation_csv(path: Path, participant_id: str, records: list[dict]) -> None:
    if not records:
        return
    fields = ["participant_id", *records[0].keys()]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({"participant_id": participant_id, **record})


def write_lsl_sidecars(data_dir: Path, pid: str, timestamps: np.ndarray, raw: "mne.io.BaseRaw") -> dict:
    csv_path = data_dir / f"{pid}_manual_ica_removed_lsl_timestamps.csv"
    npy_path = data_dir / f"{pid}_manual_ica_removed_lsl_timestamps.npy"
    npz_path = data_dir / f"{pid}_manual_ica_removed_with_lsl_bundle.npz"
    relative = timestamps - timestamps[0]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_idx", "lsl_timestamp_abs_s", "lsl_timestamp_rel_s"])
        for index, (absolute, rel) in enumerate(zip(timestamps, relative)):
            writer.writerow([index, f"{absolute:.12f}", f"{rel:.12f}"])
    np.save(npy_path, np.asarray(timestamps, dtype=np.float64))
    np.savez_compressed(
        npz_path,
        lsl_timestamp_abs_s=np.asarray(timestamps, dtype=np.float64),
        lsl_timestamp_rel_s=np.asarray(relative, dtype=np.float64),
        sfreq=np.asarray([raw.info["sfreq"]], dtype=np.float64),
        ch_names=np.asarray(raw.ch_names, dtype="<U64"),
        ch_types=np.asarray(raw.get_channel_types(), dtype="<U32"),
    )
    return {"csv": csv_path, "npy": npy_path, "npz": npz_path, "n_samples": int(timestamps.size)}


def write_provenance(path: Path, pid: str, context: dict) -> None:
    text = f"""# EEG Provenance: Recording {pid}

Input raw recording: `{context['input']['xdf_file']}`

Deterministic application command:

```text
python -m eeg_preprocessing apply --xdf {pid}.xdf --decisions {pid}_decisions.json --output-root OUTPUT
```

Pipeline version: `{PIPELINE_VERSION}`  
Input SHA-256: `{context['input']['xdf_sha256']}`

The pre-ICA and post-ICA FIF files, original-LSL timestamp sidecars, processing
context, channel-specific annotations, and QC artifacts were generated together
by the versioned pipeline. The decision file records the manual choices applied
to this recording.
"""
    path.write_text(text, encoding="utf-8")
