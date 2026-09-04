from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import DECISION_SCHEMA_VERSION, PIPELINE_VERSION


@dataclass(frozen=True)
class ChannelAnnotation:
    channel: str
    start_lsl_s: float
    stop_lsl_s: float
    description: str


@dataclass(frozen=True)
class Decision:
    recording_id: str
    hard_cut_lsl_s: float | None
    expected_kept_samples: int
    expected_input_samples: int
    source_xdf_sha256: str | None = None
    excluded_eeg_channels: tuple[str, ...] = ()
    ica_components: tuple[int, ...] = ()
    ica_n_components: int | None = None
    exclusion_intervals_lsl_s: tuple[tuple[float, float], ...] = ()
    channel_annotations: tuple[ChannelAnnotation, ...] = ()
    analysis_intervals: tuple[dict[str, Any], ...] = ()

def _decision_from_fields(recording_id: str, fields: dict[str, Any]) -> Decision:
    annotations = tuple(
        ChannelAnnotation(
            channel=str(item["channel"]),
            start_lsl_s=float(item["start_lsl_s"]),
            stop_lsl_s=float(item["stop_lsl_s"]),
            description=str(item.get("description") or f"BAD_manual_{item['channel']}"),
        )
        for item in fields.get("channel_annotations", [])
    )
    decision = Decision(
        recording_id=str(recording_id),
        hard_cut_lsl_s=(
            float(fields["hard_cut_lsl_s"]) if fields.get("hard_cut_lsl_s") is not None else None
        ),
        expected_kept_samples=int(fields["expected_kept_samples"]),
        expected_input_samples=int(fields["expected_input_samples"]),
        source_xdf_sha256=(
            str(fields["source_xdf_sha256"]).lower() if fields.get("source_xdf_sha256") else None
        ),
        excluded_eeg_channels=tuple(str(value) for value in fields.get("excluded_eeg_channels", [])),
        ica_components=tuple(int(value) for value in fields.get("ica_components_zero_based", fields.get("ica_components", []))),
        ica_n_components=(
            int(fields["ica_n_components"]) if fields.get("ica_n_components") is not None else None
        ),
        exclusion_intervals_lsl_s=tuple(
            (float(value[0]), float(value[1]))
            for value in fields.get(
                "global_exclusion_intervals_lsl_s",
                fields.get("exclusion_intervals_lsl_s", []),
            )
        ),
        channel_annotations=annotations,
        analysis_intervals=tuple(dict(value) for value in fields.get("analysis_intervals", [])),
    )
    validate_decision(decision)
    return decision


def validate_decision(decision: Decision, available_eeg_channels: tuple[str, ...] | None = None) -> None:
    """Reject incomplete or internally inconsistent manual decisions."""
    if not decision.recording_id.strip():
        raise ValueError("recording_id must not be empty.")
    if decision.expected_input_samples <= 0:
        raise ValueError("expected_input_samples must be positive.")
    if not 0 < decision.expected_kept_samples <= decision.expected_input_samples:
        raise ValueError("expected_kept_samples must be between 1 and expected_input_samples.")
    if decision.source_xdf_sha256 is None:
        raise ValueError("source_xdf_sha256 is required for a completed decision.")
    digest = decision.source_xdf_sha256
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest.lower()):
        raise ValueError("source_xdf_sha256 must be a 64-character hexadecimal digest.")
    if len(set(decision.excluded_eeg_channels)) != len(decision.excluded_eeg_channels):
        raise ValueError("excluded_eeg_channels contains duplicates.")
    if available_eeg_channels is not None:
        unknown = sorted(set(decision.excluded_eeg_channels) - set(available_eeg_channels))
        if unknown:
            raise ValueError(f"Decision references unknown EEG channels: {unknown}.")
        if len(decision.excluded_eeg_channels) >= len(available_eeg_channels):
            raise ValueError("At least one EEG channel must remain after channel exclusion.")
    if decision.ica_n_components is None or decision.ica_n_components <= 0:
        raise ValueError("ica_n_components must be a positive integer.")
    if len(set(decision.ica_components)) != len(decision.ica_components):
        raise ValueError("ica_components_zero_based contains duplicates.")
    if any(index < 0 or index >= decision.ica_n_components for index in decision.ica_components):
        raise ValueError("ICA component indices must be zero-based and smaller than ica_n_components.")
    for start, stop in decision.exclusion_intervals_lsl_s:
        if stop <= start:
            raise ValueError("Every global exclusion interval must have stop > start.")
    for annotation in decision.channel_annotations:
        if annotation.stop_lsl_s <= annotation.start_lsl_s:
            raise ValueError("Every channel annotation must have stop_lsl_s > start_lsl_s.")


def load_decision(path: Path, recording_id: str | None = None) -> Decision:
    """Load one completed, single-recording public decision file."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    version = str(payload.get("decision_schema_version", ""))
    if version != DECISION_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported decision schema version {version!r}; expected {DECISION_SCHEMA_VERSION!r}."
        )
    file_recording_id = str(payload.get("recording_id", "")).strip()
    if recording_id is not None and str(recording_id) != file_recording_id:
        raise ValueError(
            f"Decision recording_id {file_recording_id!r} does not match requested {str(recording_id)!r}."
        )
    if str(payload.get("review_status", "")) != "complete":
        raise ValueError("Decision file is not marked as a complete manual review.")
    fields = dict(payload.get("decisions", {}))
    fields["expected_input_samples"] = payload.get("input", {}).get("samples_after_timestamp_cleanup")
    fields["source_xdf_sha256"] = payload.get("input", {}).get("source_xdf_sha256")
    return _decision_from_fields(file_recording_id, fields)


def decision_payload(
    decision: Decision,
    *,
    review_status: str = "complete",
    review_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the portable, single-record public decision representation."""
    validate_decision(decision)
    return {
        "decision_schema_version": DECISION_SCHEMA_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "recording_id": decision.recording_id,
        "review_status": review_status,
        "input": {
            "samples_after_timestamp_cleanup": decision.expected_input_samples,
            "source_xdf_sha256": decision.source_xdf_sha256,
        },
        "decisions": {
            "hard_cut_lsl_s": decision.hard_cut_lsl_s,
            "expected_kept_samples": decision.expected_kept_samples,
            "excluded_eeg_channels": list(decision.excluded_eeg_channels),
            "ica_n_components": decision.ica_n_components,
            "ica_components_zero_based": list(decision.ica_components),
            "global_exclusion_intervals_lsl_s": [list(value) for value in decision.exclusion_intervals_lsl_s],
            "channel_annotations": [
                {
                    "channel": item.channel,
                    "start_lsl_s": item.start_lsl_s,
                    "stop_lsl_s": item.stop_lsl_s,
                    "description": item.description,
                }
                for item in decision.channel_annotations
            ],
        },
        "review_metadata": dict(review_metadata or {}),
    }


def write_decision(
    path: Path,
    decision: Decision,
    *,
    review_status: str = "complete",
    review_metadata: dict[str, Any] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = decision_payload(
        decision,
        review_status=review_status,
        review_metadata=review_metadata,
    )
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return path
