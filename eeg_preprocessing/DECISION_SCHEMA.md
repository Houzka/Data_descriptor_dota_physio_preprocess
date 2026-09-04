# Manual decision file

Each completed review produces one JSON file for one recording. It is a
versioned scientific input and contains no local absolute paths.

| Field | Meaning |
|---|---|
| `decision_schema_version` | Version of this JSON contract. |
| `pipeline_version` | Pipeline version that created the file. |
| `recording_id` | Identifier used in output filenames and directories. |
| `review_status` | Must be `complete` before preprocessing is allowed. |
| `input.source_xdf_sha256` | SHA-256 of the reviewed raw XDF. |
| `input.samples_after_timestamp_cleanup` | Expected samples after removal of non-increasing timestamps. |
| `decisions.hard_cut_lsl_s` | Corrected absolute LSL endpoint, or `null`. |
| `decisions.expected_kept_samples` | Required retained count after temporal decisions. |
| `decisions.excluded_eeg_channels` | Whole EEG channels removed before ICA. |
| `decisions.ica_n_components` | Number of Infomax components fitted. |
| `decisions.ica_components_zero_based` | Component indices subtracted from EEG. |
| `decisions.global_exclusion_intervals_lsl_s` | Optional globally removed intervals on the corrected LSL axis. |
| `decisions.channel_annotations` | Channel-specific BAD intervals on the corrected LSL axis. |
| `review_metadata` | Non-scientific audit details about the review interaction. |

The public review command fills all fields needed by this dataset. Global
exclusion intervals are supported by the deterministic computation and schema,
but the study decisions did not use them; adding such intervals requires explicit
editing of the JSON followed by validation.

All component indices are zero-based. Hardcuts and annotation boundaries are
stored as actual corrected LSL timestamps after nearest-sample mapping, not as
unmapped text input. The loader rejects incomplete reviews, duplicate or
out-of-range component indices, invalid intervals, and inconsistent counts.
