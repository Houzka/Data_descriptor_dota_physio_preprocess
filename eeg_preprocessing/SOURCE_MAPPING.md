# Mapping to the historical 01 and 03 scripts

The historical scripts were treated as the reference specification during the
refactor. Functions were re-expressed only after identifying the runtime branch
used by the archived outputs (script 01 version 2.7.2 and script 03 version 1.7.0).

| Publication module | Historical source | Preserved behavior |
|---|---|---|
| `xdf_io.py` | `GG_CLI2._extract_eog`, `GG_CLI2._pick_eeg_stream`, `GG_CLI2._fill_nonfinite_2d`, `pipeline_02_manual_annotate._extract_xdf_eeg5` | Full-container pyxdf import, longest EEG stream, finite-value repair, non-increasing timestamp removal. |
| `step01_preprocess.py::_build_raw` | `pipeline_02_manual_annotate._build_full_raw5`, `GG_CLI._infer_eeg_unit_mode_from_array` | Unit inference, µV-to-V conversion, effective sampling rate, four EEG plus one EOG channel, LSL-derived measurement date. |
| `step01_preprocess.py::_filter` | `GG_CLI_manual_ica._apply_pre_ica_filter` | 50 Hz EEG notch followed by 2-40 Hz EEG/EOG filtering with MNE defaults. |
| `step01_preprocess.py::_apply_temporal_decisions` | `pipeline_01_ica_prepare_1_1._apply_additional_hard_cut`, `_apply_exclusion_intervals` | Sample-aligned hardcut and global exclusions while retaining the corresponding LSL vector. |
| `step01_preprocess.py::_fit_and_apply_ica` | `pipeline_01_ica_prepare_1_1._fit_global_ica`, `_build_raw_after_specific_components` | Infomax fit, fixed seed, recording-specific component count, manual component subtraction, per-channel removal diagnostics. |
| `step01_preprocess.py::_annotation_records` | `pipeline_01_ica_prepare_1_1._channel_interval_records_from_rel_plan`, `pipeline_02_manual_annotate._build_manual_annotations` | LSL-to-sample mapping and channel-specific BAD annotations on MNE sample time. |
| `exports.py` | `pipeline_01_ica_prepare_1_1._save_lsl_timestamp_sidecars` and final export block | FIF, CSV, NPY, NPZ, context, provenance, and checksums. |
| `step03_qc.py` | `pipeline_03_psd_bandpower.py` version 1.7.0 | Gap-aware 2-40 Hz PSD, 2-s MNE/Hamming epochs, 50% overlap, 0.25-s gap threshold, linear-domain 10% trimmed aggregation, and optional block tables. Empty block figures are not part of the release. |

Removed code comprised historical GUI wrappers, unused automatic ICA-removal
branches, experimental diagnostics, compatibility launchers, and embedded
recording-specific decisions. None of those branches defined the retained
numerical path when the same manual choices were applied.
