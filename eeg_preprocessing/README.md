# EEG preprocessing pipeline

This repository contains the EEG preprocessing used for the Dota 2 multimodal
dataset. It starts from one raw XDF recording, guides the operator through the
same manual choices used in the study, and writes the pre-ICA signal, the
ICA-corrected signal, sample-aligned corrected LSL timestamps, provenance, and
quality-control outputs.

Manual choices are not bundled with the software. Each operator creates a small
JSON decision file for the XDF being reviewed. Reapplying a completed decision
file to the identical XDF with the pinned software environment is deterministic.

## Requirements

- Python 3.12
- a way to open PNG or SVG review figures while entering decisions in the terminal
- enough free disk space for an uncompressed extraction cache and the outputs

Create an isolated environment from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install --no-deps .
```

On Linux or macOS, activate the environment with `source .venv/bin/activate`.
The supported numerical environment is pinned in `requirements.txt` and
`software_versions.json`.

Verify the installation:

```powershell
python -m unittest discover -s tests -v
eeg-preprocess --version
```

## Recommended workflow

The main command performs extraction, manual review, preprocessing, and QC:

```powershell
eeg-preprocess preprocess `
  --xdf "D:\raw\recording_01.xdf" `
  --output-root "D:\processed"
```

The recording ID defaults to the XDF filename stem. Use `--recording-id` when a
different public identifier is required. The command first creates a reusable
cache, then saves combined and per-channel spectrograms, an ICA component
overview, full-record ICA/EOG correlations, and static ICA/EOG overlay windows.
The overlay windows are selected solely from high EOG activity, exclude LSL
discontinuities, and are identical for every component; they are a portable
static replacement for the original scrolling-window review, not an automated
rejection rule. Inspect the paths
printed in the terminal and enter:

1. the global hardcut, if any;
2. channel-specific BAD-to-end starts, if any;
3. whole EEG channels excluded before ICA;
4. zero-based ICA components to subtract.

Hardcuts and annotation starts are entered as absolute LSL timestamps shown on
the plots; the pipeline maps each value to the nearest real sample. Pressing Enter
at a prompt selects none. No clicking or interactive plotting backend is required.
Review figures are saved as PNG and SVG (spectrogram content is rasterized inside
SVG files to keep their size practical)
under `<output-root>/.eeg_preprocessing_work/review/<recording-id>/`. The same
directory contains the completed decision JSON, `ica_eog_correlations.csv`, and
`ica_eog_review.json`, including the exact displayed windows and selection method.

The scientific outputs are written under
`<output-root>/participants/<recording-id>/preprocessed/eeg/`. Existing results
are protected unless `--overwrite` is supplied.

The PowerShell wrapper provides the same one-command workflow:

```powershell
.\run_preprocessing.ps1 -Xdf "D:\raw\recording_01.xdf" -OutputRoot "D:\processed"
```

## Separate review and deterministic application

For review and computation on different machines, create the decisions first:

```powershell
eeg-preprocess review `
  --xdf "D:\raw\recording_01.xdf" `
  --output-dir "D:\review\recording_01"
```

Copy the completed JSON together with the identical raw XDF, then apply it:

```powershell
eeg-preprocess apply `
  --xdf "D:\raw\recording_01.xdf" `
  --decisions "D:\review\recording_01\recording_01_decisions.json" `
  --output-root "D:\processed"
```

The decision file stores the raw-XDF SHA-256 and expected sample counts. The
pipeline stops on a hash, recording-ID, sample-count, channel, or ICA-component
mismatch instead of producing a plausible output from the wrong input.

For slow XDF files, `extract` can create the cache once and `apply --cache-dir`
can reuse it. Run `eeg-preprocess <command> --help` for all options.

## Output files

- `data/*_prefiltered_raw.fif`: retained 2-40 Hz, 50 Hz notch-filtered signal before ICA subtraction.
- `data/*_manual_ica_removed_raw.fif`: corresponding signal after the selected ICA components and channel annotations.
- `data/*_manual_ica_removed_lsl_timestamps.*`: one corrected absolute LSL timestamp per retained sample.
- `data/*_manual_ica_removed_with_lsl_bundle.npz`: portable timestamps, relative time, sampling frequency, channel names, and types.
- `data/*_ica_compare_context.json`: settings, decisions, diagnostics, versions, and relative output paths.
- `provenance/`: decision, source-code, input, and output SHA-256 records.
- `qc/`: pre/post-ICA PSD, annotation audit, and optional gap-aware block tables.
  Block figures are intentionally not generated; absent analysis intervals are
  recorded explicitly as not applicable instead of producing blank charts.

See [METHODS.md](METHODS.md) for the scientific method,
[DECISION_SCHEMA.md](DECISION_SCHEMA.md) for the decision contract, and
[VALIDATION.md](VALIDATION.md) for validation evidence and acceptance criteria.

## Reproducibility boundary

The pipeline makes the computation reproducible; it cannot make subjective EEG
judgements operator-independent. Identical XDF bytes, identical completed
decisions, the pinned environment, and the same pipeline version are required for
numerically identical results. Different manual decisions are expected to produce
different outputs and must be reported as such.

The code is distributed under the MIT License. Dataset access and licensing are
separate from the software license.
