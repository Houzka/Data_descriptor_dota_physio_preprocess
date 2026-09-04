# Validation protocol and evidence

## Automated checks

Run the unit suite from the repository root:

```powershell
python -m unittest discover -s tests -v
```

The tests cover decision-file round trips and rejection rules, exact
nearest-timestamp mapping, sample-aligned cache loading, cache identity checks,
the documented command-line interface, full-record ICA/EOG correlations,
EOG-only static-window selection, exclusion of corrected-LSL gaps, rasterized
spectrogram SVGs, and explicit not-applicable handling for absent block intervals.

## Numerical regression

For development validation, generated outputs were compared with the archived
preprocessed dataset using `eeg-preprocess validate`. Add `--skip-qc-check` only
when the generated preprocessing run deliberately used `--no-qc`. The validator
still checks all scientific data in that mode:

1. channel names, order and types, sampling frequency, and retained sample count;
2. corrected absolute LSL timestamps;
3. pre-ICA and post-ICA signal values in bounded-memory chunks;
4. channel-specific MNE annotations;
5. all arrays and metadata in the NPZ bundle;
6. hardcut mapping, excluded channels, ICA dimensions and selected components.

Acceptance tolerances are `1e-10 V` for signal values and `1e-9 s` for corrected
LSL timestamps. FIF byte identity is not required because serialization metadata
can vary even when scientific arrays are equal.

The refactored numerical path was exercised on ten recordings spanning different
manual decisions (IDs 9, 13, 18, 22, 24, 28, 33, 34, 35, and 40). All ten passed;
the maximum observed pre-ICA difference, post-ICA difference, and corrected-LSL
difference were exactly zero in the validated environment. These historical
decision fixtures are retained as internal QA evidence and are deliberately not
distributed with the public pipeline.

## Independent reproduction

For a new reproduction, retain the generated JSON, CSV, and HTML validation
reports with the archived run. Any row with `status=fail` invalidates a claim of
numerical equivalence even if the figures look similar. A new operating system or
different BLAS build should be treated as a fresh environment and revalidated;
the fixed ICA seed does not by itself guarantee bitwise identity across arbitrary
numerical-library builds.
