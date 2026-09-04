# EEG preprocessing method

Raw recordings were imported from complete XDF containers with pyxdf 1.16.8
using its default clock-synchronization, clock-reset, and timestamp-dejittering
settings. The full container was loaded before the longest stream declared as
EEG was selected. Samples with non-increasing corrected timestamps were removed,
and isolated non-finite channel values were linearly interpolated within channel.
The input configuration contained four EEG channels and one EOG channel.

Amplitudes represented in microvolts were converted to volts. The effective
sampling frequency supplied to MNE-Python was the reciprocal of the median
positive difference between consecutive corrected LSL timestamps. The corrected
absolute LSL vector was retained as a separate sample-aligned sidecar and was not
replaced by the regular MNE time axis.

The complete signal was filtered before temporal cropping. A 50 Hz notch filter
was applied to EEG channels, followed by a 2-40 Hz band-pass filter applied to EEG
and EOG channels with MNE-Python 1.9.0 defaults. During manual review, hardcut and
channel-annotation timestamps were mapped to the nearest corrected LSL sample. The
pipeline verifies the raw-XDF hash, input sample count, and retained sample count
against the completed decision file before continuing.

Infomax independent component analysis was fitted separately to the retained,
prefiltered EEG channels (`random_state=97`, `max_iter="auto"`). Whole-channel
exclusions were applied before fitting. The operator-selected, zero-based
components were subtracted from EEG; the EOG channel was not ICA-corrected.
Channel-specific BAD-to-end decisions were stored as channel-specific MNE
annotations and did not remove simultaneous valid samples from other electrodes.

Manual ICA review included each component's time course and 2-40 Hz spectrum,
its full-record Pearson correlation with the filtered EOG channel, and three
static overlays of robustly standardized ICA and EOG signals. Overlay windows
were selected independently of the ICA sources as the highest-activity 12-s EOG
windows, with at least 6 s between panels and no corrected-LSL discontinuity
inside a panel. These static panels replace the original
continuous scrolling-window display for portability. Correlations and windows
were descriptive review aids only; no threshold or automated component rejection
was applied.

The pipeline exports the pre-ICA and post-ICA data as FIF, corrected LSL
timestamps as CSV and NPY, and a compact NPZ bundle. A JSON processing context
records input identity, settings, decisions, diagnostics, software versions, and
relative output paths. SHA-256 manifests cover the raw input, decision file,
pipeline modules, and generated files.

Quality-control spectra cover 2-40 Hz. They use 2-s Hamming-windowed epochs, 50%
overlap, and treat corrected-LSL gaps greater than 0.25 s as discontinuities.
Band powers are integrated for delta (2-4 Hz), theta (4-8 Hz), alpha (8-13 Hz),
beta (13-30 Hz), and low gamma (30-40 Hz), then aggregated with a 10% trimmed
mean. Block-level values are written only when analysis intervals are supplied;
the pipeline otherwise records the block QC as not applicable and does not emit
blank block figures. QC outputs are descriptive and do not modify the
preprocessed signal.

The optional unfiltered extraction cache contains the exact selected EEG/EOG
sample matrix and corrected LSL vector. It changes neither samples nor timestamps
and exists only to avoid reparsing the full XDF during review and reruns.
