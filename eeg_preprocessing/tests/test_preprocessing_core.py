from __future__ import annotations

import json
import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

from eeg_preprocessing import PIPELINE_VERSION  # package import configures the Numba cache
import mne
import numpy as np

from eeg_preprocessing.decisions import ChannelAnnotation, Decision, load_decision
from eeg_preprocessing.config import DEFAULT_CONFIG
from eeg_preprocessing.review import (
    _eog_correlations,
    _parse_channels,
    _parse_optional_timestamp,
    _review_stream,
    _select_eog_windows,
    _write_ica_eog_review,
)
from eeg_preprocessing.step03_qc import _block_qc
from eeg_preprocessing.step01_preprocess import (
    _annotation_records,
    _apply_temporal_decisions,
    _attach_annotations,
    _unit_scale,
)
from eeg_preprocessing.xdf_io import EEGStream


def _raw(n_samples: int = 6) -> mne.io.BaseRaw:
    info = mne.create_info(["EEG1", "EEG2", "EOG(ch3)"], sfreq=10.0, ch_types=["eeg", "eeg", "eog"])
    data = np.arange(3 * n_samples, dtype=float).reshape(3, n_samples) * 1e-6
    return mne.io.RawArray(data, info, verbose=False)


class PreprocessingCoreTests(unittest.TestCase):
    def test_expected_pipeline_version_is_exposed(self):
        self.assertEqual(PIPELINE_VERSION, "1.1.1")

    def test_temporal_decisions_preserve_exact_sample_alignment(self):
        timestamps = np.array([100.0, 100.1, 100.2, 100.3, 100.4, 100.5])
        decision = Decision(
            recording_id="synthetic",
            hard_cut_lsl_s=100.41,
            expected_input_samples=6,
            expected_kept_samples=3,
            ica_n_components=2,
            exclusion_intervals_lsl_s=((100.09, 100.19),),
        )
        unfiltered, filtered, retained, diagnostics = _apply_temporal_decisions(
            _raw(), _raw(), timestamps, decision
        )
        np.testing.assert_array_equal(retained, [100.0, 100.3, 100.4])
        self.assertEqual(unfiltered.n_times, 3)
        self.assertEqual(filtered.n_times, 3)
        self.assertEqual(diagnostics["hard_cut_sample_idx"], 4)
        self.assertEqual(diagnostics["exclusion_sample_ranges"], [[1, 2]])

    def test_temporal_sample_count_guard_fails_closed(self):
        timestamps = np.arange(6, dtype=float)
        decision = Decision(
            recording_id="synthetic",
            hard_cut_lsl_s=3.0,
            expected_input_samples=6,
            expected_kept_samples=5,
            ica_n_components=2,
        )
        with self.assertRaisesRegex(RuntimeError, "expected 5 retained samples"):
            _apply_temporal_decisions(_raw(), _raw(), timestamps, decision)

    def test_channel_annotation_is_sample_mapped_and_channel_specific(self):
        timestamps = np.array([10.0, 10.1, 10.2, 10.3, 10.4, 10.5])
        records = _annotation_records(
            (ChannelAnnotation("EEG2", 10.19, 10.41, "BAD_manual_EEG2"),),
            timestamps,
            sfreq=10.0,
        )
        self.assertEqual(records[0]["start_sample_idx"], 2)
        self.assertEqual(records[0]["stop_sample_idx"], 4)
        raw = _raw()
        _attach_annotations(raw, records)
        self.assertEqual(raw.annotations.description.tolist(), ["BAD_manual_EEG2"])
        self.assertEqual(list(raw.annotations.ch_names), [("EEG2",)])

    def test_unit_inference_matches_supported_input_scales(self):
        self.assertEqual(_unit_scale(np.array([[25.0, -10.0]])), (1e-6, "microvolts"))
        self.assertEqual(_unit_scale(np.array([[25e-6, -10e-6]])), (1.0, "volts"))

    def test_channel_selection_accepts_names_and_one_based_numbers(self):
        available = ["EEG1", "EEG2", "EEG4"]
        self.assertEqual(_parse_channels("EEG2, 3, EEG2", available), ["EEG2", "EEG4"])
        with self.assertRaisesRegex(ValueError, "Unknown EEG channel"):
            _parse_channels("EEG9", available)

    def test_timestamp_input_is_numeric_and_within_the_lsl_range(self):
        timestamps = np.array([100.0, 100.1, 100.2])
        self.assertIsNone(_parse_optional_timestamp("", timestamps, "Hardcut"))
        self.assertEqual(_parse_optional_timestamp("100.15", timestamps, "Hardcut"), 100.15)
        with self.assertRaisesRegex(ValueError, "must lie within"):
            _parse_optional_timestamp("99", timestamps, "Hardcut")
        with self.assertRaisesRegex(ValueError, "must be a numeric"):
            _parse_optional_timestamp("not-a-time", timestamps, "Hardcut")

    def test_eog_correlations_preserve_sign_and_strength(self):
        eog = np.sin(np.linspace(0, 20, 2000))
        sources = np.vstack([eog, -eog, np.cos(np.linspace(0, 20, 2000))])
        correlations = _eog_correlations(sources, eog)
        np.testing.assert_allclose(correlations[:2], [1.0, -1.0], atol=1e-12)
        self.assertLess(abs(correlations[2]), 0.1)

    def test_eog_review_windows_are_non_overlapping_and_component_independent(self):
        eog = np.zeros(1000)
        eog[100:200] = 8.0
        eog[450:550] = -6.0
        eog[800:900] = 4.0
        windows = _select_eog_windows(eog, sfreq=10.0, window_s=10.0, count=3)
        self.assertEqual(len(windows), 3)
        for (start, stop), (next_start, _) in zip(windows, windows[1:]):
            self.assertLessEqual(stop, next_start)

    def test_eog_review_windows_do_not_cross_lsl_gaps(self):
        eog = np.zeros(1000)
        eog[450:550] = 10.0
        eog[100:200] = 4.0
        timestamps = np.arange(1000) / 10.0
        timestamps[500:] += 10.0
        windows = _select_eog_windows(
            eog, sfreq=10.0, window_s=10.0, count=2, timestamps=timestamps
        )
        self.assertTrue(windows)
        self.assertTrue(all(not (start < 500 < stop) for start, stop in windows))

    def test_static_ica_eog_review_writes_png_svg_and_numeric_table(self):
        timestamps = 500.0 + np.arange(600) / 20.0
        eog = np.sin(np.linspace(0, 15, timestamps.size))
        sources = np.vstack([eog, np.cos(np.linspace(0, 15, timestamps.size))])
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            correlations, windows = _write_ica_eog_review(
                sources, eog, "EOG", timestamps, 20.0, output
            )
            self.assertAlmostEqual(correlations[0], 1.0)
            self.assertTrue(windows)
            for name in (
                "ica_eog_correlation.png",
                "ica_eog_correlation.svg",
                "ica_eog_alignment_windows.png",
                "ica_eog_alignment_windows.svg",
                "ica_eog_correlations.csv",
            ):
                self.assertTrue((output / name).exists(), name)

    def test_block_qc_without_intervals_is_explicitly_not_applicable(self):
        decision = Decision(
            recording_id="synthetic",
            hard_cut_lsl_s=None,
            expected_input_samples=6,
            expected_kept_samples=6,
            ica_n_components=2,
        )
        timestamps = np.arange(6) / 10.0
        with tempfile.TemporaryDirectory() as temporary:
            qc = Path(temporary)
            legacy = qc / "psd_block_qc" / "overlay_psd.png"
            legacy.parent.mkdir(parents=True)
            legacy.write_bytes(b"legacy")
            _block_qc(_raw(), _raw(), timestamps, decision, qc, DEFAULT_CONFIG)
            metadata = json.loads((legacy.parent / "run_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "not_applicable_no_analysis_intervals")
            self.assertFalse(metadata["figures_generated"])
            self.assertFalse(legacy.exists())
            self.assertTrue((legacy.parent / "blocks_summary.csv").read_text(encoding="utf-8").strip())

    def test_terminal_review_writes_a_complete_portable_decision(self):
        timestamps = 1000.0 + np.arange(2048) / 100.0
        stream = EEGStream(
            timestamps=timestamps,
            samples=np.zeros((timestamps.size, 5)),
            stream_name="EEG",
            stream_type="EEG",
            nominal_srate=100.0,
            dropped_nonincreasing=0,
        )
        answers = ["1008", "1006", "", "", "", "EEG4"]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            with (
                patch("eeg_preprocessing.review._filter", side_effect=lambda raw, config: raw.copy()),
                patch("eeg_preprocessing.review._ica_preview", return_value=(3, [1])),
                patch("builtins.input", side_effect=answers),
            ):
                path = _review_stream(stream, "synthetic", output, True, "c" * 64)
            decision = load_decision(path)
            self.assertEqual(decision.recording_id, "synthetic")
            self.assertEqual(decision.hard_cut_lsl_s, 1008.0)
            self.assertEqual(decision.expected_kept_samples, 801)
            self.assertEqual(decision.excluded_eeg_channels, ("EEG4",))
            self.assertEqual(decision.ica_components, (1,))
            self.assertEqual(decision.channel_annotations[0].channel, "EEG1")
            self.assertTrue((output / "synthetic_review_spectrogram_combined.svg").exists())
            svg = (output / "synthetic_review_spectrogram_combined.svg").read_text(encoding="utf-8")
            self.assertIn("<image", svg)


if __name__ == "__main__":
    unittest.main()
