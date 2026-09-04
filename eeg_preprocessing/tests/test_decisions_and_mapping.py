from __future__ import annotations

import gc
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from eeg_preprocessing.__main__ import build_parser
from eeg_preprocessing.decisions import (
    ChannelAnnotation,
    Decision,
    load_decision,
    write_decision,
)
from eeg_preprocessing.xdf_io import load_eeg_cache, nearest_timestamp_index


def _decision() -> Decision:
    return Decision(
        recording_id="example-recording",
        hard_cut_lsl_s=103.5,
        expected_input_samples=1000,
        source_xdf_sha256="a" * 64,
        expected_kept_samples=900,
        excluded_eeg_channels=("EEG4",),
        ica_n_components=3,
        ica_components=(0, 2),
        exclusion_intervals_lsl_s=(),
        channel_annotations=(
            ChannelAnnotation("EEG2", 102.0, 103.5, "BAD_manual_EEG2"),
        ),
    )


class DecisionAndMappingTests(unittest.TestCase):
    def test_public_decision_round_trip(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "decisions.json"
            original = _decision()
            write_decision(path, original, review_metadata={"operator": "test"})
            loaded = load_decision(path)
            self.assertEqual(loaded, original)
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["recording_id"], "example-recording")
            self.assertEqual(payload["decisions"]["ica_components_zero_based"], [0, 2])

    def test_incomplete_review_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "decisions.json"
            write_decision(path, _decision(), review_status="requires_manual_review")
            with self.assertRaisesRegex(ValueError, "not marked as a complete"):
                load_decision(path)

    def test_completed_review_without_xdf_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "decisions.json"
            write_decision(path, _decision())
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["input"]["source_xdf_sha256"] = None
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source_xdf_sha256 is required"):
                load_decision(path)

    def test_invalid_ica_index_is_rejected(self):
        invalid = Decision(
            recording_id="invalid",
            hard_cut_lsl_s=None,
            expected_input_samples=100,
            expected_kept_samples=100,
            source_xdf_sha256="b" * 64,
            ica_n_components=3,
            ica_components=(3,),
        )
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "zero-based"):
                write_decision(Path(temporary) / "decisions.json", invalid)

    def test_recording_id_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "decisions.json"
            write_decision(path, _decision())
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_decision(path, "another-recording")

    def test_nearest_lsl_mapping_is_sample_accurate(self):
        timestamps = np.array([100.0, 100.1, 100.2, 100.4])
        self.assertEqual(nearest_timestamp_index(timestamps, 100.01), 0)
        self.assertEqual(nearest_timestamp_index(timestamps, 100.16), 2)
        self.assertEqual(nearest_timestamp_index(timestamps, 101.0), 3)

    def test_cache_is_sample_aligned_and_memory_mapped(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            timestamps = np.array([10.0, 10.1, 10.2], dtype=np.float64)
            samples = np.arange(15, dtype=np.float64).reshape(3, 5)
            np.save(cache / "timestamps.npy", timestamps)
            np.save(cache / "samples.npy", samples)
            (cache / "metadata.json").write_text(
                json.dumps(
                    {
                        "cache_format_version": "1.0.0",
                        "recording_id": "example-recording",
                        "n_samples": 3,
                        "stream_name": "EEG",
                        "stream_type": "EEG",
                        "nominal_srate": 256.0,
                    }
                ),
                encoding="utf-8",
            )
            stream, nonfinite, metadata = load_eeg_cache(cache, "example-recording")
            self.assertEqual(stream.samples.shape, (3, 5))
            np.testing.assert_array_equal(stream.timestamps, timestamps)
            self.assertEqual(nonfinite, 0)
            self.assertEqual(metadata["recording_id"], "example-recording")
            del stream
            gc.collect()

    def test_cache_rejects_wrong_recording(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            np.save(cache / "timestamps.npy", np.array([1.0, 2.0]))
            np.save(cache / "samples.npy", np.zeros((2, 5)))
            (cache / "metadata.json").write_text(
                json.dumps(
                    {
                        "cache_format_version": "1.0.0",
                        "recording_id": "one",
                        "n_samples": 2,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_eeg_cache(cache, "two")

    def test_public_cli_contains_the_documented_workflow(self):
        parser = build_parser()
        actions = [action for action in parser._actions if action.dest == "command"]
        self.assertEqual(len(actions), 1)
        commands = set(actions[0].choices)
        self.assertTrue({"preprocess", "review", "apply", "extract", "qc", "validate"} <= commands)
        self.assertNotIn("reproduce-all", commands)


if __name__ == "__main__":
    unittest.main()
