from __future__ import annotations

import csv
import html
import json
from datetime import datetime, timezone
from pathlib import Path

import mne
import numpy as np


def _compare_raw(generated: Path, reference: Path, chunk_samples: int = 200_000) -> dict:
    gen = mne.io.read_raw_fif(generated, preload=False, verbose=False)
    ref = mne.io.read_raw_fif(reference, preload=False, verbose=False)
    result = {
        "channels_match": gen.ch_names == ref.ch_names,
        "channel_types_match": gen.get_channel_types() == ref.get_channel_types(),
        "n_times_match": int(gen.n_times) == int(ref.n_times),
        "sfreq_abs_difference_hz": abs(float(gen.info["sfreq"]) - float(ref.info["sfreq"])),
        "max_abs_difference_v": None,
        "rmse_v": None,
        "annotations_match": False,
    }
    if result["channels_match"] and result["n_times_match"]:
        maximum = 0.0
        sum_squared = 0.0
        count = 0
        for start in range(0, gen.n_times, chunk_samples):
            stop = min(gen.n_times, start + chunk_samples)
            difference = gen.get_data(start=start, stop=stop) - ref.get_data(start=start, stop=stop)
            maximum = max(maximum, float(np.max(np.abs(difference))))
            sum_squared += float(np.sum(difference * difference))
            count += difference.size
        result["max_abs_difference_v"] = maximum
        result["rmse_v"] = float(np.sqrt(sum_squared / count)) if count else 0.0
    gen_ann = sorted(
        (str(desc), tuple(ch), round(float(onset), 6), round(float(duration), 6))
        for desc, ch, onset, duration in zip(
            gen.annotations.description,
            gen.annotations.ch_names,
            gen.annotations.onset,
            gen.annotations.duration,
        )
    )
    ref_ann = sorted(
        (str(desc), tuple(ch), round(float(onset), 6), round(float(duration), 6))
        for desc, ch, onset, duration in zip(
            ref.annotations.description,
            ref.annotations.ch_names,
            ref.annotations.onset,
            ref.annotations.duration,
        )
    )
    result["annotations_match"] = gen_ann == ref_ann
    return result


def _compare_lsl(generated: Path, reference: Path) -> dict:
    gen = np.load(generated, allow_pickle=False)
    ref = np.load(reference, allow_pickle=False)
    if gen.shape != ref.shape:
        return {"shape_match": False, "exact_match": False, "max_abs_difference_s": None}
    difference = np.abs(gen - ref)
    return {
        "shape_match": True,
        "exact_match": bool(np.array_equal(gen, ref)),
        "max_abs_difference_s": float(np.max(difference)) if difference.size else 0.0,
    }


def _compare_npz_bundle(generated: Path, reference: Path) -> dict:
    with np.load(generated, allow_pickle=False) as gen, np.load(reference, allow_pickle=False) as ref:
        generated_keys = sorted(gen.files)
        reference_keys = sorted(ref.files)
        result = {
            "keys_match": generated_keys == reference_keys,
            "generated_keys": generated_keys,
            "reference_keys": reference_keys,
            "arrays": {},
        }
        for key in sorted(set(generated_keys) | set(reference_keys)):
            if key not in gen.files or key not in ref.files:
                result["arrays"][key] = {"present_in_both": False}
                continue
            left = gen[key]
            right = ref[key]
            shape_match = left.shape == right.shape
            exact_match = bool(shape_match and np.array_equal(left, right))
            item = {
                "present_in_both": True,
                "shape_match": shape_match,
                "exact_match": exact_match,
                "max_abs_difference": None,
            }
            if shape_match and np.issubdtype(left.dtype, np.number) and np.issubdtype(right.dtype, np.number):
                item["max_abs_difference"] = (
                    float(np.max(np.abs(left.astype(float) - right.astype(float)))) if left.size else 0.0
                )
            result["arrays"][key] = item
        result["exact_match"] = result["keys_match"] and all(
            item.get("exact_match", False) for item in result["arrays"].values()
        )
        return result


def _context_decisions(context: dict, *, generated: bool) -> dict:
    if generated:
        cut = context.get("cut_diagnostics", {})
        ica = context.get("ica", {})
        annotation_section = context.get("channel_specific_annotations", {})
        annotations = annotation_section.get("records", []) or []
        return {
            "hard_cut_lsl_s": cut.get("hard_cut_lsl_s"),
            "hard_cut_sample_idx": cut.get("hard_cut_sample_idx"),
            "kept_samples": cut.get("kept_samples"),
            "excluded_eeg_channels": context.get("excluded_eeg_channels", []) or [],
            "ica_components": ica.get("selected_components_zero_based", []) or [],
            "ica_n_components": ica.get("n_components_fit"),
            "annotations": annotations,
        }
    cut = context.get("sfreq_cut_apply_diag", {})
    ica = context.get("global_ica_diag", {})
    annotation_section = context.get("channel_specific_cut_annotations_diag", {})
    annotations = annotation_section.get("records", []) or []
    return {
        "hard_cut_lsl_s": cut.get("final_cut_abs"),
        "hard_cut_sample_idx": context.get("additional_hard_cut_diag", {}).get("cut_sample_idx"),
        "kept_samples": cut.get("kept_samples"),
        "excluded_eeg_channels": context.get("excluded_eeg_channels", []) or [],
        "ica_components": context.get("manual_selected_components_zero_based", []) or [],
        "ica_n_components": ica.get("n_components_fit"),
        "annotations": annotations,
    }


def _compare_context(generated: Path, reference: Path) -> dict:
    gen = _context_decisions(json.loads(generated.read_text(encoding="utf-8")), generated=True)
    ref = _context_decisions(json.loads(reference.read_text(encoding="utf-8")), generated=False)

    def annotation_key(row: dict) -> tuple:
        return (
            str(row.get("target", row.get("channel", ""))),
            round(float(row.get("start_abs", row.get("start_lsl_s", 0.0))), 9),
            round(float(row.get("stop_abs", row.get("stop_lsl_s", 0.0))), 9),
        )

    checks = {
        "hard_cut_lsl_s_match": gen["hard_cut_lsl_s"] == ref["hard_cut_lsl_s"],
        "hard_cut_sample_idx_match": gen["hard_cut_sample_idx"] == ref["hard_cut_sample_idx"],
        "kept_samples_match": gen["kept_samples"] == ref["kept_samples"],
        "excluded_eeg_channels_match": gen["excluded_eeg_channels"] == ref["excluded_eeg_channels"],
        "ica_components_match": gen["ica_components"] == ref["ica_components"],
        "ica_n_components_match": gen["ica_n_components"] == ref["ica_n_components"],
        "channel_annotations_match": sorted(map(annotation_key, gen["annotations"]))
        == sorted(map(annotation_key, ref["annotations"])),
    }
    return {"generated": gen, "reference": ref, **checks, "all_match": all(checks.values())}


def _required_files(pid: str, annotation_expected: bool, require_qc: bool) -> list[str]:
    files = [
        f"data/{pid}_manual_ica_removed_raw.fif",
        f"data/{pid}_prefiltered_raw.fif",
        f"data/{pid}_manual_ica_removed_lsl_timestamps.csv",
        f"data/{pid}_manual_ica_removed_lsl_timestamps.npy",
        f"data/{pid}_manual_ica_removed_with_lsl_bundle.npz",
        f"data/{pid}_ica_compare_context.json",
        "provenance/README.md",
    ]
    if require_qc:
        files.extend(
            [
                "qc/README.md",
                "qc/psd_block_qc/blocks_summary.csv",
                "qc/psd_block_qc/run_meta.json",
            ]
        )
    if annotation_expected:
        files.append(f"data/{pid}_channel_specific_cut_annotations.csv")
    return files


def validate_participant(
    participant_id: str | int,
    generated_root: Path,
    reference_root: Path,
    *,
    signal_atol_v: float = 1e-10,
    timestamp_atol_s: float = 1e-9,
    require_qc: bool = True,
) -> dict:
    pid = str(participant_id)
    gen = generated_root / "participants" / pid / "preprocessed" / "eeg"
    ref = reference_root / "participants" / pid / "preprocessed" / "eeg"
    ref_context = json.loads((ref / "data" / f"{pid}_ica_compare_context.json").read_text(encoding="utf-8"))
    annotation_expected = bool(
        ref_context.get("channel_specific_cut_annotations_diag", {}).get("n_records", 0)
        or ref_context.get("channel_specific_annotations", {}).get("n_records", 0)
    )
    missing = [
        item for item in _required_files(pid, annotation_expected, require_qc) if not (gen / item).exists()
    ]
    row = {
        "participant_id": pid,
        "generated_eeg_root": str(gen),
        "reference_eeg_root": str(ref),
        "missing_required_files": missing,
    }
    if missing:
        row["status"] = "fail"
        return row
    row["lsl"] = _compare_lsl(
        gen / "data" / f"{pid}_manual_ica_removed_lsl_timestamps.npy",
        ref / "data" / f"{pid}_manual_ica_removed_lsl_timestamps.npy",
    )
    row["prefiltered"] = _compare_raw(
        gen / "data" / f"{pid}_prefiltered_raw.fif",
        ref / "data" / f"{pid}_prefiltered_raw.fif",
    )
    row["post_ica"] = _compare_raw(
        gen / "data" / f"{pid}_manual_ica_removed_raw.fif",
        ref / "data" / f"{pid}_manual_ica_removed_raw.fif",
    )
    row["npz_bundle"] = _compare_npz_bundle(
        gen / "data" / f"{pid}_manual_ica_removed_with_lsl_bundle.npz",
        ref / "data" / f"{pid}_manual_ica_removed_with_lsl_bundle.npz",
    )
    row["decision_context"] = _compare_context(
        gen / "data" / f"{pid}_ica_compare_context.json",
        ref / "data" / f"{pid}_ica_compare_context.json",
    )
    checks = [
        row["lsl"]["shape_match"],
        row["lsl"]["max_abs_difference_s"] is not None
        and row["lsl"]["max_abs_difference_s"] <= timestamp_atol_s,
        row["npz_bundle"]["exact_match"],
        row["decision_context"]["all_match"],
    ]
    for key in ("prefiltered", "post_ica"):
        item = row[key]
        checks.extend(
            [
                item["channels_match"],
                item["channel_types_match"],
                item["n_times_match"],
                item["sfreq_abs_difference_hz"] <= 1e-9,
                item["max_abs_difference_v"] is not None
                and item["max_abs_difference_v"] <= signal_atol_v,
                item["annotations_match"] if key == "post_ica" else True,
            ]
        )
    row["status"] = "pass" if all(checks) else "fail"
    return row


def validate_all(
    generated_root: Path,
    reference_root: Path,
    participant_ids: list[str],
    report_dir: Path | None = None,
    *,
    require_qc: bool = True,
) -> Path:
    report_dir = report_dir or generated_root / "eeg_reproduction_validation"
    report_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        validate_participant(pid, generated_root, reference_root, require_qc=require_qc)
        for pid in participant_ids
    ]
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "generated_root": str(generated_root),
        "reference_root": str(reference_root),
        "qc_files_required": require_qc,
        "participants": rows,
        "n_pass": sum(row["status"] == "pass" for row in rows),
        "n_fail": sum(row["status"] != "pass" for row in rows),
    }
    (report_dir / "validation_report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    flat = []
    for row in rows:
        flat.append(
            {
                "participant_id": row["participant_id"],
                "status": row["status"],
                "missing_required_files": ";".join(row.get("missing_required_files", [])),
                "lsl_max_abs_difference_s": row.get("lsl", {}).get("max_abs_difference_s"),
                "prefiltered_max_abs_difference_v": row.get("prefiltered", {}).get("max_abs_difference_v"),
                "post_ica_max_abs_difference_v": row.get("post_ica", {}).get("max_abs_difference_v"),
                "post_ica_annotations_match": row.get("post_ica", {}).get("annotations_match"),
                "npz_bundle_exact_match": row.get("npz_bundle", {}).get("exact_match"),
                "decision_context_all_match": row.get("decision_context", {}).get("all_match"),
            }
        )
    with (report_dir / "validation_report.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]) if flat else ["participant_id", "status"])
        writer.writeheader()
        writer.writerows(flat)
    table_rows = "\n".join(
        "<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in item.values()) + "</tr>"
        for item in flat
    )
    headers = "".join(f"<th>{html.escape(key)}</th>" for key in (flat[0].keys() if flat else []))
    document = f"""<!doctype html><html><head><meta charset="utf-8"><title>EEG reproduction validation</title>
<style>body{{font:14px system-ui;margin:2rem;color:#172033}}table{{border-collapse:collapse;width:100%}}th,td{{padding:.45rem;border:1px solid #ccd2dc;text-align:left}}th{{background:#edf1f7}}</style></head>
<body><h1>EEG reproduction validation</h1><p>Pass: {payload['n_pass']}; fail: {payload['n_fail']}.</p><table><thead><tr>{headers}</tr></thead><tbody>{table_rows}</tbody></table></body></html>"""
    (report_dir / "validation_report.html").write_text(document, encoding="utf-8")
    return report_dir
