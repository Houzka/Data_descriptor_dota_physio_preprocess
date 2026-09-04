from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import DEFAULT_CONFIG, PIPELINE_VERSION
from .decisions import load_decision
from .exports import sha256_file


def _recording_id(value: str | None, xdf_path: Path | None = None) -> str:
    if value and value.strip():
        return value.strip()
    if xdf_path is not None:
        return xdf_path.stem
    raise ValueError("A recording ID is required when it cannot be inferred from the XDF filename.")


def _write_checksums(eeg_root: Path) -> Path:
    path = eeg_root / "provenance" / "checksums.sha256"
    lines = []
    for item in sorted(eeg_root.rglob("*")):
        if item.is_file() and item != path:
            lines.append(f"{sha256_file(item)}  {item.relative_to(eeg_root).as_posix()}")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def _write_source_checksums(
    eeg_root: Path,
    xdf_path: Path | None,
    decision_path: Path,
) -> Path:
    package_root = Path(__file__).resolve().parent
    context_candidates = list((eeg_root / "data").glob("*_ica_compare_context.json"))
    input_sha256 = None
    if len(context_candidates) == 1:
        context = json.loads(context_candidates[0].read_text(encoding="utf-8"))
        input_sha256 = context.get("input", {}).get("xdf_sha256")
    sources = {
        "input_xdf": {
            "file_name": xdf_path.name if xdf_path is not None else "provided_via_extraction_cache",
            "sha256": input_sha256 or (sha256_file(xdf_path) if xdf_path is not None else None),
        },
        "manual_decisions": {
            "file_name": decision_path.name,
            "sha256": sha256_file(decision_path),
        },
        "pipeline_files": {
            item.name: sha256_file(item) for item in sorted(package_root.glob("*.py"))
        },
    }
    path = eeg_root / "provenance" / "source_checksums.json"
    path.write_text(json.dumps(sources, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return path


def _apply(
    *,
    decision_path: Path,
    output_root: Path,
    recording_id: str | None,
    xdf_path: Path | None,
    cache_dir: Path | None,
    overwrite: bool,
    create_qc: bool,
) -> Path:
    from .step01_preprocess import reproduce

    decision = load_decision(decision_path, recording_id)
    if xdf_path is None and cache_dir is None:
        raise ValueError("Supply --xdf or an existing --cache-dir.")
    eeg_root = reproduce(
        xdf_path,
        output_root,
        decision,
        cache_dir=cache_dir,
        overwrite=overwrite,
        create_qc=create_qc,
    )
    _write_source_checksums(eeg_root, xdf_path, decision_path)
    _write_checksums(eeg_root)
    return eeg_root


def _run_preprocess(args: argparse.Namespace) -> int:
    from .review import review_cache
    from .xdf_io import extract_eeg_cache

    recording_id = _recording_id(args.recording_id, args.xdf)
    context_path = (
        args.output_root
        / "participants"
        / recording_id
        / "preprocessed"
        / "eeg"
        / "data"
        / f"{recording_id}_ica_compare_context.json"
    )
    if context_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {context_path}. Pass --overwrite to replace it.")
    working_root = args.work_dir or (args.output_root / ".eeg_preprocessing_work")
    cache_dir = working_root / "cache" / recording_id
    review_dir = working_root / "review" / recording_id
    if not (cache_dir / "metadata.json").exists():
        print(f"[{recording_id}] Extracting EEG from XDF...", flush=True)
        extract_eeg_cache(args.xdf, cache_dir, recording_id)
    decision_path = review_cache(cache_dir, recording_id, review_dir, interactive=True)
    eeg_root = _apply(
        decision_path=decision_path,
        output_root=args.output_root,
        recording_id=recording_id,
        xdf_path=args.xdf,
        cache_dir=cache_dir,
        overwrite=args.overwrite,
        create_qc=not args.no_qc,
    )
    print(f"Completed recording {recording_id}: {eeg_root}")
    print(f"Manual decisions: {decision_path}")
    return 0


def _run_review(args: argparse.Namespace) -> int:
    from .review import review_xdf

    recording_id = _recording_id(args.recording_id, args.xdf)
    path = review_xdf(
        args.xdf,
        recording_id,
        args.output_dir,
        interactive=not args.figures_only,
    )
    print(path)
    if args.figures_only:
        print("The decision file is intentionally incomplete; rerun without --figures-only to make decisions.")
    return 0


def _run_apply(args: argparse.Namespace) -> int:
    eeg_root = _apply(
        decision_path=args.decisions,
        output_root=args.output_root,
        recording_id=args.recording_id,
        xdf_path=args.xdf,
        cache_dir=args.cache_dir,
        overwrite=args.overwrite,
        create_qc=not args.no_qc,
    )
    print(f"Completed recording {eeg_root.parents[1].name}: {eeg_root}")
    return 0


def _run_extract(args: argparse.Namespace) -> int:
    from .xdf_io import extract_eeg_cache

    recording_id = _recording_id(args.recording_id, args.xdf)
    path = extract_eeg_cache(args.xdf, args.cache_dir, recording_id)
    print(f"Extraction cache completed: {path}")
    return 0


def _run_qc(args: argparse.Namespace) -> int:
    from .step03_qc import build_qc_from_outputs

    decision = load_decision(args.decisions, args.recording_id)
    qc_dir = build_qc_from_outputs(args.output_root, decision, DEFAULT_CONFIG)
    _write_checksums(qc_dir.parent)
    print(f"QC completed: {qc_dir}")
    return 0


def _run_validate(args: argparse.Namespace) -> int:
    from .validation import validate_all

    recording_ids = [value.strip() for value in args.recording_ids.split(",") if value.strip()]
    if not recording_ids:
        raise ValueError("--recording-ids must contain at least one identifier.")
    report = validate_all(
        args.generated_root,
        args.reference_root,
        recording_ids,
        args.report_dir,
        require_qc=not args.skip_qc_check,
    )
    payload = json.loads((report / "validation_report.json").read_text(encoding="utf-8"))
    print(f"Validation: pass={payload['n_pass']} fail={payload['n_fail']} report={report}")
    return 1 if payload["n_fail"] else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eeg_preprocessing",
        description="Manual-review and deterministic preprocessing of compatible EEG XDF recordings.",
    )
    parser.add_argument("--version", action="version", version=PIPELINE_VERSION)
    subparsers = parser.add_subparsers(dest="command", required=True)

    preprocess = subparsers.add_parser(
        "preprocess",
        help="Run manual review and preprocessing from one raw XDF.",
    )
    preprocess.add_argument("--xdf", type=Path, required=True)
    preprocess.add_argument("--output-root", type=Path, required=True)
    preprocess.add_argument("--recording-id", help="Defaults to the XDF filename stem.")
    preprocess.add_argument("--work-dir", type=Path, help="Optional cache/review directory.")
    preprocess.add_argument("--overwrite", action="store_true")
    preprocess.add_argument("--no-qc", action="store_true")
    preprocess.set_defaults(func=_run_preprocess)

    review = subparsers.add_parser(
        "review",
        help="Create spectrograms and a portable manual-decision file.",
    )
    review.add_argument("--xdf", type=Path, required=True)
    review.add_argument("--output-dir", type=Path, required=True)
    review.add_argument("--recording-id", help="Defaults to the XDF filename stem.")
    review.add_argument(
        "--figures-only",
        action="store_true",
        help="Generate review figures without collecting complete decisions.",
    )
    review.set_defaults(func=_run_review)

    apply = subparsers.add_parser(
        "apply",
        help="Apply a completed manual-decision file deterministically.",
    )
    apply.add_argument("--decisions", type=Path, required=True)
    apply.add_argument("--output-root", type=Path, required=True)
    apply.add_argument("--xdf", type=Path)
    apply.add_argument("--cache-dir", type=Path)
    apply.add_argument("--recording-id", help="Optional cross-check against the ID stored in the decision file.")
    apply.add_argument("--overwrite", action="store_true")
    apply.add_argument("--no-qc", action="store_true")
    apply.set_defaults(func=_run_apply)

    extract = subparsers.add_parser("extract", help="Extract a reusable EEG cache from XDF.")
    extract.add_argument("--xdf", type=Path, required=True)
    extract.add_argument("--cache-dir", type=Path, required=True)
    extract.add_argument("--recording-id", help="Defaults to the XDF filename stem.")
    extract.set_defaults(func=_run_extract)

    qc = subparsers.add_parser("qc", help="Regenerate QC for existing outputs.")
    qc.add_argument("--decisions", type=Path, required=True)
    qc.add_argument("--output-root", type=Path, required=True)
    qc.add_argument("--recording-id")
    qc.set_defaults(func=_run_qc)

    validate = subparsers.add_parser(
        "validate",
        help="Advanced regression comparison against reference outputs.",
    )
    validate.add_argument("--generated-root", type=Path, required=True)
    validate.add_argument("--reference-root", type=Path, required=True)
    validate.add_argument("--recording-ids", required=True, help="Comma-separated recording identifiers.")
    validate.add_argument("--report-dir", type=Path)
    validate.add_argument(
        "--skip-qc-check",
        action="store_true",
        help="Validate scientific data from a --no-qc run without requiring QC files.",
    )
    validate.set_defaults(func=_run_validate)
    return parser


def main() -> int:
    try:
        args = build_parser().parse_args()
        return int(args.func(args))
    except (FileNotFoundError, KeyError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
