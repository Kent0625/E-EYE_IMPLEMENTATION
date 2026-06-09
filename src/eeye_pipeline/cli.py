from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from eeye_pipeline.capture import (
    CaptureConfig,
    capture_mock_session,
    capture_picamera2_session,
)
from eeye_pipeline.detection import detect_pupil, detection_to_jsonable
from eeye_pipeline.frames import extract_frames
from eeye_pipeline.lpw_transfer import prepare_lpw_participant
from eeye_pipeline.low_shot import (
    load_low_shot_instances,
    run_low_shot_benchmark,
    write_low_shot_report,
)
from eeye_pipeline.pipeline import process_session
from eeye_pipeline.visualization import create_session_preview


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    payload = args.handler(args)
    if payload is not None:
        print(json.dumps(payload, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eeye-pipeline",
        description="E-Eye dataset generation pipeline utilities",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    capture = subparsers.add_parser("capture")
    capture.add_argument("--output-root", type=Path, default=Path("data/processed/sessions"))
    capture.add_argument("--session-id", required=True)
    capture.add_argument("--mode", choices=["mock", "picamera2"], default="mock")
    capture.add_argument("--duration-seconds", type=float, default=3.0)
    capture.add_argument("--fps", type=int, default=30)
    capture.add_argument("--distance-cm", type=float, default=12.0)
    capture.add_argument("--width", type=int, default=640)
    capture.add_argument("--height", type=int, default=480)
    capture.set_defaults(handler=handle_capture)

    extract = subparsers.add_parser("extract-frames")
    extract.add_argument("--video", type=Path, required=True)
    extract.add_argument("--output-dir", type=Path, required=True)
    extract.set_defaults(handler=handle_extract_frames)

    detect = subparsers.add_parser("detect-pupil")
    detect.add_argument("--frame", type=Path, required=True)
    detect.add_argument("--min-radius", type=int, default=5)
    detect.add_argument("--max-radius", type=int, default=0)
    detect.set_defaults(handler=handle_detect_pupil)

    process = subparsers.add_parser("process-session")
    process.add_argument("--session-dir", type=Path, required=True)
    process.add_argument("--output-root", type=Path, default=Path("data/processed/dataset"))
    process.add_argument("--instance-id", required=True)
    process.add_argument("--subject-id", required=True)
    process.add_argument("--eye-side", choices=["left", "right"], required=True)
    process.add_argument("--sphere", type=float, required=True)
    process.add_argument("--cylinder", type=float, required=True)
    process.add_argument("--sample-count", type=int, default=10)
    process.add_argument("--blur-threshold", type=float, default=100.0)
    process.set_defaults(handler=handle_process_session)

    lpw = subparsers.add_parser("prepare-lpw-transfer")
    lpw.add_argument("--participant-dir", type=Path, required=True)
    lpw.add_argument("--output-root", type=Path, default=Path("data/processed/lpw_transfer"))
    lpw.add_argument("--sample-count", type=int, default=10)
    lpw.add_argument("--blur-threshold", type=float, default=100.0)
    lpw.add_argument("--annotation-tolerance-px", type=float, default=80.0)
    lpw.set_defaults(handler=handle_prepare_lpw_transfer)

    low_shot = subparsers.add_parser("low-shot-benchmark")
    low_shot.add_argument("--dataset-root", type=Path, required=True)
    low_shot.add_argument("--metadata-path", type=Path)
    low_shot.add_argument("--output-dir", type=Path, required=True)
    low_shot.add_argument("--k-values", type=int, nargs="+", default=[1, 3])
    low_shot.add_argument("--repeats", type=int, default=20)
    low_shot.add_argument("--seed", type=int, default=0)
    low_shot.add_argument("--ridge-alpha", type=float, default=1.0)
    low_shot.set_defaults(handler=handle_low_shot_benchmark)

    preview = subparsers.add_parser("preview-session")
    preview.add_argument("--session-dir", type=Path, required=True)
    preview.add_argument("--output-dir", type=Path)
    preview.add_argument("--video-path", type=Path)
    preview.add_argument("--fps", type=int, default=5)
    preview.set_defaults(handler=handle_preview_session)
    return parser


def handle_capture(args: argparse.Namespace) -> dict[str, str]:
    config = CaptureConfig(
        session_id=args.session_id,
        duration_seconds=args.duration_seconds,
        fps=args.fps,
        distance_cm=args.distance_cm,
        resolution=(args.width, args.height),
    )
    if args.mode == "mock":
        result = capture_mock_session(output_root=args.output_root, config=config)
    else:
        result = capture_picamera2_session(output_root=args.output_root, config=config)

    return {
        "session_dir": str(result.session_dir),
        "video_path": str(result.video_path),
        "distance_path": str(result.distance_path),
    }


def handle_extract_frames(args: argparse.Namespace) -> dict[str, object]:
    frame_paths = extract_frames(args.video, args.output_dir)
    return {
        "output_dir": str(args.output_dir),
        "frame_count": len(frame_paths),
    }


def handle_detect_pupil(args: argparse.Namespace) -> dict[str, int] | None:
    frame = cv2.imread(str(args.frame), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Could not read frame: {args.frame}")
    detection = detect_pupil(
        frame,
        min_radius=args.min_radius,
        max_radius=args.max_radius,
    )
    return detection_to_jsonable(detection)


def handle_process_session(args: argparse.Namespace) -> dict[str, object]:
    result = process_session(
        session_dir=args.session_dir,
        output_root=args.output_root,
        instance_id=args.instance_id,
        subject_id=args.subject_id,
        eye_side=args.eye_side,
        sphere=args.sphere,
        cylinder=args.cylinder,
        sample_count=args.sample_count,
        blur_threshold=args.blur_threshold,
    )
    return {
        "selected_frame_count": len(result.selected_frame_paths),
        "feature_vector": result.features.as_vector(),
        "metadata_path": str(result.metadata_path),
        "instance_dir": str(result.instance_dir),
        "quality_manifest_path": str(result.quality_manifest_path),
        "selected_manifest_path": str(result.selected_manifest_path),
    }


def handle_prepare_lpw_transfer(args: argparse.Namespace) -> dict[str, object]:
    results = prepare_lpw_participant(
        participant_dir=args.participant_dir,
        output_root=args.output_root,
        sample_count=args.sample_count,
        blur_threshold=args.blur_threshold,
        annotation_tolerance_px=args.annotation_tolerance_px,
    )
    return {
        "instance_count": len(results),
        "instance_ids": [result.instance_id for result in results],
        "output_root": str(args.output_root),
        "index_path": str(args.output_root / "lpw_transfer_index.csv"),
    }


def handle_low_shot_benchmark(args: argparse.Namespace) -> dict[str, object]:
    metadata_path = args.metadata_path or args.dataset_root / "metadata.csv"
    instances = load_low_shot_instances(
        dataset_root=args.dataset_root,
        metadata_path=metadata_path,
    )
    report = run_low_shot_benchmark(
        instances,
        k_values=args.k_values,
        repeats=args.repeats,
        seed=args.seed,
        ridge_alpha=args.ridge_alpha,
    )
    paths = write_low_shot_report(report, output_dir=args.output_dir)
    return {
        "instance_count": len(instances),
        "k_values": args.k_values,
        "repeats": args.repeats,
        **paths,
    }


def handle_preview_session(args: argparse.Namespace) -> dict[str, object]:
    result = create_session_preview(
        session_dir=args.session_dir,
        output_dir=args.output_dir,
        video_path=args.video_path,
        fps=args.fps,
    )
    return {
        "preview_frame_count": result.frame_count,
        "output_dir": str(result.output_dir),
        "video_path": str(result.video_path),
    }


if __name__ == "__main__":
    raise SystemExit(main())
