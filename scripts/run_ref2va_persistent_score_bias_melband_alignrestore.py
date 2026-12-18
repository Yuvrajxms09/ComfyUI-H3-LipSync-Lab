#!/usr/bin/env python3
"""Run the canonical MelBand + Ref2VA Score Bias 2 production workflow."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
import urllib.error
import urllib.parse
import uuid
from pathlib import Path

try:
    from h3_duration_contract import plan_duration
except ModuleNotFoundError:
    from scripts.h3_duration_contract import plan_duration

try:
    from run_ref2va_persistent_baseline import (
        download,
        ffprobe_duration,
        http_json,
        patch_graph,
        stage_media,
        upload,
    )
    from run_ref2va_persistent_lipforcing_alignrestore import media_contract
except ModuleNotFoundError:
    from scripts.run_ref2va_persistent_baseline import (
        download,
        ffprobe_duration,
        http_json,
        patch_graph,
        stage_media,
        upload,
    )
    from scripts.run_ref2va_persistent_lipforcing_alignrestore import media_contract


FPS = 24
BIAS = 2.0
TIME_SCALE = 8.0
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv"}


def mux_original_audio(
    generated_video: Path,
    original_audio: Path,
    destination: Path,
    *,
    frame_count: int,
    duration_seconds: float,
) -> dict:
    """Package the generated video with the original input audio."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(generated_video),
            "-i",
            str(original_audio),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-frames:v",
            str(frame_count),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(FPS),
            "-af",
            "apad",
            "-t",
            f"{duration_seconds:.6f}",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(destination),
        ],
        check=True,
    )
    media = media_contract(destination)
    actual_frames = int(media.get("video", {}).get("nb_frames", 0))
    if actual_frames != frame_count:
        raise RuntimeError(
            f"Final output has {actual_frames} frames; expected {frame_count}: {destination}"
        )
    return media


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the canonical MelBand + Score Bias 2 Ref2VA workflow."
    )
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--workflow", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resolution", required=True)
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Requested output duration in seconds; defaults to input-audio duration.",
    )
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    source = args.source.resolve()
    original_audio = args.audio.resolve()
    workflow = args.workflow.resolve()
    width, height = (int(value) for value in args.resolution.lower().split("x"))

    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise FileExistsError(f"Refusing to reuse non-empty run directory: {args.run_dir}")
    args.run_dir.mkdir(parents=True, exist_ok=True)

    input_audio_duration = ffprobe_duration(original_audio)
    target_duration = (
        args.duration if args.duration is not None else input_audio_duration
    )
    duration_plan = plan_duration(target_duration, FPS)

    staged_source, staged_audio, h3_duration, h3_frames = stage_media(
        source,
        original_audio,
        args.run_dir,
        fps=FPS,
        target_duration=target_duration,
    )
    prefix = args.run_dir.name + "_score_bias_melband_alignrestore"
    graph = patch_graph(
        workflow,
        staged_source.name,
        staged_audio.name,
        width,
        height,
        h3_frames,
        25,
        prefix,
        fps=FPS,
    )

    # The canonical workflow already contains MelBand, Exact Audio Lock, and
    # LipForcingNotebookPostprocess. Only runtime media, dimensions, and the
    # duration input are patched here.
    graph["132"]["inputs"]["value"] = h3_duration
    if "trace_internal" in graph:
        graph["trace_internal"]["inputs"].update(
            workflow_label=f"{prefix}_persistent_score_bias",
            run_tag=f"{prefix}_score_bias",
        )

    workflow_sha256 = hashlib.sha256(workflow.read_bytes()).hexdigest()
    submission = {
        "workflow": str(workflow),
        "workflow_sha256": workflow_sha256,
        "source": str(source),
        "original_audio": str(original_audio),
        "staged_source": str(staged_source),
        "staged_conditioning_audio": str(staged_audio),
        "requested_duration_seconds": target_duration,
        "duration_plan": duration_plan.as_dict(),
        "h3_duration_seconds": h3_duration,
        "h3_frames": h3_frames,
        "fps": FPS,
        "resolution": f"{width}x{height}",
        "score_bias_enabled": True,
        "bias": BIAS,
        "time_scale": TIME_SCALE,
        "live_graph_validation": False,
    }
    (args.run_dir / "submission_contract.json").write_text(
        json.dumps(submission, indent=2) + "\n"
    )
    (args.run_dir / "submitted_graph.json").write_text(
        json.dumps(graph, indent=2) + "\n"
    )

    uploads = {
        "source": upload(base, staged_source),
        "audio": upload(base, staged_audio),
    }
    (args.run_dir / "upload_responses.json").write_text(
        json.dumps(uploads, indent=2) + "\n"
    )

    request = {
        "prompt": graph,
        "client_id": "h3-production-melband-score-bias-" + uuid.uuid4().hex[:12],
    }
    (args.run_dir / "prompt_request.json").write_text(
        json.dumps(request, indent=2) + "\n"
    )
    try:
        response = http_json(base, "/prompt", "POST", request)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        (args.run_dir / "submit_error.txt").write_text(
            f"HTTP {exc.code}\n{detail}\n"
        )
        raise RuntimeError(
            f"Persistent endpoint rejected prompt: HTTP {exc.code}: {detail}"
        ) from exc

    (args.run_dir / "prompt_response.json").write_text(
        json.dumps(response, indent=2) + "\n"
    )
    prompt_id = response.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(f"Persistent endpoint rejected prompt: {response}")

    while True:
        time.sleep(10)
        history = http_json(
            base, "/history/" + urllib.parse.quote(prompt_id, safe="")
        )
        entry = history.get(prompt_id)
        if not entry:
            continue
        (args.run_dir / "history.json").write_text(
            json.dumps(entry, indent=2) + "\n"
        )
        status = entry.get("status", {})
        if not status.get("completed") and status.get("status_str") not in {
            "error",
            "exception",
        }:
            continue
        if status.get("status_str") in {"error", "exception"} or not entry.get(
            "outputs"
        ):
            raise RuntimeError(
                f"Persistent inference failed; see {args.run_dir / 'history.json'}"
            )

        descriptors = []
        for node_id, node_output in entry["outputs"].items():
            for kind in ("files", "gifs", "videos", "images"):
                for item in node_output.get(kind, []):
                    descriptors.append({"node_id": node_id, "kind": kind, **item})
        (args.run_dir / "output_descriptors.json").write_text(
            json.dumps(descriptors, indent=2) + "\n"
        )

        downloaded_outputs = []
        final_outputs = []
        for index, item in enumerate(descriptors, start=1):
            suffix = Path(item["filename"]).suffix or ".bin"
            raw_path = (
                args.run_dir
                / "output"
                / f"comfy_score_bias_melband_alignrestore_{index:02d}{suffix}"
            )
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            download(base, item, raw_path)
            raw_media = (
                media_contract(raw_path) if raw_path.suffix.lower() in VIDEO_SUFFIXES else {}
            )
            downloaded = {
                "path": str(raw_path),
                "kind": item["kind"],
                "media": raw_media,
            }
            downloaded_outputs.append(downloaded)

            if raw_path.suffix.lower() not in VIDEO_SUFFIXES:
                continue
            final_path = (
                args.run_dir
                / "output"
                / f"persistent_score_bias_melband_alignrestore_{index:02d}.mp4"
            )
            final_media = mux_original_audio(
                raw_path,
                original_audio,
                final_path,
                frame_count=duration_plan.requested_frame_count,
                duration_seconds=duration_plan.output_duration_seconds,
            )
            final_outputs.append(
                {
                    "path": str(final_path),
                    "media": final_media,
                    "audio_source": str(original_audio),
                    "audio_role": "original input audio",
                }
            )

        if not final_outputs:
            raise RuntimeError("Inference completed without a video output")

        manifest = {
            "status": "completed",
            "persistent_endpoint": base,
            "prompt_id": prompt_id,
            "workflow": str(workflow),
            "workflow_sha256": workflow_sha256,
            "score_bias_enabled": True,
            "bias": BIAS,
            "time_scale": TIME_SCALE,
            "source": str(source),
            "audio": str(original_audio),
            "conditioning_audio": (
                "MelBandRoFormerSampler output 0 (vocals), inside the submitted workflow"
            ),
            "final_audio": "Original input audio muxed after ComfyUI inference",
            "resolution": f"{width}x{height}",
            "fps": FPS,
            "requested_output_duration_seconds": target_duration,
            "input_audio_duration_seconds": input_audio_duration,
            "duration_plan": duration_plan.as_dict(),
            "h3_duration_seconds": h3_duration,
            "h3_frames": h3_frames,
            "postprocess_node": "LipForcingNotebookPostprocess",
            "audio_contract": {
                "conditioning": "raw uploaded audio -> MelBand vocals -> MiniMaxH3TimedAudio",
                "final_soundtrack": "original uploaded audio, not MelBand vocals",
                "time_stretch": False,
                "tail_policy": "trim to requested duration or pad only with trailing silence",
            },
            "downloaded_outputs": downloaded_outputs,
            "final_outputs": final_outputs,
            "live_graph_validation": False,
            "output_dir": str(args.run_dir / "output"),
        }
        (args.run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        print(json.dumps(manifest, indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
