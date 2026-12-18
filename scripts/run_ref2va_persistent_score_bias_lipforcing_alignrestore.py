#!/usr/bin/env python3
"""Run one Ref2VA Score Bias 2 render with notebook-parity postprocessing."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.error
import urllib.parse
import uuid
from pathlib import Path

try:
    from h3_duration_contract import plan_duration
except ModuleNotFoundError:  # Allow importing as scripts.run_* from the repo root.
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
    from run_ref2va_persistent_lipforcing_alignrestore import (
        POSTPROCESS_NODE,
        add_notebook_postprocess,
        media_contract,
    )
except ModuleNotFoundError:  # Allow importing as scripts.run_* from the repo root.
    from scripts.run_ref2va_persistent_baseline import (
        download,
        ffprobe_duration,
        http_json,
        patch_graph,
        stage_media,
        upload,
    )
    from scripts.run_ref2va_persistent_lipforcing_alignrestore import (
        POSTPROCESS_NODE,
        add_notebook_postprocess,
        media_contract,
    )


BIAS = 2.0
TIME_SCALE = 8.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resolution", required=True)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Requested final duration in seconds; use the smallest H3 grid internally, then trim.",
    )
    parser.add_argument("--fps", type=int, choices=(24, 30), default=24)
    parser.add_argument(
        "--h3-frame-grid",
        type=int,
        default=None,
        help="Optional explicit H3 17k+5 frame count; pads the timeline to that grid.",
    )
    parser.add_argument(
        "--audio-strength",
        type=float,
        default=None,
        help="Optional H3 audio residual strength override; omitted keeps the template value.",
    )
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    width, height = (int(value) for value in args.resolution.lower().split("x"))
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise FileExistsError(f"Refusing to reuse non-empty run directory: {args.run_dir}")
    args.run_dir.mkdir(parents=True, exist_ok=True)

    input_audio_duration = ffprobe_duration(args.audio.resolve())
    target_duration = args.duration if args.duration is not None else input_audio_duration
    duration_plan = plan_duration(target_duration, args.fps) if args.duration is not None else None
    if args.h3_frame_grid is not None and args.h3_frame_grid < 5:
        raise ValueError("--h3-frame-grid must be at least 5 frames")
    if args.duration is not None and args.h3_frame_grid is not None:
        raise ValueError("Use either --duration or --h3-frame-grid, not both")
    staged_source, staged_audio, duration, frames = stage_media(
        args.source.resolve(), args.audio.resolve(), args.run_dir,
        fps=args.fps,
        align_h3_grid=(args.fps != 24),
        frame_count_override=args.h3_frame_grid,
        target_duration=args.duration,
    )
    prefix = args.run_dir.name + "_score_bias_notebook_alignrestore"
    graph = patch_graph(
        args.template.resolve(), staged_source.name, staged_audio.name,
        width, height, frames, args.steps, prefix, fps=args.fps,
    )
    if "trace_internal" in graph:
        graph["trace_internal"]["inputs"].update(
            workflow_label=f"{prefix}_persistent_score_bias",
            run_tag=f"{prefix}_score_bias",
        )
    coupling_nodes = [
        node
        for node in graph.values()
        if isinstance(node, dict)
        and node.get("class_type") == "MiniMaxH3AudioReferenceCoupling"
    ]
    if len(coupling_nodes) != 1:
        raise ValueError(
            "Expected exactly one MiniMaxH3AudioReferenceCoupling node, "
            f"found {len(coupling_nodes)}"
        )
    if args.audio_strength is not None:
        if args.audio_strength < 0.0:
            raise ValueError("--audio-strength must be non-negative")
        coupling_nodes[0]["inputs"]["audio_strength"] = args.audio_strength
    audio_strength = float(coupling_nodes[0]["inputs"]["audio_strength"])
    graph = add_notebook_postprocess(graph, duration)
    (args.run_dir / "submitted_graph.json").write_text(json.dumps(graph, indent=2) + "\n")

    preflight = {
        "system_stats": http_json(base, "/system_stats"),
        "queue": http_json(base, "/queue"),
        "object_info": http_json(base, "/object_info"),
        "score_bias_enabled": True,
        "implementation": "persistent H3 service hook",
        "bias": BIAS,
        "time_scale": TIME_SCALE,
        "audio_strength": audio_strength,
        "experiment": "score_bias_2_notebook_lipforcing_mouth_composite_alignrestore",
        "postprocess_node": POSTPROCESS_NODE,
        "resolution": f"{width}x{height}",
        "steps": args.steps,
        "frames": frames,
        "audio_duration_seconds": duration,
        "input_audio_duration_seconds": input_audio_duration,
        "requested_output_duration_seconds": target_duration,
        "duration_plan": duration_plan.as_dict() if duration_plan else None,
        "h3_audio_duration_seconds": (
            duration_plan.h3_audio_duration_seconds if duration_plan else None
        ),
        "fps": args.fps,
        "h3_frame_grid_override": args.h3_frame_grid,
    }
    (args.run_dir / "persistent_preflight.json").write_text(
        json.dumps(preflight, indent=2) + "\n"
    )
    required = {
        node.get("class_type")
        for node in graph.values()
        if isinstance(node, dict)
    }
    missing = sorted(required - set(preflight["object_info"]))
    if missing:
        raise RuntimeError(f"Persistent endpoint is missing graph nodes: {missing}")
    if POSTPROCESS_NODE not in preflight["object_info"]:
        raise RuntimeError(
            f"Persistent Score Bias endpoint does not expose {POSTPROCESS_NODE}"
        )

    uploads = {
        "source": upload(base, staged_source),
        "audio": upload(base, staged_audio),
    }
    (args.run_dir / "upload_responses.json").write_text(json.dumps(uploads, indent=2) + "\n")

    request = {
        "prompt": graph,
        "client_id": "h3-persistent-score-bias-alignrestore-" + uuid.uuid4().hex[:12],
    }
    (args.run_dir / "prompt_request.json").write_text(json.dumps(request, indent=2) + "\n")
    try:
        response = http_json(base, "/prompt", "POST", request)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        (args.run_dir / "submit_error.txt").write_text(f"HTTP {exc.code}\n{detail}\n")
        raise RuntimeError(
            f"Persistent Score Bias endpoint rejected prompt: HTTP {exc.code}: {detail}"
        ) from exc
    (args.run_dir / "prompt_response.json").write_text(json.dumps(response, indent=2) + "\n")
    prompt_id = response.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(f"Persistent endpoint rejected prompt: {response}")

    while True:
        time.sleep(10)
        history = http_json(base, "/history/" + urllib.parse.quote(prompt_id, safe=""))
        entry = history.get(prompt_id)
        if not entry:
            continue
        (args.run_dir / "history.json").write_text(json.dumps(entry, indent=2) + "\n")
        status = entry.get("status", {})
        if not status.get("completed") and status.get("status_str") not in {"error", "exception"}:
            continue
        if status.get("status_str") in {"error", "exception"} or not entry.get("outputs"):
            raise RuntimeError(f"Persistent inference failed; see {args.run_dir / 'history.json'}")

        descriptors = []
        for node_id, node_output in entry["outputs"].items():
            for kind in ("files", "gifs", "videos", "images"):
                for item in node_output.get(kind, []):
                    descriptors.append({"node_id": node_id, "kind": kind, **item})
        (args.run_dir / "output_descriptors.json").write_text(
            json.dumps(descriptors, indent=2) + "\n"
        )

        downloaded_outputs = []
        for index, item in enumerate(descriptors, start=1):
            suffix = Path(item["filename"]).suffix or ".bin"
            output = (
                args.run_dir / "output"
                / f"persistent_score_bias_notebook_alignrestore_{index:02d}{suffix}"
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            download(base, item, output)
            downloaded = {"path": str(output), "kind": item["kind"]}
            if item["kind"] == "files":
                downloaded["format"] = output.suffix.lstrip(".")
            else:
                downloaded["media"] = media_contract(output)
            downloaded_outputs.append(downloaded)

        output_contract_warning = None
        for item in downloaded_outputs:
            video = item.get("media", {}).get("video", {})
            if video.get("duration") is None:
                continue
            actual_duration = float(video["duration"])
            if abs(actual_duration - duration) > (1.0 / args.fps):
                output_contract_warning = {
                    "requested_duration_seconds": duration,
                    "actual_video_duration_seconds": actual_duration,
                    "missing_tail_seconds": round(max(0.0, duration - actual_duration), 6),
                    "message": (
                        "Downloaded output is shorter than the staged audio; do not claim "
                        "the missing tail was tested."
                    ),
                }
                break

        trimmed_outputs = []
        if args.fps != 24 or args.h3_frame_grid is not None or args.duration is not None:
            for item in downloaded_outputs:
                output_path = Path(item["path"])
                if output_path.suffix.lower() not in {".mp4", ".mov", ".webm", ".mkv"}:
                    continue
                trimmed = output_path.with_name(output_path.stem + "_trimmed_to_input.mp4")
                trim_frames = (
                    duration_plan.requested_frame_count
                    if duration_plan is not None
                    else round(input_audio_duration * args.fps)
                )
                trim_duration = trim_frames / args.fps
                subprocess.run(
                    [
                        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                        "-i", str(output_path), "-i", str(args.audio.resolve()),
                        "-map", "0:v:0", "-map", "1:a:0",
                        "-frames:v", str(trim_frames),
                        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                        "-r", str(args.fps), "-af", "apad", "-t", f"{trim_duration:.6f}",
                        "-c:a", "aac", "-b:a", "192k", str(trimmed),
                    ],
                    check=True,
                )
                trimmed_media = media_contract(trimmed)
                trimmed_video = trimmed_media.get("video", {})
                actual_trimmed_frames = int(trimmed_video.get("nb_frames", 0))
                if actual_trimmed_frames != trim_frames:
                    raise RuntimeError(
                        f"Trimmed output has {actual_trimmed_frames} frames; expected "
                        f"{trim_frames}: {trimmed}"
                    )
                trimmed_outputs.append({
                    "raw": str(output_path),
                    "trimmed": str(trimmed),
                    "trimmed_frame_count": trim_frames,
                    "trimmed_duration_seconds": trim_duration,
                    "trimmed_media": trimmed_media,
                    "audio": str(args.audio.resolve()),
                })
        final_trim_frames = (
            duration_plan.requested_frame_count
            if duration_plan is not None else "input-derived"
        )
        manifest = {
            "status": "completed",
            "persistent_endpoint": base,
            "prompt_id": prompt_id,
            "score_bias_enabled": True,
            "bias": BIAS,
            "time_scale": TIME_SCALE,
            "audio_strength": audio_strength,
            "experiment": "score_bias_2_notebook_lipforcing_mouth_composite_alignrestore",
            "changed_variable": (
                f"requested output duration={target_duration:g}s; internal H3 "
                f"NextGrid={frames} frames/{duration:.6f}s, final trim={final_trim_frames} frames; "
                "score bias 2 plus post-decode notebook-equivalent restoration; "
                f"audio_strength={audio_strength:g}"
            ),
            "source": str(args.source.resolve()),
            "audio": str(args.audio.resolve()),
            "resolution": f"{width}x{height}",
            "steps": args.steps,
            "frames": frames,
            "audio_duration_seconds": duration,
            "input_audio_duration_seconds": input_audio_duration,
            "requested_output_duration_seconds": target_duration,
            "duration_node_seconds": duration,
            "h3_audio_duration_seconds": (
                duration_plan.h3_audio_duration_seconds if duration_plan else None
            ),
            "fps": args.fps,
            "h3_generation_fps": args.fps,
            "h3_frame_grid_override": args.h3_frame_grid,
            "duration_plan": duration_plan.as_dict() if duration_plan else None,
            "temporal_contract": {
                "generation_fps": args.fps,
                "audio_latent_fps": 40,
                "frame_rescale_audio_ticks_per_pixel_frame": 40.0 / args.fps,
                "h3_frame_grid": "17k+5",
                "frame_count_override": args.h3_frame_grid,
                "tail_padding": (
                    "last source frame cloned and audio padded to the next valid H3 "
                    "frame-grid duration"
                    if args.fps != 24 or args.h3_frame_grid is not None or args.duration is not None else None
                ),
                "production_default_unchanged": True,
            },
            "postprocess_node": POSTPROCESS_NODE,
            "postprocess_contract": {
                "mouth_composite": (
                    "generated_aligned * (1 - keep_mask) + original_aligned * keep_mask"
                ),
                "restore": "pinned LipForcing AlignRestore.restore_img",
                "conditioning_changed": False,
                "worker_assets": "existing /root/LipForcing and mounted volume assets",
            },
            "downloaded_outputs": downloaded_outputs,
            "trimmed_outputs": trimmed_outputs,
            "output_contract_warning": output_contract_warning,
            "output_dir": str(args.run_dir / "output"),
        }
        (args.run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(manifest, indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
