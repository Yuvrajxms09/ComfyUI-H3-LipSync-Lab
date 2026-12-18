#!/usr/bin/env python3
"""Run one VHS Ref2VA baseline graph through a persistent ComfyUI endpoint."""

from __future__ import annotations

import argparse
import copy
import json
import mimetypes
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

try:
    from h3_duration_contract import (
        align_h3_frame_count as _align_h3_frame_count,
        plan_duration,
    )
except ModuleNotFoundError:  # Allow importing as scripts.run_* from the repo root.
    from scripts.h3_duration_contract import (
        align_h3_frame_count as _align_h3_frame_count,
        plan_duration,
    )


def http_json(base: str, path: str, method: str = "GET", payload: object | None = None):
    body = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(base + path, data=body, method=method)
    request.add_header("Accept", "application/json")
    if body is not None:
        request.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.loads(response.read())


def upload(base: str, path: Path) -> dict:
    boundary = "----H3Persistent" + uuid.uuid4().hex
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    body = b"".join(
        [
            f"--{boundary}\r\n".encode(),
            b'Content-Disposition: form-data; name="type"\r\n\r\n',
            b"input\r\n",
            f"--{boundary}\r\n".encode(),
            b'Content-Disposition: form-data; name="overwrite"\r\n\r\n',
            b"true\r\n",
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="image"; filename="{path.name}"\r\n'.encode(),
            f"Content-Type: {mime}\r\n\r\n".encode(),
            path.read_bytes(),
            b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
    )
    request = urllib.request.Request(
        base + "/upload/image",
        data=body,
        method="POST",
        headers={
            "Accept": "application/json",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read())


def ffprobe_duration(path: Path) -> float:
    output = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nw=1:nk=1",
            str(path),
        ],
        text=True,
    )
    return float(output.strip())


def align_h3_frame_count(frame_count: int) -> int:
    return _align_h3_frame_count(frame_count)


def stage_media(
    source: Path,
    audio: Path,
    run_dir: Path,
    *,
    fps: int = 24,
    align_h3_grid: bool = False,
    frame_count_override: int | None = None,
    target_duration: float | None = None,
) -> tuple[Path, Path, float, int]:
    inputs = run_dir / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    source_duration = ffprobe_duration(audio)
    duration = target_duration if target_duration is not None else source_duration
    duration_plan = plan_duration(duration, fps) if target_duration is not None else None
    requested_frames = round(duration * fps)
    if duration_plan is not None:
        frames = duration_plan.h3_frame_count
        requested_frames = duration_plan.requested_frame_count
    elif frame_count_override is not None:
        if frame_count_override != align_h3_frame_count(frame_count_override):
            raise ValueError(
                "frame_count_override must already be on H3's 17k+5 grid; "
                f"got {frame_count_override}"
            )
        frames = frame_count_override
    else:
        frames = align_h3_frame_count(requested_frames) if align_h3_grid else requested_frames
    use_grid_timeline = duration_plan is not None or align_h3_grid or frame_count_override is not None
    timeline_duration = frames / fps if use_grid_timeline else duration
    # The persistent runners may share one Modal Volume across multiple apps.
    # Fixed input names plus upload(overwrite=true) let concurrent jobs replace
    # one another's source or audio before ComfyUI reads them.
    run_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_dir.name).strip("._") or "run"
    staged_source = inputs / f"{run_slug}_source_{fps}fps.mp4"
    staged_audio = inputs / f"{run_slug}_audio_32k_mono_pcm16.wav"
    video_filter = f"fps={fps}"
    if duration_plan is not None:
        video_filter = (
            f"trim=duration={duration_plan.requested_duration_seconds:.6f},"
            f"setpts=PTS-STARTPTS,{video_filter},"
            # Over-pad from the trimmed source, then cap with -frames:v. This
            # also covers a requested duration longer than the source clip.
            f"tpad=stop_mode=clone:stop={duration_plan.h3_frame_count}"
        )
    elif use_grid_timeline:
        video_filter += f",tpad=stop_mode=clone:stop_duration={timeline_duration:.6f}"
    audio_timeline_duration = (
        duration_plan.h3_audio_duration_seconds
        if duration_plan is not None
        else timeline_duration
    )
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-vf",
            video_filter,
            "-frames:v",
            str(frames),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            str(staged_source),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(audio),
            "-ac",
            "1",
            "-ar",
            "32000",
            "-c:a",
            "pcm_s16le",
            "-af",
            "apad",
            "-t",
            f"{audio_timeline_duration:.6f}",
            str(staged_audio),
        ],
        check=True,
    )
    return staged_source, staged_audio, timeline_duration, frames


def patch_graph(
    template: Path,
    source_name: str,
    audio_name: str,
    width: int,
    height: int,
    frames: int,
    steps: int,
    prefix: str,
    *,
    fps: int = 24,
) -> dict:
    graph = copy.deepcopy(json.loads(template.read_text()))
    source_node = graph.get("r2v_source_video")
    if not source_node or source_node.get("class_type") != "VHS_LoadVideo":
        raise ValueError("The persistent smoke requires the reviewed VHS_LoadVideo graph")
    forbidden = {
        node.get("class_type", "")
        for node in graph.values()
        if isinstance(node, dict)
    }
    if any("scorebias" in name.lower() or "score_bias" in name.lower() for name in forbidden):
        raise ValueError("Score-bias node detected; refusing to submit the baseline graph")
    source_node["inputs"].update(
        video=source_name,
        force_rate=fps,
        custom_width=width,
        custom_height=height,
        frame_load_cap=frames,
        skip_first_frames=0,
        select_every_nth=1,
    )
    graph["r2v_speech_audio"]["inputs"]["audio"] = audio_name
    length_nodes = [
        node for node in graph.values()
        if isinstance(node, dict)
        and node.get("class_type") == "ComfyMathExpression"
        and "round(a * 24)" in node.get("inputs", {}).get("expression", "")
    ]
    if len(length_nodes) != 1:
        raise ValueError(f"Expected one reviewed H3 length expression, found {len(length_nodes)}")
    length_nodes[0]["inputs"]["expression"] = length_nodes[0]["inputs"]["expression"].replace(
        "a * 24", f"a * {fps}"
    )
    create_video_nodes = [
        node for node in graph.values()
        if isinstance(node, dict) and node.get("class_type") == "CreateVideo"
    ]
    if len(create_video_nodes) != 1:
        raise ValueError(f"Expected one reviewed CreateVideo node, found {len(create_video_nodes)}")
    create_video_nodes[0]["inputs"]["fps"] = float(fps)
    graph["151"]["inputs"]["value"] = width
    graph["152"]["inputs"]["value"] = height
    schedulers = [node for node in graph.values() if node.get("class_type") == "BasicScheduler"]
    if len(schedulers) != 1:
        raise ValueError("Expected exactly one BasicScheduler")
    schedulers[0]["inputs"]["steps"] = steps
    graph["92"]["inputs"]["filename_prefix"] = prefix
    if "trace_internal" in graph:
        graph["trace_internal"]["inputs"].update(
            workflow_label=f"{prefix}_persistent_baseline",
            run_tag=f"{prefix}_baseline",
        )
    return graph


def download(base: str, item: dict, destination: Path) -> None:
    query = urllib.parse.urlencode(
        {
            "filename": item["filename"],
            "subfolder": item.get("subfolder", ""),
            "type": item.get("type", "output"),
        }
    )
    with urllib.request.urlopen(base + "/view?" + query, timeout=600) as response:
        destination.write_bytes(response.read())


def probe_video_contract(path: Path) -> dict:
    output = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=avg_frame_rate,nb_frames,duration",
            "-of", "json", str(path),
        ],
        text=True,
    )
    streams = json.loads(output).get("streams", [])
    return streams[0] if streams else {}


def trim_to_requested_duration(
    generated: Path,
    audio: Path,
    destination: Path,
    *,
    duration_plan,
) -> dict:
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(generated), "-i", str(audio),
            "-map", "0:v:0", "-map", "1:a:0",
            "-frames:v", str(duration_plan.requested_frame_count),
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-r", str(duration_plan.fps), "-af", "apad",
            "-t", f"{duration_plan.output_duration_seconds:.6f}",
            "-c:a", "aac", "-b:a", "192k", str(destination),
        ],
        check=True,
    )
    media = probe_video_contract(destination)
    actual_frames = int(media.get("nb_frames", 0))
    if actual_frames != duration_plan.requested_frame_count:
        raise RuntimeError(
            f"Trimmed output has {actual_frames} frames; expected "
            f"{duration_plan.requested_frame_count}: {destination}"
        )
    return {
        "path": str(destination),
        "frame_count": actual_frames,
        "duration_seconds": duration_plan.output_duration_seconds,
        "fps": duration_plan.fps,
        "audio": str(audio),
    }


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
        help="Requested final duration in seconds; H3 grid padding is internal and trimmed afterward.",
    )
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    width, height = (int(value) for value in args.resolution.lower().split("x"))
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise FileExistsError(f"Refusing to reuse non-empty run directory: {args.run_dir}")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    staged_source, staged_audio, duration, frames = stage_media(
        args.source.resolve(), args.audio.resolve(), args.run_dir,
        target_duration=args.duration,
    )
    duration_plan = plan_duration(args.duration) if args.duration is not None else None
    prefix = args.run_dir.name + "_baseline"
    graph = patch_graph(
        args.template.resolve(), staged_source.name, staged_audio.name,
        width, height, frames, args.steps, prefix,
    )
    (args.run_dir / "submitted_graph.json").write_text(json.dumps(graph, indent=2) + "\n")
    preflight = {
        "system_stats": http_json(base, "/system_stats"),
        "queue": http_json(base, "/queue"),
        "object_info": http_json(base, "/object_info"),
        "score_bias_enabled": False,
        "resolution": f"{width}x{height}",
        "steps": args.steps,
        "frames": frames,
        "audio_duration_seconds": duration,
    }
    (args.run_dir / "persistent_preflight.json").write_text(json.dumps(preflight, indent=2) + "\n")
    required = {
        node.get("class_type")
        for node in graph.values()
        if isinstance(node, dict)
    }
    missing = sorted(required - set(preflight["object_info"]))
    if missing:
        raise RuntimeError(f"Persistent endpoint is missing graph nodes: {missing}")
    uploads = {
        "source": upload(base, staged_source),
        "audio": upload(base, staged_audio),
    }
    (args.run_dir / "upload_responses.json").write_text(json.dumps(uploads, indent=2) + "\n")
    request = {"prompt": graph, "client_id": "h3-persistent-" + uuid.uuid4().hex[:12]}
    (args.run_dir / "prompt_request.json").write_text(json.dumps(request, indent=2) + "\n")
    try:
        response = http_json(base, "/prompt", "POST", request)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        (args.run_dir / "submit_error.txt").write_text(
            f"HTTP {exc.code}\n{detail}\n"
        )
        raise RuntimeError(f"Persistent endpoint rejected prompt: HTTP {exc.code}: {detail}") from exc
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
            for kind in ("gifs", "videos", "images"):
                for item in node_output.get(kind, []):
                    descriptors.append({"node_id": node_id, "kind": kind, **item})
        (args.run_dir / "output_descriptors.json").write_text(json.dumps(descriptors, indent=2) + "\n")
        downloaded_outputs = []
        for index, item in enumerate(descriptors, start=1):
            suffix = Path(item["filename"]).suffix or ".bin"
            output = args.run_dir / "output" / f"persistent_baseline_{index:02d}{suffix}"
            output.parent.mkdir(parents=True, exist_ok=True)
            download(base, item, output)
            downloaded_outputs.append(output)
        trimmed_outputs = []
        if duration_plan is not None:
            for output in downloaded_outputs:
                if output.suffix.lower() not in {".mp4", ".mov", ".webm", ".mkv"}:
                    continue
                trimmed = output.with_name(output.stem + "_trimmed_to_request.mp4")
                trimmed_outputs.append(
                    trim_to_requested_duration(
                        output, args.audio.resolve(), trimmed,
                        duration_plan=duration_plan,
                    )
                )
        manifest = {
            "status": "completed",
            "persistent_endpoint": base,
            "prompt_id": prompt_id,
            "score_bias_enabled": False,
            "source": str(args.source.resolve()),
            "audio": str(args.audio.resolve()),
            "resolution": f"{width}x{height}",
            "steps": args.steps,
            "frames": frames,
            "audio_duration_seconds": duration,
            "requested_output_duration_seconds": args.duration,
            "duration_plan": duration_plan.as_dict() if duration_plan else None,
            "trimmed_outputs": trimmed_outputs,
            "output_dir": str(args.run_dir / "output"),
        }
        (args.run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(manifest, indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
