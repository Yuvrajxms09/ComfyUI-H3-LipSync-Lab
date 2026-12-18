#!/usr/bin/env python3
"""Run the fixed Ref2VA baseline plus notebook-parity postprocessing."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import time
import urllib.error
import urllib.parse
import uuid
from pathlib import Path

try:
    from run_ref2va_persistent_baseline import (
        download,
        http_json,
        patch_graph,
        stage_media,
        upload,
    )
except ModuleNotFoundError:  # Allow importing as scripts.run_* from the repo root.
    from scripts.run_ref2va_persistent_baseline import (
        download,
        http_json,
        patch_graph,
        stage_media,
        upload,
    )


POSTPROCESS_NODE = "LipForcingNotebookPostprocess"


def media_contract(path: Path) -> dict:
    probe = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-show_entries",
            "stream=index,codec_type,width,height,avg_frame_rate,nb_frames,duration",
            "-of", "json", str(path),
        ],
        text=True,
    )
    streams = json.loads(probe).get("streams", [])
    result = {}
    for stream in streams:
        if stream.get("codec_type") == "video" and "video" not in result:
            result["video"] = stream
        if stream.get("codec_type") == "audio" and "audio" not in result:
            result["audio"] = stream
    return result


def add_notebook_postprocess(graph: dict, duration: float) -> dict:
    required_nodes = {"r2v_source_video", "122", "130"}
    missing = sorted(required_nodes.difference(graph))
    if missing:
        raise ValueError(f"Graph is missing required postprocess nodes: {missing}")

    graph = copy.deepcopy(graph)
    if "132" not in graph or graph["132"].get("class_type") != "PrimitiveFloat":
        raise ValueError("Graph is missing the reviewed duration node 132")
    graph["132"]["inputs"]["value"] = duration
    postprocess_id = "notebook_lipforcing_postprocess"
    postprocess = graph.get(postprocess_id)
    if postprocess is None:
        postprocess = {
            "class_type": POSTPROCESS_NODE,
            "inputs": {},
            "_meta": {
                "title": "LipForcing notebook mouth composite + AlignRestore",
            },
        }
        graph[postprocess_id] = postprocess
    elif postprocess.get("class_type") != POSTPROCESS_NODE:
        raise ValueError(
            f"Workflow node {postprocess_id!r} must be {POSTPROCESS_NODE}, "
            f"found {postprocess.get('class_type')!r}"
        )
    postprocess["inputs"] = {
        "images": ["122", 0],
        "source_images": ["r2v_source_video", 0],
        "onnx_provider": "CPUExecutionProvider",
        "lipforcing_root": "/root/LipForcing",
        "fixed_mask_path": "weights/mask(1).png",
    }
    graph["130"]["inputs"]["images"] = [postprocess_id, 0]
    return graph


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resolution", required=True)
    parser.add_argument("--steps", type=int, default=25)
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    width, height = (int(value) for value in args.resolution.lower().split("x"))
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise FileExistsError(f"Refusing to reuse non-empty run directory: {args.run_dir}")
    args.run_dir.mkdir(parents=True, exist_ok=True)

    staged_source, staged_audio, duration, frames = stage_media(
        args.source.resolve(), args.audio.resolve(), args.run_dir
    )
    prefix = args.run_dir.name + "_notebook_alignrestore"
    graph = patch_graph(
        args.template.resolve(), staged_source.name, staged_audio.name,
        width, height, frames, args.steps, prefix,
    )
    graph = add_notebook_postprocess(graph, duration)
    (args.run_dir / "submitted_graph.json").write_text(json.dumps(graph, indent=2) + "\n")

    preflight = {
        "system_stats": http_json(base, "/system_stats"),
        "queue": http_json(base, "/queue"),
        "object_info": http_json(base, "/object_info"),
        "score_bias_enabled": False,
        "experiment": "notebook_lipforcing_mouth_composite_alignrestore",
        "resolution": f"{width}x{height}",
        "steps": args.steps,
        "frames": frames,
        "audio_duration_seconds": duration,
        "postprocess_node": POSTPROCESS_NODE,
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
        raise RuntimeError(f"Persistent endpoint does not expose {POSTPROCESS_NODE}")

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
        (args.run_dir / "submit_error.txt").write_text(f"HTTP {exc.code}\n{detail}\n")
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
        (args.run_dir / "output_descriptors.json").write_text(
            json.dumps(descriptors, indent=2) + "\n"
        )
        downloaded_outputs = []
        for index, item in enumerate(descriptors, start=1):
            suffix = Path(item["filename"]).suffix or ".bin"
            output = args.run_dir / "output" / f"persistent_notebook_alignrestore_{index:02d}{suffix}"
            output.parent.mkdir(parents=True, exist_ok=True)
            download(base, item, output)
            downloaded_outputs.append({"path": str(output), "media": media_contract(output)})

        output_contract_warning = None
        for item in downloaded_outputs:
            video = item["media"].get("video", {})
            if video.get("duration") is None:
                continue
            actual_duration = float(video["duration"])
            if abs(actual_duration - duration) > (1.0 / 24.0):
                output_contract_warning = {
                    "requested_duration_seconds": duration,
                    "actual_video_duration_seconds": actual_duration,
                    "missing_tail_seconds": round(max(0.0, duration - actual_duration), 6),
                    "message": "Downloaded output is shorter than the staged audio; do not claim the missing tail was tested.",
                }
                break

        manifest = {
            "status": "completed",
            "persistent_endpoint": base,
            "prompt_id": prompt_id,
            "score_bias_enabled": False,
            "experiment": "notebook_lipforcing_mouth_composite_alignrestore",
            "changed_variable": "post-decode notebook-equivalent restoration only",
            "source": str(args.source.resolve()),
            "audio": str(args.audio.resolve()),
            "resolution": f"{width}x{height}",
            "steps": args.steps,
            "frames": frames,
            "audio_duration_seconds": duration,
            "duration_node_seconds": duration,
            "postprocess_node": POSTPROCESS_NODE,
            "postprocess_contract": {
                "mouth_composite": "generated_aligned * (1 - keep_mask) + original_aligned * keep_mask",
                "restore": "pinned LipForcing AlignRestore.restore_img",
                "conditioning_changed": False,
                "worker_assets": "existing /root/LipForcing and mounted volume assets",
            },
            "downloaded_outputs": downloaded_outputs,
            "output_contract_warning": output_contract_warning,
            "output_dir": str(args.run_dir / "output"),
        }
        (args.run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(manifest, indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
