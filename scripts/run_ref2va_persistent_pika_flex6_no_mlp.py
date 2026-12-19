#!/usr/bin/env python3
"""Run the production Pika six-step graph on a patched Ref2VA worker."""

from __future__ import annotations

import argparse
import copy
import json
import time
import urllib.parse
import uuid
from pathlib import Path

from run_ref2va_persistent_baseline import download, http_json, stage_media, upload


PIKA_LORA = "pika_h3_flex_ref2va_comfy_bf16.safetensors"
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"
COMFYUI_RUNTIME = "Yuvrajxms09/ComfyUI-H3-Ref2VA@3c0493b9dd0737cb1036cd3cbb9e26f329b44b34"


def patch_graph(template: Path, source_name: str, audio_name: str, width: int,
                height: int, frames: int, prefix: str) -> dict:
    graph = copy.deepcopy(json.loads(template.read_text()))
    source = graph.get("r2v_source_video")
    if not source or source.get("class_type") != "VHS_LoadVideo":
        raise ValueError("Expected the reviewed Ref2VA VHS source-video node")
    source["inputs"].update(
        video=source_name,
        force_rate=24,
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
        raise ValueError(f"Expected one 24-FPS H3 length expression, found {len(length_nodes)}")
    create_video = [
        node for node in graph.values()
        if isinstance(node, dict) and node.get("class_type") == "CreateVideo"
    ]
    if len(create_video) != 1:
        raise ValueError(f"Expected one CreateVideo node, found {len(create_video)}")
    create_video[0]["inputs"]["fps"] = 24.0
    graph["151"]["inputs"]["value"] = width
    graph["152"]["inputs"]["value"] = height

    sampler = graph.get("123")
    scheduler = graph.get("124")
    if not sampler or sampler.get("class_type") != "KSamplerSelect":
        raise ValueError("Expected KSamplerSelect node 123")
    if not scheduler or scheduler.get("class_type") not in {"BasicScheduler", "ManualSigmas"}:
        raise ValueError("Expected BasicScheduler or ManualSigmas node 124 in the six-step template")
    sampler["inputs"]["sampler_name"] = "lcm"
    scheduler["class_type"] = "ManualSigmas"
    scheduler["inputs"] = {"sigmas": PIKA_SIGMAS}

    if "pika_lora" in graph:
        lora = graph["pika_lora"]
    else:
        lora = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["127", 0],
                "lora_name": PIKA_LORA,
                "strength_model": 1.0,
            },
        }
        graph["pika_lora"] = lora
    if lora.get("class_type") != "LoraLoaderModelOnly":
        raise ValueError("Pika node is not LoraLoaderModelOnly")
    lora["inputs"].update(model=["127", 0], lora_name=PIKA_LORA, strength_model=1.0)
    graph["h3_coupling"]["inputs"]["model"] = ["pika_lora", 0]

    classes = {node.get("class_type") for node in graph.values() if isinstance(node, dict)}
    if "MelBandRoFormerSampler" in classes:
        raise ValueError("This isolation arm must use raw audio, without MelBand")
    if "LipForcingNotebookPostprocess" in classes:
        raise ValueError("This isolation arm must not use AlignRestore/postprocess")
    graph["92"]["inputs"]["filename_prefix"] = prefix
    if "trace_internal" in graph:
        graph["trace_internal"]["inputs"].update(
            workflow_label=f"{prefix}_pika_flex6_no_mlp",
            run_tag=f"{prefix}_pika_flex6_no_mlp",
            # The no-chunk 25-step template carries 2,12,22. Six NFE has
            # six denoising intervals, so those indices are invalid.
            steps="0,2,5",
        )
    return graph


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resolution", required=True)
    args = parser.parse_args()

    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise FileExistsError(f"Refusing to reuse non-empty run directory: {args.run_dir}")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    width, height = (int(value) for value in args.resolution.lower().split("x"))
    staged_source, staged_audio, duration, frames = stage_media(
        args.source.resolve(), args.audio.resolve(), args.run_dir
    )
    prefix = args.run_dir.name
    graph = patch_graph(
        args.template.resolve(), staged_source.name, staged_audio.name,
        width, height, frames, prefix,
    )
    (args.run_dir / "submitted_graph.json").write_text(json.dumps(graph, indent=2) + "\n")

    base = args.base_url.rstrip("/")
    preflight = {
        "system_stats": http_json(base, "/system_stats"),
        "queue": http_json(base, "/queue"),
        "object_info": http_json(base, "/object_info"),
        "resolution": f"{width}x{height}",
        "frames": frames,
        "fps": 24,
        "steps": 6,
        "sampler": "lcm",
        "sigmas": PIKA_SIGMAS,
        "pika_lora": PIKA_LORA,
        "pika_lora_strength": 1.0,
        "mlp_chunking": f"disabled in {COMFYUI_RUNTIME}",
        "melband": False,
        "postprocess": False,
        "audio_mux": False,
        "audio_duration_seconds": duration,
    }
    (args.run_dir / "persistent_preflight.json").write_text(json.dumps(preflight, indent=2) + "\n")
    required = {node.get("class_type") for node in graph.values() if isinstance(node, dict)}
    missing = sorted(required - set(preflight["object_info"]))
    if missing:
        raise RuntimeError(f"Isolated Pika endpoint is missing graph nodes: {missing}")
    lora_options = (
        preflight["object_info"].get("LoraLoaderModelOnly", {})
        .get("input", {}).get("required", {}).get("lora_name", [[]])[0]
    )
    if PIKA_LORA not in lora_options:
        raise RuntimeError(f"Pika LoRA is not exposed by the worker: {PIKA_LORA}")

    uploads = {"source": upload(base, staged_source), "audio": upload(base, staged_audio)}
    (args.run_dir / "upload_responses.json").write_text(json.dumps(uploads, indent=2) + "\n")
    request = {"prompt": graph, "client_id": "h3-pika-no-mlp-" + uuid.uuid4().hex[:12]}
    (args.run_dir / "prompt_request.json").write_text(json.dumps(request, indent=2) + "\n")
    response = http_json(base, "/prompt", "POST", request)
    (args.run_dir / "prompt_response.json").write_text(json.dumps(response, indent=2) + "\n")
    prompt_id = response.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(f"Endpoint rejected prompt: {response}")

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
            raise RuntimeError(f"Pika inference failed; see {args.run_dir / 'history.json'}")
        descriptors = []
        for node_id, node_output in entry["outputs"].items():
            for kind in ("gifs", "videos", "images"):
                for item in node_output.get(kind, []):
                    descriptors.append({"node_id": node_id, "kind": kind, **item})
        (args.run_dir / "output_descriptors.json").write_text(json.dumps(descriptors, indent=2) + "\n")
        output_dir = args.run_dir / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        for index, item in enumerate(descriptors, start=1):
            suffix = Path(item["filename"]).suffix or ".bin"
            download(base, item, output_dir / f"pika_flex6_no_mlp_{index:02d}{suffix}")
        manifest = {
            "status": "completed",
            "persistent_endpoint": base,
            "prompt_id": prompt_id,
            "source": str(args.source.resolve()),
            "audio": str(args.audio.resolve()),
            "resolution": f"{width}x{height}",
            "frames": frames,
            "fps": 24,
            "steps": 6,
            "sampler": "lcm",
            "sigmas": PIKA_SIGMAS,
            "pika_lora": PIKA_LORA,
            "pika_lora_strength": 1.0,
            "mlp_chunking": f"disabled in {COMFYUI_RUNTIME}",
            "melband": False,
            "postprocess": False,
            "audio_mux": False,
            "output_dir": str(output_dir),
        }
        (args.run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(manifest, indent=2), flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
