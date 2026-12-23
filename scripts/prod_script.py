#!/usr/bin/env python3
"""Run the production Pika six-step graph on the pinned Ref2VA worker."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import time
import urllib.parse
import uuid
from pathlib import Path

from run_ref2va_persistent_baseline import download, http_json, stage_media, upload

try:
    from h3_duration_contract import plan_duration
except ModuleNotFoundError:  # Allow importing as scripts.prod_script from the repo root.
    from scripts.h3_duration_contract import plan_duration


PIKA_LORA = "pika_h3_flex_ref2va_comfy_bf16.safetensors"
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"
COMFYUI_RUNTIME = "Yuvrajxms09/ComfyUI-H3-Ref2VA@de86439a7ae440f1b3c66da92987423c31cddee5"
FPS = 24
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv"}
POSTPROCESS_CLASS = "LipForcingNotebookPostprocess"
CONTEXT_WINDOWS_CLASS = "MiniMaxH3ContextWindows"
CONTEXT_WINDOWS_NODE = "h3_context_windows"
CONTEXT_WINDOWS_DEFAULTS = {
    "context_length": 124,
    "context_overlap": 39,
    "fuse_method": "pyramid",
    "freenoise": True,
    "split_conds_to_windows": False,
    "sequential_steps": 0,
    "carry_frames": 5,
}


def mux_original_audio(
    generated_video: Path,
    original_audio: Path,
    destination: Path,
    *,
    frame_count: int,
    duration_seconds: float,
) -> None:
    """Deliver generated video frames with the exact supplied soundtrack."""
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
            "-r",
            str(FPS),
            "-af",
            "apad",
            "-t",
            f"{duration_seconds:.6f}",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(destination),
        ],
        check=True,
    )

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames",
            "-of",
            "default=nw=1:nk=1",
            str(destination),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    actual_frames = int(probe.stdout.strip())
    if actual_frames != frame_count:
        raise RuntimeError(
            f"Final output has {actual_frames} frames; expected {frame_count}: {destination}"
        )


def patch_graph(template: Path, source_name: str, audio_name: str, width: int,
                height: int, frames: int, duration_seconds: float, prefix: str) -> dict:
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
    duration_ref = length_nodes[0].get("inputs", {}).get("values.a")
    if not isinstance(duration_ref, list) or len(duration_ref) != 2:
        raise ValueError("The H3 length expression must be driven by one duration node")
    duration_node = graph.get(duration_ref[0])
    if not isinstance(duration_node, dict) or duration_node.get("class_type") != "PrimitiveFloat":
        raise ValueError(f"Expected PrimitiveFloat duration node {duration_ref[0]!r}")
    duration_node["inputs"]["value"] = float(duration_seconds)
    create_video = [
        node for node in graph.values()
        if isinstance(node, dict) and node.get("class_type") == "CreateVideo"
    ]
    if len(create_video) != 1:
        raise ValueError(f"Expected one CreateVideo node, found {len(create_video)}")
    create_video[0]["inputs"]["fps"] = 24.0

    postprocess = [
        (node_id, node)
        for node_id, node in graph.items()
        if isinstance(node, dict) and node.get("class_type") == POSTPROCESS_CLASS
    ]
    if len(postprocess) != 1:
        raise ValueError(
            f"Expected one {POSTPROCESS_CLASS} node in the production template, "
            f"found {len(postprocess)}"
        )
    postprocess_id, postprocess_node = postprocess[0]
    decode_nodes = [
        (node_id, node)
        for node_id, node in graph.items()
        if isinstance(node, dict) and node.get("class_type") == "VAEDecode"
    ]
    if len(decode_nodes) != 1:
        raise ValueError(f"Expected one VAEDecode node, found {len(decode_nodes)}")
    decode_id, _ = decode_nodes[0]
    postprocess_node["inputs"].update(
        images=[decode_id, 0],
        source_images=["r2v_source_video", 0],
        onnx_provider="CPUExecutionProvider",
        lipforcing_root="/root/LipForcing",
        fixed_mask_path="weights/mask(1).png",
    )
    create_video[0]["inputs"]["images"] = [postprocess_id, 0]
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

    context_node = graph.get(CONTEXT_WINDOWS_NODE)
    if not isinstance(context_node, dict) or context_node.get("class_type") != CONTEXT_WINDOWS_CLASS:
        raise ValueError(
            f"Production graph must contain {CONTEXT_WINDOWS_CLASS} as {CONTEXT_WINDOWS_NODE}"
        )
    context_node["inputs"].update(
        model=["h3_coupling", 0],
        **CONTEXT_WINDOWS_DEFAULTS,
    )
    guider = graph.get("126")
    if not isinstance(guider, dict) or guider.get("class_type") != "BasicGuider":
        raise ValueError("Expected BasicGuider node 126")
    guider["inputs"]["model"] = [CONTEXT_WINDOWS_NODE, 0]

    context_nodes = [
        node for node in graph.values()
        if isinstance(node, dict) and node.get("class_type") == CONTEXT_WINDOWS_CLASS
    ]
    if len(context_nodes) != 1:
        raise ValueError(
            f"Production graph must contain exactly one {CONTEXT_WINDOWS_CLASS}; "
            f"found {len(context_nodes)}"
        )

    exact_lock = graph.get("r2v_exact_audio_lock")
    if not isinstance(exact_lock, dict) or exact_lock.get("class_type") != "MiniMaxH3ExactAudioLock":
        raise ValueError("Expected the production MiniMaxH3ExactAudioLock node")
    # MelBand can expose one inclusive endpoint sample beyond the H3 timeline.
    # Crop only that boundary sample; final mux still uses the original input audio.
    exact_lock["inputs"]["overflow_policy"] = "crop"

    graph["92"]["inputs"]["filename_prefix"] = prefix
    return graph


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resolution", required=True)
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help=(
            "Requested final duration in seconds. The runner pads internally to "
            "the nearest valid H3 frame grid, then trims the delivered MP4."
        ),
    )
    args = parser.parse_args()

    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise FileExistsError(f"Refusing to reuse non-empty run directory: {args.run_dir}")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    width, height = (int(value) for value in args.resolution.lower().split("x"))
    duration_plan = plan_duration(args.duration) if args.duration is not None else None
    source = args.source.resolve()
    original_audio = args.audio.resolve()
    staged_source, staged_audio, duration, frames = stage_media(
        source, original_audio, args.run_dir, target_duration=args.duration
    )
    prefix = args.run_dir.name
    graph = patch_graph(
        args.template.resolve(), staged_source.name, staged_audio.name,
        width, height, frames, duration, prefix,
    )
    (args.run_dir / "submitted_graph.json").write_text(json.dumps(graph, indent=2) + "\n")

    base = args.base_url.rstrip("/")
    classes = {node.get("class_type") for node in graph.values() if isinstance(node, dict)}
    melband_enabled = "MelBandRoFormerSampler" in classes
    postprocess_enabled = POSTPROCESS_CLASS in classes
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
        "mlp_chunking": f"native tensor_split(2) in {COMFYUI_RUNTIME}",
        "melband": melband_enabled,
        "postprocess": postprocess_enabled,
        "postprocess_node": POSTPROCESS_CLASS,
        "audio_mux": True,
        "context_windows": dict(CONTEXT_WINDOWS_DEFAULTS),
        "audio_duration_seconds": duration,
        "h3_audio_duration_seconds": (
            duration_plan.h3_audio_duration_seconds if duration_plan else duration
        ),
        "requested_output_duration_seconds": args.duration,
        "output_frame_count": (
            duration_plan.requested_frame_count if duration_plan else frames
        ),
        "output_duration_seconds": (
            duration_plan.output_duration_seconds if duration_plan else duration
        ),
        "duration_plan": duration_plan.as_dict() if duration_plan else None,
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
    request = {"prompt": graph, "client_id": "h3-pika-tensor-split-" + uuid.uuid4().hex[:12]}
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
        downloaded_outputs = []
        final_outputs = []
        for index, item in enumerate(descriptors, start=1):
            suffix = Path(item["filename"]).suffix or ".bin"
            raw_path = output_dir / f"comfy_pika_flex6_{index:02d}{suffix}"
            download(base, item, raw_path)
            downloaded_outputs.append(str(raw_path))
            if raw_path.suffix.lower() not in VIDEO_SUFFIXES:
                continue
            final_path = output_dir / f"pika_flex6_tensor_split_mlp_{index:02d}.mp4"
            output_frame_count = (
                duration_plan.requested_frame_count if duration_plan else frames
            )
            output_duration = (
                duration_plan.output_duration_seconds if duration_plan else duration
            )
            mux_original_audio(
                raw_path,
                original_audio,
                final_path,
                frame_count=output_frame_count,
                duration_seconds=output_duration,
            )
            final_outputs.append(str(final_path))

        if not final_outputs:
            raise RuntimeError("Inference completed without a video output")
        manifest = {
            "status": "completed",
            "persistent_endpoint": base,
            "prompt_id": prompt_id,
            "source": str(source),
            "audio": str(original_audio),
            "resolution": f"{width}x{height}",
            "frames": frames,
            "fps": 24,
            "steps": 6,
            "sampler": "lcm",
            "sigmas": PIKA_SIGMAS,
            "pika_lora": PIKA_LORA,
            "pika_lora_strength": 1.0,
            "mlp_chunking": f"native tensor_split(2) in {COMFYUI_RUNTIME}",
            "melband": melband_enabled,
            "postprocess": postprocess_enabled,
            "postprocess_node": POSTPROCESS_CLASS,
            "audio_mux": True,
            "context_windows": dict(CONTEXT_WINDOWS_DEFAULTS),
            "h3_audio_duration_seconds": (
                duration_plan.h3_audio_duration_seconds if duration_plan else duration
            ),
            "requested_output_duration_seconds": args.duration,
            "output_frame_count": (
                duration_plan.requested_frame_count if duration_plan else frames
            ),
            "output_duration_seconds": (
                duration_plan.output_duration_seconds if duration_plan else duration
            ),
            "duration_plan": duration_plan.as_dict() if duration_plan else None,
            "conditioning_audio": (
                "MelBandRoFormer vocals" if melband_enabled else "supplied audio"
            ),
            "final_audio": "original input audio muxed after inference",
            "downloaded_outputs": downloaded_outputs,
            "final_outputs": final_outputs,
            "output_dir": str(output_dir),
        }
        (args.run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(manifest, indent=2), flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
