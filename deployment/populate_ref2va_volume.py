"""Populate the Ref2VA inference Volume before building the Modal image.

This deliberately keeps large model downloads out of the ComfyUI image build.
The function uses Hugging Face ``snapshot_download`` for model weights and
commits a manifest that the runtime links into its model tree.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

import modal


APP_NAME = "h3-ref2va-volume-bootstrap"
VOLUME_NAME = os.getenv("MODAL_VOLUME_NAME", "hf-hub-cache-ref2va-lipsync")
HF_REPO = "Comfy-Org/MiniMax-H3"
MELBAND_REPO = "Kijai/MelBandRoFormer_comfy"
MELBAND_FILENAME = "MelBandRoformer_fp16.safetensors"
PIKA_REPO = "Pika-Labs/Pika-H3-Flex"
PIKA_REVISION = "ca45d99f9b1d1859ffb9dc1cd6bfaaa994257f56"
PIKA_FILENAME = "comfy/loras/pika_h3_flex_ref2va_comfy_bf16.safetensors"
PIKA_TARGET = "loras/pika_h3_flex_ref2va_comfy_bf16.safetensors"

MODEL_SPECS = (
    {
        "filename": "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "target": "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    },
    {
        "filename": "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "target": "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    },
    {
        "filename": "vae/minimax_h3_video_vae_fp16.safetensors",
        "target": "vae/minimax_h3_video_vae_fp16.safetensors",
    },
    {
        "filename": "vae/minimax_h3_audio_vae_fp32.safetensors",
        "target": "vae/minimax_h3_audio_vae_fp32.safetensors",
    },
)

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "huggingface_hub>=0.36.0"
)
app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _replace_symlink(target: Path, source: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(source)


def _volume_path(path: Path, root: Path) -> Path:
    """Return a stable path for a file inside the mounted Volume."""
    parts = path.parts
    try:
        index = next(i for i, part in enumerate(parts) if part.startswith("models--"))
    except StopIteration as exc:
        raise RuntimeError(f"Could not locate the HF cache root in {path}") from exc
    return root.joinpath(*parts[index:])


def _download_lipforcing_assets(root: Path) -> dict[str, object]:
    """Stage the fixed mask and only the InsightFace models this node uses."""
    lipforcing = root / "LipForcing"
    mask_path = lipforcing / "weights" / "mask(1).png"
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    if not mask_path.is_file():
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/GYUabc123/Lip_Sync_mask/main/mask%281%29.png",
            mask_path,
        )

    buffalo_dir = lipforcing / "checkpoints" / "auxiliary" / "models" / "buffalo_l"
    buffalo_dir.mkdir(parents=True, exist_ok=True)
    archive = root / "buffalo_l.zip"
    if not archive.is_file():
        urllib.request.urlretrieve(
            "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
            archive,
        )
    required = ("det_10g.onnx", "2d106det.onnx")
    with zipfile.ZipFile(archive) as bundle:
        members = {Path(info.filename).name: info for info in bundle.infolist()}
        missing = [name for name in required if name not in members]
        if missing:
            raise RuntimeError(f"buffalo_l.zip is missing {missing}")
        for name in required:
            destination = buffalo_dir / name
            if not destination.is_file():
                with bundle.open(members[name]) as source, destination.open("wb") as target:
                    shutil.copyfileobj(source, target)
    archive.unlink(missing_ok=True)
    return {
        "mask": str(mask_path),
        "mask_sha256": _sha256(mask_path),
        "insightface": {name: str(buffalo_dir / name) for name in required},
        "insightface_sha256": {name: _sha256(buffalo_dir / name) for name in required},
    }


def _download_workflow_assets(root: Path, token: str | None) -> list[str]:
    from huggingface_hub import hf_hub_download

    workflow_root = root / "ComfyUI" / "user" / "default" / "workflows"
    workflow_root.mkdir(parents=True, exist_ok=True)
    downloaded = []
    for filename in ("r2v_v2_prod.json", "t2v_v2_prod.json"):
        cached = Path(
            hf_hub_download(
                repo_id="Yuvrajxms09/h3",
                filename=filename,
                repo_type="model",
                revision="main",
                cache_dir="/cache",
                token=token,
            )
        )
        destination = workflow_root / filename
        _replace_symlink(destination, cached)
        downloaded.append(str(destination))
    return downloaded


@app.function(
    image=image,
    volumes={"/cache": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=60 * 60 * 6,
)
def populate() -> None:
    from huggingface_hub import snapshot_download

    root = Path("/cache")
    token = os.environ.get("HF_TOKEN")
    model_manifest = []
    snapshot_dir = Path(
        snapshot_download(
            repo_id=HF_REPO,
            repo_type="model",
            allow_patterns=[spec["filename"] for spec in MODEL_SPECS],
            cache_dir="/cache",
            token=token,
        )
    )
    for spec in MODEL_SPECS:
        source = snapshot_dir / spec["filename"]
        if not source.is_file():
            raise FileNotFoundError(f"Snapshot is missing {source}")
        volume_source = _volume_path(source, root)
        target = root / "ComfyUI" / "models" / spec["target"]
        _replace_symlink(target, volume_source)
        model_manifest.append(
            {
                "repo_id": HF_REPO,
                "filename": spec["filename"],
                "source": str(volume_source),
                "target": spec["target"],
                "bytes": source.stat().st_size,
                "sha256": _sha256(source),
            }
        )
        print(f"READY {spec['filename']} {source.stat().st_size} bytes")

    from huggingface_hub import hf_hub_download

    melband_snapshot = Path(
        hf_hub_download(
            repo_id=MELBAND_REPO,
            filename=MELBAND_FILENAME,
            repo_type="model",
            cache_dir="/cache",
            token=token,
        )
    )
    melband_source = _volume_path(melband_snapshot, root)
    melband_target = root / "ComfyUI" / "models" / "diffusion_models" / MELBAND_FILENAME
    _replace_symlink(melband_target, melband_source)
    model_manifest.append(
        {
            "repo_id": MELBAND_REPO,
            "filename": MELBAND_FILENAME,
            "source": str(melband_source),
            "target": f"diffusion_models/{MELBAND_FILENAME}",
            "bytes": melband_snapshot.stat().st_size,
            "sha256": _sha256(melband_snapshot),
            "purpose": "MelBand vocal conditioning before Ref2VA",
        }
    )
    print(f"READY {MELBAND_FILENAME} {melband_snapshot.stat().st_size} bytes")

    pika_snapshot = Path(
        hf_hub_download(
            repo_id=PIKA_REPO,
            filename=PIKA_FILENAME,
            revision=PIKA_REVISION,
            repo_type="model",
            cache_dir="/cache",
            token=token,
        )
    )
    pika_source = _volume_path(pika_snapshot, root)
    pika_target = root / "ComfyUI" / "models" / PIKA_TARGET
    _replace_symlink(pika_target, pika_source)
    model_manifest.append(
        {
            "repo_id": PIKA_REPO,
            "revision": PIKA_REVISION,
            "filename": PIKA_FILENAME,
            "source": str(pika_source),
            "target": PIKA_TARGET,
            "bytes": pika_snapshot.stat().st_size,
            "sha256": _sha256(pika_snapshot),
            "purpose": "Pika H3 Flex Ref2VA six-step adapter",
        }
    )
    print(f"READY {PIKA_TARGET} {pika_snapshot.stat().st_size} bytes")

    lipforcing = _download_lipforcing_assets(root)
    workflows = _download_workflow_assets(root, token)
    manifest = {
        "schema": 1,
        "profile": "ref2va_lipsync",
        "models": model_manifest,
        "lipforcing": lipforcing,
        "workflows": workflows,
    }
    manifest_path = root / "h3_ref2va_model_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    print(f"COMMITTED {VOLUME_NAME}")
    print(f"MANIFEST {manifest_path}")


@app.local_entrypoint()
def main() -> None:
    populate.remote()
