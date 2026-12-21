"""Build and deploy the production H3 Ref2VA Modal worker."""

from __future__ import annotations

import json
import os
import shlex
import socket
import subprocess
import time
from pathlib import Path

import modal


APP_NAME = os.getenv("MODAL_APP_NAME", "ref2va-pika-v6-melband-clean-audio-both")
GPU = os.getenv("MODAL_GPU", "RTX-PRO-6000")
VOLUME_NAME = os.getenv("MODAL_VOLUME_NAME", "hf-hub-cache-ref2va-lipsync")
WORKER_TIMEOUT_SECONDS = int(os.getenv("MODAL_WORKER_TIMEOUT_SECONDS", "10800"))
if WORKER_TIMEOUT_SECONDS <= 0:
    raise ValueError("MODAL_WORKER_TIMEOUT_SECONDS must be positive")
COMFY_ROOT = Path("/root/comfy/ComfyUI")
VOLUME = modal.Volume.from_name(VOLUME_NAME)

COMFY_REPO = "https://github.com/Yuvrajxms09/ComfyUI-H3-Ref2VA.git"
COMFY_COMMIT = "de86439a7ae440f1b3c66da92987423c31cddee5"
EXACT_REPO = "https://github.com/Yuvrajxms09/ComfyUI-H3-ExactAudioLock-H3.git"
EXACT_COMMIT = "302180ef99ed228fc9364750ab28661479460acb"
LAB_REPO = "https://github.com/Yuvrajxms09/ComfyUI-H3-LipSync-Lab.git"
LAB_COMMIT = "483611a2b7cf4bab867cda375acae08388f09697"
LIPFORCING_REPO = "https://github.com/cvlab-kaist/LipForcing.git"
LIPFORCING_COMMIT = "fc864771eb347ca3ccaaef9c0b583ff6ccc9f184"

NODE_REPOS = (
    (
        "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git",
        "775ae691ecbab6a6d09a2c186f95d130cf8a10d3",
        "VideoHelperSuite",
    ),
    (
        "https://github.com/drozbay/MaskVidExperiments.git",
        "c32ed8c17e6fe892a174ebf25fe98b1317de97fb",
        "MaskVidExperiments",
    ),
    (EXACT_REPO, EXACT_COMMIT, "ComfyUI-H3-ExactAudioLock"),
    (
        "https://github.com/Yuvrajxms09/ComfyUI-LipForcingMask.git",
        "4ca0b1063c6b045e913d9b2652da4148f1721f8f",
        "ComfyUI-LipForcingMask",
    ),
    (
        "https://github.com/kijai/ComfyUI-MelBandRoFormer.git",
        "92c86854e6654f4aacc97484471af95c98ea16d4",
        "ComfyUI-MelBandRoFormer",
    ),
)

def _clone_node(image: modal.Image, url: str, commit: str, folder: str) -> modal.Image:
    target = f"{COMFY_ROOT}/custom_nodes/{folder}"
    command = (
        f"mkdir -p {shlex.quote(str(COMFY_ROOT / 'custom_nodes'))} && "
        f"git clone --depth 1 {shlex.quote(url)} {shlex.quote(target)} && "
        f"cd {shlex.quote(target)} && git fetch --depth=1 origin {shlex.quote(commit)} && "
        f"git checkout --detach {shlex.quote(commit)} && "
        "if [ -f requirements.txt ]; then "
        "uv pip install --no-deps --python $(command -v python) -r requirements.txt; fi"
    )
    return image.run_commands(command)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "git-lfs", "ffmpeg", "libgl1-mesa-dev", "libglib2.0-0")
    .uv_pip_install(
        [
            "pip",
            "uv",
            "comfy-cli",
            "aiohttp>=3.14.1,!=3.14.2,!=3.14.3,!=3.14.4",
            "websockets",
            "setuptools~=81.0",
            "insightface==0.7.3",
            "kornia>=0.7.2,<1",
            "einops>=0.7,<1",
            "onnxruntime>=1.18",
        ],
        extra_options="--upgrade",
    )
    .uv_pip_install(
        [
            "torch==2.10.0",
            "torchao==0.16.0",
            "torchvision==0.25.0",
            "torchaudio==2.10.0",
            "torchcodec==0.10.0",
        ],
        index_url="https://download.pytorch.org/whl/cu130",
        extra_options="--upgrade",
    )
    .run_commands(
        "git clone --depth 1 --branch main "
        f"{shlex.quote(COMFY_REPO)} {shlex.quote(str(COMFY_ROOT))} && "
        f"test \"$(git -C {shlex.quote(str(COMFY_ROOT))} rev-parse HEAD)\" = \"{COMFY_COMMIT}\" && "
        f"grep -q 'minimax_h3_video_row_mask' {COMFY_ROOT}/comfy/ldm/minimax/model.py && "
        f"grep -q 'tensor_split(2)' {COMFY_ROOT}/comfy/ldm/minimax/model.py && "
        f"cd {shlex.quote(str(COMFY_ROOT))} && "
        "comfy --skip-prompt --here install --restore --nvidia "
        "--cuda-version 13.0 --skip-torch-or-directml"
    )
)

for node_url, node_commit, node_folder in NODE_REPOS:
    image = _clone_node(image, node_url, node_commit, node_folder)

lab_target = COMFY_ROOT / "custom_nodes/ComfyUI-H3-LipSync-Lab"
image = image.run_commands(
    f"git clone --depth 1 {shlex.quote(LAB_REPO)} {shlex.quote(str(lab_target))} && "
    f"cd {shlex.quote(str(lab_target))} && "
    f"git fetch --depth 1 origin {shlex.quote(LAB_COMMIT)} && "
    f"git checkout --detach {shlex.quote(LAB_COMMIT)}"
)
image = image.run_commands(
    f"git clone --depth 1 {shlex.quote(LIPFORCING_REPO)} /root/LipForcing && "
    f"cd /root/LipForcing && git fetch --depth 1 origin {shlex.quote(LIPFORCING_COMMIT)} && "
    f"git checkout --detach {shlex.quote(LIPFORCING_COMMIT)}"
)

if modal.is_local():
    project_root = Path(__file__).resolve().parents[2]
    h3_core_model = project_root / "optimization_repos/ComfyUI-H3-Ref2VA-memory-parity/comfy/ldm/minimax/model.py"
    h3_nodes_model = project_root / "optimization_repos/ComfyUI-H3-Ref2VA-memory-parity/comfy_extras/nodes_minimax_h3.py"
    lab_root = Path(__file__).resolve().parent
    for path in (h3_core_model, h3_nodes_model):
        if not path.is_file():
            raise FileNotFoundError(f"Missing H3 runtime overlay: {path}")
    if not lab_root.is_dir():
        raise FileNotFoundError(f"Missing Lab overlay: {lab_root}")
    if "tensor_split(2)" not in h3_core_model.read_text(encoding="utf-8"):
        raise RuntimeError("The H3 model overlay does not contain native tensor_split(2)")
    image = image.add_local_file(
        h3_core_model,
        f"{COMFY_ROOT}/comfy/ldm/minimax/model.py",
        copy=True,
    )
    image = image.add_local_file(
        h3_nodes_model,
        f"{COMFY_ROOT}/comfy_extras/nodes_minimax_h3.py",
        copy=True,
    )
    image = image.add_local_dir(
        str(lab_root),
        remote_path=str(lab_target),
        copy=True,
        ignore=[".git", ".venv", "__pycache__", "*.pyc"],
    )
image = image.env(
    {
        "H3_SCORE_BIAS_SERVICE": "1",
        "H3_SCORE_BIAS_ACTIVE": "1",
        "H3_GENERATION_FPS": "24",
        # The memory path is opt-in so the pinned production image remains
        # unchanged until its parity benchmark is explicitly approved.
        "H3_MEMORY_OPTIMIZED": os.getenv("H3_MEMORY_OPTIMIZED", "0"),
        "H3_SCORE_BIAS_BACKEND": os.getenv("H3_SCORE_BIAS_BACKEND", "temporal_groups"),
        "H3_SCORE_BIAS_QUERY_CHUNK": os.getenv("H3_SCORE_BIAS_QUERY_CHUNK", "4096"),
        "H3_ATTENTION_QUERY_CHUNK": os.getenv("H3_ATTENTION_QUERY_CHUNK", "4096"),
        "H3_LAB_CONTIGUOUS_QKV": os.getenv("H3_LAB_CONTIGUOUS_QKV", "0"),
    }
)


def link_volume_assets() -> None:
    manifest = json.loads(Path("/cache/h3_ref2va_model_manifest.json").read_text())
    models_root = COMFY_ROOT / "models"
    for entry in manifest.get("models", []):
        source = Path(entry["source"])
        target = models_root / entry["target"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to(source)

    lipforcing_root = Path("/root/LipForcing")
    for relative in (
        "weights/mask(1).png",
        "checkpoints/auxiliary/models/buffalo_l/det_10g.onnx",
        "checkpoints/auxiliary/models/buffalo_l/2d106det.onnx",
    ):
        source = Path("/cache/LipForcing") / relative
        target = lipforcing_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to(source)


def wait_for_port(port: int, timeout: int = 900) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=2):
                return
        except OSError:
            time.sleep(1)
    raise TimeoutError(f"ComfyUI did not open port {port} within {timeout}s")


app = modal.App(APP_NAME, image=image)


@app.cls(
    max_containers=1,
    gpu=GPU,
    volumes={"/cache": VOLUME},
    scaledown_window=900,
    startup_timeout=900,
    timeout=WORKER_TIMEOUT_SECONDS,
)
class Ref2VAV6:
    @modal.enter()
    def start(self):
        link_volume_assets()
        self.proc = subprocess.Popen(
            [
                "python",
                str(COMFY_ROOT / "main.py"),
                "--listen",
                "0.0.0.0",
                "--port",
                "8188",
                "--output-directory",
                "/cache/ComfyUI/output",
                "--input-directory",
                "/cache/ComfyUI/input",
                "--temp-directory",
                "/cache/ComfyUI/temp",
                "--user-directory",
                "/cache/ComfyUI/user",
            ],
            env={**os.environ, "H3_SCORE_BIAS_ACTIVE": "1"},
        )
        wait_for_port(8188)
        print(
            f"V6_READY app={APP_NAME} comfy={COMFY_COMMIT} "
            f"mlp=tensor_split(2) memory_optimized={os.environ.get('H3_MEMORY_OPTIMIZED')} "
            f"score_bias_chunk={os.environ.get('H3_SCORE_BIAS_QUERY_CHUNK')} "
            f"score_bias_backend={os.environ.get('H3_SCORE_BIAS_BACKEND')} "
            f"attention_chunk={os.environ.get('H3_ATTENTION_QUERY_CHUNK')} "
            f"exact={EXACT_COMMIT}",
            flush=True,
        )

    @modal.web_server(port=8188, startup_timeout=900, requires_proxy_auth=False)
    def serve(self):
        pass

    @modal.exit()
    def stop(self):
        if getattr(self, "proc", None) is not None:
            self.proc.terminate()


if __name__ == "__main__":
    app.deploy()

