"""Paste this entire file into one fresh Google Colab cell.

It installs the pinned ComfyUI/H3 Ref2VA baseline dependencies, the working
normal VHS_LoadVideo graph dependencies, the LipForcing assets, and only the
four baseline H3 model files required by the workflow. It does not launch
ComfyUI or run inference.
"""

from pathlib import Path
import hashlib
import shutil
import subprocess
import sys
import urllib.request
import zipfile


ROOT = Path("/content")
COMFY = ROOT / "ComfyUI"
CUSTOM = COMFY / "custom_nodes"
LIPFORCING = ROOT / "LipForcing"
LIPFORCING_MASK_REPO = ROOT / "Lip_Sync_mask"
MODELS = COMFY / "models"
LAB = CUSTOM / "ComfyUI-H3-LipSync-Lab"
EXACT_AUDIO = CUSTOM / "ComfyUI-H3-ExactAudioLock"


def run(*args):
    print("+", " ".join(str(arg) for arg in args))
    subprocess.run([str(arg) for arg in args], check=True)


def replace_repo(url, destination, revision):
    """Replace one explicitly managed checkout with its known-good revision."""
    if destination.exists():
        print("replace", destination)
        if destination.is_symlink():
            destination.unlink()
        else:
            shutil.rmtree(destination)
    run("git", "clone", "--depth", "1", url, destination)
    run("git", "-C", destination, "fetch", "--depth", "1", "origin", revision)
    run("git", "-C", destination, "checkout", "-q", revision)


def clone(url, destination, *, branch="main"):
    if (destination / ".git").is_dir():
        print("reuse", destination)
        return
    run("git", "clone", "--depth", "1", "--branch", branch, url, destination)


run(sys.executable, "-m", "pip", "install", "-q", "--upgrade", "pip")
run("apt-get", "-qq", "update")
run("apt-get", "-qq", "install", "-y", "ffmpeg", "libgl1", "libglib2.0-0")

if not (COMFY / ".git").is_dir():
    clone("https://github.com/Comfy-Org/ComfyUI.git", COMFY, branch="v0.39.0")
else:
    run("git", "-C", COMFY, "fetch", "--depth", "1", "origin", "tag", "v0.39.0")
    run("git", "-C", COMFY, "checkout", "-q", "v0.39.0")

CUSTOM.mkdir(parents=True, exist_ok=True)

# These are the only custom-node packages used by the working direct-VHS graph.
# Existing folders with these exact names are replaced so a stale Colab checkout
# cannot silently change the graph or its mask/audio behavior. Other custom nodes
# in /content/ComfyUI/custom_nodes are left untouched.
managed_nodes = (
    (
        "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git",
        CUSTOM / "ComfyUI-VideoHelperSuite",
        "775ae691ecbab6a6d09a2c186f95d130cf8a10d3",
    ),
    (
        "https://github.com/kijai/ComfyUI-KJNodes.git",
        CUSTOM / "ComfyUI-KJNodes",
        "2a64f592a9b27166642527dd42f759bc73431286",
    ),
    (
        "https://github.com/drozbay/MaskVidExperiments.git",
        CUSTOM / "MaskVidExperiments",
        "c32ed8c17e6fe892a174ebf25fe98b1317de97fb",
    ),
    (
        "https://github.com/badgids/ComfyUI-H3-ExactAudioLock.git",
        EXACT_AUDIO,
        "559196913108ca9bb58abf6f1a3d06be369532e9",
    ),
    (
        "https://github.com/Yuvrajxms09/ComfyUI-H3-LipSync-Lab.git",
        LAB,
        "80d7886c7a75838af59340c4a2edd0246feb0300",
    ),
    (
        "https://github.com/Yuvrajxms09/ComfyUI-LipForcingMask.git",
        CUSTOM / "ComfyUI-LipForcingMask",
        "4ca0b1063c6b045e913d9b2652da4148f1721f8f",
    ),
)
for repository, destination, revision in managed_nodes:
    replace_repo(repository, destination, revision)

run(sys.executable, "-m", "pip", "install", "-q", "-r", COMFY / "requirements.txt")

for node_dir in (
    CUSTOM / "ComfyUI-VideoHelperSuite",
    CUSTOM / "ComfyUI-KJNodes",
    CUSTOM / "MaskVidExperiments",
    EXACT_AUDIO,
    CUSTOM / "ComfyUI-LipForcingMask",
):
    requirements = node_dir / "requirements.txt"
    if requirements.is_file():
        run(sys.executable, "-m", "pip", "install", "-q", "-r", requirements)

run(
    sys.executable,
    "-m",
    "pip",
    "install",
    "-q",
    "insightface==0.7.3",
    "onnxruntime>=1.18",
    "kornia>=0.7.2,<1",
    "einops>=0.7,<1",
    "huggingface_hub>=0.25.0",
)

# Install the validated CUDA 13.0 PyTorch stack last so ComfyUI or a node
# requirements file cannot replace it with a generic CPU/default-CUDA wheel.
run(
    sys.executable,
    "-m",
    "pip",
    "install",
    "-q",
    "--upgrade",
    "torch~=2.10.0",
    "torchao~=0.16.0",
    "torchvision~=0.25.0",
    "torchaudio~=2.10.0",
    "torchcodec~=0.10.0",
    "--index-url",
    "https://download.pytorch.org/whl/cu130",
)

# LipForcing is intentionally pinned to the checkout used by the accepted
# full-frame mask implementation.
if not (LIPFORCING / ".git").is_dir():
    clone("https://github.com/cvlab-kaist/LipForcing.git", LIPFORCING)
run(
    "git",
    "-C",
    LIPFORCING,
    "fetch",
    "--depth",
    "1",
    "origin",
    "fc864771eb347ca3ccaaef9c0b583ff6ccc9f184",
)
run("git", "-C", LIPFORCING, "checkout", "-q", "fc864771eb347ca3ccaaef9c0b583ff6ccc9f184")

# The pinned LipForcing source does not contain the notebook's fixed mask
# template. It is maintained in the separate upstream mask repository.
replace_repo(
    "https://github.com/GYUabc123/Lip_Sync_mask.git",
    LIPFORCING_MASK_REPO,
    "3dcc25eb66ed6401f48bfa2c8fe60fce655f55ab",
)
mask_path = LIPFORCING / "weights" / "mask(1).png"
mask_path.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(LIPFORCING_MASK_REPO / "mask(1).png", mask_path)
if hashlib.sha256(mask_path.read_bytes()).hexdigest() != (
    "76f71f29f1d6ba16b77d54cd4b756963cfba3a21a36a47753709b91507c2f61e"
):
    raise ValueError("LipForcing mask checksum does not match the validated template.")

# The upstream Exact Audio Lock node rejects ComfyUI's standard [T,1,H,W]
# video mask even though that mask is the format emitted by the working H3
# graph. Apply the small, checked-in compatibility patch once.
lock_patch = LAB / "patches" / "ComfyUI-H3-ExactAudioLock-h3-mask-layout.patch"
lock_init = EXACT_AUDIO / "__init__.py"
if "def _normalize_h3_video_noise_mask" not in lock_init.read_text(encoding="utf-8"):
    run("git", "-C", EXACT_AUDIO, "apply", lock_patch)

# Download only the Ref2VA files used by the accepted dense baseline. This
# preserves ComfyUI's expected diffusion_models/vae/text_encoders layout.
from huggingface_hub import snapshot_download

MODELS.mkdir(parents=True, exist_ok=True)
snapshot_download(
    repo_id="Comfy-Org/MiniMax-H3",
    local_dir=MODELS,
    allow_patterns=[
        "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "vae/minimax_h3_video_vae_fp16.safetensors",
        "vae/minimax_h3_audio_vae_fp32.safetensors",
    ],
)

# LipForcing refuses hidden runtime downloads. Put the two required official
# buffalo_l detector files at the exact path expected by LipForcingMask.
buffalo_dir = LIPFORCING / "checkpoints" / "auxiliary" / "models" / "buffalo_l"
buffalo_dir.mkdir(parents=True, exist_ok=True)
buffalo_zip = ROOT / "buffalo_l.zip"
if not buffalo_zip.is_file():
    urllib.request.urlretrieve(
        "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
        buffalo_zip,
    )
with zipfile.ZipFile(buffalo_zip) as archive:
    for member in archive.infolist():
        filename = Path(member.filename).name
        if filename in {"det_10g.onnx", "2d106det.onnx"}:
            (buffalo_dir / filename).write_bytes(archive.read(member))

required = [
    MODELS / "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    MODELS / "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    MODELS / "vae/minimax_h3_video_vae_fp16.safetensors",
    MODELS / "vae/minimax_h3_audio_vae_fp32.safetensors",
    LIPFORCING / "weights/mask(1).png",
    buffalo_dir / "det_10g.onnx",
    buffalo_dir / "2d106det.onnx",
]
missing = [str(path) for path in required if not path.is_file()]
if missing:
    raise FileNotFoundError("H3/LipForcing setup is incomplete: " + ", ".join(missing))

print("\nSetup complete. Use only the direct VHS graph:")
print("VHS_LoadVideo.IMAGE -> ReferenceToVideo.ref_videos")
print("VHS_LoadVideo.IMAGE -> LipForcingMask.images")
print("VHS_LoadVideo.IMAGE -> source-preservation VAEEncode.pixels")
print("external fitted WAV -> LoadAudio -> MiniMaxH3TimedAudio -> MiniMaxH3ExactAudioLock")
print("Do not use ImageScale, GetVideoComponents.video, VHS_LoadVideoFFmpeg, or VHS_LoadVideoPath.")
print("Restart the existing ComfyUI launcher after this cell, then verify /object_info before inference.")
