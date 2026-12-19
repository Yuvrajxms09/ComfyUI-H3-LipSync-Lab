from __future__ import annotations

import os
import json
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import modal

# This runs on both locally and on container
GPU_MODEL = os.getenv("MODAL_GPU", "L4")

def parse_gpu_model(value):
    choices = [choice.strip() for choice in value.split(",") if choice.strip()]
    if not choices:
        choices = ["L4"]
    primary = choices[0]
    name, _, count = primary.partition(":")
    request = choices if len(choices) > 1 else primary
    return request, name, int(count) if count else 1

GPU_REQUEST, GPU_NAME, GPU_COUNT = parse_gpu_model(GPU_MODEL)
USE_AUTH = os.getenv("MODAL_USE_AUTH", "True").lower() in ("true", "1", "yes", "on") # App endpoint can only be accessed with Proxy token
MAXTIME = int(os.getenv("MODAL_MAXTIME", "3600")) # stream & websocket max lifetime before forcefully terminated, will also affects startup time when lower than MAXSTARTTIME.
IDLETIME = int(os.getenv("MODAL_IDLETIME", "60")) # spin down on idle timeout
WAITTIME = int(os.getenv("MODAL_WAITTIME", "20")) # wait time to finished progressbar animation when inference is done (ie. VHS save video node)
MAXSTARTTIME = int(os.getenv("MODAL_MAXSTARTTIME", "300")) # ComfyUI & it's custom nodes initialization/startup timeout
ENABLE_MEMORY_SNAPSHOT = os.getenv("MODAL_ENABLE_MEMORY_SNAPSHOT", "True").lower() in ("true", "1", "yes", "on")
ENABLE_GPU_SNAPSHOT = os.getenv("MODAL_ENABLE_GPU_SNAPSHOT", "True").lower() in ("true", "1", "yes", "on")
COMFY_VER = os.getenv("COMFY_VER") or "latest" # ComfyUI version to install
DOWNLOAD_MODELS = os.getenv("MODAL_DOWNLOAD_MODELS", "true").lower() in ("true", "1", "yes", "on")
PIN_COMFY_TORCH = os.getenv("MODAL_PIN_COMFY_TORCH", "false").lower() in ("true", "1", "yes", "on")
from models import resolve_profiles
COMFY_PROFILES = resolve_profiles(os.getenv("COMFY_PROFILES", "h3"))
SGLANG_PROFILE = "h3_sgld" in COMFY_PROFILES
if SGLANG_PROFILE and COMFY_PROFILES != ("h3_sgld",):
    raise ValueError("The h3_sgld profile must be deployed by itself to keep its PyTorch stack isolated.")
COMFYGPU_ARGS = os.getenv("COMFYGPU_ARGS", "") # additional ComfyUI arguments on GPU instance
if SGLANG_PROFILE and "--disable-cuda-malloc" not in shlex.split(COMFYGPU_ARGS):
    COMFYGPU_ARGS = f"{COMFYGPU_ARGS} --disable-cuda-malloc".strip()


def apply_profile_runtime_args():
    """Apply only profile-specific runtime defaults."""
    global COMFYGPU_ARGS
    if "meridian_geometry" in COMFY_PROFILES:
        forbidden = {"--lowvram", "--novram", "--cpu-vae", "--cpu"}
        requested = forbidden.intersection(shlex.split(COMFYGPU_ARGS))
        if requested:
            raise ValueError(
                "meridian_geometry requires the normal GPU VAE/model path; "
                f"remove unsupported ComfyUI flags: {', '.join(sorted(requested))}"
            )
        return
    if "h3_reshot_vfx" not in COMFY_PROFILES or GPU_NAME.upper() != "T4":
        return
    args = shlex.split(COMFYGPU_ARGS)
    for flag in ("--lowvram", "--cpu-vae"):
        if flag not in args:
            args.append(flag)
    COMFYGPU_ARGS = shlex.join(args)


apply_profile_runtime_args()
COMFYMIX_ARGS = os.getenv("COMFYMIX_ARGS", "") # additional ComfyUI arguments for ComfyMix instance
JOBS_CUTOFFTIME = int(os.getenv("JOBS_CUTOFFTIME", "86400")) # completed jobs history cutoff (ie. only shows jobs from the last 24 hours)
APP_NAME = os.getenv("MODAL_APP_NAME", "modal-comfyui")
H3_SCORE_BIAS_SERVICE = os.getenv("H3_SCORE_BIAS_SERVICE", "0").lower() in (
    "true",
    "1",
    "yes",
    "on",
)
H3_SCORE_BIAS_ACTIVE = os.getenv("H3_SCORE_BIAS_ACTIVE", "0").lower() in (
    "true",
    "1",
    "yes",
    "on",
)
H3_GENERATION_FPS = int(os.getenv("H3_GENERATION_FPS", "24"))
if H3_GENERATION_FPS not in {24, 30}:
    raise ValueError("H3_GENERATION_FPS must be 24 or 30")
if H3_SCORE_BIAS_ACTIVE and not H3_SCORE_BIAS_SERVICE:
    raise ValueError("H3_SCORE_BIAS_ACTIVE requires H3_SCORE_BIAS_SERVICE=1")

def update_vars_from_env():
    global GPU_MODEL
    global GPU_NAME
    global GPU_COUNT
    global USE_AUTH
    global MAXTIME
    global IDLETIME
    global WAITTIME
    global MAXSTARTTIME
    global COMFY_VER
    global COMFYGPU_ARGS
    global COMFYMIX_ARGS
    global JOBS_CUTOFFTIME
    global H3_GENERATION_FPS
    # Reassigned using Secrets Env vars on container
    GPU_MODEL = os.getenv("MODAL_GPU", "L4")
    _, GPU_NAME, GPU_COUNT = parse_gpu_model(GPU_MODEL)
    USE_AUTH = os.getenv("MODAL_USE_AUTH", "True").lower() in ("true", "1", "yes", "on")
    MAXTIME = int(os.getenv("MODAL_MAXTIME", "3600"))
    IDLETIME = int(os.getenv("MODAL_IDLETIME", "60"))
    WAITTIME = int(os.getenv("MODAL_WAITTIME", "20"))
    MAXSTARTTIME = int(os.getenv("MODAL_MAXSTARTTIME", "300"))
    COMFY_VER = os.getenv("COMFY_VER") or "latest"
    COMFYGPU_ARGS = os.getenv("COMFYGPU_ARGS", "")
    apply_profile_runtime_args()
    COMFYMIX_ARGS = os.getenv("COMFYMIX_ARGS", "")
    JOBS_CUTOFFTIME = int(os.getenv("JOBS_CUTOFFTIME", "86400"))
    H3_GENERATION_FPS = int(os.getenv("H3_GENERATION_FPS", "24"))
    if H3_GENERATION_FPS not in {24, 30}:
        raise ValueError("H3_GENERATION_FPS must be 24 or 30")

root_dir = Path(__file__).parent
base_dir = Path("/cache/ComfyUI")
input_dir = Path("/cache/ComfyUI/input")
output_dir = Path("/cache/ComfyUI/output")
user_dir = Path("/cache/ComfyUI/user")
models_dir = Path("/cache/ComfyUI/models")
cusnodes_dir = Path("/cache/ComfyUI/custom_nodes")
temp_dir = Path("/cache/ComfyUI/temp")

COMFYUI_ROOT = Path("/root/comfy/ComfyUI")
COMFY_MODELS_ROOT = Path(COMFYUI_ROOT / "models")

# create persistent storage
# Keep profile caches separate so an LTX-only deployment does not inherit the H3 cache.
DEFAULT_VOLUME_NAME = "hf-hub-cache" if COMFY_PROFILES == ("h3",) else "hf-hub-cache-" + "-".join(COMFY_PROFILES)
VOLUME_NAME = os.getenv("MODAL_VOLUME_NAME", DEFAULT_VOLUME_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# construct images and install deps/custom nodes
VERSION = f"--version {COMFY_VER}" if COMFY_VER else ""
H3_TORCH_PACKAGES = [
    "torch==2.10.0",
    "torchao==0.16.0",
    "torchvision==0.25.0",
    "torchaudio==2.10.0",
    "torchcodec==0.10.0",
]
image_base = (
    modal.Image.from_registry("lmsysorg/sglang:latest")
    if SGLANG_PROFILE
    else modal.Image.debian_slim(python_version="3.12")
)
runtime_packages = [
    "aiohttp>=3.14.1,!=3.14.2,!=3.14.3,!=3.14.4",
    "fastapi",
    "websockets",
    "httpx",
    "brotli",
    "zstandard",
    "starlette",
    "starlette-compress",
    "comfy-cli",
    "comfyui-manager>=4.1b1",
    "setuptools~=81.0",
    "gradio>=4",
]
if not SGLANG_PROFILE:
    runtime_packages.append("kernels~=0.12.0")

image = (
    image_base
    .run_commands("apt-get update")
    .apt_install("git", "git-lfs", "libgl1-mesa-dev", "libglib2.0-0", "curl", "wget", "axel", "ffmpeg") #rav1e
    .uv_pip_install(["pip", "uv"], extra_options="--upgrade")
    .uv_pip_install(runtime_packages, extra_options="--upgrade")
    .pip_install_from_requirements(str(root_dir / "requirements_comfy.txt")) # uv=True
    .run_commands("comfy --skip-prompt --no-enable-telemetry tracking disable")
    #.run_commands("git config --global core.fileMode false")
    #.run_commands("git config --global pull.rebase") 
    # ComfyUI installation is added below after the optional Torch preinstall.
    #  || cd /cache/ComfyUI && comfy --here install --restore && cd - 
    #.run_commands(f"comfy --skip-prompt --workspace /cache/ComfyUI set-default {base_dir}", volumes={"/cache": vol})
    #.run_commands(f"comfy --skip-prompt set-default {COMFYUI_ROOT} --launch-extras='--network-mode personal_cloud --security-level normal'") # Allow installing custom nodes from Manager
    .run_commands("git lfs install") # --skip-smudge
)

# Comfy CLI normally installs the newest CUDA Torch before the later H3 pin
# below.  For the isolated Ref2VA research runner, install the validated
# Torch 2.10/cu130 stack first and make Comfy leave it untouched.  The flag is
# opt-in so ordinary deployments retain their existing image recipe.
if PIN_COMFY_TORCH and not SGLANG_PROFILE:
    image = image.uv_pip_install(
        H3_TORCH_PACKAGES,
        extra_options="--upgrade",
        index_url="https://download.pytorch.org/whl/cu130",
    )

COMFY_TORCH_FLAG = " --skip-torch-or-directml" if PIN_COMFY_TORCH else ""
image = image.run_commands(
    f"comfy --skip-prompt install --restore --nvidia --cuda-version 13.0{COMFY_TORCH_FLAG} {VERSION}",
    volumes={"/cache": vol},
)

if SGLANG_PROFILE:
    from plugins import SGLANG_COMMIT, SGLANG_REPO

    sglang_source = f"sglang[diffusion] @ git+{SGLANG_REPO}@{SGLANG_COMMIT}#subdirectory=python"
    image = (
        image
        .uv_pip_install(sglang_source, extra_options="--prerelease=allow")
        # SGLang pins PyAV 16.1, but the current ComfyUI release imports
        # ColorPrimaries/ColorRange/ColorTrc added in newer PyAV. Keep the
        # SGLang dependency set, then override only PyAV for ComfyUI startup.
        .uv_pip_install("av==19.0.2", extra_options="--no-deps")
        .uv_pip_install("torchao")
        .run_commands(
            "python -c 'import torch, sglang; from av.video.reformatter import ColorPrimaries, ColorRange, ColorTrc; print(f\"SGLang profile PyTorch={torch.__version__}; SGLang={sglang.__file__}\")' "
            "&& nvcc --version"
        )
    )
else:
    # Nunchaku's available wheels currently target PyTorch 2.10.
    image = (
        image
        .uv_pip_install(H3_TORCH_PACKAGES, extra_options="--upgrade", index_url="https://download.pytorch.org/whl/cu130")
        .uv_pip_install("cupy-cuda13x", extra_options="--upgrade")
    )


def detect_comfyui_path() -> Path:
    global COMFYUI_ROOT
    global COMFY_MODELS_ROOT

    # Prevent detecting local ComfyUI path, which might have backslash issue on Windows
    if modal.is_local():
        return COMFYUI_ROOT

    comfyui_path = COMFYUI_ROOT
    try:
        result = subprocess.check_output(["comfy", "which"], text=True)
        if ":" in result:
            # Newer comfy-cli use JSON format
            import json
            try:
                obj = json.loads(result)
                comfyui_path = Path((obj.get("data") or {}).get("workspace_path", str(COMFYUI_ROOT)))
            except Exception as e:
                comfyui_path = Path(result.split(":", 1)[1].strip())
                
            COMFYUI_ROOT = comfyui_path
            COMFY_MODELS_ROOT = Path(COMFYUI_ROOT / "models")
            #print(f"Comfy Which: {result}")
            print(f"ComfyUI Path: {comfyui_path}")
        else:
            print("Path not found in output")
    except FileNotFoundError:
        if not modal.is_local():
            print("comfy-cli is not installed or not in PATH")
    
    return comfyui_path


def resolve_model_dir(model_dir: str) -> Path:
    """Resolve model_dir: absolute paths are used as-is, relative paths are
    placed under /root/comfy/ComfyUI/models/ (e.g. "checkpoints")."""
    p = Path(model_dir)
    return p if p.is_absolute() else COMFY_MODELS_ROOT / p


def hf_snapshot_download_models(models):
    """Download selected model files through HF snapshots into the Modal volume."""
    from huggingface_hub import snapshot_download

    grouped = {}
    for model in models:
        key = (model["repo_id"], model.get("revision"))
        grouped.setdefault(key, []).append(model)

    for (repo_id, revision), repo_models in grouped.items():
        options = {
            "repo_id": repo_id,
            "repo_type": "model",
            "allow_patterns": sorted({model["filename"] for model in repo_models}),
            "cache_dir": "/cache",
            "token": os.environ.get("HF_TOKEN"),
        }
        if revision:
            options["revision"] = revision
        snapshot_dir = Path(snapshot_download(**options))
        for model in repo_models:
            source_path = snapshot_dir / model["filename"]
            if not source_path.is_file():
                raise FileNotFoundError(
                    f"Hugging Face snapshot is missing {model['filename']} from {repo_id}"
                )
            target_dir = resolve_model_dir(model["model_dir"])
            target_dir.mkdir(parents=True, exist_ok=True)
            target_path = target_dir / Path(model["filename"]).name
            if target_path.exists() or target_path.is_symlink():
                target_path.unlink()
            target_path.symlink_to(source_path)
            print(f"Linked {repo_id}/{model['filename']} to {target_path}")


def download_external_model(url: str, filename: str, model_dir: str):
    import subprocess

    cache_dir = "/cache"
    Path(cache_dir).mkdir(parents=True, exist_ok=True)

    cached_path = Path(cache_dir) / filename
    if not cached_path.exists():
        print(f"Downloading {filename} from {url}...")
        # Pass the CivitAI token as a query param rather than an Authorization
        # header: axel re-sends -H headers to the redirect target (an R2
        # presigned URL), which rejects them with 400.
        download_url = url
        if url.startswith(("https://civitai.com/", "https://civitai.red/")):
            token = os.environ.get("CIVITAI_TOKEN", "")
            if token:
                parts = urlsplit(url)
                query = dict(parse_qsl(parts.query))
                query.setdefault("token", token)
                download_url = urlunsplit(parts._replace(query=urlencode(query)))
            
        try:
            result = subprocess.run(
                [
                    "axel",
                    "-n", "16",
                    "-o", cached_path,
                    download_url,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
        except subprocess.CalledProcessError as e:
            #print("STDOUT:", e.stdout)
            print("STDERR:", e.stderr)
            raise

    target_dir = resolve_model_dir(model_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / filename

    # Remove existing file/link if it exists to ensure fresh link
    if target_path.exists() or target_path.is_symlink():
        target_path.unlink()

    # Create symlink
    target_path.symlink_to(cached_path)
    print(f"Linked {filename} to {target_path}")


def prepare_directories():
    detect_comfyui_path()
    Path(base_dir).mkdir(parents=True, exist_ok=True)
    Path(input_dir).mkdir(parents=True, exist_ok=True)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(cusnodes_dir).mkdir(parents=True, exist_ok=True)
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    Path(str(user_dir / "default/workflows")).mkdir(parents=True, exist_ok=True)
    materialize_volume_models()
    #subprocess.run(['rsync', '-a', '/root/comfy/ComfyUI/', '/cache/ComfyUI/'], volumes={"/cache": vol})


def materialize_volume_models():
    """Link pre-populated model files from the persistent Volume into ComfyUI."""
    manifest_path = Path("/cache/h3_ref2va_model_manifest.json")
    if not manifest_path.is_file():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest.get("models", []):
        source = Path(entry["source"])
        target = COMFY_MODELS_ROOT / entry["target"]
        if not source.is_file():
            raise FileNotFoundError(f"Pre-populated model is missing: {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to(source)
        print(f"Linked Volume model {source} to {target}")

    # LipForcing code is baked into the image, while its fixed mask and
    # InsightFace detector weights live in the persistent Volume.
    lipforcing_root = Path("/root/LipForcing")
    if not (lipforcing_root / "OmniAvatar").is_dir():
        print("LipForcing source is not installed yet; deferring Volume asset links.")
        return
    for relative in (
        Path("weights/mask(1).png"),
        Path("checkpoints/auxiliary/models/buffalo_l/det_10g.onnx"),
        Path("checkpoints/auxiliary/models/buffalo_l/2d106det.onnx"),
    ):
        source = Path("/cache/LipForcing") / relative
        target = lipforcing_root / relative
        if not source.is_file():
            raise FileNotFoundError(f"Pre-populated LipForcing asset is missing: {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to(source)
        print(f"Linked Volume LipForcing asset {source} to {target}")


def stage_meridian_assets():
    """Stage Meridian inputs and runtime-patched graphs into the selected Volume."""
    source_root = Path("/root/meridian_inputs")
    source_videos = sorted(source_root.rglob("*.mp4"))
    if not source_videos:
        raise FileNotFoundError(f"Meridian test inputs are missing from the image: {source_root}")
    for source_video in source_videos:
        target_video = input_dir / source_video.relative_to(source_root)
        target_video.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_video, target_video)

    target_video = input_dir / "peter_parker_first3s_360x640_73f.mp4"
    if not target_video.is_file():
        raise FileNotFoundError(f"Peter Parker baseline is missing from the staged inputs: {target_video}")
    source_workflow = Path("/root/meridian_workflow_geometry_api.json")
    if not source_workflow.is_file():
        raise FileNotFoundError(f"Meridian API workflow is missing from the image: {source_workflow}")
    workflow = json.loads(source_workflow.read_text(encoding="utf-8"))
    geometry = workflow["geo"]["inputs"]
    geometry["video"] = str(target_video)
    geometry["repo"] = "/root/Meridian"
    geometry["python"] = sys.executable
    geometry["args"] = (
        "--pivot 0.5,0.55 --boom 0.35 --ease --sweep "
        "--vggt-repo /root/vggt-omega "
        "--vggt /cache/vggt-omega/checkpoints/vggt_omega_1b_512.pt"
    )
    workflow["froz"]["inputs"]["assets_dir"] = "/cache/Meridian/assets"
    runtime_workflow = base_dir / "meridian_workflow_geometry_peter_parker_api.json"
    runtime_workflow.parent.mkdir(parents=True, exist_ok=True)
    runtime_workflow.write_text(json.dumps(workflow, indent=2) + "\n", encoding="utf-8")
    print(f"Staged Meridian input at {target_video}")
    print(f"Staged Meridian API workflow at {runtime_workflow}")


def download_all(profile_selection=None):
    from models import get_model_config

    profile_selection = profile_selection or os.environ.get("COMFY_PROFILES", "h3")

    models, models_ext = get_model_config(profile_selection)
    hf_snapshot_download_models(models)

    for model in models_ext:
        download_external_model(model["url"], model["filename"], model["model_dir"])

    download_workflow_assets(profile_selection)
    # This runs through Image.run_function with the Volume mounted for the build.
    # Modal persists build-step Volume writes on exit; calling commit() here fails
    # because the build callback's runtime context does not expose the Volume as
    # an attached function resource. Runtime functions commit their own writes.


def download_workflow_assets(profile_selection):
    """Download public H3 guides and optional local-only private workflow assets."""
    from models import resolve_profiles
    if "h3" not in resolve_profiles(profile_selection):
        return

    import hashlib
    import json
    from huggingface_hub import hf_hub_download
    token = os.environ.get("HF_TOKEN")
    assets_dir = Path("/cache/ComfyUI/assets")
    prompt_guides_dir = assets_dir / "prompt_guides"

    def download_file(repo_id, filename, destination, expected_bytes=None, expected_sha256=None):
        cached_path = Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="model", revision="main", cache_dir="/cache", token=token))
        if expected_bytes is not None and cached_path.stat().st_size != expected_bytes:
            raise RuntimeError(f"Size mismatch for {filename}: expected {expected_bytes}, got {cached_path.stat().st_size}")
        if expected_sha256:
            digest = hashlib.sha256()
            with cached_path.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected_sha256:
                raise RuntimeError(f"SHA-256 mismatch for {filename}")
        if destination.suffix == ".json":
            try:
                parsed = json.loads(cached_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise RuntimeError(f"Downloaded JSON is invalid: {filename}") from exc
            if not isinstance(parsed, dict) or not parsed:
                raise RuntimeError(f"Downloaded JSON is not a nonempty object: {filename}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() or destination.is_symlink():
            destination.unlink()
        destination.symlink_to(cached_path)
        print(f"Cached workflow asset {repo_id}/{filename} at {destination}")
        return cached_path

    for filename in ("VIDEO_PROMPT_WRITING_GUIDE_base_en.md", "VIDEO_PROMPT_WRITING_GUIDE_ref_en.md"):
        download_file("MiniMaxAI/MiniMax-H3", f"docs/{filename}", prompt_guides_dir / filename)

    try:
        from private_assets import PRIVATE_WORKFLOW_ASSETS, PRIVATE_PROMPT_PACK
    except ImportError:
        print("No private_assets.py found; skipping optional personal H3 workflows and prompt packs.")
        return

    for filename, relative_destination in PRIVATE_WORKFLOW_ASSETS["files"].items():
        download_file(PRIVATE_WORKFLOW_ASSETS["repo_id"], filename, Path("/cache/ComfyUI") / relative_destination)

    prompt_pack = PRIVATE_PROMPT_PACK
    manifest_file = "gemini_r2v_prompt_pack/manifest.json"
    manifest_path = download_file(prompt_pack["repo_id"], manifest_file, Path("/cache/ComfyUI") / prompt_pack["files"][manifest_file])
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError("Gemini prompt-pack manifest is invalid JSON") from exc
    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        raise RuntimeError("Gemini prompt-pack manifest has no file entries")
    for entry in entries:
        filename = entry.get("filename")
        expected_bytes = entry.get("bytes")
        expected_sha256 = entry.get("sha256")
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise RuntimeError(f"Unsafe or invalid prompt-pack filename: {filename!r}")
        if not isinstance(expected_bytes, int) or not isinstance(expected_sha256, str):
            raise RuntimeError(f"Incomplete manifest metadata for {filename}")
        relative_destination = prompt_pack["files"].get(f"gemini_r2v_prompt_pack/{filename}", f"assets/gemini_r2v_prompt_pack/{filename}")
        download_file(prompt_pack["repo_id"], f"gemini_r2v_prompt_pack/{filename}", Path("/cache/ComfyUI") / relative_destination, expected_bytes=expected_bytes, expected_sha256=expected_sha256)

    for filename in ("t2v_v2_prod.json", "r2v_v2_prod.json"):
        if filename in prompt_pack["files"]:
            download_file(prompt_pack["repo_id"], filename, Path("/cache/ComfyUI") / prompt_pack["files"][filename])


def get_secrets() -> list[modal.Secret]:
    """Prefer Modal Secret 'huggingface-secret' or 'custom-secret'; fall back to local HF_TOKEN and CIVITAI_TOKEN 
    env. Public models work even when both are absent (warned)."""
    secrets = []
    # Try with 'custom-secret'
    try:
        s = modal.Secret.from_name("custom-secret")
        s.hydrate()  # from_name is lazy, force the existence check here
        secrets.append(s)
    except modal.exception.NotFoundError:
        civ_token = os.environ.get("CIVITAI_TOKEN", "")
        if not civ_token:
            print(
                "Warning: no Modal Secret 'custom-secret' and no CIVITAI_TOKEN env. "
                "Gated models will fail."
            )
        secrets.append(modal.Secret.from_dict({"CIVITAI_TOKEN": civ_token}))
    # Try with 'huggingface-secret'
    try:
        s = modal.Secret.from_name("huggingface-secret")
        s.hydrate()  # from_name is lazy, force the existence check here
        secrets.append(s)
    except modal.exception.NotFoundError:
        hf_token = os.environ.get("HF_TOKEN", "")
        if not hf_token:
            print(
                "Warning: no Modal Secret 'huggingface-secret' and no HF_TOKEN env. "
                "Public models will download with throttled bandwidth; "
                "gated models will fail."
            )
        else:
            secrets.append(modal.Secret.from_dict({"HF_TOKEN": hf_token}))
        civ_token = os.environ.get("CIVITAI_TOKEN", "")
        if not civ_token:
            print(
                "Warning: no Modal Secret 'custom-secret' and no CIVITAI_TOKEN env. "
                "Gated models will fail."
            )
        else:
            secrets.append(modal.Secret.from_dict({"CIVITAI_TOKEN": civ_token}))
    return secrets


# Build functions import both registries, so include them before those run.
image = image.add_local_python_source("models", copy=True)
image = image.add_local_python_source("plugins", copy=True)

# prepare directories
image = image.run_function(prepare_directories, volumes={"/cache": vol})

# use extra model paths when available
extra_file_path = Path(__file__).parent / "extra_model_paths.yaml"
if extra_file_path.exists():
    image = image.add_local_file(
        extra_file_path, 
        str(COMFYUI_ROOT / "extra_model_paths.yaml"), 
        copy=True
    )
else:
    print(f"Extra Model Paths file ({extra_file_path}) Not Found!")

# setup custom nodes
workflow_file_path = Path(__file__).parent / "workflow_api.json"
if workflow_file_path.exists():
    image = image.add_local_file(
        workflow_file_path, "/root/workflow_api.json", copy=True
    ).run_commands("comfy node install-deps --workflow=/root/workflow_api.json", volumes={"/cache": vol})
else:
    print(f"No local {workflow_file_path.name}; skipping workflow dependency scanning.")

from plugins import get_plugins
comfy_plugins, comfy_plugins_ext = get_plugins(COMFY_PROFILES)

if comfy_plugins:
    image = image.run_commands("comfy node install " + " ".join(comfy_plugins), volumes={"/cache": vol}) #, gpu=GPU_MODEL

def install_ext_plugin(image: modal.Image, plugin: dict) -> modal.Image:
    """Install one external custom node from git into ComfyUI's custom_nodes.

    Supports optional ``branch``, ``commit``, ``folder``, ``source_subdir``,
    ``requirements`` (a list of requirement files), an ``install`` script
    (.py), and ``ext_deps`` (a list of extra pip packages).
    """
    nodes_dir = str(COMFYUI_ROOT / "custom_nodes")
    url = plugin["url"]
    repo_name = url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")
    name = plugin.get("folder", repo_name)
    if Path(name).name != name or name in (".", ".."):
        raise ValueError(f"Invalid custom-node folder name: {name!r}")
    work_dir = f"{nodes_dir}/{name}"
    quoted_nodes_dir = shlex.quote(nodes_dir)
    quoted_work_dir = shlex.quote(work_dir)
    quoted_url = shlex.quote(url)
    branch = plugin.get("branch", "").strip()
    branch_opt = f"--branch {shlex.quote(branch)} " if branch else ""
    commit = plugin.get("commit", "").strip()
    source_subdir = plugin.get("source_subdir", "").strip("/")
    if source_subdir and (Path(source_subdir).is_absolute() or ".." in Path(source_subdir).parts):
        raise ValueError(f"Invalid custom-node source_subdir: {source_subdir!r}")

    if source_subdir:
        staging_dir = f"/tmp/{name}-source"
        clone_cmd = (
            f"mkdir -p {quoted_nodes_dir} && "
            f"git clone --recurse-submodules --single-branch {branch_opt}"
            f"{quoted_url} {shlex.quote(staging_dir)}"
        )
        image = image.run_commands(clone_cmd)
        if commit:
            image = image.run_commands(
                f"cd {shlex.quote(staging_dir)} && "
                f"git fetch --depth=1 origin {shlex.quote(commit)} && "
                f"git checkout --detach {shlex.quote(commit)}"
            )
        image = image.run_commands(
            f"test -d {shlex.quote(f'{staging_dir}/{source_subdir}')} && "
            f"cp -a {shlex.quote(f'{staging_dir}/{source_subdir}')} {quoted_work_dir} && "
            f"rm -rf {shlex.quote(staging_dir)}"
        )
    else:
        image = image.run_commands(
            f"mkdir -p {quoted_nodes_dir} && "
            f"git clone --recurse-submodules --single-branch {branch_opt}"
            f"{quoted_url} {quoted_work_dir}"
        )
        if commit:
            image = image.run_commands(
                f"cd {quoted_work_dir} && "
                f"git fetch --depth=1 origin {shlex.quote(commit)} && "
                f"git checkout --detach {shlex.quote(commit)}"
            )

    requirements = plugin.get("requirements") or []
    if requirements:
        install_requirements = " ".join(
            f"if [ -f {filename} ]; then "
            f"uv pip install --no-deps --python $(command -v python) "
            f"--compile-bytecode -r {filename}; "
            "fi;"
            for filename in (shlex.quote(f) for f in requirements)
        )
        # --no-deps keeps a node's requirements from replacing the CUDA build;
        # use "ext_deps" to install selected packages with their dependencies.
        image = image.run_commands(f"cd {quoted_work_dir} && {install_requirements}")

    # Note: Installer script might not be able to detect CUDA availability when running in CPU-only container.
    install = plugin.get("install", "").strip()
    if install:
        if install.endswith(".py"):
            image = image.run_commands(f"cd {quoted_work_dir} && python {shlex.quote(install)}")
        else:
            print(f"Unsupported installation script: {install}")

    ext_deps = plugin.get("ext_deps") or []
    if ext_deps:
        image = image.uv_pip_install(ext_deps) #, gpu=GPU_MODEL

    return image


if comfy_plugins_ext:
    for plugin in comfy_plugins_ext:
        image = install_ext_plugin(image, plugin)

# The Ref2VA lipsync deployment also needs the local, pinned diagnostics and
# coupling node. Keep it in the image (rather than the model Volume) so the
# runtime loads the exact checkout used by the approved research graph.
if "h3" in COMFY_PROFILES:
    h3_lipsync_lab = root_dir.parent / "ComfyUI-H3-LipSync-Lab"
    h3_historical_lab = root_dir / "v2_runtime"
    lipforcing_mask_node = root_dir.parent / "ComfyUI-LipForcingMask"
    h3_core_model = h3_historical_lab / "model.py"
    h3_nodes_model = h3_historical_lab / "nodes_minimax_h3.py"
    exact_audio_lock_patch = (
        root_dir.parent
        / "artifacts"
        / "h3_custom_audio_5s_12_pairings"
        / "runtime_adapter"
        / "ComfyUI-H3-ExactAudioLock__init__.py.patched"
    )
    if modal.is_local():
        if not h3_lipsync_lab.is_dir():
            raise FileNotFoundError(f"H3 LipSync Lab checkout is missing: {h3_lipsync_lab}")
        if not h3_historical_lab.is_dir():
            raise FileNotFoundError(f"Pinned historical H3 lab checkout is missing: {h3_historical_lab}")
        if not lipforcing_mask_node.is_dir():
            raise FileNotFoundError(f"LipForcing mask node checkout is missing: {lipforcing_mask_node}")
        if not h3_core_model.is_file():
            raise FileNotFoundError(f"Patched H3 core model is missing: {h3_core_model}")
        if not h3_nodes_model.is_file():
            raise FileNotFoundError(f"H3 node source is missing: {h3_nodes_model}")
        h3_core_text = h3_core_model.read_text()
        if "minimax_h3_video_row_mask" not in h3_core_text:
            raise RuntimeError(
                "The local H3 core model does not expose the verified masked-baseline metadata seam: "
                f"{h3_core_model}"
            )
        if not exact_audio_lock_patch.is_file():
            raise FileNotFoundError(f"H3 exact-audio-lock compatibility patch is missing: {exact_audio_lock_patch}")
        # Stock ComfyUI v0.39.0 does not expose the LipForcing edit mask to the
        # H3 attention patch. Bake the reviewed local core file into the image
        # so the persistent service has the same mask propagation as the
        # historical working baseline runner.
        image = image.add_local_file(
            h3_core_model,
            f"{COMFYUI_ROOT}/comfy/ldm/minimax/model.py",
            copy=True,
        )
        image = image.add_local_file(
            h3_nodes_model,
            f"{COMFYUI_ROOT}/comfy_extras/nodes_minimax_h3.py",
            copy=True,
        )
        image = image.add_local_dir(
            h3_lipsync_lab,
            f"{COMFYUI_ROOT}/custom_nodes/ComfyUI-H3-LipSync-Lab",
            copy=True,
        )
        # The accepted baseline runner used this exact lab revision. Keep the
        # persistent service on the same coupling/trace implementation rather
        # than silently changing behavior with the moving local checkout.
        image = image.add_local_file(
            h3_historical_lab / "nodes.py",
            f"{COMFYUI_ROOT}/custom_nodes/ComfyUI-H3-LipSync-Lab/nodes.py",
            copy=True,
        )
        image = image.add_local_file(
            h3_historical_lab / "trace_core.py",
            f"{COMFYUI_ROOT}/custom_nodes/ComfyUI-H3-LipSync-Lab/trace_core.py",
            copy=True,
        )
        image = image.add_local_dir(
            lipforcing_mask_node,
            f"{COMFYUI_ROOT}/custom_nodes/ComfyUI-LipForcingMask",
            copy=True,
        )
        image = image.add_local_file(
            exact_audio_lock_patch,
            f"{COMFYUI_ROOT}/custom_nodes/ComfyUI-H3-ExactAudioLock/__init__.py",
            copy=True,
        )
        if H3_SCORE_BIAS_SERVICE:
            score_bias_impl = root_dir / "score_bias_multi_arm.py"
            if not score_bias_impl.is_file():
                raise FileNotFoundError(f"Score-bias implementation is missing: {score_bias_impl}")
            nodes_text = (h3_historical_lab / "nodes.py").read_text()
            head, tail = nodes_text.split("class _AudioVideoReferenceAttention:", 1)
            layout_line = "        layout = transformer_options.get(\"minimax_h3_layout\")"
            if layout_line not in tail:
                raise RuntimeError("Pinned H3 lab attention seam is missing")
            patched_tail = tail.replace(
                layout_line,
                "        from . import score_bias\n"
                "        full = score_bias.apply(full, q, k, v, base, transformer_options)\n\n"
                + layout_line,
                1,
            )
            generated_dir = Path(tempfile.mkdtemp(prefix="h3-score-bias-image-"))
            patched_nodes = generated_dir / "nodes.py"
            patched_nodes.write_text(
                head + "class _AudioVideoReferenceAttention:" + patched_tail
            )
            image = image.add_local_file(
                patched_nodes,
                f"{COMFYUI_ROOT}/custom_nodes/ComfyUI-H3-LipSync-Lab/nodes.py",
                copy=True,
            )
            image = image.add_local_file(
                score_bias_impl,
                f"{COMFYUI_ROOT}/custom_nodes/ComfyUI-H3-LipSync-Lab/score_bias.py",
                copy=True,
            )
    image = (
        image
        .run_commands(
            "git clone --depth 1 https://github.com/cvlab-kaist/LipForcing.git /root/LipForcing && "
            "cd /root/LipForcing && git fetch --depth 1 origin "
            "fc864771eb347ca3ccaaef9c0b583ff6ccc9f184 && "
            "git checkout --detach fc864771eb347ca3ccaaef9c0b583ff6ccc9f184"
        )
        .uv_pip_install(
            [
                "insightface==0.7.3",
                "kornia>=0.7.2,<1",
                "einops>=0.7,<1",
                "onnxruntime>=1.18",
            ]
        )
    )

if {"h3_reshot_vfx", "h3_viggle_remake"}.intersection(COMFY_PROFILES):
    image = image.add_local_dir(
        root_dir / "local_nodes" / "h3_retake_bridge",
        f"{COMFYUI_ROOT}/custom_nodes/h3_retake_bridge",
        copy=True,
    )

if {"h3_viggle_remake", "h3_viggle_h3studio", "h3_viggle_temporal"}.intersection(COMFY_PROFILES):
    # Reuse the workspace's pinned Viggle checkouts. The official node pack is
    # distributed inside the HF repository rather than as a lightweight Git
    # plugin, and the extended conditioning node is a local workspace fork.
    # Image construction happens locally, then the module is imported again
    # inside the build/runtime container. The source checkouts only exist on
    # the local side; the add_local_dir layers are already part of the image
    # by the time the remote import occurs.
    if modal.is_local():
        viggle_nodes = root_dir.parent / "Viggle-Remake" / "comfyui" / "ComfyUI-Viggle-Remake"
        viggle_extended = (
            root_dir.parent
            / "experiments"
            / "viggle_remake_extended_conditioning"
            / "custom_nodes"
            / "ComfyUI-Viggle-Remake-Extended"
        )
        for node_dir in (viggle_nodes, viggle_extended):
            if not node_dir.is_dir():
                raise FileNotFoundError(f"Viggle custom-node checkout is missing: {node_dir}")
        image = image.add_local_dir(
            viggle_nodes,
            f"{COMFYUI_ROOT}/custom_nodes/ComfyUI-Viggle-Remake",
            copy=True,
        )
        image = image.add_local_dir(
            viggle_extended,
            f"{COMFYUI_ROOT}/custom_nodes/ComfyUI-Viggle-Remake-Extended",
            copy=True,
        )

if "h3_viggle_temporal" in COMFY_PROFILES:
    # Use the checked-out MaskVid implementation that the hybrid workflow was
    # audited against. This keeps the Droz crop/mask/uncrop node contract tied
    # to the workflow instead of silently resolving a moving git revision.
    if modal.is_local():
        maskvid_nodes = root_dir.parent / "MaskVidExperiments"
        if not maskvid_nodes.is_dir():
            raise FileNotFoundError(f"MaskVid checkout is missing: {maskvid_nodes}")
        image = image.add_local_dir(
            maskvid_nodes,
            f"{COMFYUI_ROOT}/custom_nodes/MaskVidExperiments",
            copy=True,
        )

if "h3_viggle_h3studio" in COMFY_PROFILES:
    # This is the existing H3 Studio custom-node checkout in the workspace.
    # Copy it as-is; no adapter or local replacement node is introduced.
    # The module is imported again inside the image-build/runtime container;
    # only the local import has access to the workspace checkout.
    if modal.is_local():
        h3studio_nodes = root_dir.parent / "ComfyUI-H3Studio"
        if not h3studio_nodes.is_dir():
            raise FileNotFoundError(f"H3 Studio custom-node checkout is missing: {h3studio_nodes}")
        image = image.add_local_dir(
            h3studio_nodes,
            f"{COMFYUI_ROOT}/custom_nodes/ComfyUI-H3Studio",
            copy=True,
        )

if "reframe_h3" in COMFY_PROFILES:
    # ReFrameVideo's node pack is local to the workspace and intentionally has
    # no git install step. Keep it pinned to the checkout used by the editor.
    if modal.is_local():
        reframe_nodes = root_dir.parent / "ReFrameVideo" / "comfyui" / "ComfyUI-Reframe"
        if not reframe_nodes.is_dir():
            raise FileNotFoundError(f"ReFrameVideo custom-node checkout is missing: {reframe_nodes}")
        image = image.add_local_dir(
            reframe_nodes,
            f"{COMFYUI_ROOT}/custom_nodes/ComfyUI-Reframe",
            copy=True,
        )

if "meridian_geometry" in COMFY_PROFILES:
    # The geometry node and the API graph are the checked-out files that were
    # used for the Peter Parker test. Keep them in the image; the large model
    # and embedding files remain Volume-backed through models.py.
    if modal.is_local():
        meridian_root = root_dir.parent / "research" / "Meridian"
        meridian_workflow = root_dir.parent / "meridian_workflow_geometry_api.json"
        meridian_input = root_dir.parent / "prepared_inputs" / "peter_parker_first3s_360x640_73f.mp4"
        for path in (meridian_root, meridian_workflow, meridian_input):
            if not path.exists():
                raise FileNotFoundError(f"Meridian deployment asset is missing: {path}")
        image = image.add_local_dir(
            meridian_root,
            "/root/Meridian",
            copy=True,
        )
        image = image.add_local_dir(
            meridian_root / "comfyui",
            f"{COMFYUI_ROOT}/custom_nodes/Meridian",
            copy=True,
        )
        image = image.add_local_file(
            meridian_workflow,
            "/root/meridian_workflow_geometry_api.json",
            copy=True,
        )
        meridian_workflow_api = root_dir.parent / "meridian_workflow_api.json"
        meridian_future_inputs = root_dir.parent / "prepared_inputs" / "meridian_future"
        meridian_runner = root_dir / "scripts" / "run_meridian_sequence.py"
        for path in (meridian_workflow_api, meridian_future_inputs, meridian_runner):
            if not path.exists():
                raise FileNotFoundError(f"Meridian sequence asset is missing: {path}")
        image = image.add_local_file(
            meridian_input,
            "/root/meridian_inputs/peter_parker_first3s_360x640_73f.mp4",
            copy=True,
        )
        image = image.add_local_dir(
            meridian_future_inputs,
            "/root/meridian_inputs/meridian_future",
            copy=True,
        )
        image = image.add_local_file(
            meridian_workflow_api,
            "/root/meridian_workflow_api.json",
            copy=True,
        )
        image = image.add_local_file(
            meridian_runner,
            "/root/run_meridian_sequence.py",
            copy=True,
        )

    # VGGT-Omega is intentionally not shipped by the Meridian repository. Its
    # code is pinned in the image; its gated checkpoint is snapshot_downloaded
    # into /cache/vggt-omega/checkpoints by the selected model profile.
    image = image.uv_pip_install(
        [
            "numpy==1.26.4",
            "scipy==1.14.1",
            "einops",
            "opencv-python-headless",
            "peft==0.18.0",
            "safetensors>=0.7",
        ]
    )
    image = image.uv_pip_install(
        "git+https://github.com/huggingface/diffusers@d6726f3",
        extra_options="--no-deps",
    )
    image = image.run_commands(
        "git clone --depth 1 https://github.com/facebookresearch/vggt-omega.git /root/vggt-omega && "
        "cd /root/vggt-omega && git checkout 48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6 && "
        "uv pip install --system --no-deps ."
    )
    image = image.run_function(stage_meridian_assets, volumes={"/cache": vol})

# Bake in the reverse-proxy fix so workflow save works behind Modal's edge
# proxy, independent of user plugin config (see vendor_nodes/reverse_proxy_fix).
#nodes_dir = str(get_comfyui_path() / "custom_nodes") # may need to mount volume
#image = image.add_local_dir(
#    root_dir / "vendor_nodes" / "reverse_proxy_fix",
#    "/root/comfy/ComfyUI/custom_nodes/reverse_proxy_fix",
#    copy=True,
#)

# install missing/additional dependencies or override broken one with a compatible version
def install_wheels():
    import torch, subprocess, sys
    ver = ".".join(torch.__version__.split(".")[:2])
    # flash-attn
    url = f"https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.0/flash_attn-2.8.3+cu130torch{ver}-cp{sys.version_info.major}{sys.version_info.minor}-cp{sys.version_info.major}{sys.version_info.minor}-linux_x86_64.whl"
    subprocess.check_call([sys.executable, "-m", "uv", "pip", "install", "--no-deps", url])
    # nunchaku
    url = f"https://github.com/nunchaku-tech/nunchaku/releases/download/v1.2.1/nunchaku-1.2.1+cu13.0torch{ver}-cp{sys.version_info.major}{sys.version_info.minor}-cp{sys.version_info.major}{sys.version_info.minor}-linux_x86_64.whl"
    subprocess.check_call([sys.executable, "-m", "uv", "pip", "install", "--no-deps", url])


if not SGLANG_PROFILE:
    image = (
        image
        # Detect pytorch version and install prebuilt wheels inside the container
        .run_function(install_wheels) #, gpu=GPU_MODEL
        .uv_pip_install("sageattention", extra_options="--no-build-isolation --extra-index-url https://comfy-org.github.io/wheels") # ~=2.2.0
        .uv_pip_install("sageattn3", extra_options="--no-build-isolation --extra-index-url https://comfy-org.github.io/wheels")
        #.uv_pip_install("flash-attn", extra_options="--no-build-isolation") # need to build with nvcc
        .uv_pip_install("flash-attn-3", extra_options="--no-build-isolation --extra-index-url https://download.pytorch.org/whl/cu130")
        # Also install the latest ultralytics, in case a custom node installed an old version with exploitable bugs.
        .uv_pip_install(["flash-attn-4[cu13]", "ultralytics"], extra_options="--no-build-isolation --extra-index-url https://download.pytorch.org/whl/cu130", pre=True) # use dependencies
        .uv_pip_install("llama-cpp-python[server]", extra_options="--no-build-isolation --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu130", pre=True) # use dependencies
        .uv_pip_install(["https://huggingface.co/pseudobacon/SpargeAttn/resolve/main/spas_sage_attn-0.1.0%2Bcu130torch2.11.0andhigher-cp39-abi3-linux_x86_64.whl", "https://huggingface.co/Kijai/PrecompiledWheels/resolve/main/sparse_sageattn-0.1.0-py3-none-any.whl"], extra_options="--no-build-isolation ", pre=True) # SpargeAttn
        .uv_pip_install("tokenizers>=0.23.1", extra_options="--only-binary=tokenizers --no-deps", pre=True)
        #.uv_pip_install("tokenizers~=0.19.1", extra_options="--only-binary=tokenizers --no-deps", pre=True) # needed for transformers<4.43
        #.uv_pip_install("transformers~=4.42.4") # extra_options="--no-deps --no-build-isolation" # Fix KeyError: 'default' issue on bytedance Lance
        #.uv_pip_install("peft~=0.10.0") # compatible peft version for transformers 4.40–4.42
        .uv_pip_install("aiohttp==3.14.1") # Making sure we don't use a buggy aiohttp that could cause websocket to disconnect
        .uv_pip_install(H3_TORCH_PACKAGES, extra_options="--extra-index-url https://download.pytorch.org/whl/cu130") # Restore the validated H3 stack after optional wheels
    )
else:
    image = image.run_commands(
        "uv pip show torch sglang torchao && "
        "python -c 'import torch; assert torch.__version__.startswith(\"2.14.1\"), torch.__version__'",
        volumes={"/cache": vol},
    )

private_assets_path = root_dir / "private_assets.py"
if private_assets_path.is_file():
    image = image.add_local_python_source("private_assets", copy=True)

# Model files are normally populated explicitly with
# ``scripts/populate_ref2va_volume.py``. Keep the legacy build-time downloader
# available for other profiles, but allow a deployment to consume an already
# populated Volume without downloading weights during image construction.
image = image.env(
    {
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "HF_XET_HIGH_PERFORMANCE": "1",
        "COMFY_PROFILES": ",".join(COMFY_PROFILES),
    }
)
if DOWNLOAD_MODELS:
    image = image.run_function(download_all, volumes={"/cache": vol}, secrets=get_secrets())
else:
    print("Skipping build-time model downloads; expecting a pre-populated Modal Volume.")

# Disable ultralytics' Anonymized Google Analytics
if not SGLANG_PROFILE:
    image = image.run_commands(["yolo settings sync=False", "uv pip show torch"])
else:
    image = image.run_commands("uv pip show torch sglang torchao")

# Testing for vulnerability on custom nodes
nodes_dir = str(COMFYUI_ROOT / "custom_nodes")
if os.getenv("MODAL_SKIP_BANDIT", "false").lower() not in ("true", "1", "yes", "on"):
    image = image.run_commands(
        f"python -m venv /tmp/temp_venv && "
        f"/tmp/temp_venv/bin/pip install bandit[toml] && "
        f"/tmp/temp_venv/bin/bandit -r {nodes_dir} -n 3 --severity-level=high || true "
        f"; rm -rf /tmp/temp_venv || true",
        volumes={"/cache": vol},
    )
else:
    print("Skipping Bandit build scan for this deployment.")

# copy custom nodes to base_dir
#import shutil
#print("Copying custom_nodes structure...")
#shutil.copytree(COMFYUI_ROOT / "custom_nodes", base_dir / "custom_nodes", symlinks=True, ignore_dangling_symlinks=True, dirs_exist_ok=True)

def wait_for_port(port: int, timeout: int = 60):
    """Block until the port is accepting connections."""
    import time
    import socket
    
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return  # port is open — ComfyUI is ready
        except OSError:
            time.sleep(0.5)
    print(f"WARNING: ComfyUI didn't became ready on port {port} after {timeout} seconds!")
    #raise TimeoutError(f"ComfyUI didn't became ready on port {port} after {timeout} seconds!")


with image.imports():
    import psutil
    import asyncio
    import httpx
    import websockets
    from fastapi import Request, WebSocket, HTTPException, status
    from fastapi.responses import StreamingResponse, JSONResponse, Response
    #from fastapi.middleware.gzip import GZipMiddleware
    from starlette.websockets import WebSocketState, WebSocketDisconnect
    from starlette_compress import CompressMiddleware
    from websockets.exceptions import ConnectionClosedError, ConnectionClosed
    from websockets.asyncio.client import connect as ws_connect
    from contextlib import asynccontextmanager

from fastapi import FastAPI

web_app = FastAPI()
try:
    from starlette_compress import CompressMiddleware  # safe: only runs inside container
    
    # Enable automatic compression
    web_app.add_middleware(
        #GZipMiddleware, 
        #compresslevel=5,     # Balance between speed (1) and size reduction (9)
        CompressMiddleware, # All-in-One compression middleware (Zstd, Brotli, and Gzip)
        zstd_level=10,        # Standard Zstd compression level (1-19)
        brotli_quality=6,   # Brotli: 0 to 11
        gzip_level=5,        # Gzip: 1 to 9
        minimum_size=1000,  # Bytes: skip small payloads to protect CPU overhead
    )
except ImportError:
    pass  # starlette_compress not installed locally; middleware skipped


app = modal.App(
    name=APP_NAME,
    image=image, 
    secrets=[
        modal.Secret.from_dict(
            {
                "MODAL_GPU": str(GPU_MODEL),
                "MODAL_MAXTIME": str(MAXTIME),
                "MODAL_IDLETIME": str(IDLETIME),
                "MODAL_WAITTIME": str(WAITTIME),
                "MODAL_MAXSTARTTIME": str(MAXSTARTTIME),
                "MODAL_APP_NAME": str(APP_NAME),
                "COMFY_VER": str(COMFY_VER),
                "COMFYGPU_ARGS": str(COMFYGPU_ARGS),
                "COMFYMIX_ARGS": str(COMFYMIX_ARGS),
                "JOBS_CUTOFFTIME": str(JOBS_CUTOFFTIME),
                "H3_SCORE_BIAS_SERVICE": "1" if H3_SCORE_BIAS_SERVICE else "0",
                "H3_SCORE_BIAS_ACTIVE": "1" if H3_SCORE_BIAS_ACTIVE else "0",
                "H3_GENERATION_FPS": str(H3_GENERATION_FPS),
            }
        ),
    ]
)


def deployed_app_name() -> str:
    """Resolve the deployed app name inside Modal containers."""
    return os.getenv("MODAL_APP_NAME") or app.name


shared_dict = modal.Dict.from_name(app.name, create_if_missing=True)
jobs_dict = modal.Dict.from_name(app.name+"_jobs", create_if_missing=True)
# Reset the contents when redeployed, but doing it here will cleared it during spin up!
#shared_dict.clear()
num_prompts = 0

uiport = 8188


from enum import IntEnum, auto

class LogsType(IntEnum):
    ERROR = auto()  # Starts at 1 by default
    WARNING = auto()  # 2
    INFO = auto()  # 3
    DEBUG = auto()   # 4
    VERBOSE = auto()   # 5
    
async def send_logs_msg(websocket: WebSocket, msg: str, logs_type: LogsType = 0):
    import json
    from datetime import datetime
    
    if websocket.client_state != WebSocketState.DISCONNECTED:
        prefixtype = ""
        match logs_type:
            case LogsType.ERROR:
                prefixtype = "\u001b[1m\u001b[31m[ERROR]\u001b[0m "
            case LogsType.WARNING:
                prefixtype = "\u001b[1m\u001b[33m[WARNING]\u001b[0m "
            case LogsType.INFO:
                prefixtype = "\033[32m[INFO]\033[0m "
                
        msg = f"\n{prefixtype}{msg}"
        data = {"type": "logs","data": {"entries": [{"t": datetime.utcnow().isoformat(),"m": msg}],"size": None}}
        await websocket.send_text(json.dumps(data))

async def fix_gpu_active_count():
    # Fix active count, in the case where the GPU container got SIGKILLed (which couldn't reached @modal.exit stage)
    GpuClass = modal.Cls.from_name(deployed_app_name(), "ComfyGPU")
    stats = await GpuClass().ui.get_current_stats.aio()
    active_count = stats.num_total_runners
    await shared_dict.put.aio("active", active_count)
    print(f"Detected Active GPU instance(s): {active_count}")
    # if there is no active GPU instance, inqueue should be 0 too
    if active_count == 0:
        await shared_dict.put.aio("inqueue", 0)
    
async def get_remote_url(class_name: str) -> str:
    remote_cls = modal.Cls.from_name(deployed_app_name(), class_name)
    url = await remote_cls().ui.get_web_url.aio()
    return url

async def do_vol_commit(class_name: str):
    # Dynamically look up the class from the other deployed app
    TargetCls = modal.Cls.from_name(deployed_app_name(), class_name)

    active_count = await shared_dict.get.aio("active", 0)
    if active_count > 0:
        try:
            print(f"Commiting Volume changes on {class_name} instance.")
            # Instantiate and await the method remotely (.remote.aio())
            remote_instance = TargetCls()
            await remote_instance.vol_commit.remote.aio()
        except Exception as e:
            print(f"do_vol_commit Throw: {e!r}")

async def wait_websocket_ready():
    import time
    
    print("Waiting for Internal websocket to be Ready...")
    deadline = time.time() + MAXSTARTTIME
    while time.time() < deadline:
        try:
            ws_ready = await shared_dict.get.aio("ws_ready", False)
            if ws_ready:
                #print(f"Internal websocket is Ready!")
                break # websocket is connected to GPU instance
            #print(f"Wait: Time = {time.time()}, (active:{active_count}, ready:{ws_ready}, host: {ws_host})")
        except Exception as e:
            print(f"Waiting websocket Throw: {e!r}")
        
        await asyncio.sleep(0.1)
    else:
        print("Internal Websocket Timeout!") # raise TimeoutError("Internal Websocket Timeout!")

async def forward_httpx(url: str, request: Request, try_json: bool = False, timeout: int = 120, new_body: bytes = b'', show_logs: bool = False):
    # Strip Host from headers to prevent loopback
    headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in (
            "host",
            "content-length",
            "x-forwarded-proto",
            "x-forwarded-for",
            "x-forwarded-host",
            "x-forwarded-port",
        )
    }
    # Enforce using only encoding that will be automatically decoded (ie. gzip/deflate/br) by request
    #headers["accept-encoding"] = "gzip, deflate" # , br # "identity;q=1, *;q=0" 
    # Use original range header (for partial streaming) if exist
    #if range_header := request.headers.get("range"):
    #    headers["Range"] = range_header
        
    # Load the full content into memory instead of streaming in chunk with request.stream()
    try:
        body = await request.body()
    except Exception as e:
        print(f"Request Body Throw: {e!r}")
        
    if new_body:
        body = new_body
    
    # Forward to remote ComfyUI
    async def make_stream():
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream(
                    method=request.method,
                    url=f"{url}{request.url.path}",
                    params=request.query_params,
                    headers=headers,
                    content=body,
                    #stream=True,
                    #extensions={"decode_content": False}, 
                ) as resp:
                    # Yield metadata as first item, then chunks
                    yield resp
                    async for chunk in resp.aiter_bytes(chunk_size=65536):
                        #if show_logs:
                        #    print(f"[{request.method}:{request.url.path}?{request.query_params}({len(chunk)})]: >..> {chunk} <..<")
                        yield chunk
        except httpx.TimeoutException:
            # Return 504 when the upstream server fails to reply within the timeout period
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="The upstream server took too long to respond."
            )
        except httpx.HTTPStatusError as exc:
            # Handle other forwarding status errors
            raise HTTPException(
                status_code=exc.response.status_code,
                detail="Upstream server error occurred."
            )

    gen = make_stream()

    # First yield is the response object with headers/status
    resp = await anext(gen) # await gen.__anext__()
    
    # Filter hop-by-hop headers that must not be forwarded
    HOP_BY_HOP = {
        "transfer-encoding", "connection", "keep-alive",
        "proxy-authenticate", "proxy-authorization",
        "te", "trailers", "upgrade",
        "content-encoding",  # httpx already decoded it
        # CORS — let your proxy set its own
        #"access-control-allow-origin",
        #"access-control-allow-credentials", # FIXME: credentials need to be False when origin='*'?
        #"access-control-allow-headers",
        #"access-control-allow-methods",
        #"access-control-expose-headers",
        # vendor-specific
        #"alt-svc",               # HTTP/3 hint, irrelevant for proxied response
        "modal-function-call-id", # upstream vendor header, not for client (can cause image not to shows up)
    }
    filtered_headers = {
        k: v for k, v in resp.headers.items()
        if k.lower() not in HOP_BY_HOP
    }

    is_chunked = resp.headers.get("transfer-encoding", "").lower() == "chunked"
    is_json = "application/json" in resp.headers.get("content-type", "")
    is_empty = int(resp.headers.get("content-length", "-1")) == 0

    # Stream only non-JSON chunked responses (SSE, binary, etc.)
    if is_chunked and not is_json and not try_json and not is_empty: # or (resp.status_code==206 and not resp.headers.get("content-length", "")):
        if show_logs:
            print(f"[{request.method}:{request.url.path}?{request.query_params}]: {request.headers} >> {body} ==> [[{resp.status_code}]] =>> {resp.headers} >>>> ")
        # Remaining yields are byte chunks — client/stream stays open
        new_resp = StreamingResponse(
            gen,  # continues from where we left off
            status_code=resp.status_code,
            headers=filtered_headers,
            media_type=resp.headers.get("content-type"),
        )
    else:
        # Safe to buffer small/complete responses
        content = await resp.aread()
        # Close the generator cleanly
        await gen.aclose()
        if show_logs:
            print(f"[{request.method}:{request.url.path}?{request.query_params}({len(content)})]: {request.headers} >> {body} ==> [[{resp.status_code}]] =>> {resp.headers} >>> {content} <<<")
        new_resp = Response(
            content=content,
            status_code=resp.status_code,
            headers=filtered_headers,
            media_type=resp.headers.get("content-type"),
        )
        if try_json:
            import json
            if content:
                try:
                    # NOTE: resp.content might be zstd compressed (depends on resp.headers["content-encoding"]), thus resp.json() might failed without explicitly decompressing the content first
                    #import zstandard as zstd
                    #dctx = zstd.ZstdDecompressor()
                    #decompressed = dctx.decompress(resp.content)

                    new_resp = JSONResponse(content=json.loads(content), status_code=resp.status_code) # JSONResponse(json.loads(new_resp.body), status_code=new_resp.status_code)
                except Exception as e: # (json.JSONDecodeError, UnicodeDecodeError):
                    print(f"[{request.method}:{request.url.path}({len(content)})] Throw: {e!r} => {resp.headers} ==> {resp}")
            #else:
            #    new_resp = JSONResponse(content={}, status_code=resp.status_code)
        
    return new_resp
    

@web_app.post("/prompt")
@web_app.post("/api/prompt")
async def proxy_prompt(request: Request):
    global num_prompts
    url = await get_remote_url("ComfyGPU")

    pending_prompt = await shared_dict.get.aio("pending_prompt", 0)
    await shared_dict.put.aio("pending_prompt", pending_prompt + 1)
    num_prompts += 1
    #print(f"Increasing Pending Prompt to: {pending_prompt + 1}")

    # spin-up GPU instance
    active_count = await shared_dict.get.aio("active", 0)
    if active_count == 0:
        print("Spinning Up GPU instance...")
        async with httpx.AsyncClient(timeout=MAXSTARTTIME) as client:
            await client.get(url)
            # Testing for pending_prompt value as spinning up GPU instance could reset the shared_dict
            #pending_prompt = await shared_dict.get.aio("pending_prompt", 0)
            #print(f"Rechecked pending_prompt: {pending_prompt}")

    # TODO: ws_host, ws_ready, inqueue, pending_prompt, and internal sid should be created per EndUser's sid/clientId/client_id (ie. ws_ready[client_id])
    # wait until websocket is connected to GPU instance
    print("Waiting for GPU websocket to be Ready...")
    import time
    sid = ""
    deadline = time.time() + MAXSTARTTIME
    while time.time() < deadline:
        try:
            #shared_dict.hydrate()
            active_count = await shared_dict.get.aio("active", 0)
            sid = await shared_dict.get.aio("sid", "")
            ws_ready = await shared_dict.get.aio("ws_ready", False)
            ws_host  = await shared_dict.get.aio("ws_host", "127.0.")
            if active_count>0 and sid and ws_ready and not ws_host.startswith("127.0."):
                print(f"GPU websocket is Ready! (Active:{active_count}, Ready:{ws_ready}, Host: {ws_host})")
                break # websocket is connected to GPU instance
            #print(f"Wait: Time = {time.time()}, (active:{active_count}, ready:{ws_ready}, host: {ws_host})")
        except Exception as e:
            print(f"Waiting GPU Throw: {e!r}")
        
        await asyncio.sleep(0.1)
    else:
        print("GPU instance Timeout!")

    # Replace client_id content with the new sid, because sometimes the progressbar didn't shows up
    body = await request.body()
    import json
    try:
        bodyobj = json.loads(body)
        oldid = bodyobj.get("client_id", "")
        if oldid and sid:
            print(f"Replacing client_id: {oldid} ==> {sid}")
            bodyobj["client_id"] = sid
        body = json.dumps(bodyobj).encode('utf-8')
    except Exception as e:
        print(f"[{request.method}:{request.url.path}] Body JSON Throw: {e!r}")
        
    # Forward request
    try:
        print(f"Forwarding {request.method}:{request.url.path} to GPU instance...")
        new_resp = await forward_httpx(url, request, True, new_body=body)
    except Exception as e:
        print(f"[{request.method}:{request.url.path}?{request.query_params}] Throw: {e!r}")
        if isinstance(e, httpx.ConnectError):
            detail = "Could not connect to GPU instance."
        elif isinstance(e, httpx.TimeoutException):
            detail = "GPU instance timed out."
        else:
            detail = "Internal error while forwarding request to GPU instance."
        new_resp = JSONResponse(content={"detail": detail}, status_code=status.HTTP_500_INTERNAL_SERVER_ERROR)
    
    # NOTE: If the input got preempted/interrupted midway, pending_prompt might not get decreased!
    pending_prompt = await shared_dict.get.aio("pending_prompt", 0)
    if pending_prompt > 0:
        await shared_dict.put.aio("pending_prompt", pending_prompt - 1)
        #print(f"Decreasing Pending Prompt to: {pending_prompt - 1}")
    num_prompts -= 1
    
    return new_resp

@web_app.get("/prompt")
@web_app.get("/api/prompt")
@web_app.get("/queue")
@web_app.get("/api/queue")
@web_app.post("/queue")
@web_app.post("/api/queue")
async def proxy_queue(request: Request):
    url = f"http://127.0.0.1:{uiport}"
    active_count = await shared_dict.get.aio("active", 0)
    if active_count > 0:
        url = await get_remote_url("ComfyGPU")

    # wait until internal websocket is connected and ready
    await wait_websocket_ready()
    
    # Forward request
    new_resp = await forward_httpx(url, request, True, show_logs=True)
 
    return new_resp

@web_app.post("/api/v2/manager{path:path}") 
@web_app.get("/object_info{path:path}")
@web_app.get("/api/object_info{path:path}")
async def proxy_object(request: Request, path: str):
    url = f"http://127.0.0.1:{uiport}"
    active_count = await shared_dict.get.aio("active", 0)
    if active_count > 0:
        url = await get_remote_url("ComfyGPU")

    # wait until internal websocket is connected and ready
    #await wait_websocket_ready()
    
    # Forward request
    new_resp = await forward_httpx(url, request, True, show_logs=True)
 
    return new_resp

#@web_app.get("/system_stats")
#@web_app.get("/api/system_stats")
@web_app.post("/free")
@web_app.post("/interrupt")
@web_app.post("/api/interrupt")
async def proxy_interrupt(request: Request):
    url = f"http://127.0.0.1:{uiport}"
    active_count = await shared_dict.get.aio("active", 0)
    if active_count > 0:
        url = await get_remote_url("ComfyGPU")

    # wait until internal websocket is connected and ready
    await wait_websocket_ready()
    
    # Forward request
    new_resp = await forward_httpx(url, request, True, show_logs=True)
 
    return new_resp

# Proxy history API routes
@web_app.get("/history{path:path}")
@web_app.post("/history{path:path}")
@web_app.get("/api/history{path:path}")
@web_app.post("/api/history{path:path}")
async def proxy_history(request: Request, path: str):
    url = f"http://127.0.0.1:{uiport}"
    active_count = await shared_dict.get.aio("active", 0)
    if active_count > 0:
        url = await get_remote_url("ComfyGPU")

    body = await request.body()
    bodyobj = {}
    import json
    try:
        bodyobj = json.loads(body)
    except Exception as e:
        print(f"[{request.method}:{request.url.path}] Body JSON Throw: {e!r}")

    # Forward request
    new_resp = await forward_httpx(url, request, True, new_body=body, show_logs=True)

    # TODO: get all history (similar to /api/jobs ?)
    max_items = int(request.query_params.get("max_items", 200))
    offset = int(request.query_params.get("offset", -1))

    # get the job from cache if not found
    if (new_resp.status_code == 404 or not new_resp.body) and request.method=="GET" and path.startswith("/") and len(path)>1:
        job_id = path[1:]
        job = await jobs_dict.get.aio(str(job_id), None)
        if job:
            new_resp = JSONResponse(content=job)
            
    # Clear/delete cached history too
    elif new_resp.status_code == 200 and request.method=="POST":
        if bodyobj.get("clear", False):
            print("Clearing All completed jobs!")
            await jobs_dict.clear.aio()
        if "delete" in bodyobj:
            to_delete = bodyobj["delete"]
            for id_to_delete in to_delete:
                await jobs_dict.pop.aio(str(id_to_delete), None)
    
    return new_resp

@web_app.get("/api/jobs{path:path}")
async def proxy_jobs(request: Request, path: str):
    import json
    import time
    
    url = f"http://127.0.0.1:{uiport}"
    active_count = await shared_dict.get.aio("active", 0)
    if active_count > 0:
        url = await get_remote_url("ComfyGPU")

    # wait until internal websocket is connected and ready
    #await wait_websocket_ready()
    
    # Forward request
    new_resp = await forward_httpx(url, request, True)

    # get the job from cache if not found
    if new_resp.status_code == 404 and path.startswith("/") and len(path)>1:
        job_id = path[1:]
        job = await jobs_dict.get.aio(str(job_id), None)
        if job:
            new_resp = JSONResponse(content=job)
    else:
        # cache completed jobs to be persistent across sessions
        params = request.query_params.get("status", "")
        sort_by = request.query_params.get('sort_by', 'created_at').lower()
        sort_order = request.query_params.get('sort_order', 'desc').lower()

        if params and "completed" in params:
            try:
                respobj = json.loads(new_resp.body)
                # update jobs_dict with new jobs
                jobs = respobj.get("jobs", [])
                pagination = respobj.get("pagination", {})
                if jobs:
                    await asyncio.gather(*[
                        jobs_dict.put.aio(str(item["id"]), item)  # skip_if_exists=True
                        for item in jobs
                    ])
                # current time in milliseconds (create_time is in ms)
                cutoff = time.time() * 1000 - (JOBS_CUTOFFTIME * 1000)
                # retrieve the full jobs (filter out old jobs when needed)
                jobs = [v async for _, v in jobs_dict.items.aio() if JOBS_CUTOFFTIME < 0 or v.get("create_time", 0) >= cutoff]
    
                # update pagination
                if pagination:
                    jobs_count = len(jobs)
                    page_offset = int(pagination.get("offset", 0))
                    page_limit = int(pagination.get("limit", 200)) # limit is optional, but we should cap it.
                    pagination["has_more"] = (page_offset+page_limit < jobs_count)
                    if jobs_count > page_limit:
                        jobs_count = page_limit
                    pagination["total"] = jobs_count
                    # sort jobs by sort_by(ie. create_time) in sort_order(ie. desc) order
                    jobs.sort(key=lambda x: x.get(sort_by, 0), reverse=(sort_order=="desc"))
                    # only retrieve jobs up to limit from offset
                    jobs = jobs[page_offset:page_offset + page_limit]
                    # update response's pagination
                    pagination["limit"] = page_limit
                    respobj["pagination"] = pagination
                
                # update response' jobs
                respobj["jobs"] = jobs
    
                # construct new response
                new_body = json.dumps(respobj).encode("utf-8")
            
                # update headers with correct content-length
                headers = dict(new_resp.headers)
                headers["content-length"] = str(len(new_body))
            
                new_resp = Response(
                    content=new_body,
                    status_code=new_resp.status_code,
                    headers=headers,
                    media_type=new_resp.media_type,
                )
            except Exception as e:
                print(f"[{request.method}:{request.url.path}] Body JSON Throw: {e!r}")

    return new_resp

@web_app.get("/view")
@web_app.get("/viewvideo")
@web_app.get("/api/view")
@web_app.get("/api/viewvideo")
async def proxy_view(request: Request):
    url = f"http://127.0.0.1:{uiport}"
    active_count = await shared_dict.get.aio("active", 0)
    if active_count > 0:
        url = await get_remote_url("ComfyGPU")

    # wait until internal websocket is connected and ready
    #await wait_websocket_ready()
    
    # Forward request
    new_resp = await forward_httpx(url, request, False) #stream=True 

    # Making sure the content is downloadable
    #headers = {} # dict(new_resp.headers)
    ##headers.pop("transfer-encoding", None)  # avoid conflict with content-length
    #for key in ("content-disposition", "content-range", "accept-ranges", "content-length", "etag", "cache-control", "last-modified", "transfer-encoding"):
    #    if val := new_resp.headers.get(key):
    #        headers[key] = val
    #    
    #new_resp = Response(
    #        content=new_resp.body,
    #        media_type=new_resp.media_type,
    #        status_code=new_resp.status_code,
    #        headers=headers,
    #)
    return new_resp

# Proxy Logs API routes
@web_app.patch("/internal/logs{path:path}")
@web_app.get("/internal/logs{path:path}")
async def proxy_logs(request: Request, path: str):
    url = f"http://127.0.0.1:{uiport}"
    active_count = await shared_dict.get.aio("active", 0)
    if active_count > 0:
        url = await get_remote_url("ComfyGPU")

    # wait until internal websocket is connected and ready
    await wait_websocket_ready()

    # store logs subscribe enabled state
    body = await request.body()
    import json
    if path == "/subscribe" and request.method == "PATCH":
        try:
            bodyobj = json.loads(body)
            value = bodyobj.get("enabled", "false")
            logs_enabled = value if isinstance(value, bool) else value.lower() == "true"
            await shared_dict.put.aio("logs_enabled", logs_enabled)
        except Exception as e:
            print(f"[{request.method}:{request.url.path}] Body JSON Throw: {e!r}")

    # Forward request
    new_resp = await forward_httpx(url, request, True, new_body=body)
 
    return new_resp

# Proxy Crystools API routes
@web_app.patch("/api/crystools{path:path}")
@web_app.get("/api/crystools{path:path}")
async def proxy_crystools(request: Request, path: str):
    url = f"http://127.0.0.1:{uiport}"
    active_count = await shared_dict.get.aio("active", 0)
    if active_count > 0:
        url = await get_remote_url("ComfyGPU")

    # wait until internal websocket is connected and ready
    await wait_websocket_ready()

    # Forward request
    new_resp = await forward_httpx(url, request, True, show_logs=True)

    # Check and tamper GPU info with fake GPUs
    # NOTE: Trying to access faked GPU will get status_code=400 (ie. PATCH /api/crystools/monitor/GPU/0 -> 400 Bad Request)
    try:
        # NOTE: StreamingResponse doesn't have body and can throw exception here!
        body = new_resp.body
    except Exception as e:
        print(f"NoBody Throw: {e!r}")
        
    import json
    if path == "/monitor/GPU" and request.method == "GET":
        #await shared_dict.put.aio("crystools_enabled", True)
        #fakeGPUs = b'[{"index": 0, "name": "NVIDIA L4"}]'
        #gpus = json.loads(fakeGPUs)
        #duplicated = [{"index": i, "name": gpus[0]["name"]} for i in range(GPU_COUNT)]
        duplicated = [{"index": i, "name": f"NVIDIA {GPU_NAME}"} for i in range(GPU_COUNT)]
        fakeGPUs = json.dumps(duplicated).encode('utf-8')
        try:
            bodyobj = json.loads(body)
            # If no GPU detected
            if not bodyobj or not bodyobj[0]:
                print(f"Faking to have {GPU_COUNT}x NVIDIA {GPU_NAME} GPU!")
                body = fakeGPUs
        except Exception as e:
            print(f"[{request.method}:{request.url.path}] Body JSON Throw: {e!r}")
            if not body:
                print(f"Faking (e) to have {GPU_COUNT}x NVIDIA {GPU_NAME} GPU!")
                body = fakeGPUs

    headers = dict(new_resp.headers)
    headers.pop("transfer-encoding", None)  # avoid conflict with content-length

    new_resp = Response(
            content=body, # content-length will be set if "transfer-encoding: chunked" is not present.
            media_type=new_resp.media_type,
            status_code=new_resp.status_code,
            headers=headers,
    )
    return new_resp 

# Proxy other API routes
@web_app.get("/api/{path:path}")
@web_app.get("/internal/{path:path}")
async def proxy_api(request: Request, path: str):
    url = f"http://127.0.0.1:{uiport}"
    active_count = await shared_dict.get.aio("active", 0)
    if active_count > 0:
        url = await get_remote_url("ComfyGPU")

    # Forward request
    new_resp = await forward_httpx(url, request, True)
 
    return new_resp

# Proxy websocket
@web_app.websocket("/ws")
async def proxy_websocket(websocket: WebSocket): # (websocket: WebSocket, request: Request)
    await websocket.accept()

    import json
    import time
    from websockets.connection import State 
    
    # Strip Host from headers to prevent loopback
    headers = {
        k: v for k, v in websocket.headers.items()
        if k.lower() not in (
            "host",
            "content-length",
            "accept-encoding",   # not applicable to websockets
            "x-forwarded-proto",
            "x-forwarded-for",
            "x-forwarded-host",
            "x-forwarded-port",
        )
    }
    # Enforce using only encoding that will be automatically decoded (ie. gzip/deflate/br) by request
    #headers["accept-encoding"] = "deflate" #gzip, br, # "identity;q=1, *;q=0"

    # Get query parameters as an ImmutableMultiDict
    query_params = dict(websocket.query_params)
    params = ""
    if query_params:
        params = f"?{'&'.join([f'{k}={v}' for k, v in query_params.items()])}"

    # Use existing clientId (including from CPU instance) when available
    sid = await shared_dict.get.aio("sid", "")
    if sid and not params: 
        params = f"?clientId={sid}"
        
    # We should only exit the function when connection to client lost
    while True:
        # Use active GPU instance when available, otherwise use localhost (CPU)
        uri = f"ws://127.0.0.1:{uiport}/ws"
        #shared_dict.hydrate()
        active_count = await shared_dict.get.aio("active", 0)
        inqueue_count = await shared_dict.get.aio("inqueue", 0)
        pending_prompt = await shared_dict.get.aio("pending_prompt", 0)
        print(f"Active = {active_count}, InQueue = {inqueue_count}, PendingPrompt = {pending_prompt}")
        if active_count > 0 and (inqueue_count>0 or pending_prompt>0):
            url = await get_remote_url("ComfyGPU")
            from urllib.parse import urlparse, urlunparse
            scheme_map = {"http": "ws", "https": "wss"}
            parsed = urlparse(url)
            if parsed.scheme in scheme_map:
                # Create a new URL object with the updated scheme
                new_parsed = parsed._replace(scheme=scheme_map[parsed.scheme])
                url = urlunparse(new_parsed)
            uri = f"{url}/ws"
        uri = f"{uri}{params}"

        # Send a message to Enduser's websocket
        await send_logs_msg(websocket, f"Connecting to {uri} ...\n", LogsType.INFO)

        try:
            print(f"CONNECTing to {uri}")
            print(f"Headers: {headers}")
            async with websockets.connect(
                uri,
                additional_headers=headers, 
                #compression="deflate",  # this is the only valid option (and it's the default)
                open_timeout=MAXSTARTTIME,  # handshake timeout (seconds)
                close_timeout=10,           # graceful close timeout
                ping_interval=15,           # send pings every N seconds
                ping_timeout=20,            # wait N seconds for pong before closing
            ) as comfy_ws:
                dc_time = 0
                
                async def client_to_comfy():
                    try:
                        async for message in websocket.iter_bytes():
                            #if isinstance(message, str) and message.startswith("{"):
                            #    msgobj = json.loads(message)
                            print(f"client_to_comfy: {message}")
                            if message is not None:
                                await comfy_ws.send(message)
                    except Exception as e:
                        print(f"client_to_comfy Throw: {e!r}")
                        # Update "active" with the actual number
                        await fix_gpu_active_count()
                    finally:
                        # Close internal connection when there are no more messages
                        #print("Internal websocket is Not Ready!")
                        #await shared_dict.put.aio("ws_ready", False)
                        #await comfy_ws.close()
                        pass
                        
                async def comfy_to_client():
                    nonlocal dc_time
                    try:
                        async for message in comfy_ws:
                            if isinstance(message, bytes):
                                print(f"comfy_to_client(b): {message}")
                                await websocket.send_bytes(message)
                                #ws_ready = await shared_dict.get.aio("ws_ready", False)
                                #if not ws_ready and comfy_ws.state != State.CLOSED:
                                #    await shared_dict.put.aio("ws_ready", True)
                                #    print(f"Internal websocket is Ready[b]!({comfy_ws.request.headers.get("Host", "")})")
                            elif message is not None:
                                print_msg = True
                                status_updated = False
                                inqueue_count = 0
                                sid = ""
                                if message.startswith("{"):
                                    try:
                                        msgobj = json.loads(message)
                                        # Don't logs messages for crystools.monitor, since it can flood the logs
                                        if msgobj.get("type", "").startswith("crystools.monitor"):
                                            print_msg = False
                                        # Check sid existence when receiving status message
                                        if msgobj.get("type", "").startswith("status"):
                                            sid = (msgobj["data"]).get("sid", "")
                                            # Update sid
                                            if sid:
                                                await shared_dict.put.aio("sid", sid)
                                            # Update number of inqueue when connected to GPU instance
                                            if not comfy_ws.request.headers.get("Host", "").startswith("127.0."):
                                                inqueue_count = int(msgobj["data"]["status"]["exec_info"]["queue_remaining"])
                                                await shared_dict.put.aio("inqueue", inqueue_count)
                                                status_updated = True
                                                # Update sid if it's from GPU instance
                                                #if sid:
                                                #    await shared_dict.put.aio("sid", sid)
                                                #    ws_ready = await shared_dict.get.aio("ws_ready", False)
                                                #    if not ws_ready and comfy_ws.state != State.CLOSED:
                                                #        await shared_dict.put.aio("ws_ready", True)
                                                #        print(f"Internal websocket is Ready!({comfy_ws.request.headers.get("Host", "")})")
                                    except Exception as e:
                                        print(f"message JSON Throw: {e!r}")
                                        
                                if print_msg:
                                    print(f"comfy_to_client: {message}")
                                
                                await websocket.send_text(message)
                                active_count = await shared_dict.get.aio("active", 0)
                                # Update ws_ready after receiving status message with sid
                                ws_ready = await shared_dict.get.aio("ws_ready", False)
                                if not ws_ready and sid and comfy_ws.state != State.CLOSED:
                                    await shared_dict.put.aio("ws_ready", True)
                                    print(f"Internal websocket is Ready!({comfy_ws.request.headers.get("Host", "")})")
                                    if active_count > 0:
                                        await send_logs_msg(websocket, f"{active_count} Active GPU instance(s) detected.\n", LogsType.INFO)
                                    # Re-subscribe the Logs on GPU instance
                                    logs_enabled = await shared_dict.get.aio("logs_enabled", False)
                                    if logs_enabled and not comfy_ws.request.headers.get("Host", "").startswith("127.0."):
                                        print(f"Re-subscribing Logs({logs_enabled})...")
                                        logs_url = f"http://127.0.0.1:{uiport}"
                                        if active_count > 0:
                                            logs_url = await get_remote_url("ComfyGPU")
                                        logs_url += "/internal/logs/subscribe"
                                        logs_body = json.dumps({"enabled": logs_enabled, "clientId": sid}).encode("utf-8") 
                                        async with httpx.AsyncClient(timeout=120) as logs_client:
                                            await logs_client.patch(logs_url, content=logs_body)
                                    # Re-Patch Crystools monitor on GPU instance
                                    #crystools_enabled = await shared_dict.get.aio("crystools_enabled", False)
                                    #if crystools_enabled and not comfy_ws.request.headers.get("Host", "").startswith("127.0."):
                                    #    print(f"Re-patching Crystools Monitor ({gpu_enabled})...")
                                    #    crystools_url = f"http://127.0.0.1:{uiport}"
                                    #    if active_count > 0:
                                    #        crystools_url = await get_remote_url("ComfyGPU")
                                    #        crystools_url += "/api/crystools/monitor/GPU"
                                    #        async with httpx.AsyncClient(timeout=120) as crystools_client:
                                    #            crystools_resp = await crystools_client.get(crystools_url)
                                    #        crystools_body = json.dumps({"temperature": True, "utilization": True, "vram": True}).encode("utf-8") 
                                    #        async with httpx.AsyncClient(timeout=120) as crystools_client:
                                    #            await crystools_client.patch(crystools_url+"/0", content=crystools_body)
                                    
                                # Disconnect from GPU instance when there are no running inference anymore
                                if status_updated:
                                    pending_prompt = await shared_dict.get.aio("pending_prompt", 0)
                                    inqueue_count = await shared_dict.get.aio("inqueue", 0)
                                    if active_count>0 and inqueue_count==0 and pending_prompt==0 and not comfy_ws.request.headers.get("Host", "").startswith("127.0."):
                                        countdown = WAITTIME
                                        dc_time = time.time() + countdown
                                        print(f"{inqueue_count}(+{pending_prompt}) Queue remaining in GPU instance. Disconnecting from GPU instance in {countdown} seconds.")
                                        # Send to logs too
                                        await send_logs_msg(websocket, f"No queued prompt left. Disconnecting from GPU instance in {countdown} seconds.\n", LogsType.INFO)
                                        # Force remote instance to commit changes on volume
                                        await do_vol_commit("ComfyGPU")
                                        # Commit the volume locally too
                                        await vol.commit.aio()
                                        #print("Internal websocket is Not Ready anymore!")
                                        #await shared_dict.put.aio("ws_ready", False)
                                        #await comfy_ws.close()
                    except Exception as e:
                        print(f"comfy_to_client Throw: {e!r}")
                        # NOTE: ConnectionClosedError(None, Close(code=<CloseCode.PROTOCOL_ERROR: 1002> could mean the remote ComfyUI (GPU instance) got SIGKILLed/crashed! (and didn't reached App CleanUp stage!)
                        # Update "active" with the actual number
                        await fix_gpu_active_count()
                    finally:
                        # Close internal connection when there are no more messages
                        #print("Internal websocket is Not Ready!")
                        #await shared_dict.put.aio("ws_ready", False)
                        #await comfy_ws.close()
                        pass
                        
                async def watch_active():
                    nonlocal dc_time
                    prev_pending = 0
                    try:
                        while True:
                            #shared_dict.hydrate()
                            active_count = await shared_dict.get.aio("active", 0)
                            inqueue_count = await shared_dict.get.aio("inqueue", 0)
                            pending_prompt = await shared_dict.get.aio("pending_prompt", 0)
                            #print(f"watch_active: Active = {active_count}, Request = {comfy_ws.request}, Response = {comfy_ws.response}")
                            # Fake a queue while spinning up  GPU instance
                            if active_count == 0 and prev_pending != pending_prompt and websocket.client_state != WebSocketState.DISCONNECTED:
                                print(f"Pending prompt changed! Faking queue_remaining ({pending_prompt})")
                                fakedata = {"type": "status", "data": {"status": {"exec_info": {"queue_remaining": pending_prompt+inqueue_count}}}}
                                await websocket.send_text(json.dumps(fakedata))
                                # Send to logs too
                                await send_logs_msg(websocket, f"Starting GPU instance...\n", LogsType.INFO)
                            prev_pending = pending_prompt
                            
                            # Reset countdown timer when there are pending jobs
                            if active_count > 0 and (pending_prompt > 0 or inqueue_count > 0) and not comfy_ws.request.headers.get("Host", "").startswith("127.0."):
                                dc_time = 0

                            if dc_time != 0 and dc_time <= time.time():
                                print("Internal websocket is Not Ready anymore!")
                                await shared_dict.put.aio("ws_ready", False)
                                await comfy_ws.close()
                                break
                            if websocket.client_state == WebSocketState.DISCONNECTED:
                                print(f"Disconnected EndUser Websocket State = {websocket.client_state}")
                                # Disconnect internal websocket too
                                if comfy_ws.state != State.CLOSED:
                                    print("Internal websocket is Not Ready!")
                                    await shared_dict.put.aio("ws_ready", False)
                                    await comfy_ws.close()
                                break
                            if active_count>0 and (inqueue_count>0 or pending_prompt>0) and comfy_ws.request.headers.get("Host", "").startswith("127.0."):
                                print(f"{active_count} Active GPU instance detected. Disconnecting from CPU instance.")
                                if comfy_ws.state != State.CLOSED:
                                    print("Internal websocket is Not Ready!")
                                    await shared_dict.put.aio("ws_ready", False)
                                    await comfy_ws.close()
                                break
                            if comfy_ws.state == State.CLOSED:
                                print("Closed Internal Websocket!")
                                break
                            #import time
                            #print(f"Watch: Time = {time.time()}, (Active:{active_count}, InQueue:{inqueue_count}, PendingPrompt:{pending_prompt}, Host: {comfy_ws.request.headers.get("Host", "")})")
                            await asyncio.sleep(0.1)  # poll interval
                    except Exception as e:
                        print(f"watch_active Throw: {e!r}")

                ws_host = comfy_ws.request.headers.get("Host", "127.0.0.")
                #if ws_host == "127.0.0.":
                #    print("WARNING: Host not found in request!")
                print(f"Connected Internal WebSocket Host: {ws_host}")
                await shared_dict.put.aio("ws_host", ws_host)
                try:
                    # cancel both tasks when either side closes their internal connection
                    # Create named tasks so we can cancel them
                    client_task = asyncio.create_task(client_to_comfy())
                    server_task = asyncio.create_task(comfy_to_client())
                    watch_task  = asyncio.create_task(watch_active())
    
                    all_tasks = {client_task, server_task, watch_task}
    
                    # Return as soon as ANY task finishes (e.g. watch_active breaks)
                    done, pending = await asyncio.wait(all_tasks, return_when=asyncio.FIRST_COMPLETED)
    
                    # Cancel the remaining tasks
                    for task in pending:
                        task.cancel()
    
                    # Wait for cancellations to complete cleanly
                    await asyncio.gather(*pending, return_exceptions=True)
                except Exception as e:
                    print(f"comfy_ws Throw: {e!r}")
                finally:
                    # Make sure we close internal websocket to avoid double websocket when reconnected (ie. refreshing the tab)
                    if comfy_ws.state != State.CLOSED:
                        print("Internal websocket is Not Ready!")
                        await shared_dict.put.aio("ws_ready", False)
                        await comfy_ws.close()
                print("Internal websocket connection was Closed!")
        except ConnectionClosedError as e:
            # Handles errors during active connection (e.g., ping timeout)
            print(f"Connection closed unexpectedly: {e!r}")
        except (OSError, Exception) as e:
            # Handles connection refused, DNS issues, or handshake failures
            print(f"Failed to connect: {e!r}")
            # NOTE: Response status_code = 204, the GPU instance might be crashed!
            # Send an error message to EndUser's websocket
            await send_logs_msg(websocket, f"Failed to connect to GPU instance: {e!r}.\n", LogsType.ERROR)
            
        # Exit when EndUser connection is lost
        if websocket.client_state == WebSocketState.DISCONNECTED:
            break
        await asyncio.sleep(1)  # poll every second

# Proxy everything else to local ComfyUI
@web_app.api_route("/{path:path}", methods=["GET", "HEAD", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "TRACE"])
async def proxy(request: Request, path: str):
    url = f"http://127.0.0.1:{uiport}"
    
    try:
        # Forward request
        new_resp = await forward_httpx(url, request, False)
    except Exception as e:
        print(f"[{request.method}:{request.url.path}?{request.query_params}] Throw: {e!r}")
        if isinstance(e, httpx.ConnectError):
            detail = "Could not connect to GPU instance."
        elif isinstance(e, httpx.TimeoutException):
            detail = "GPU instance timed out."
        else:
            detail = "Internal error while forwarding request to GPU instance."
        new_resp = JSONResponse(content={"detail": detail}, status_code=status.HTTP_500_INTERNAL_SERVER_ERROR)
    
    return new_resp
    

def find_comfy_process():
    for p in psutil.process_iter(["pid", "name", "cmdline", "status"]):
        try:
            cmdline = p.info["cmdline"] or []
            cmd = " ".join(cmdline)

            if "ComfyUI" in cmd and "--listen" in cmd:
                return p
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    return None
    
@app.cls(
    max_containers=1,
    gpu=GPU_REQUEST,
    memory=(128, 262144), # (request, limit) in MiB, set hard limit to avoid high cost when memory leaks occurred
    volumes={"/cache": vol},
    scaledown_window=IDLETIME,  # idle 1 minutes to shutdown
    enable_memory_snapshot=ENABLE_MEMORY_SNAPSHOT,
    experimental_options={"enable_gpu_snapshot": True} if ENABLE_GPU_SNAPSHOT else {},
    startup_timeout=MAXSTARTTIME, # container's startup timeout
    timeout=MAXTIME, # execution timeout, this will also be websocket timeout
)
@modal.concurrent(max_inputs=20)
class ComfyGPU:
    def run_comfyui(self):
        args = [
            sys.executable,
            "-B",
            "-u",
            "main.py",
            "--log-stdout",
            *shlex.split(COMFYGPU_ARGS),
            "--listen",
            "0.0.0.0",
            "--port",
            str(uiport),
            "--enable-cors-header",
            "http://127.0.0.1:8188",
            "--user-directory",
            str(user_dir),
            "--output-directory",
            str(output_dir),
            "--input-directory",
            str(input_dir),
            "--temp-directory",
            str(temp_dir),
        ]
        self._ = subprocess.Popen(
            args,
            cwd=COMFYUI_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        def forward_logs():
            assert self._.stdout is not None
            for line in self._.stdout:
                print(f"[ComfyUI] {line.rstrip()}", flush=True)
            print(f"[ComfyUI] process exited with code {self._.poll()}", flush=True)

        threading.Thread(target=forward_logs, name="comfyui-log-forwarder", daemon=True).start()
        
    @modal.enter(snap=ENABLE_MEMORY_SNAPSHOT)
    def start_checkpoint(self):
        try:
            update_vars_from_env()
            materialize_volume_models()
            print(f"Additional ComfyUI Arguments: {COMFYGPU_ARGS}")
            self.run_comfyui()
            # Block here — snapshot is taken only after this returns
            wait_for_port(uiport, timeout=MAXSTARTTIME)
        except Exception as e:
            print(f"ComfyGPU Checkpoint Throw: {e!r}")
            
        self.proc = find_comfy_process()
        if self.proc is not None:
            self.proc_name = psutil.Process(self.proc.pid).name()
            print(f"ComfyUI process (PID={self.proc.pid}:{self.proc_name}) is still running (status={self.proc.status()}).")
        else:
            print(f"ComfyUI process not found.")
    
    @modal.enter(snap=False)
    def start_restore(self):
        update_vars_from_env()
        active_count = shared_dict.get("active", 0)
        shared_dict["active"] = active_count + 1
    
        proc = getattr(self, "proc", None)
        if proc is not None:
            try:
                # Sometimes saved PID doesn't exist after restored from snapshot (as if the restoration was faked).
                # If PID doesn't exist, Psutil will raise "process PID not found" exception.
                proc_name = psutil.Process(self.proc.pid).name()
                print(f"ComfyUI process (PID={self.proc.pid}:{proc_name}) is still running (status={self.proc.status()}).")
                if proc_name != self.proc_name:
                    print(f"But the process name is different ({proc_name} vs {self.proc_name})! Restoration might be failed?")
                    raise RuntimeError("Mismatched process name! Restoration might be failed?")
            except Exception as e:
                print(f"ComfyGPU Restore Throw: {e!r}")
                # Try finding ComfyUI process again
                self.proc2 = find_comfy_process()
                if self.proc2 is not None:
                    self.proc2_name = psutil.Process(self.proc2.pid).name()
                    print(f"ComfyUI process (PID={self.proc2.pid}:{self.proc2_name}) is still running (status={self.proc2.status()}).")
                    # Overwrite the old process info
                    self.proc = self.proc2
                    self.proc_name = self.proc2_name
                else:
                    print(f"ComfyUI process no longer found.")
                    # TODO: Either we raise Exception (which could loop the cold-boot) or run ComfyUI again
                    #raise RuntimeError("ComfyUI no longer running! Restoration might be failed?")
                    self.run_comfyui()
        else:
            print(f"ComfyUI process not found.")
            self.run_comfyui()
        # wait until ComfyUI ready to accept connection
        wait_for_port(uiport, timeout=MAXSTARTTIME)
        print("App Restored!")

    # Note: Sometimes ComfyUI process no longer exist after restored from Snapshot (even though it still existed during restoration), thus web_server got timedout or connectionRefused error, wasting MAXSTARTTIME of GPU cost
    '''@modal.web_server(port=uiport, startup_timeout=MAXSTARTTIME, requires_proxy_auth=USE_AUTH)
    def ui(self):
        proc = getattr(self, "proc", None)
        if proc is not None:
            try:
                # Sometimes saved PID doesn't exist after restored from snapshot (as if the restoration was faked).
                # If PID doesn't exist, Psutil will raise "process PID not found" exception.
                proc_name = psutil.Process(self.proc.pid).name()
                print(f"ComfyUI process (PID={self.proc.pid}:{proc_name}) is still running (status={self.proc.status()}).")
                if proc_name != self.proc_name:
                    print(f"But the process name is different ({proc_name} vs {self.proc_name})! Restoration might be failed?")
                    raise RuntimeError("Mismatched process name! Restoration might be failed?")
            except Exception as e:
                print(f"ComfyGPU Server Throw: {e!r}")
                # Try finding ComfyUI process again
                self.proc2 = find_comfy_process()
                if self.proc2 is not None:
                    self.proc2_name = psutil.Process(self.proc2.pid).name()
                    print(f"ComfyUI process (PID={self.proc2.pid}:{self.proc2_name}) is still running (status={self.proc2.status()}).")
                    # Overwrite the old process info
                    self.proc = self.proc2
                    self.proc_name = self.proc2_name
                else:
                    print(f"ComfyUI process no longer found.")
                    # TODO: Either we raise Exception (which could loop the cold-boot) or run ComfyUI again
                    raise RuntimeError("ComfyUI no longer running! Restoration might be failed?")
        else:
            print(f"ComfyUI process not found.") 
        print("App Ready!")'''
    @modal.asgi_app(requires_proxy_auth=USE_AUTH)
    def ui(self):
        proc = getattr(self, "proc", None)
        if proc is not None:
            try:
                # Sometimes saved PID doesn't exist after restored from snapshot (as if the restoration was faked).
                # If PID doesn't exist, Psutil will raise "process PID not found" exception.
                proc_name = psutil.Process(self.proc.pid).name()
                print(f"ComfyUI process (PID={self.proc.pid}:{proc_name}) is still running (status={self.proc.status()}).")
                if proc_name != self.proc_name:
                    print(f"But the process name is different ({proc_name} vs {self.proc_name})! Restoration might be failed?")
                    raise RuntimeError("Mismatched process name! Restoration might be failed?")
            except Exception as e:
                print(f"ComfyGPU Server Throw: {e!r}")
                # Try finding ComfyUI process again
                self.proc2 = find_comfy_process()
                if self.proc2 is not None:
                    self.proc2_name = psutil.Process(self.proc2.pid).name()
                    print(f"ComfyUI process (PID={self.proc2.pid}:{self.proc2_name}) is still running (status={self.proc2.status()}).")
                    # Overwrite the old process info
                    self.proc = self.proc2
                    self.proc_name = self.proc2_name
                else:
                    print(f"ComfyUI process no longer found.")
                    # TODO: Either we raise Exception (which could loop the cold-boot) or run ComfyUI again
                    raise RuntimeError("ComfyUI no longer running! Restoration might be failed?")
        else:
            print(f"ComfyUI process not found.")
            
        BACKEND_HTTP = f"http://127.0.0.1:{uiport}"
        BACKEND_WS = f"ws://127.0.0.1:{uiport}"
        STRIP_HEADERS = {
            "modal-function-call-id", # modal header that could cause images not to shows up (ie. rendering issue) on client side.
        }
        HOP_BY_HOP = {
            "connection", "keep-alive", 
            "transfer-encoding", "content-length", "content-encoding",
        }
        WS_HANDSHAKE_HEADERS = {
            "host", "connection", "upgrade", "origin",
            "sec-websocket-key", "sec-websocket-version",
            "sec-websocket-extensions", "sec-websocket-accept", "sec-websocket-protocol"
            "keep-alive", "transfer-encoding", "content-length", "content-encoding",
        }

        client = httpx.AsyncClient(base_url=BACKEND_HTTP, timeout=httpx.Timeout(30.0, read=300.0))
        
        @asynccontextmanager
        async def lifespan(app: FastAPI):
            # startup (runs before the app starts serving)
            yield
            # shutdown (runs when the app is stopping)
            await client.aclose()
    
        app = FastAPI(lifespan=lifespan)
        
        # Enable automatic compression
        app.add_middleware(
            CompressMiddleware, # All-in-One compression middleware (Zstd, Brotli, and Gzip)
            zstd_level=10,      # Standard Zstd compression level (1-19)
            brotli_quality=6,   # Brotli: 0 to 11
            gzip_level=5,       # Gzip: 1 to 9
            minimum_size=1000,  # Bytes: skip small payloads to protect CPU overhead
        )

        def filtered(headers):
            return {k: v for k, v in headers.items() if k.lower() not in STRIP_HEADERS | HOP_BY_HOP}

        def filtered_ws(headers):
            return {
                k: v for k, v in headers.items()
                if k.lower() not in (STRIP_HEADERS | WS_HANDSHAKE_HEADERS)
            }

        @app.on_event("shutdown")
        async def shutdown():
            await client.aclose()

        @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])
        async def proxy_http(path: str, request: Request):
            query = request.url.query  # str, the raw query as received
            url = f"/{path}" + (f"?{query}" if query else "")
            req = client.build_request(
                request.method,
                url,
                headers=filtered(request.headers),
                content=request.stream(),   # stream request body in
            )
            
            try:
                backend_resp = await client.send(req, stream=True)
            except httpx.ConnectError as e:
                print(f"proxy_http Throw: {e!r} \nRequest: {request.method} {url}")
                return JSONResponse({"error": "backend unavailable"}, status_code=502)
            except httpx.TimeoutException:
                return JSONResponse({"error": "backend timeout"}, status_code=504)

            async def body_iter():
                try:
                    async for chunk in backend_resp.aiter_bytes():
                        yield chunk
                except httpx.StreamError:
                    pass  # client or backend disconnected mid-stream; nothing more we can do
                finally:
                    await backend_resp.aclose()

            return StreamingResponse(
                body_iter(),
                status_code=backend_resp.status_code,
                headers=filtered(backend_resp.headers),
            )

        @app.websocket("/{path:path}")
        async def proxy_ws(websocket: WebSocket, path: str):
            headers = filtered_ws(websocket.headers)
            raw_protocols = websocket.headers.get("sec-websocket-protocol")
            subprotocols = [p.strip() for p in raw_protocols.split(",")] if raw_protocols else None
 
            qs = websocket.url.query
            backend_url = f"{BACKEND_WS}/{path}" + (f"?{qs}" if qs else "")

            try:
                backend_ws = await ws_connect(
                    backend_url,
                    additional_headers=headers,
                    subprotocols=subprotocols,
                ).__aenter__()
            except Exception:
                await websocket.close(code=1011)  # internal error
                return

            await websocket.accept(subprotocol=backend_ws.subprotocol)

            try:
                async def client_to_backend():
                    try:
                        while True:
                            msg = await websocket.receive()
                            if msg["type"] == "websocket.disconnect":
                                break
                            if "text" in msg:
                                await backend_ws.send(msg["text"])
                            elif "bytes" in msg:
                                await backend_ws.send(msg["bytes"])
                    except (WebSocketDisconnect, ConnectionClosed):
                        pass

                async def backend_to_client():
                    try:
                        async for message in backend_ws:
                            if isinstance(message, str):
                                await websocket.send_text(message)
                            else:
                                await websocket.send_bytes(message)
                    except ConnectionClosed:
                        pass

                done, pending = await asyncio.wait(
                    [asyncio.create_task(client_to_backend()), asyncio.create_task(backend_to_client())],
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
            finally:
                await backend_ws.close()
                if websocket.client_state.name != "DISCONNECTED":
                    await websocket.close()
            
        print("App Ready!")
        return app

    @modal.method()
    def vol_commit(self):
        print("Forcing volume commits!")
        # Force the volume to commit changes 
        vol.commit()

    @modal.method()
    def run_meridian_sequence(self, stage: str, run_id: str):
        """Run Meridian preview or H3 stages serially inside this GPU app."""
        if "meridian_geometry" not in COMFY_PROFILES:
            raise RuntimeError("run_meridian_sequence requires COMFY_PROFILES=meridian_geometry")
        command = [sys.executable, "/root/run_meridian_sequence.py", stage, "--run-id", run_id]
        result = subprocess.run(command, check=False, text=True, capture_output=True)
        print(result.stdout, flush=True)
        if result.stderr:
            print(result.stderr, file=sys.stderr, flush=True)
        # Modal's mounted Volume performs background commits and a final commit
        # on container shutdown. Avoid calling commit() on this deploy-time
        # handle from the class method; it is not the runtime mount handle.
        if result.returncode:
            raise RuntimeError(
                f"Meridian {stage} runner failed with exit code {result.returncode}"
            )
        return result.stdout
    
    @modal.exit()
    def cleanup(self):
        if shared_dict.get("active", 0) > 0:
            shared_dict["active"] -= 1
        else:
            shared_dict["active"] = 0
        # There won't be any inference running when ComfyUI is shutting down
        shared_dict["inqueue"] = 0
        
        proc = getattr(self, "proc", None)
        if proc is not None:
            try:
                # Sometimes saved PID doesn't exist anymore, thus terminate/kill failed with psutil.NoSuchProcess exception (web_server probably got timedout too because of this)
                proc.terminate()
                proc.wait()
            except Exception as e: # (ProcessLookupError, OSError)
                print(f"ComfyGPU Exit Throw: {e!r}")
        print("App CleanUp!")


@app.cls(
    max_containers=1,
    #cpu=2.0, memory=4096,
    volumes={"/cache": vol},
    scaledown_window=60, # IDLETIME # idle 1 minutes to shutdown
    enable_memory_snapshot=False,
    experimental_options={},
    startup_timeout=MAXSTARTTIME, # container's startup timeout
    timeout=MAXTIME, # execution timeout, this will also be websocket timeout
)
@modal.concurrent(max_inputs=20)
class ComfyMix:
    @modal.enter(snap=False)
    async def start_checkpoint(self):
        update_vars_from_env()
        materialize_volume_models()
        await fix_gpu_active_count()
        print(f"Additional ComfyUI Arguments: {COMFYMIX_ARGS}")
        global num_prompts
        num_prompts = 0
        try:
            self.proc = subprocess.Popen(
                f"python {COMFYUI_ROOT}/main.py -h ", shell=True
            )
            self.proc = subprocess.Popen(
                f"comfy manager enable-gui && comfy launch --background -- {COMFYMIX_ARGS} --listen 0.0.0.0 --port {uiport} --enable-cors-header 'http://127.0.0.1:{uiport}' --user-directory {user_dir} --output-directory {output_dir} --input-directory {input_dir} --temp-directory {temp_dir} --cpu ", shell=True # --base-directory {base_dir} --extra-model-paths-config {COMFYUI_ROOT}/extra_model_paths.yaml
            )
            # Block here — snapshot is taken only after this returns
            wait_for_port(uiport, timeout=MAXSTARTTIME)
        except Exception as e:
            print(f"ComfyMix Throw: {e!r}")

    @modal.enter(snap=False)
    async def start_restore(self):
        update_vars_from_env()
        print("App Restored!")
        await fix_gpu_active_count()
        global num_prompts
        num_prompts = 0
        # On restore, sockets may need to be rebound
        #self.proc = subprocess.Popen(
        #    f"comfy manager enable-legacy-gui && comfy launch --background -- --listen 0.0.0.0 --port {uiport} --user-directory {user_dir} --output-directory {output_dir} --input-directory {input_dir} --cpu ", shell=True # --base-directory {base_dir} --extra-model-paths-config {COMFYUI_ROOT}/extra_model_paths.yaml 
        #)
        wait_for_port(uiport, timeout=30)
    
    @modal.asgi_app(requires_proxy_auth=USE_AUTH)
    def ui(self):
        print("App Ready!")
        return web_app
    
    @modal.exit()
    def cleanup(self):
        global num_prompts
        # Detects preemptive interruption to fix pending_prompt
        if num_prompts > 0:
            pending_prompt = int(shared_dict.get("pending_prompt", 0))
            shared_dict["pending_prompt"] = max(0, pending_prompt - num_prompts)
            print(f"Preemptive/Interruption detected during Prompting! ({pending_prompt} - {num_prompts})")
            num_prompts = 0
        
        proc = getattr(self, "proc", None)
        if proc is not None:
            try:
                proc.terminate()
                proc.wait()
            except (ProcessLookupError, OSError):
                pass
        print("App CleanUp!")


@app.cls(
    max_containers=1,
    #cpu=2.0, memory=4096,
    volumes={"/cache": vol},
    scaledown_window=60, # IDLETIME # idle 1 minutes to shutdown
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
    startup_timeout=MAXSTARTTIME, # container's startup timeout
    timeout=MAXTIME, # execution timeout, this will also be websocket timeout
)
@modal.concurrent(max_inputs=20)
class ComfyCPU:
    @modal.enter(snap=True)
    async def start_checkpoint(self):
        update_vars_from_env()
        print(f"Additional ComfyUI Arguments: {COMFYMIX_ARGS}")
        try:
            self.proc = subprocess.Popen(
                f"python {COMFYUI_ROOT}/main.py -h ", shell=True
            )
            self.proc = subprocess.Popen(
                f"comfy manager enable-gui && comfy launch --background -- {COMFYMIX_ARGS} --listen 0.0.0.0 --port {uiport} --enable-cors-header 'http://127.0.0.1:{uiport}' --user-directory {user_dir} --output-directory {output_dir} --input-directory {input_dir} --temp-directory {temp_dir} --cpu ", shell=True # --base-directory {base_dir} --extra-model-paths-config {COMFYUI_ROOT}/extra_model_paths.yaml
            )
            # Block here — snapshot is taken only after this returns
            wait_for_port(uiport, timeout=MAXSTARTTIME)
        except Exception as e:
            print(f"ComfyCPU Throw: {e!r}")

    @modal.enter(snap=False)
    async def start_restore(self):
        update_vars_from_env()
        print("App Restored!")
        # On restore, sockets may need to be rebound
        #self.proc = subprocess.Popen(
        #    f"comfy manager enable-legacy-gui && comfy launch --background -- --listen 0.0.0.0 --port {uiport} --user-directory {user_dir} --output-directory {output_dir} --input-directory {input_dir} --cpu ", shell=True # --base-directory {base_dir} --extra-model-paths-config {COMFYUI_ROOT}/extra_model_paths.yaml 
        #)
        wait_for_port(uiport, timeout=30)
    
    @modal.web_server(port=uiport, startup_timeout=MAXSTARTTIME, requires_proxy_auth=USE_AUTH)
    def ui(self):
        print("App Ready!")
    
    @modal.exit()
    def cleanup(self):
        proc = getattr(self, "proc", None)
        if proc is not None:
            try:
                proc.terminate()
                proc.wait()
            except (ProcessLookupError, OSError):
                pass
        print("App CleanUp!")


# This will get executed by: python comfyui.py
if __name__ == "__main__":
    with modal.enable_output():
        # Clear the dict before deploying new logic
        with app.run():
            print("Clearing shared_dict ...")
            shared_dict.clear() # Removes all items

        # Alternative to: modal deploy comfyui.py
        print(f"Deploying App({app.name}) ...")
        app.deploy()
