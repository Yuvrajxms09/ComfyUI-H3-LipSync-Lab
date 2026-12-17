"""Notebook-equivalent LipForcing post-decode compositing for Ref2VA.

This node deliberately does not alter H3 conditioning. Ref2VA decodes a full
frame, so the node first adapts that frame into LipForcing's aligned face crop,
then applies the notebook's mouth-only composite and pinned AlignRestore path.
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import sys
import threading

import cv2
import kornia
import numpy as np
import onnxruntime
import torch

import comfy.model_management
import comfy.utils
from comfy_api.latest import io


PROCESSOR_LOCK = threading.RLock()
PROCESSORS: dict[tuple, object] = {}
SUPPORTED_ONNX_PROVIDERS = ("CPUExecutionProvider", "CUDAExecutionProvider")
LMK_ADAPT_ORIGIN_ORDER = [
    1, 10, 12, 14, 16, 3, 5, 7, 0, 23, 21, 19, 32, 30, 28, 26,
    17, 43, 48, 49, 51, 50, 102, 103, 104, 105, 101, 73, 74, 86,
]


def _resolve_path(value: str, *, root: Path | None = None) -> Path:
    path = Path(os.path.expandvars(os.path.expanduser(value.strip())))
    if not path.is_absolute() and root is not None:
        path = root / path
    return path.resolve()


def _validate_install(lipforcing_root: str, fixed_mask_path: str):
    root = _resolve_path(lipforcing_root)
    mask_path = _resolve_path(fixed_mask_path, root=root)
    source_files = tuple(
        root / relative
        for relative in (
            "OmniAvatar/utils/latentsync/image_processor.py",
            "OmniAvatar/utils/latentsync/face_detector.py",
            "OmniAvatar/utils/latentsync/affine_transform.py",
        )
    )
    missing = [path for path in source_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "LipForcing alignment sources are incomplete: "
            + ", ".join(str(path) for path in missing)
        )
    if not mask_path.is_file():
        raise FileNotFoundError(f"LipForcing fixed mask not found: {mask_path}")

    insightface_root = root / "checkpoints/auxiliary"
    buffalo = insightface_root / "models/buffalo_l"
    required_onnx = tuple(buffalo / name for name in ("det_10g.onnx", "2d106det.onnx"))
    missing = [path.name for path in required_onnx if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"InsightFace buffalo_l assets are incomplete under {buffalo}; missing {', '.join(missing)}"
        )
    return root, mask_path, insightface_root, source_files + required_onnx


def _import_lipforcing(root: Path):
    module_name = "OmniAvatar.utils.latentsync.image_processor"
    existing = sys.modules.get(module_name)
    if existing is not None and root not in Path(existing.__file__).resolve().parents:
        raise RuntimeError(
            f"{module_name} is already imported from {existing.__file__}, not {root}; restart ComfyUI"
        )
    root_string = str(root)
    if root_string not in sys.path:
        sys.path.insert(0, root_string)
    module = importlib.import_module(module_name)
    if root not in Path(module.__file__).resolve().parents:
        raise RuntimeError(f"Imported LipForcing from unexpected path: {module.__file__}")
    return module, module.ImageProcessor, module.load_fixed_mask


def _cuda_context_id(device: str) -> int:
    parsed = torch.device(device)
    if parsed.type != "cuda":
        raise ValueError(f"CUDAExecutionProvider requires a CUDA device, got {device!r}")
    return 0 if parsed.index is None else int(parsed.index)


class _ProviderAwareFaceDetector:
    """Pinned LipForcing detector logic with an explicit ORT provider."""

    def __init__(self, device: str, insightface_root: str, provider: str):
        from insightface.app import FaceAnalysis

        self.app = FaceAnalysis(
            allowed_modules=["detection", "landmark_2d_106"],
            root=insightface_root,
            providers=[provider],
        )
        context_id = -1 if provider == "CPUExecutionProvider" else _cuda_context_id(device)
        self.app.prepare(ctx_id=context_id, det_size=(512, 512))

    def __call__(self, frame, threshold=0.5):
        height, width, _ = frame.shape
        selected = None
        max_size = 0
        for face in self.app.get(frame):
            bbox = face.bbox.astype(np.int_).tolist()
            face_width = bbox[2] - bbox[0]
            face_height = bbox[3] - bbox[1]
            if face_width < 50 or face_height < 80:
                continue
            if face_width / face_height > 1.5 or face_width / face_height < 0.2:
                continue
            if face.det_score < threshold:
                continue
            size = face_width * face_height
            if size > max_size:
                max_size = size
                selected = face
        if selected is None:
            return None, None

        landmarks = np.round(selected.landmark_2d_106).astype(np.int_)
        half_face = np.mean([landmarks[74], landmarks[73]], axis=0)
        subset = landmarks[LMK_ADAPT_ORIGIN_ORDER]
        half_face_distance = np.max(subset[:, 1]) - half_face[1]
        upper_bound = half_face[1] - half_face_distance
        x1 = int(np.min(subset[:, 0]))
        y1 = int(upper_bound)
        x2 = int(np.max(subset[:, 0]))
        y2 = int(np.max(subset[:, 1]))
        if y2 - y1 <= 0 or x2 - x1 <= 0 or x1 < 0:
            x1, y1, x2, y2 = selected.bbox.astype(np.int_).tolist()
        y2 += int((x2 - x1) * 0.1)
        x1 -= int((x2 - x1) * 0.05)
        x2 += int((x2 - x1) * 0.05)
        return (max(0, x1), max(0, y1), min(width, x2), min(height, y2)), landmarks


def _processor_key(root, mask_path, fingerprint_files, device, provider):
    fingerprints = tuple(
        (str(path), path.stat().st_mtime_ns, path.stat().st_size)
        for path in (*fingerprint_files, mask_path)
    )
    return str(root), fingerprints, device, provider


def _get_processor(root, mask_path, insightface_root, fingerprint_files, device, provider):
    key = _processor_key(root, mask_path, fingerprint_files, device, provider)
    if key in PROCESSORS:
        return PROCESSORS[key]

    module, ImageProcessor, load_fixed_mask = _import_lipforcing(root)
    processor = ImageProcessor(
        resolution=512,
        device="cpu",
        mask_image=load_fixed_mask(512, str(mask_path)),
        insightface_root=str(insightface_root),
    )
    processor.restorer = module.AlignRestore(resolution=512, device=device)
    processor.face_detector = _ProviderAwareFaceDetector(
        device=device, insightface_root=str(insightface_root), provider=provider
    )
    PROCESSORS.clear()
    PROCESSORS[key] = processor
    return processor


def _frame_to_rgb_u8(frame: torch.Tensor) -> np.ndarray:
    return (
        frame[..., :3].detach().to(device="cpu", dtype=torch.float32)
        .clamp(0.0, 1.0).mul(255.0).round().to(dtype=torch.uint8).numpy()
    )


def _pingpong_indices(count: int, target: int) -> list[int]:
    if count >= target:
        return list(range(target))
    if count == 1:
        return [0] * target
    cycle = list(range(count)) + list(range(count - 2, 0, -1))
    result: list[int] = []
    while len(result) < target:
        result.extend(cycle)
    return result[:target]


def _warp_generated_to_crop(processor, frame_rgb, affine_matrix):
    restorer = processor.restorer
    face_width, face_height = restorer.face_size
    source = torch.from_numpy(frame_rgb).to(device=restorer.device, dtype=restorer.dtype)
    source = source.permute(2, 0, 1).unsqueeze(0) / 255.0
    fill = (restorer.fill_value / 255.0).to(dtype=restorer.dtype)
    warped = kornia.geometry.transform.warp_affine(
        source,
        affine_matrix.to(device=restorer.device, dtype=restorer.dtype),
        (face_height, face_width),
        mode="bilinear",
        padding_mode="fill",
        fill_value=fill,
    )[0].permute(1, 2, 0).float().clamp(0.0, 1.0).cpu().numpy()
    resized = cv2.resize(
        warped, (processor.resolution, processor.resolution), interpolation=cv2.INTER_LANCZOS4
    )
    return torch.from_numpy(resized).permute(2, 0, 1).contiguous().float()


class LipForcingNotebookPostprocess(io.ComfyNode):
    """Apply notebook mouth compositing and pinned AlignRestore after H3 decode."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LipForcingNotebookPostprocess",
            display_name="LipForcing Notebook Postprocess (AlignRestore)",
            category="MiniMax H3/Lip Sync",
            description=(
                "Apply the notebook-equivalent aligned mouth composite and pinned "
                "AlignRestore after H3 decode; H3 conditioning is unchanged."
            ),
            inputs=[
                io.Image.Input("images"),
                io.Image.Input("source_images"),
                io.Combo.Input(
                    "onnx_provider",
                    options=list(SUPPORTED_ONNX_PROVIDERS),
                    default="CPUExecutionProvider",
                ),
                io.String.Input("lipforcing_root", default="/root/LipForcing"),
                io.String.Input("fixed_mask_path", default="weights/mask(1).png"),
            ],
            outputs=[io.Image.Output(), io.String.Output()],
        )

    @classmethod
    def execute(cls, images, source_images, onnx_provider, lipforcing_root, fixed_mask_path):
        if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[-1] < 3:
            raise ValueError(f"Expected IMAGE [frames,height,width,channels], got {tuple(images.shape)}")
        if not isinstance(source_images, torch.Tensor) or source_images.ndim != 4:
            raise ValueError(f"Expected source IMAGE batch, got {tuple(source_images.shape)}")
        if images.shape[1:] != source_images.shape[1:]:
            raise ValueError("Decoded H3 frames and source frames must have equal image geometry")
        root, mask_path, insightface_root, fingerprints = _validate_install(
            lipforcing_root, fixed_mask_path
        )
        available = tuple(onnxruntime.get_available_providers())
        if onnx_provider not in SUPPORTED_ONNX_PROVIDERS or onnx_provider not in available:
            raise RuntimeError(f"Requested ONNX provider {onnx_provider!r}; available={available}")

        device = comfy.model_management.get_torch_device()
        if device.type != "cuda":
            raise RuntimeError("LipForcing notebook restoration requires CUDA ComfyUI")
        frame_count = int(images.shape[0])
        indices = _pingpong_indices(int(source_images.shape[0]), frame_count)
        restored_frames = []
        progress = comfy.utils.ProgressBar(frame_count)
        with PROCESSOR_LOCK:
            processor = _get_processor(
                root, mask_path, insightface_root, fingerprints, str(device), onnx_provider
            )
            processor.restorer.p_bias = None
            keep_mask = processor.mask_image[0:1].to(device="cpu", dtype=torch.float32)
            for index, source_index in enumerate(indices):
                source_rgb = _frame_to_rgb_u8(source_images[source_index])
                generated_rgb = _frame_to_rgb_u8(images[index])
                try:
                    original_aligned_u8, _, affine_matrix = processor.affine_transform(source_rgb)
                    generated_aligned = _warp_generated_to_crop(
                        processor, generated_rgb, affine_matrix
                    )
                    original_aligned = original_aligned_u8.to(dtype=torch.float32) / 255.0
                    mouth_composite = (
                        generated_aligned * (1.0 - keep_mask)
                        + original_aligned * keep_mask
                    )
                    from torchvision.transforms import functional as TF_v

                    face_width, face_height = processor.restorer.face_size
                    face_for_restore = TF_v.resize(
                        mouth_composite,
                        size=[face_height, face_width],
                        interpolation=TF_v.InterpolationMode.BICUBIC,
                        antialias=True,
                    )
                    restored = processor.restorer.restore_img(
                        source_rgb, face_for_restore * 2.0 - 1.0, affine_matrix
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"LipForcing postprocess failed at output frame {index} "
                        f"using source frame {source_index}: {exc}"
                    ) from exc
                restored_frames.append(torch.from_numpy(restored))
                progress.update(1)

        output = torch.stack(restored_frames, dim=0).to(dtype=torch.float32) / 255.0
        output = output.to(device=images.device, dtype=images.dtype).clamp(0.0, 1.0)
        report = json.dumps({
            "operation": "LipForcing notebook mouth composite + AlignRestore",
            "frames": frame_count,
            "source_frames": int(source_images.shape[0]),
            "mask_semantics": "1=keep source, 0=mouth edit",
            "model_conditioning_changed": False,
            "onnx_provider_requested": onnx_provider,
            "onnx_available_providers": list(available),
            "parity": {
                "mouth_only_composite": "exact notebook equation",
                "native_restore_resize": "restorer.face_size",
                "restore": "pinned AlignRestore.restore_img",
            },
        }, sort_keys=True)
        return io.NodeOutput(output, report)
