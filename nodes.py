from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import torch

import comfy.patcher_extension
import comfy.utils
import comfy.model_management
import comfy.quant_ops
import folder_paths
from comfy_api.latest import ComfyExtension, io

from .trace_core import (
    DEFAULT_BLOCK_FRACTIONS,
    TraceSession,
    latent_metadata,
    parse_thresholds,
    resolve_indices,
)
from .lipforcing_postprocess import LipForcingNotebookPostprocess


LOG_PREFIX = "[H3 LipSync Lab]"
WRAPPER_KEY = "h3_lipsync_internal_trace"


def _audio_video_indices(layout, *, kind: str, device: torch.device) -> torch.Tensor:
    spans = [(int(start), int(stop)) for start, stop, segment_kind in layout.segments if segment_kind == kind]
    if not spans:
        return torch.empty(0, dtype=torch.long, device=device)
    return torch.cat([torch.arange(start, stop, device=device) for start, stop in spans])


def _step_inclusive_range(transformer_options, start: int, end: int) -> bool:
    """Return whether the current sampler step is inside an inclusive window.

    Missing sigma metadata is treated as enabled so older callers retain the
    original all-step behavior instead of silently disabling the patch.
    """
    schedule = transformer_options.get("sample_sigmas")
    sigma = transformer_options.get("sigmas")
    if schedule is None or sigma is None:
        return True
    schedule_cpu = schedule.detach().flatten().to(device="cpu", dtype=torch.float32)
    if schedule_cpu.numel() == 0:
        return True
    sigma_value = float(sigma.flatten()[0])
    step = int(torch.argmin((schedule_cpu - sigma_value).abs()))
    return int(start) <= step <= int(end)


def _editable_video_selection(layout, transformer_options, device: torch.device):
    """Return editable target-video rows and their fractional mask weights."""
    video = _audio_video_indices(layout, kind="video", device=device)
    if video.numel() == 0:
        return video, torch.empty(0, dtype=torch.float32, device=device)
    row_mask = transformer_options.get("minimax_h3_video_row_mask")
    if row_mask is None:
        return video, torch.ones(video.numel(), dtype=torch.float32, device=device)
    row_mask = row_mask.to(device=device, dtype=torch.float32).flatten()
    if row_mask.numel() != video.numel():
        raise ValueError(
            "H3 video-row mask does not match packed target-video rows: "
            f"mask={row_mask.numel()} rows={video.numel()}"
        )
    editable = row_mask > (1.0 / 256.0)
    return video[editable], row_mask[editable]


def _audio_energy_gate(v: torch.Tensor, layout, video: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
    """Map packed target-audio value-projection energy onto target-video token times."""
    if video.numel() == 0 or audio.numel() < 2:
        return torch.ones(video.numel(), device=v.device, dtype=v.dtype)
    positions = layout.position_ids.to(device=v.device, dtype=torch.float32)
    video_times = positions[video, 0]
    audio_times = positions[audio, 0]
    audio_energy = v[audio].float().square().mean(dim=(1, 2)).sqrt()

    unique_times, inverse = torch.unique(audio_times, sorted=True, return_inverse=True)
    energy_sum = torch.zeros_like(unique_times)
    energy_sum.scatter_add_(0, inverse, audio_energy)
    energy_count = torch.bincount(inverse, minlength=unique_times.numel()).to(energy_sum.dtype)
    energy_by_time = energy_sum / energy_count.clamp_min(1.0)
    nearest = (video_times[:, None] - unique_times[None, :]).abs().argmin(dim=1)
    mapped = energy_by_time[nearest]
    median = mapped.median()
    mad = (mapped - median).abs().median().clamp_min(1e-5)
    gate = torch.sigmoid((mapped - median) / (2.5 * mad)) * 2.0
    return gate.clamp_(0.25, 2.0).to(dtype=v.dtype)


def _audio_time_mask(layout, video: torch.Tensor, audio: torch.Tensor, routing: str, window: float,
                     *, dtype: torch.dtype, device: torch.device) -> torch.Tensor | None:
    """Return an additive mask for the extra residual's audio-token routing."""
    if routing == "global":
        return None
    if routing not in {"window", "nearest"}:
        raise ValueError(f"Unsupported H3 audio routing: {routing!r}")
    positions = layout.position_ids.to(device=device, dtype=torch.float32)
    delta = positions[video, 0, None] - positions[audio, 0][None, :]
    if routing == "nearest":
        allowed = torch.zeros(delta.shape, dtype=torch.bool, device=device)
        nearest = delta.abs().argmin(dim=1)
        allowed.scatter_(1, nearest[:, None], True)
    else:
        if window <= 0.0:
            return None
        allowed = delta.abs() <= float(window)
        missing = ~allowed.any(dim=1)
        if bool(missing.any()):
            nearest = delta[missing].abs().argmin(dim=1)
            allowed[missing, nearest] = True
    mask = torch.zeros(allowed.shape, dtype=dtype, device=device)
    return mask.masked_fill_(~allowed, torch.finfo(dtype).min)


def _positive_int_env(name: str) -> int | None:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return None
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer when set") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer when set")
    return parsed


def _memory_optimized_enabled() -> bool:
    return os.environ.get("H3_MEMORY_OPTIMIZED") == "1"


def _needs_h3_compiler_workaround() -> bool:
    """Detect Comfy's AIMDO malloc graph without changing global state."""
    try:
        import comfy.cli_args
        import comfy.model_prefetch

        args = comfy.cli_args.args
        aimdo = getattr(comfy.model_prefetch, "comfy_aimdo", None)
        return (
            hasattr(args, "disable_comfy_compiler")
            and aimdo is not None
            and hasattr(aimdo, "malloc_graph")
            and not bool(args.disable_comfy_compiler)
        )
    except Exception:
        return False


def _without_h3_comfy_compiler(executor, *args, **kwargs):
    """Run the patched H3 forward outside AIMDO's allocation graph."""
    import comfy.cli_args

    previous = comfy.cli_args.args.disable_comfy_compiler
    comfy.cli_args.args.disable_comfy_compiler = True
    try:
        return executor(*args, **kwargs)
    finally:
        comfy.cli_args.args.disable_comfy_compiler = previous


def _project_h3_qkv(base, x, rope_freqs):
    """Project H3 Q/K/V without forcing three full contiguous copies.

    The pinned H3 runtime's native attention path consumes the transposed
    views directly.  The Lab override historically added `.contiguous()` to
    each view, creating a second full-sequence Q/K/V allocation before the
    selected backend ran.  Keep the exact projection, norm, and RoPE logic,
    but retain the native view layout unless an explicit compatibility flag
    requests the old materialization.
    """
    sequence = x.shape[0]
    q, k, v = base.qkv_proj(x).split(base.heads * base.head_dim, dim=-1)
    v = v.view(sequence, base.heads, base.head_dim)
    if rope_freqs is not None:
        q = q.view(1, sequence, base.heads, base.head_dim)
        k = k.view(1, sequence, base.heads, base.head_dim)
        qw = comfy.model_management.cast_to(base.q_norm.weight, device=x.device)
        kw = comfy.model_management.cast_to(base.k_norm.weight, device=x.device)
        rot = rope_freqs.shape[-3] * 2
        if comfy.model_management.in_training:
            q, k = comfy.quant_ops.ck.rms_rope_split_half(
                q, k, rope_freqs, qw, kw, epsilon=base.q_norm.eps, rot_dim=rot
            )
        else:
            comfy.quant_ops.ck.rms_rope_split_half_(
                q, k, rope_freqs, qw, kw, epsilon=base.q_norm.eps, rot_dim=rot
            )
        q = q[0]
        k = k[0]
    else:
        q = base.q_norm(q.view(sequence, base.heads, base.head_dim))
        k = base.k_norm(k.view(sequence, base.heads, base.head_dim))

    q = q.transpose(0, 1).unsqueeze(0)
    k = k.transpose(0, 1).unsqueeze(0)
    v = v.transpose(0, 1).unsqueeze(0)
    if not _memory_optimized_enabled() or os.environ.get("H3_LAB_CONTIGUOUS_QKV") == "1":
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
    return q, k, v


def _run_h3_attention(optimized_attention, q, k, v, heads, *, preferred_attention, mask,
                      transformer_options):
    """Run dense attention in bounded query tiles when explicitly requested.

    Query rows are independent.  Tiling therefore preserves the dense
    attention equation and packed-row ordering; it only limits the backend's
    temporary QK workspace.  The default path remains the stock single call.
    """
    query_chunk = _positive_int_env("H3_ATTENTION_QUERY_CHUNK")
    if query_chunk is None and _memory_optimized_enabled():
        query_chunk = 4096

    def run(q_rows, mask_rows):
        if not _memory_optimized_enabled():
            return optimized_attention(
                q_rows,
                k,
                v,
                heads,
                preferred_attention=preferred_attention,
                mask=mask_rows,
                skip_reshape=True,
                transformer_options=transformer_options,
            )
        from comfy.ldm.modules.attention import AttentionTensorContainer

        return optimized_attention(
            AttentionTensorContainer(q_rows),
            AttentionTensorContainer(k),
            AttentionTensorContainer(v),
            heads,
            preferred_attention=preferred_attention,
            mask=mask_rows,
            skip_reshape=True,
            transformer_options=transformer_options,
        )

    if query_chunk is None or query_chunk >= q.shape[2]:
        return run(q, mask)
    output = torch.empty(
        (q.shape[0], q.shape[2], q.shape[1] * q.shape[3]),
        dtype=q.dtype,
        device=q.device,
    )
    for start in range(0, q.shape[2], query_chunk):
        stop = min(start + query_chunk, q.shape[2])
        tile_mask = mask
        if mask is not None and mask.shape[-2] == q.shape[2]:
            tile_mask = mask[..., start:stop, :]
        elif mask is not None and mask.shape[-2] != 1:
            raise ValueError(
                "H3 query tiling requires an additive mask with a singleton or query-sized row axis"
            )
        output[:, start:stop] = run(q[:, :, start:stop, :], tile_mask)
    return output


class _AudioVideoResidualAttention:
    """Stock H3 attention plus a bounded audio->target-video residual."""

    def __init__(self, base_attention, strength: float, normalize: bool):
        self.base_attention = base_attention
        self.strength = float(strength)
        self.normalize = bool(normalize)

    def __call__(self, x, rope_freqs=None, transformer_options={}):
        from comfy.ldm.modules.attention import optimized_attention

        base = self.base_attention
        q, k, v = _project_h3_qkv(base, x, rope_freqs)
        full = _run_h3_attention(
            optimized_attention,
            q,
            k,
            v,
            base.heads,
            preferred_attention=base.comfy_attention,
            mask=None,
            transformer_options=transformer_options,
        ).squeeze(0)

        config = transformer_options.get("h3_audio_video_residual")
        layout = transformer_options.get("minimax_h3_layout")
        if not config or layout is None or self.strength <= 0.0:
            return base.out_proj(full)

        video, video_weights = _editable_video_selection(layout, transformer_options, x.device)
        audio = _audio_video_indices(layout, kind="audio", device=x.device)
        if video.numel() == 0 or audio.numel() == 0:
            return base.out_proj(full)

        audio_only = _run_h3_attention(
            optimized_attention,
            q[:, :, video, :],
            k[:, :, audio, :],
            v[:, :, audio, :],
            base.heads,
            preferred_attention=base.comfy_attention,
            mask=None,
            transformer_options=transformer_options,
        ).squeeze(0)
        if self.normalize:
            target_rms = full[video].float().square().mean().sqrt().clamp_min(1e-6)
            audio_rms = audio_only.float().square().mean().sqrt().clamp_min(1e-6)
            audio_only = audio_only * (target_rms / audio_rms).to(audio_only.dtype)
        audio_only = audio_only * video_weights[:, None].to(audio_only.dtype)
        if _memory_optimized_enabled():
            full[video] = full[video] + self.strength * audio_only
        else:
            full = full.clone()
            full[video] = full[video] + self.strength * audio_only
        return base.out_proj(full)


class _ReferenceAttenuationAttention:
    """Stock H3 attention with a bounded target-video/reference residual subtraction."""

    def __init__(self, base_attention, strength: float, normalize: bool):
        self.base_attention = base_attention
        self.strength = float(strength)
        self.normalize = bool(normalize)

    def __call__(self, x, rope_freqs=None, transformer_options={}):
        from comfy.ldm.modules.attention import optimized_attention

        base = self.base_attention
        q, k, v = _project_h3_qkv(base, x, rope_freqs)
        full = _run_h3_attention(
            optimized_attention,
            q,
            k,
            v,
            base.heads,
            preferred_attention=base.comfy_attention,
            mask=None,
            transformer_options=transformer_options,
        ).squeeze(0)

        layout = transformer_options.get("minimax_h3_layout")
        if layout is None or self.strength <= 0.0:
            return base.out_proj(full)
        video, video_weights = _editable_video_selection(layout, transformer_options, x.device)
        reference = _audio_video_indices(layout, kind="ref_img", device=x.device)
        if video.numel() == 0 or reference.numel() == 0:
            return base.out_proj(full)

        reference_only = _run_h3_attention(
            optimized_attention,
            q[:, :, video, :],
            k[:, :, reference, :],
            v[:, :, reference, :],
            base.heads,
            preferred_attention=base.comfy_attention,
            mask=None,
            transformer_options=transformer_options,
        ).squeeze(0)
        if self.normalize:
            target_rms = full[video].float().square().mean().sqrt().clamp_min(1e-6)
            reference_rms = reference_only.float().square().mean().sqrt().clamp_min(1e-6)
            reference_only = reference_only * (target_rms / reference_rms).to(reference_only.dtype)
        reference_only = reference_only * video_weights[:, None].to(reference_only.dtype)
        if _memory_optimized_enabled():
            full[video] = full[video] - self.strength * reference_only
        else:
            full = full.clone()
            full[video] = full[video] - self.strength * reference_only
        return base.out_proj(full)


def _make_audio_video_residual_patch(base_attention, strength, normalize, previous_patch):
    residual_attention = _AudioVideoResidualAttention(base_attention, strength, normalize)

    def patch(args, extra):
        patched_args = dict(args)
        patched_args["attention"] = residual_attention
        if previous_patch is not None:
            return previous_patch(patched_args, extra)
        return extra["original_block"](patched_args)

    return patch


def _make_reference_attenuation_patch(base_attention, strength, normalize, previous_patch):
    reference_attention = _ReferenceAttenuationAttention(base_attention, strength, normalize)

    def patch(args, extra):
        patched_args = dict(args)
        patched_args["attention"] = reference_attention
        if previous_patch is not None:
            return previous_patch(patched_args, extra)
        return extra["original_block"](patched_args)

    return patch


class _AudioVideoReferenceAttention:
    """Stock H3 attention with bounded audio addition and reference subtraction."""

    def __init__(
        self,
        base_attention,
        audio_strength: float,
        reference_strength: float,
        normalize: bool,
        use_audio_energy_gate: bool,
        audio_routing: str,
        audio_time_window: float,
        reference_routing: str,
        reference_step_start: int,
        reference_step_end: int,
    ):
        self.base_attention = base_attention
        self.audio_strength = float(audio_strength)
        self.reference_strength = float(reference_strength)
        self.normalize = bool(normalize)
        self.use_audio_energy_gate = bool(use_audio_energy_gate)
        self.audio_routing = str(audio_routing)
        self.audio_time_window = float(audio_time_window)
        self.reference_routing = str(reference_routing)
        self.reference_step_start = int(reference_step_start)
        self.reference_step_end = int(reference_step_end)

    def __call__(self, x, rope_freqs=None, transformer_options={}):
        from comfy.ldm.modules.attention import optimized_attention

        base = self.base_attention
        q, k, v = _project_h3_qkv(base, x, rope_freqs)
        full = _run_h3_attention(
            optimized_attention,
            q,
            k,
            v,
            base.heads,
            preferred_attention=base.comfy_attention,
            mask=None,
            transformer_options=transformer_options,
        ).squeeze(0)

        from . import score_bias
        full = score_bias.apply(full, q, k, v, base, transformer_options)

        layout = transformer_options.get("minimax_h3_layout")
        coupling_measurement = transformer_options.get("h3_coupling_measurement")
        if layout is None or (self.audio_strength <= 0.0 and self.reference_strength <= 0.0):
            return base.out_proj(full)
        video, video_weights = _editable_video_selection(layout, transformer_options, x.device)
        audio = _audio_video_indices(layout, kind="audio", device=x.device)
        reference_kind = {
            "ref_img": "ref_img",
            "cond_endpoint": "cond",
            "none": None,
        }[self.reference_routing]
        reference = (
            _audio_video_indices(layout, kind=reference_kind, device=x.device)
            if reference_kind is not None
            else torch.empty(0, dtype=torch.long, device=x.device)
        )
        if video.numel() == 0:
            return base.out_proj(full)

        target_rms = full[video].float().square().mean().sqrt().clamp_min(1e-6)
        delta = torch.zeros_like(full[video])
        audio_raw = None
        audio_normalized = None
        audio_gated = None
        audio_post_gate = None
        gate = None
        if self.audio_strength > 0.0 and audio.numel() > 0:
            audio_mask = _audio_time_mask(
                layout,
                video,
                audio,
                self.audio_routing,
                self.audio_time_window,
                dtype=q.dtype,
                device=x.device,
            )
            audio_only = _run_h3_attention(
                optimized_attention,
                q[:, :, video, :],
                k[:, :, audio, :],
                v[:, :, audio, :],
                base.heads,
                preferred_attention=base.comfy_attention,
                mask=audio_mask,
                transformer_options=transformer_options,
            ).squeeze(0)
            audio_raw = audio_only
            if self.normalize:
                audio_rms = audio_only.float().square().mean().sqrt().clamp_min(1e-6)
                audio_only = audio_only * (target_rms / audio_rms).to(audio_only.dtype)
            audio_normalized = audio_only
            if self.use_audio_energy_gate:
                sigma = transformer_options.get("sigmas")
                sigma_key = None if sigma is None else float(sigma.flatten()[0])
                cached = transformer_options.get("h3_audio_energy_gate")
                cached_gate = cached.get("gate") if isinstance(cached, dict) else None
                if (
                    cached_gate is None
                    or cached.get("sigma") != sigma_key
                    or cached_gate.shape[0] != video.shape[0]
                    or cached_gate.device != x.device
                ):
                    # The attention kernel uses [batch, heads, sequence, dim], while the
                    # gate operates on packed tokens as [sequence, heads, dim].
                    gate = _audio_energy_gate(v[0].transpose(0, 1), layout, video, audio).detach()
                    transformer_options["h3_audio_energy_gate"] = {"sigma": sigma_key, "gate": gate}
                else:
                    gate = cached["gate"]
                audio_only = audio_only * gate[:, None]
                audio_gated = audio_only
                if self.normalize:
                    audio_rms = audio_only.float().square().mean().sqrt().clamp_min(1e-6)
                    audio_only = audio_only * (target_rms / audio_rms).to(audio_only.dtype)
            else:
                gate = torch.ones(video.shape[0], dtype=audio_only.dtype, device=audio_only.device)
                audio_gated = audio_only
            audio_post_gate = audio_only
            delta = delta + self.audio_strength * audio_only
        reference_raw = None
        reference_normalized = None
        if (
            self.reference_strength > 0.0
            and reference.numel() > 0
            and _step_inclusive_range(
                transformer_options,
                self.reference_step_start,
                self.reference_step_end,
            )
        ):
            # Advanced-indexed reference rows are a small subset of the packed
            # K/V sequence, but their view/allocator lifetime is independent of
            # the full H3 Q/K/V tensors.  Materialize only these bounded slices
            # before handing them to ComfyUI's single-owner attention wrapper.
            # This keeps the exact reference-only softmax while avoiding an
            # invalid cudaMallocAsync free observed on the sliced-view path.
            reference_keys = k[:, :, reference, :].contiguous()
            reference_values = v[:, :, reference, :].contiguous()
            reference_only = _run_h3_attention(
                optimized_attention,
                q[:, :, video, :],
                reference_keys,
                reference_values,
                base.heads,
                preferred_attention=base.comfy_attention,
                mask=None,
                transformer_options=transformer_options,
            ).squeeze(0)
            del reference_keys, reference_values
            reference_raw = reference_only
            if self.normalize:
                reference_rms = reference_only.float().square().mean().sqrt().clamp_min(1e-6)
                reference_only = reference_only * (target_rms / reference_rms).to(reference_only.dtype)
            reference_normalized = reference_only
            delta = delta - self.reference_strength * reference_only
        if coupling_measurement is not None:
            audio_delta = (
                self.audio_strength * audio_post_gate
                if audio_post_gate is not None
                else torch.zeros_like(delta)
            )
            reference_delta = (
                -self.reference_strength * reference_normalized
                if reference_normalized is not None
                else torch.zeros_like(delta)
            )
            combined_delta = audio_delta + reference_delta
            weights = video_weights[:, None].to(delta.dtype)
            try:
                coupling_measurement(
                    layout=layout,
                    transformer_options=transformer_options,
                    video_indices=video,
                    video_weights=video_weights,
                    metrics={
                        "gate": gate,
                        "audio_raw": audio_raw,
                        "audio_normalized": audio_normalized,
                        "audio_gated": audio_gated,
                        "audio_post_gate": audio_post_gate,
                        "reference_raw": reference_raw,
                        "reference_normalized": reference_normalized,
                        "audio_delta": audio_delta,
                        "reference_delta": reference_delta,
                        "combined_delta": combined_delta,
                        "masked_audio_delta": audio_delta * weights,
                        "masked_reference_delta": reference_delta * weights,
                        "masked_combined_delta": combined_delta * weights,
                    },
                )
            except Exception:
                logging.exception("%s coupling measurement failed; disabling telemetry", LOG_PREFIX)
                transformer_options["h3_coupling_measurement"] = None
        delta = delta * video_weights[:, None].to(delta.dtype)
        if _memory_optimized_enabled():
            full[video] = full[video] + delta
        else:
            full = full.clone()
            full[video] = full[video] + delta
        return base.out_proj(full)


def _make_coupled_patch(
    base_attention,
    audio_strength,
    reference_strength,
    normalize,
    use_audio_energy_gate,
    audio_routing,
    audio_time_window,
    reference_routing,
    reference_step_start,
    reference_step_end,
    previous_patch,
):
    coupled_attention = _AudioVideoReferenceAttention(
        base_attention,
        audio_strength,
        reference_strength,
        normalize,
        use_audio_energy_gate,
        audio_routing,
        audio_time_window,
        reference_routing,
        reference_step_start,
        reference_step_end,
    )

    def patch(args, extra):
        patched_args = dict(args)
        patched_args["attention"] = coupled_attention
        if previous_patch is not None:
            return previous_patch(patched_args, extra)
        return extra["original_block"](patched_args)

    return patch


def _source_video(latent: Any) -> torch.Tensor | None:
    if latent is None:
        return None
    if not isinstance(latent, dict):
        raise ValueError("source_video_latent must be a ComfyUI LATENT mapping")
    samples = latent.get("samples")
    if getattr(samples, "is_nested", False):
        parts = samples.unbind()
        if not parts:
            raise ValueError("source_video_latent contains no streams")
        samples = parts[0]
    if not torch.is_tensor(samples) or samples.ndim != 5 or samples.shape[1] != 24:
        raise ValueError(
            "source_video_latent must contain an H3 video latent [B,24,T,H,W]; "
            f"got {getattr(samples, 'shape', None)}"
        )
    return samples


def _step_from_sigma(model_options: dict[str, Any], sigma: float) -> int:
    transformer_options = model_options.get("transformer_options", {})
    schedule = transformer_options.get("sample_sigmas")
    if schedule is None:
        return -1
    schedule_cpu = schedule.detach().flatten().to(device="cpu", dtype=torch.float32)
    return int(torch.argmin((schedule_cpu - sigma).abs()))


def _unpack_video(packed: Any, latent_shapes: Any) -> torch.Tensor:
    if getattr(packed, "is_nested", False):
        streams = list(packed.unbind())
    else:
        if not torch.is_tensor(packed):
            raise ValueError("expected a packed sampler latent tensor")
        if not latent_shapes:
            raise ValueError("sampling run did not expose latent_shapes")
        streams = comfy.utils.unpack_latents(packed, latent_shapes)
    if not isinstance(streams, (list, tuple)) or not streams:
        raise ValueError("packed sampler latent has no H3 video stream")
    video = streams[0]
    if not torch.is_tensor(video) or video.ndim != 5:
        raise ValueError("unpacked H3 video stream is invalid")
    return video


def _current_latent_shapes(model: Any, fallback: Any) -> Any:
    """Return context-window shapes when H3 is sampling a sub-window."""
    candidates = [
        model,
        getattr(model, "inner_model", None),
        getattr(model, "model_patcher", None),
        getattr(getattr(model, "model_patcher", None), "model", None),
    ]
    for candidate in candidates:
        shapes = getattr(candidate, "latent_shapes", None)
        if shapes:
            return shapes
    return fallback


def _window_source_pair(video: torch.Tensor, session: TraceSession, model_options: dict[str, Any]):
    """Align a context-window x0 video with the corresponding source rows.

    H3's context handler temporarily changes ``latent_shapes`` and may append
    guide rows.  Comparing that packed window with the full source latent was
    the tracer's previous shape error.
    """
    source = session.source_for(video)
    if source is None or tuple(video.shape) == tuple(source.shape):
        return video, source

    transformer_options = model_options.get("transformer_options", {})
    window = transformer_options.get("context_window")
    index_list = list(getattr(window, "index_list", ())) if window is not None else []
    if not index_list:
        raise ValueError(
            "guided source-drift shape mismatch without a context window: "
            f"video={tuple(video.shape)} source={tuple(source.shape)}"
        )

    anchor = getattr(window, "causal_anchor_index", None)
    if anchor is not None and anchor >= 0:
        index_list.insert(0, int(anchor))
    guide_count = len(getattr(window, "guide_frames_indices", ()))
    observed_count = video.shape[2] - guide_count
    if observed_count != len(index_list):
        raise ValueError(
            "guided source-drift context shape mismatch: "
            f"video_t={video.shape[2]} guides={guide_count} "
            f"window_rows={len(index_list)}"
        )
    if any(index < 0 or index >= source.shape[2] for index in index_list):
        raise ValueError("guided source-drift context window is outside source latent bounds")

    indices = torch.as_tensor(index_list, device=source.device, dtype=torch.long)
    source_window = source.index_select(2, indices)
    return video[:, :, :observed_count], source_window


def _make_block_probe(session: TraceSession, block_index: int, previous_patch):
    def patch(args, extra):
        transformer_options = args["transformer_options"]
        selected, _step, _sigma = session.selected_step(transformer_options)
        allowed, _branch = session.branch_allowed(transformer_options)
        should_measure = session.run is not None and selected and allowed
        if should_measure:
            session.record_mask_diagnostics(
                layout=args["layout"],
                transformer_options=transformer_options,
            )
        # Stock H3 updates the packed stream in place. Clone only at selected
        # measurement points or the pre-block state would be overwritten.
        source = args["img"].detach().clone() if should_measure else None
        output = previous_patch(args, extra) if previous_patch is not None else extra["original_block"](args)
        result = output["img"]
        if source is not None:
            try:
                session.record_block(
                    block_index=block_index,
                    source=source,
                    output=result,
                    segments=args["layout"].segments,
                    transformer_options=transformer_options,
                )
            except Exception:
                logging.exception("%s block %d measurement failed", LOG_PREFIX, block_index)
                run = session.run
                if run is not None:
                    message = f"block {block_index} measurement failed; see server log"
                    if message not in run.warnings:
                        run.warnings.append(message)
        return output

    return patch


def _make_outer_wrapper(session: TraceSession):
    def wrapper(executor, *args, **kwargs):
        session.begin(latent_shapes=kwargs.get("latent_shapes"))
        error = None
        result = None
        try:
            result = executor(*args, **kwargs)
            run = session.run
            if run is not None and session.source_video is not None:
                try:
                    video = _unpack_video(result, run.latent_shapes)
                    session.record_guided_video(video, sigma=0.0, step=-1, source_kind="final_sample")
                except Exception as capture_error:
                    message = f"final sample source-drift capture failed: {capture_error}"
                    if message not in run.warnings:
                        run.warnings.append(message)
            return result
        except BaseException as caught:
            error = caught
            raise
        finally:
            path = session.end(error=error)
            if path is not None:
                logging.info("%s trace report -> %s", LOG_PREFIX, path)

    return wrapper


def _make_post_cfg_observer(session: TraceSession):
    def observer(args):
        denoised = args["denoised"]
        run = session.run
        if run is None or session.source_video is None:
            return denoised
        try:
            sigma_tensor = args.get("sigma")
            if sigma_tensor is None:
                raise ValueError("post-CFG observer received no sigma")
            sigma = float(sigma_tensor.flatten()[0])
            model = args.get("model")
            latent_shapes = _current_latent_shapes(model, run.latent_shapes)
            video = _unpack_video(denoised, latent_shapes)
            video, source = _window_source_pair(video, session, args.get("model_options", {}))
            step = _step_from_sigma(args.get("model_options", {}), sigma)
            session.record_guided_video(
                video,
                sigma=sigma,
                step=step,
                source_kind="guided_x0",
                source_reference=source,
            )
        except Exception as error:
            message = f"guided source-drift capture failed: {error}"
            if message not in run.warnings:
                run.warnings.append(message)
            logging.warning("%s %s", LOG_PREFIX, message)
        return denoised

    return observer


def _make_attention_override(session: TraceSession):
    def override(original_attention, q, k, v, heads, *args, **kwargs):
        transformer_options = kwargs.get("transformer_options") or {}
        layout = transformer_options.get("minimax_h3_layout")
        if layout is not None:
            try:
                session.record_attention(
                    q=q,
                    k=k,
                    segments=layout.segments,
                    transformer_options=transformer_options,
                    position_ids=layout.position_ids,
                )
            except Exception:
                logging.exception("%s attention measurement failed", LOG_PREFIX)
                run = session.run
                if run is not None:
                    message = "attention measurement failed; see server log"
                    if message not in run.warnings:
                        run.warnings.append(message)
        return original_attention(q, k, v, heads, *args, **kwargs)

    return override


class MiniMaxH3AVInternalTrace(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3AVInternalTrace",
            display_name="MiniMax H3 AV Internal Trace",
            category="model/patch/minimax",
            description=(
                "Output-neutral H3 block/step instrumentation for comparing lip-sync and "
                "source-video preservation. Writes bounded aggregate reports under output/h3_lipsync_lab/."
            ),
            inputs=[
                io.Model.Input("model"),
                io.String.Input("workflow_label", default="unlabelled_h3_workflow"),
                io.String.Input("run_tag", default="h3_trace"),
                io.String.Input(
                    "blocks",
                    default="auto",
                    tooltip="auto selects early/middle/late blocks; use all or a comma list such as 5,24,44.",
                ),
                io.String.Input(
                    "steps",
                    default="auto",
                    tooltip="auto selects early/middle/late denoising steps; use all or a comma list.",
                ),
                io.Boolean.Input("capture_unconditional", default=False),
                io.Boolean.Input(
                    "capture_cross_stream_attention",
                    default=False,
                    tooltip=(
                        "Experimental: measure bounded audio/video attention mass. Leave disabled for strict "
                        "output-neutral tracing because ComfyUI's override path can change backend dispatch."
                    ),
                ),
                io.Int.Input(
                    "attention_queries_per_stream",
                    default=16,
                    min=1,
                    max=128,
                    tooltip="Evenly sampled target-audio and target-video queries per selected block/step.",
                ),
                io.String.Input("source_drift_thresholds", default="0.02,0.05,0.10,0.20"),
                io.Float.Input("score_floor", default=0.0001, min=1e-8, max=1.0, step=0.0001),
                io.Latent.Input(
                    "source_video_latent",
                    optional=True,
                    tooltip="Optional VAE-encoded source video used only as a source-preservation baseline.",
                ),
                io.Latent.Input(
                    "target_av_latent",
                    optional=True,
                    tooltip="Optional target AV latent used only to record stream shapes and noise-mask statistics.",
                ),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(
        cls,
        model,
        workflow_label,
        run_tag,
        blocks,
        steps,
        capture_unconditional,
        capture_cross_stream_attention,
        attention_queries_per_stream,
        source_drift_thresholds,
        score_floor,
        source_video_latent=None,
        target_av_latent=None,
    ) -> io.NodeOutput:
        diffusion_model = model.get_model_object("diffusion_model")
        model_blocks = getattr(diffusion_model, "blocks", None)
        if model_blocks is None or not model_blocks:
            raise ValueError("MiniMax H3 AV Internal Trace requires an H3 model with DiT blocks")

        selected_blocks = resolve_indices(
            blocks,
            len(model_blocks),
            default_fractions=DEFAULT_BLOCK_FRACTIONS,
        )
        thresholds = parse_thresholds(source_drift_thresholds)
        source = _source_video(source_video_latent)
        static_manifest = {
            "model_class": f"{type(diffusion_model).__module__}.{type(diffusion_model).__name__}",
            "block_count": len(model_blocks),
            "selected_blocks": selected_blocks,
            "source_video_shape": None if source is None else list(source.shape),
            "target_av_latent": latent_metadata(target_av_latent),
        }
        session = TraceSession(
            base_dir=Path(folder_paths.get_output_directory()) / "h3_lipsync_lab",
            run_tag=run_tag,
            workflow_label=workflow_label,
            steps_spec=steps,
            capture_unconditional=bool(capture_unconditional),
            thresholds=thresholds,
            score_floor=float(score_floor),
            source_video=source,
            attention_queries_per_stream=int(attention_queries_per_stream),
            static_manifest=static_manifest,
        )

        patched = model.clone()
        replacements = (
            model.model_options.get("transformer_options", {})
            .get("patches_replace", {})
            .get("dit", {})
        )
        for block_index in selected_blocks:
            key = ("double_block", block_index)
            patched.set_model_patch_replace(
                _make_block_probe(session, block_index, replacements.get(key)),
                "dit",
                "double_block",
                block_index,
            )

        transformer_options = patched.model_options.setdefault("transformer_options", {})
        existing_attention_override = transformer_options.get("optimized_attention_override")
        if capture_cross_stream_attention and existing_attention_override is None:
            transformer_options["optimized_attention_override"] = _make_attention_override(session)
            static_manifest["attention_capture"] = "enabled"
        elif capture_cross_stream_attention:
            static_manifest["attention_capture"] = "disabled_existing_attention_override"
            static_manifest.setdefault("configuration_warnings", []).append(
                "Cross-stream attention capture was disabled because the model already has an optimized-attention override. Block and source-drift metrics remain enabled."
            )
        else:
            static_manifest["attention_capture"] = "disabled_by_user"

        transformer_options["h3_coupling_measurement"] = session.record_coupling

        comfy.patcher_extension.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
            WRAPPER_KEY,
            _make_outer_wrapper(session),
            patched.model_options,
            is_model_options=True,
        )
        post_cfg = list(patched.model_options.get("sampler_post_cfg_function", []))
        post_cfg.append(_make_post_cfg_observer(session))
        patched.model_options["sampler_post_cfg_function"] = post_cfg

        logging.info(
            "%s armed label=%s blocks=%s steps=%s source=%s",
            LOG_PREFIX,
            workflow_label,
            selected_blocks,
            steps,
            None if source is None else tuple(source.shape),
        )
        return io.NodeOutput(patched)


class MiniMaxH3AudioVideoResidual(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3AudioVideoResidual",
            display_name="MiniMax H3 Audio→Video Residual",
            category="model/patch/minimax",
            description=(
                "Reversible H3-native audio-to-target-video residual. Only target video queries are changed; "
                "the checkpoint, VAE, LoRA, sampler, mask, and attention backend remain unchanged."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Float.Input("strength", default=0.05, min=0.0, max=1.0, step=0.005),
                io.Int.Input("block_start", default=0, min=0, max=49),
                io.Int.Input("block_end", default=49, min=0, max=49),
                io.Boolean.Input("normalize_audio_residual", default=True),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, strength, block_start, block_end, normalize_audio_residual):
        if strength <= 0.0:
            return io.NodeOutput(model)
        start = int(block_start)
        end = int(block_end)
        if end < start:
            raise ValueError(f"block_end ({end}) must be >= block_start ({start})")

        diffusion_model = model.get_model_object("diffusion_model")
        blocks = getattr(diffusion_model, "blocks", None)
        if blocks is None or not blocks:
            raise ValueError("MiniMax H3 Audio→Video Residual requires an H3 model with DiT blocks")
        if end >= len(blocks):
            raise ValueError(f"block_end {end} is outside the H3 block range [0, {len(blocks)})")

        patched = model.clone()
        replacements = (
            patched.model_options.get("transformer_options", {})
            .get("patches_replace", {})
            .get("dit", {})
        )
        for block_index in range(start, end + 1):
            key = ("double_block", block_index)
            patched.set_model_patch_replace(
                _make_audio_video_residual_patch(
                    blocks[block_index].attn,
                    float(strength),
                    bool(normalize_audio_residual),
                    replacements.get(key),
                ),
                "dit",
                "double_block",
                block_index,
            )

        transformer_options = patched.model_options.setdefault("transformer_options", {})
        transformer_options["h3_audio_video_residual"] = {
            "strength": float(strength),
            "block_start": start,
            "block_end": end,
        }
        logging.info(
            "%s armed strength=%s blocks=%d..%d normalize=%s",
            LOG_PREFIX,
            strength,
            start,
            end,
            normalize_audio_residual,
        )
        return io.NodeOutput(patched)


class MiniMaxH3ReferenceAttenuation(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ReferenceAttenuation",
            display_name="MiniMax H3 Reference Attention Attenuation",
            category="model/patch/minimax",
            description=(
                "Reversible H3-native attenuation of moving/reference-image attention for target-video queries. "
                "It leaves target audio, weights, VAE, LoRA, sampler, mask, and attention backend unchanged."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Float.Input("strength", default=0.10, min=0.0, max=1.0, step=0.005),
                io.Int.Input("block_start", default=25, min=0, max=49),
                io.Int.Input("block_end", default=49, min=0, max=49),
                io.Boolean.Input("normalize_reference_residual", default=True),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, strength, block_start, block_end, normalize_reference_residual):
        if strength <= 0.0:
            return io.NodeOutput(model)
        start = int(block_start)
        end = int(block_end)
        if end < start:
            raise ValueError(f"block_end ({end}) must be >= block_start ({start})")

        diffusion_model = model.get_model_object("diffusion_model")
        blocks = getattr(diffusion_model, "blocks", None)
        if blocks is None or not blocks:
            raise ValueError("MiniMax H3 Reference Attention Attenuation requires an H3 model with DiT blocks")
        if end >= len(blocks):
            raise ValueError(f"block_end {end} is outside the H3 block range [0, {len(blocks)})")

        patched = model.clone()
        replacements = (
            patched.model_options.get("transformer_options", {})
            .get("patches_replace", {})
            .get("dit", {})
        )
        for block_index in range(start, end + 1):
            key = ("double_block", block_index)
            patched.set_model_patch_replace(
                _make_reference_attenuation_patch(
                    blocks[block_index].attn,
                    float(strength),
                    bool(normalize_reference_residual),
                    replacements.get(key),
                ),
                "dit",
                "double_block",
                block_index,
            )

        transformer_options = patched.model_options.setdefault("transformer_options", {})
        transformer_options["h3_reference_attenuation"] = {
            "strength": float(strength),
            "block_start": start,
            "block_end": end,
        }
        logging.info(
            "%s armed reference attenuation strength=%s blocks=%d..%d normalize=%s",
            LOG_PREFIX,
            strength,
            start,
            end,
            normalize_reference_residual,
        )
        return io.NodeOutput(patched)


class MiniMaxH3AudioReferenceCoupling(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3AudioReferenceCoupling",
            display_name="MiniMax H3 Audio/Reference Coupling",
            category="model/patch/minimax",
            description=(
                "Reversible H3-native coupling for target-video queries: add a bounded target-audio residual "
                "and subtract bounded moving-reference attention. All model weights and the stock attention "
                "backend remain unchanged."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Float.Input("audio_strength", default=0.05, min=0.0, max=1.0, step=0.005),
                io.Float.Input("reference_strength", default=0.10, min=0.0, max=1.0, step=0.005),
                io.Int.Input("block_start", default=25, min=0, max=49),
                io.Int.Input("block_end", default=49, min=0, max=49),
                io.Boolean.Input("normalize_residuals", default=True),
                io.Boolean.Input(
                    "use_audio_energy_gate",
                    default=True,
                    tooltip="Map packed target-audio energy onto target-video token times before adding the audio residual.",
                ),
                io.Combo.Input(
                    "audio_routing",
                    options=["global", "window", "nearest"],
                    default="global",
                    tooltip="Routing for the extra audio residual: all target-audio rows, a local time window, or the nearest H3 audio time.",
                ),
                io.Float.Input(
                    "audio_time_window",
                    default=0.0,
                    min=0.0,
                    max=100.0,
                    step=1.0,
                    tooltip="Optional local H3 time window for the extra audio residual; 0 keeps the original global routing.",
                ),
                io.Combo.Input(
                    "reference_routing",
                    options=["ref_img", "cond_endpoint", "none"],
                    default="ref_img",
                    tooltip="Reference subtraction source: Ref2VA moving reference rows, native FL2VA endpoint rows, or disabled.",
                ),
                io.Int.Input(
                    "reference_step_start",
                    default=0,
                    min=0,
                    max=100,
                    tooltip="Inclusive sampler step at which moving-reference subtraction starts.",
                ),
                io.Int.Input(
                    "reference_step_end",
                    default=100,
                    min=0,
                    max=100,
                    tooltip="Inclusive sampler step at which moving-reference subtraction ends.",
                ),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(
        cls,
        model,
        audio_strength,
        reference_strength,
        block_start,
        block_end,
        normalize_residuals,
        use_audio_energy_gate,
        audio_routing,
        audio_time_window,
        reference_routing,
        reference_step_start,
        reference_step_end,
    ):
        if audio_strength <= 0.0 and reference_strength <= 0.0:
            return io.NodeOutput(model)
        start = int(block_start)
        end = int(block_end)
        if end < start:
            raise ValueError(f"block_end ({end}) must be >= block_start ({start})")
        if int(reference_step_end) < int(reference_step_start):
            raise ValueError(
                "reference_step_end must be >= reference_step_start"
            )
        if reference_routing not in {"ref_img", "cond_endpoint", "none"}:
            raise ValueError(f"Unsupported H3 reference routing: {reference_routing!r}")

        diffusion_model = model.get_model_object("diffusion_model")
        blocks = getattr(diffusion_model, "blocks", None)
        if blocks is None or not blocks:
            raise ValueError("MiniMax H3 Audio/Reference Coupling requires an H3 model with DiT blocks")
        if end >= len(blocks):
            raise ValueError(f"block_end {end} is outside the H3 block range [0, {len(blocks)})")

        patched = model.clone()
        replacements = (
            patched.model_options.get("transformer_options", {})
            .get("patches_replace", {})
            .get("dit", {})
        )
        for block_index in range(start, end + 1):
            key = ("double_block", block_index)
            patched.set_model_patch_replace(
                _make_coupled_patch(
                    blocks[block_index].attn,
                    float(audio_strength),
                    float(reference_strength),
                    bool(normalize_residuals),
                    bool(use_audio_energy_gate),
                    str(audio_routing),
                    float(audio_time_window),
                    str(reference_routing),
                    int(reference_step_start),
                    int(reference_step_end),
                    replacements.get(key),
                ),
                "dit",
                "double_block",
                block_index,
            )

        transformer_options = patched.model_options.setdefault("transformer_options", {})
        transformer_options["h3_audio_reference_coupling"] = {
            "audio_strength": float(audio_strength),
            "reference_strength": float(reference_strength),
            "block_start": start,
            "block_end": end,
            "use_audio_energy_gate": bool(use_audio_energy_gate),
            "audio_routing": str(audio_routing),
            "audio_time_window": float(audio_time_window),
            "reference_routing": str(reference_routing),
            "reference_step_start": int(reference_step_start),
            "reference_step_end": int(reference_step_end),
        }
        if _needs_h3_compiler_workaround():
            comfy.patcher_extension.add_wrapper_with_key(
                comfy.patcher_extension.WrappersMP.APPLY_MODEL,
                "h3_lipsync_lab_compiler",
                _without_h3_comfy_compiler,
                patched.model_options,
                is_model_options=True,
            )
            logging.warning(
                "%s disabled AIMDO malloc-graph replay for the patched H3 "
                "coupling forward; output math and packed-row semantics are unchanged",
                LOG_PREFIX,
            )
        logging.info(
            "%s armed audio/reference coupling audio=%s reference=%s blocks=%d..%d normalize=%s audio_gate=%s audio_routing=%s audio_window=%s reference_routing=%s ref_steps=%d..%d",
            LOG_PREFIX,
            audio_strength,
            reference_strength,
            start,
            end,
            normalize_residuals,
            use_audio_energy_gate,
            audio_routing,
            audio_time_window,
            reference_routing,
            reference_step_start,
            reference_step_end,
        )
        return io.NodeOutput(patched)


class H3LipSyncLabExtension(ComfyExtension):
    async def get_node_list(self):
        return [
            MiniMaxH3AVInternalTrace,
            MiniMaxH3AudioVideoResidual,
            MiniMaxH3ReferenceAttenuation,
            MiniMaxH3AudioReferenceCoupling,
            LipForcingNotebookPostprocess,
        ]


async def comfy_entrypoint() -> H3LipSyncLabExtension:
    return H3LipSyncLabExtension()
