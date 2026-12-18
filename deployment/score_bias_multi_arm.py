"""Runtime-gated native score-bias implementation for the selection A/B.

The selection runner executes the baseline and score-bias arms in one
ComfyUI process.  The arm is selected by the runner immediately before each
prompt; the baseline therefore uses the exact same patched graph and native
attention path, with this hook returning the stock attention output.
"""

from __future__ import annotations

import logging
import os

import torch


LOG = logging.getLogger("h3_native_audio_key_bias")
BIAS = 2.0
TIME_SCALE = 8.0
COMMON_AUDIO_TIMES = 160


def _indices(layout, kind: str, device: torch.device) -> torch.Tensor:
    spans = [
        (int(start), int(stop))
        for start, stop, segment_kind in layout.segments
        if segment_kind == kind
    ]
    if not spans:
        return torch.empty(0, dtype=torch.long, device=device)
    return torch.cat([torch.arange(start, stop, device=device) for start, stop in spans])


def _apply_enabled(full, q, k, v, base, transformer_options):
    layout = transformer_options.get("minimax_h3_layout")
    if layout is None:
        return full

    mask = transformer_options.get("minimax_h3_video_row_mask")
    video = _indices(layout, "video", q.device)
    if mask is not None:
        mask = mask.to(device=q.device, dtype=torch.float32).flatten()
        video = video[mask > (1.0 / 256.0)]
    if video.numel() == 0:
        return full

    cond_audio = _indices(layout, "cond_audio", q.device)
    target_audio = _indices(layout, "audio", q.device)
    if cond_audio.numel() == 0 or target_audio.numel() == 0:
        return full

    positions = layout.position_ids.to(device=q.device, dtype=torch.float32)
    target_times = positions[target_audio, 0]
    unique_target_times = torch.unique(target_times, sorted=True)
    common_count = min(COMMON_AUDIO_TIMES, unique_target_times.numel())
    if common_count == 0:
        return full
    common_limit = unique_target_times[common_count - 1]
    common_target = target_audio[target_times <= common_limit]
    key_indices = torch.cat((cond_audio, common_target))
    key_times = positions[key_indices, 0]
    query_times = positions[video, 0]
    dt = (query_times[:, None] - key_times[None, :]).abs()
    local_bias = BIAS * torch.exp(-0.5 * (dt / TIME_SCALE).square())

    # The selected ComfyUI backends accept [B, 1, Q, K] additive masks.  The
    # mask is scoped to editable rows; preserved rows retain stock output.
    additive = torch.zeros(
        (1, 1, video.numel(), q.shape[2]), dtype=q.dtype, device=q.device
    )
    additive[..., key_indices] = local_bias.to(dtype=q.dtype)

    from comfy.ldm.modules.attention import optimized_attention

    biased = optimized_attention(
        q[:, :, video, :],
        k,
        v,
        base.heads,
        preferred_attention=base.comfy_attention,
        mask=additive,
        skip_reshape=True,
        transformer_options=transformer_options,
    ).squeeze(0)
    result = full.clone()
    result[video] = biased

    if not transformer_options.get("h3_native_audio_key_bias_logged"):
        transformer_options["h3_native_audio_key_bias_logged"] = True
        LOG.info(
            "native audio-key score bias active: rows=%d keys=%d bias=%.3f "
            "time_scale=%.3f common_audio_times=%d mask=%s",
            video.numel(),
            key_indices.numel(),
            BIAS,
            TIME_SCALE,
            common_count,
            tuple(additive.shape),
        )
    return result


def apply(full, q, k, v, base, transformer_options):
    """Return stock output for baseline, biased output for score-bias arm."""

    if os.environ.get("H3_SCORE_BIAS_ACTIVE") != "1":
        return full
    return _apply_enabled(full, q, k, v, base, transformer_options)
