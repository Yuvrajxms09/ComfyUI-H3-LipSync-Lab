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


def _score_bias_backend() -> str:
    return os.environ.get("H3_SCORE_BIAS_BACKEND", "temporal_groups").strip().lower()


def _indices(layout, kind: str, device: torch.device) -> torch.Tensor:
    spans = [
        (int(start), int(stop))
        for start, stop, segment_kind in layout.segments
        if segment_kind == kind
    ]
    if not spans:
        return torch.empty(0, dtype=torch.long, device=device)
    return torch.cat([torch.arange(start, stop, device=device) for start, stop in spans])


def _apply_flex_attention(
    q,
    k,
    v,
    transformer_options,
    video,
    query_times,
    key_indices,
    key_times,
):
    """Apply the exact Score Bias without materializing a query-by-key mask.

    This path is opt-in because FlexAttention compiles a score modifier for the
    active Torch/GPU pair.  The captured vectors are packed-row metadata only;
    the H3 Q/K/V tensors, bias strength, and key selection are unchanged.
    """
    try:
        from torch.nn.attention.flex_attention import flex_attention
    except ImportError as exc:
        raise RuntimeError(
            "H3_SCORE_BIAS_BACKEND=flex requires torch.nn.attention.flex_attention"
        ) from exc

    query_chunk = _positive_int_env("H3_SCORE_BIAS_QUERY_CHUNK") or 4096
    key_times_all = torch.zeros(q.shape[2], dtype=torch.float32, device=q.device)
    key_times_all[key_indices] = key_times.to(device=q.device, dtype=torch.float32)
    selected_keys = torch.zeros(q.shape[2], dtype=torch.bool, device=q.device)
    selected_keys[key_indices] = True

    # FlexAttention returns [B, H, Q, D].  The surrounding H3 attention
    # contract, including `full` below, is [B, Q, H * D].  Keep the output in
    # that contract so the packed-row replacement remains shape- and order-
    # preserving.
    result = q.new_empty((q.shape[0], video.numel(), q.shape[1] * q.shape[3]))
    for start in range(0, video.numel(), query_chunk):
        stop = min(start + query_chunk, video.numel())
        query_arg = q[:, :, video[start:stop], :]
        tile_times = query_times[start:stop]

        def score_mod(score, _batch, _head, q_idx, kv_idx):
            dt = (tile_times[q_idx] - key_times_all[kv_idx]).abs()
            bias = BIAS * torch.exp(-0.5 * (dt / TIME_SCALE).square())
            return score + bias.to(score.dtype) * selected_keys[kv_idx].to(score.dtype)

        flex_output = flex_attention(
            query_arg,
            k,
            v,
            score_mod=score_mod,
        )
        result[:, start:stop, :] = (
            flex_output.transpose(1, 2)
            .reshape(q.shape[0], stop - start, q.shape[1] * q.shape[3])
        )

    if not transformer_options.get("h3_native_audio_key_bias_logged"):
        transformer_options["h3_native_audio_key_bias_logged"] = True
        LOG.info(
            "native audio-key score bias active: backend=flex rows=%d keys=%d "
            "bias=%.3f time_scale=%.3f query_chunk=%d mask_rows=0",
            video.numel(),
            key_indices.numel(),
            BIAS,
            TIME_SCALE,
            query_chunk,
        )
    return result.squeeze(0)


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
    from comfy.ldm.modules.attention import optimized_attention
    explicit_chunk = _positive_int_env("H3_SCORE_BIAS_QUERY_CHUNK")
    if not _memory_optimized_enabled() and explicit_chunk is None:
        # Keep the unmodified production behavior available as the default
        # compatibility path. The bounded path below is opt-in.
        dt = (query_times[:, None] - key_times[None, :]).abs()
        local_bias = BIAS * torch.exp(-0.5 * (dt / TIME_SCALE).square())
        additive = torch.zeros(
            (1, 1, video.numel(), q.shape[2]), dtype=q.dtype, device=q.device
        )
        additive[..., key_indices] = local_bias.to(dtype=q.dtype)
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
        return result

    if _memory_optimized_enabled() and _score_bias_backend() == "flex":
        biased = _apply_flex_attention(
            q,
            k,
            v,
            transformer_options,
            video,
            query_times,
            key_indices,
            key_times,
        )
        result = full
        result[video] = biased
        return result

    attention_containers = None
    if _memory_optimized_enabled():
        from comfy.ldm.modules.attention import AttentionTensorContainer

        attention_containers = AttentionTensorContainer

    # The legacy path materializes [1, 1, Q_video, K_all] even though the
    # non-zero bias only touches the selected audio keys. H3 video rows are
    # ordered by temporal slice, and every spatial row in one slice has the
    # same first position coordinate. The bias therefore has one exact key
    # vector per temporal slice; it does not need one value per query row.
    # Query tiling is retained as a bound for unusually large or irregular
    # groups, while the normal path passes [1, 1, 1, K_all] and relies on
    # attention's broadcast semantics.
    query_chunk = explicit_chunk
    if query_chunk is None and _memory_optimized_enabled():
        query_chunk = 4096
    if query_chunk is None:
        query_chunk = video.numel()

    # `full` is no longer needed as an unmodified copy: preserved rows remain
    # untouched and editable rows are replaced below.  Mutating this fresh
    # attention result avoids another full packed-sequence allocation.
    result = full

    # Keep group detection on the device. Only the compact boundary list is
    # synchronized to Python; copying every video timestamp to the host would
    # itself become a long-sequence memory and latency regression.
    group_start_flags = torch.ones(
        query_times.numel(), dtype=torch.bool, device=q.device
    )
    if query_times.numel() > 1:
        group_start_flags[1:] = query_times[1:] != query_times[:-1]
    group_starts = torch.nonzero(group_start_flags, as_tuple=False).flatten().tolist()
    group_stops = group_starts[1:] + [video.numel()]
    max_group_rows = 0

    for group_start, group_stop in zip(group_starts, group_stops):
        max_group_rows = max(max_group_rows, group_stop - group_start)
        # The position coordinate is constant within this contiguous group.
        group_time = query_times[group_start]
        local_bias = BIAS * torch.exp(
            -0.5 * ((group_time - key_times).abs() / TIME_SCALE).square()
        )
        additive = torch.zeros(
            (1, 1, 1, q.shape[2]), dtype=q.dtype, device=q.device
        )
        additive[..., key_indices] = local_bias.to(dtype=q.dtype)

        for start in range(group_start, group_stop, query_chunk):
            stop = min(start + query_chunk, group_stop)
            query_slice = video[start:stop]
            query_arg = q[:, :, query_slice, :]
            key_arg = k
            value_arg = v
            if attention_containers is not None:
                query_arg = attention_containers(query_arg)
                key_arg = attention_containers(key_arg)
                value_arg = attention_containers(value_arg)
            biased = optimized_attention(
                query_arg,
                key_arg,
                value_arg,
                base.heads,
                preferred_attention=base.comfy_attention,
                mask=additive,
                skip_reshape=True,
                transformer_options=transformer_options,
            ).squeeze(0)
            result[query_slice] = biased

        del additive, local_bias

    if not transformer_options.get("h3_native_audio_key_bias_logged"):
        transformer_options["h3_native_audio_key_bias_logged"] = True
        LOG.info(
            "native audio-key score bias active: rows=%d keys=%d bias=%.3f "
            "time_scale=%.3f common_audio_times=%d query_chunk=%d "
            "temporal_groups=%d max_group_rows=%d mask_rows=1",
            video.numel(),
            key_indices.numel(),
            BIAS,
            TIME_SCALE,
            common_count,
            query_chunk,
            len(group_starts),
            max_group_rows,
        )
    return result


def apply(full, q, k, v, base, transformer_options):
    """Return stock output for baseline, biased output for score-bias arm."""

    if os.environ.get("H3_SCORE_BIAS_ACTIVE") != "1":
        return full
    return _apply_enabled(full, q, k, v, base, transformer_options)
