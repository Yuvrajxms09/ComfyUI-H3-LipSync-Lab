# MiniMax H3 Ref2VA lipsync — fresh-chat handoff

Date: 2026-12-16  
Workspace: `/Users/yuvraj/Desktop/minimax_h3`

This is the compact continuation handoff for a new agent. The root workspace
copy is `MINIMAX_H3_FRESH_CHAT_HANDOFF_2026-12-16.md`; this repository copy is
kept beside the worker instructions so an agent working from the custom node
repository sees the same state.

## Read before acting

Read, in order:

1. `/Users/yuvraj/Desktop/minimax_h3/AGENTS.md`
2. `/Users/yuvraj/Desktop/minimax_h3/MINIMAX_H3_FRESH_CHAT_HANDOFF_2026-12-11.md`
3. `docs/REF2VA_LIP_SYNC_AGENT_INSTRUCTIONS_2026-12-13.md`
4. `docs/REF2VA_PERSISTENT_MODAL_WORKERS_AND_JUDE_CASE_2026-12-16.md`
5. `docs/REF2VA_CURRENT_RESULTS_AND_RUN_CONTRACT_2026-12-15.md`
6. `/Users/yuvraj/Desktop/minimax_h3/runs/ref2va_jude_inputaudio_comparison_20261216/README.md`

Initial review is read-only. Do not open Chrome, Colab, Modal, or a new
runtime, and do not render, until the operator explicitly requests execution.

## Production baseline

The current production path is the dense native Ref2VA baseline:

- official `minimax_h3_ref2va_pruned_int8_convrot.safetensors`;
- FP16 video VAE and FP32 audio VAE;
- dense/default attention;
- VHS direct-load graph with a 32-aligned output canvas;
- LipForcing latent mask and exact audio lock;
- 25 steps, `res_multistep`, simple scheduler, denoise `1.0`, seed `424242`;
- `MiniMaxH3AudioReferenceCoupling`: audio `.05`, reference `.15`, blocks
  `25..49`, normalized residuals, energy gate enabled, reference subtraction
  steps `0..100`;
- no LoRA or acceleration adapter.

Routine output uses the baseline arm. Score Bias 2 is experimental provenance,
not production. Do not invoke the retired `h3_score_bias_check.py` transport,
add a score/logit bias to the baseline, rebuild the image, redownload weights,
or use Modal `--detach`.

Routine target-only output does not require a neutral control. A neutral
control is only for a new causal/engineering claim or when explicitly asked.

## Persistent Modal workers

Use the already deployed workers. Do not launch temporary runners when these
services are available. Both use the validated image, Volume
`hf-hub-cache-ref2va-lipsync`, `RTX-PRO-6000`, ComfyUI `0.39.0`, and Torch
`2.10.0+cu130`. Snapshots are disabled. A cold start after idle is expected.

### Baseline worker

```text
app:      modal-comfyui-h3-ref2va-persistent-v5
endpoint: https://support-13279--modal-comfyui-h3-ref2va-persistent-v5-com-3a1139.us-east.modal.run
client:   scripts/run_ref2va_persistent_baseline.py
proof:    completed run_manifest.json with score_bias_enabled=false
```

### Experimental Score Bias 2 worker

```text
app:      modal-comfyui-h3-ref2va-score-bias
endpoint: https://support-13279--modal-comfyui-h3-ref2va-score-bias-comfygpu-ui.us-east.modal.run
client:   scripts/run_ref2va_persistent_score_bias.py
fixed:    bias=2.0, time_scale=8.0
proof:    completed run_manifest.json with score_bias_enabled=true
```

Never label a file “baseline” from its filename alone. Verify the completed
manifest and the worker/client used. A queued prompt or a prompt ID is not
completion proof; require completed `/history/{prompt_id}`, downloaded media,
and the manifest.

## Sequential scheduling

For a batch, use a checked-in sequential scheduler that invokes the correct
persistent client, waits for completed history and download, records the case,
and only then starts the next case. Save `scheduler_status.json`, per-case
logs, prompt IDs, histories, manifests, and MP4s. Stop on the first failure.

If the local chat ends, run the scheduler under a local supervisor rather than
Modal detach:

```sh
nohup .venv/bin/python scripts/<checked-in-sequential-scheduler>.py \
  > runs/<batch>/scheduler.log 2>&1 &
echo $! > runs/<batch>/scheduler.pid
```

The next agent should inspect durable scheduler state rather than repeatedly
polling from chat.

## Current source/audio inventory

### Jude Bellingham negative case

Source:
`/Users/yuvraj/Downloads/lip-sync-benchmark/02-jude-480p/input-video.mp4`

Cleaned Rap God:
`runs/ref2va_resolution_rdj_native_1920x1088_rapgod_20261214/inputs/rdj_rap_god_cleaned_4p45_32k_mono.wav`

Unclean Rap God:
`/Users/yuvraj/Downloads/lip-sync-benchmark/02-jude-480p/input-audio-55.1s-to-59.1s.wav`

Completed outputs:

- cleaned baseline: `runs/ref2va_jude_480p_rapgod_baseline_576x1024_20261216/output/persistent_baseline_01.mp4`
- cleaned Score Bias 2: `runs/ref2va_jude_480p_rapgod_score_bias2_576x1024_20261216/output/persistent_score_bias_01.mp4`
- unclean baseline: `runs/ref2va_jude_inputaudio_baseline_576x1024_20261216/output/persistent_baseline_01.mp4`
- unclean Score Bias 2: `runs/ref2va_jude_inputaudio_score_bias2_576x1024_20261216/output/persistent_score_bias_01.mp4`

Both cleaned and unclean Jude cases were reviewed as **very bad lipsync** and
rejected. The unclean rerun staged 96 frames / 4.0 seconds but downloaded 90
frames / 3.75 seconds; the missing final 0.25 seconds is an output-contract
discrepancy and must not be treated as tested evidence.

### Other established inputs

- RDJ normalized source:
  `runs/ref2va_resolution_rdj_native_1920x1088_rapgod_20261214/inputs/rdj_iron_man_quote_1920x1080_24fps_107f.mp4`
- Tom Holland prepared source:
  `runs/ref2va_score_bias_selection_inputs_20261213/inputs/videos/tom_holland_576x320_107f.mp4`
- Titanic Leo prepared source:
  `runs/ref2va_score_bias_selection_inputs_20261213/inputs/videos/titanic_leo_576x576_107f.mp4`
- cleaned Rap God:
  `runs/ref2va_melband_clean_rap_god_20261213/rap_god_vocals_32k_mono.wav`
- cleaned Despacito:
  `runs/ref2va_melband_clean_despacito_full_20261213/dspacito_vocals_from3s_4p45_32k_mono.wav`
- cleaned DemoDay15:
  `runs/ref2va_melband_clean_demoday15_20261213/demoday15_vocals_32k_mono_4p45.wav`
- cleaned man-speak and Discord fits:
  `runs/ref2va_rdj_audio_fit_20261215/`
- Love2 and other singing/audio-fit inputs:
  `runs/ref2va_score_bias_selection_inputs_20261213/inputs/audio_fit/` and
  `runs/ref2va_tom_holland_singing_baseline_20261213/`
- complete source/audio catalog:
  `runs/ref2va_singing_audio_source_catalog_20261213/`

Every render record must state source, audio and cleaning status, fitted
duration, resolution, steps, worker endpoint, prompt ID, completed history,
output path, and manifest proof.

## Current quality assessment

- Dense baseline is the production default and is accepted on multiple
  documented source/audio pairs.
- Jude Bellingham + cleaned Rap God and Jude Bellingham + unclean Rap God are
  both very bad and rejected.
- RDJ + Rap God at `1920x1088` is a known bad high-resolution case; the
  `704`-class RDJ result is the stronger reference. High resolution is not
  universally bad, but is unreliable on some sources.
- Score Bias 2 usually makes mouth/teeth motion stronger or broader without a
  defensible timing improvement. It is not the production choice.
- Do not infer a result from a filename, directory name, queued request, or
  plausible graph. Use the completed manifest and visual/evidence review.

## New-agent decision rule

Before a new render, write one hypothesis, one changed variable, exact
source/audio duration contract, resolution, worker endpoint, expected output,
and hard failure condition. After completion, save the full run record and one
blunt verdict. Do not start another current-weight branch merely because a
result looks plausible.
