# Ref2VA Modal target-only baseline runbook

This runbook records the exact working path used for the Tom Holland singing
and rap baseline set. It is for routine target generation, not for opening the
closed current-weight research branch.

## Default arm policy

For a routine user-requested output, run the target arm only. Do not pay for a
same-seed neutral render unless:

- a behavior-changing patch is being tested;
- a causal/audio-specific engineering claim is being made; or
- the operator explicitly requests the control.

There is no score-bias switch for baseline output. Do not set
`H3_SCORE_BIAS_ARMS`, use `score_bias_identity.py`, or invoke the historical
score-bias runner. A baseline-only transport must load the accepted graph
without importing any score-bias module. If the only available transport is
the historical score-bias runner, stop before Modal preflight instead of
simulating a baseline by disabling the bias.

## Fixed Modal runtime

Reuse the existing path. Do not create a new Volume, restart a worker, deploy a
second ComfyUI server, or change CUDA/Torch to solve a preflight problem.

- Volume: `hf-hub-cache-ref2va-lipsync`
- GPU: `RTX-PRO-6000` Blackwell Server Edition
- ComfyUI: `v0.39.0`
- Python: `3.12.x`; verify the live patch version. The 2026-12-14 direct-VHS
  smoke reported `3.12.6`; older 2026-12-13 evidence reported `3.12.10`.
- Torch: `2.10.0+cu130`
- attention: dense/default PyTorch attention
- private API inside the function: `127.0.0.1:8188`
- controller flags: `COMFY_PROFILES=h3`,
  `MODAL_PIN_COMFY_TORCH=true`

The historical local controller is **retired for execution**:

```text
/Users/yuvraj/Desktop/minimax_h3/modal-comfyui/h3_score_bias_check.py
```

It is retained only for provenance of old runs. It is not a baseline runner.

The runner uses the existing `comfyui.image` definition and pre-populated
Volume. Modal may build/cache the local image on the first invocation; do not
replace it with a generic image or install a second CUDA stack. Later runs
reuse the cached image. The runner performs live `/system_stats`, `/queue`,
and `/object_info/<class>` checks and saves `stats.json`, `queue.json`, and
`schemas.json` before sampling.

## Input and run-root rules

The short Tom Holland graph contains the source filename
`tom_holland_576x320_107f.mp4`. Stage that exact filename and the selected audio
basename together in one flat input directory. Do not use the old
`tom_holland_576x320_141f.mp4` contract.

Create each run directory directly under the workspace `runs/` directory:

```text
/Users/yuvraj/Desktop/minimax_h3/runs/<one_case_name>/
```

This is required because the existing runner resolves the local repository
root with `run.parents[1]`. A nested run root such as
`runs/batch/case/` resolves source repositories incorrectly and fails before
Modal inference.

## Audio-duration rule

The exact-audio-lock node uses `overflow_policy=error` and this 107-frame
contract accepts a 4.450-second H3 target audio timeline. Check duration before
uploading. If the supplied audio is longer, create a deterministic first-4.450
second derivative and preserve the original separately:

```bash
ffmpeg -hide_banner -loglevel error -y \
  -i original.wav -t 4.45 -c:a pcm_s16le first_4p45s.wav
```

Do not silently stretch, pad, or let the node reject the original after GPU
startup. If audio is shorter than 4.450 s, use it unchanged; the exact-lock
contract leaves the remaining timeline silent. Record the original duration,
the actual uploaded basename, and the trim decision in the run README.

## Baseline invocation policy

No execution command is published here until a baseline-only transport is
installed and statically checked. This deliberate stop prevents another
score-bias artifact from being mislabeled as baseline. When a baseline-only
transport is available, it must use the fixed Modal contract above, accept one
target graph and one fitted audio file, and expose no score-bias environment
variables or implementation file.

## What proves a successful run

Do not treat a queued prompt, Modal app ID, local commit, or plausible graph as
an output. Require all of the following:

1. `baseline/manifest.json` proves that no score-bias module or score/logit
   operation was loaded.
2. `baseline/stats.json` proves the expected runtime and GPU.
3. `baseline/schemas.json` is present and contains the expected H3 nodes.
4. `baseline/target_history.json` has `status.completed=true` and
   `status.status_str=success`.
5. `baseline/target.mp4` exists and passes `ffprobe` for the expected
   resolution, 24 fps, frame count, and duration.
6. If the neutral arm was requested, its history and MP4 must also complete.
7. The exact input basename, source hash, prompt ID, and output path are
   recorded in the dated run README.

The runner streams MP4 responses in 512-KiB parts and reassembles them locally.
This transport detail matters: an earlier one-payload transfer lost the Modal
generator after target history completion even though ComfyUI had successfully
rendered. That was a transport failure, not a model-quality result.

## Evidence and review

For a routine target-only render, save the target output and inspect it at
normal speed. If making an engineering claim, additionally run the existing
PCM16/RMS event-sheet and comparison tools with a crop appropriate to the
source geometry. Pixel MAE and RMS peaks are localization evidence only; they
are not phoneme or singing-quality scores.

The completed four-case example is documented in:

```text
runs/ref2va_tom_holland_singing_baseline_20261213/README.md
```

Do not use that singing/rap stress set to replace the ordinary-speech
acceptance references. Do not infer a new lipsync mechanism from these cases,
and do not reopen score-bias, routing, gate, strength, block, or backend
sweeps.
