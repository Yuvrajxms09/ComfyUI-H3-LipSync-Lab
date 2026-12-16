# Persistent Modal workers and Jude Bellingham case

Date: 2026-12-16

This document is the operational handoff for the already deployed Ref2VA
workers. It supersedes any older instruction that creates a temporary Modal
runner per input or invokes the retired one-shot score-bias controller.

## Persistent worker roles

Both services use the same validated code-defined image and Volume:

- Volume: `hf-hub-cache-ref2va-lipsync`
- GPU: `RTX-PRO-6000`
- ComfyUI: `0.39.0`
- Torch/CUDA: `2.10.0+cu130` / CUDA 13.0
- official Ref2VA checkpoint
- FP16 video VAE, FP32 audio VAE, dense/default attention
- VHS direct-load graph, LipForcing mask, exact audio lock

### Production baseline worker

- App: `modal-comfyui-h3-ref2va-persistent-v5`
- Endpoint: `https://support-13279--modal-comfyui-h3-ref2va-persistent-v5-com-3a1139.us-east.modal.run`
- Client: `scripts/run_ref2va_persistent_baseline.py`
- Required proof: completed `run_manifest.json` with `score_bias_enabled=false`.

Use this worker for ordinary inference, regression outputs, and all production
comparisons.

### Explicit Score Bias 2 worker

- App: `modal-comfyui-h3-ref2va-score-bias`
- Endpoint: `https://support-13279--modal-comfyui-h3-ref2va-score-bias-comfygpu-ui.us-east.modal.run`
- Client: `scripts/run_ref2va_persistent_score_bias.py`
- Fixed experimental values: bias `2.0`, temporal scale `8.0`.
- Required proof: completed `run_manifest.json` with
  `score_bias_enabled=true`, `bias=2.0`, and `time_scale=8.0`.

Use this worker only when the operator explicitly requests a historical or
experimental Score Bias 2 comparison. It is never baseline and must never be
labelled baseline. Do not use `modal-comfyui/h3_score_bias_check.py`,
`score_bias_identity.py`, or a newly built score-bias image for this purpose.

## Correct run procedure

1. Create a new empty dated `runs/` directory. Never reuse a non-empty root.
2. Use the reviewed VHS graph template and set the source, exact audio,
   24-fps frame count, 32-aligned output canvas, and step count.
3. Run the matching persistent client. It performs live `/system_stats`,
   `/queue`, and `/object_info` preflight, uploads the staged inputs, submits
   one prompt, waits for `/history/{prompt_id}`, downloads the output, and
   writes the manifest.
4. Require a completed history and downloaded MP4 before recording the case as
   complete. A prompt response or app id is not completion evidence.
5. Classify the output from its manifest, never from a directory named
   `score_bias/`.

Do not create a temporary `modal run` app, use Modal `--detach`, rebuild the
image, redownload weights, use snapshots, or send two jobs to the same worker
when the persistent services are available. The worker may cold-start after
its 60-second idle cooldown; that is expected and it reuses the Volume.

## Sequential scheduling without manual polling

For a batch on one worker, use a checked-in sequential scheduler that calls the
persistent client with `subprocess.run`. The client itself waits for its
current prompt's completed history. The scheduler starts case N+1 only after
case N returns successfully, and writes:

- `scheduler_status.json` with `pending`, `running`, `completed`, or `failed`;
- one log per case under `logs/`;
- each case's prompt response, history, output descriptor, manifest, and MP4.

The scheduling contract is:

```text
preflight once per case
submit case 1 -> wait for completed history -> download -> mark completed
submit case 2 -> wait for completed history -> download -> mark completed
...
stop immediately on the first failed case
```

Do not manually resubmit or repeatedly poll from the chat. To let a local
batch continue after the chat/terminal view closes, start the already-written
sequential scheduler under a local supervisor and inspect its saved state
later, for example:

```sh
nohup .venv/bin/python scripts/<checked-in-sequential-scheduler>.py \
  > runs/<batch>/scheduler.log 2>&1 &
echo $! > runs/<batch>/scheduler.pid
```

This is a local supervisor, not Modal `--detach`. The Modal app remains the
same persistent worker. When the operator asks for results, read
`scheduler_status.json` and the per-case manifests; do not infer completion
from elapsed time. A chat turn cannot push a message after it ends, so the
durable state and outputs are the source of truth.

For a baseline/Score Bias A/B, use two separate persistent workers. They may
run in parallel only when explicitly requested; otherwise schedule the cases
sequentially to control GPU load and simplify provenance.

## Jude Bellingham media inventory

Source video:
`/Users/yuvraj/Downloads/lip-sync-benchmark/02-jude-480p/input-video.mp4`

The earlier cleaned Rap God run used:
`runs/ref2va_resolution_rdj_native_1920x1088_rapgod_20261214/inputs/rdj_rap_god_cleaned_4p45_32k_mono.wav`

The new operator-supplied audio used for the negative rerun was:
`/Users/yuvraj/Downloads/lip-sync-benchmark/02-jude-480p/input-audio-55.1s-to-59.1s.wav`

That new file is the unclean Rap God clip. Do not call it cleaned Rap God.

Completed cleaned-audio artifacts:

- baseline: `runs/ref2va_jude_480p_rapgod_baseline_576x1024_20261216/`
- Score Bias 2: `runs/ref2va_jude_480p_rapgod_score_bias2_576x1024_20261216/`

Completed unclean-audio artifacts:

- baseline: `runs/ref2va_jude_inputaudio_baseline_576x1024_20261216/`
- Score Bias 2: `runs/ref2va_jude_inputaudio_score_bias2_576x1024_20261216/`
- combined record: `runs/ref2va_jude_inputaudio_comparison_20261216/README.md`

## Jude quality verdict

The operator rejected both the cleaned Rap God Jude outputs and the unclean
Rap God Jude outputs as **very bad lipsync**. The two audio versions are both
negative cases. Score Bias 2 makes the mouth/teeth motion stronger in places,
but does not make the timing credible and must not be presented as a fix.
Neither Jude case is a positive H3 quality reference.

The unclean-audio rerun submitted 96 frames for 4.0 seconds but both downloaded
MP4s contain 90 frames / 3.75 seconds. The missing final 0.25 seconds is an
output-contract discrepancy and must be recorded in future reviews.
