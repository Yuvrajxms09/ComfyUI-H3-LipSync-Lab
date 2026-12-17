# Persistent Modal workers and Jude Bellingham case

Date: 2026-12-16

This document is the operational handoff for the already deployed Ref2VA
workers. It supersedes any older instruction that creates a temporary Modal
runner per input or invokes the retired one-shot score-bias controller. As of
2026-12-17, the selected ordinary-output lane is fixed Score Bias 2 plus the
notebook-parity postprocessor; the dense baseline remains the control lane.

For the consolidated, paste-ready Rap God failure diagnosis and no-repeat
decision, also read
`REF2VA_JUDE_RAPGOD_CANONICAL_DIAGNOSTIC_HANDOFF_2026-12-17.md`.
For the separately labeled notebook-style post-decode experiment, also read
`REF2VA_LIPFORCING_POSTPROCESS_PARITY_20261217.md`; it does not change the
production baseline or establish a timing fix.

## Persistent worker roles

Both services use the same validated code-defined image and Volume:

- Volume: `hf-hub-cache-ref2va-lipsync`
- GPU: `RTX-PRO-6000`
- ComfyUI: `0.39.0`
- Torch/CUDA: `2.10.0+cu130` / CUDA 13.0
- official Ref2VA checkpoint
- FP16 video VAE, FP32 audio VAE, dense/default attention
- VHS direct-load graph, LipForcing mask, exact audio lock

### Dense baseline control worker

- App: `modal-comfyui-h3-ref2va-persistent-v5`
- Endpoint: `https://support-13279--modal-comfyui-h3-ref2va-persistent-v5-com-3a1139.us-east.modal.run`
- Client: `scripts/run_ref2va_persistent_baseline.py`
- Required proof: completed `run_manifest.json` with `score_bias_enabled=false`.

Use this worker for baseline controls, regression outputs, and explicit A/B
comparisons. It is not the selected ordinary-output lane.

### Selected Score Bias 2 worker

- App: `modal-comfyui-h3-ref2va-score-bias`
- Endpoint: `https://support-13279--modal-comfyui-h3-ref2va-score-bias-comfygpu-ui.us-east.modal.run`
- Client: `scripts/run_ref2va_persistent_score_bias.py`
- Fixed experimental values: bias `2.0`, temporal scale `8.0`.
- Required proof: completed `run_manifest.json` with
  `score_bias_enabled=true`, `bias=2.0`, and `time_scale=8.0`.

For ordinary selected outputs, use the dedicated
`scripts/run_ref2va_persistent_score_bias_lipforcing_alignrestore.py` client.
It adds `LipForcingNotebookPostprocess` after H3 VAE decode and requires the
manifest to contain `postprocess_node=LipForcingNotebookPostprocess` in addition
to the Score Bias proof above. The postprocessor is pixel-space restoration,
not a new H3 conditioning path. Do not use `modal-comfyui/h3_score_bias_check.py`,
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

## 2026-12-17 selected-lane decision and evidence

The operator selected Score Bias 2 + AlignRestore instead of baseline +
AlignRestore for ordinary outputs. The reason is visual movement on edge cases:
Score Bias 2 produces stronger, more useful lip/jaw motion, while baseline and
Score Bias are close on easier videos. In the reviewed RDJ Discord/Despacito
cases, the operator judged Score Bias 2 materially better; the baseline showed
little or no visible lip movement in the weak comparison. This is a visual
selection decision, not a claim that Score Bias repairs Jude + Rap God or that
it provides a universal phoneme-timing guarantee.

The 17 completed selected-lane cases are under
`runs/ref2va_score_bias2_alignrestore_parallel_batch_20261217/`. The three
completed baseline + AlignRestore RDJ controls are under
`runs/ref2va_rdj_baseline_alignrestore_sequential_20261217/`. The exact
completed manifests, prompt IDs, histories, output paths, and postprocess node
proof are authoritative; filenames and queued prompts are not.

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

## Rap God cross-source diagnostic metrics and interpretation lock

The full report is runs/ref2va_rapgod_root_cause_diagnostic_20261216/README.md.
No new inference is authorized by this record.

The diagnostic used one exact cleaned Rap God WAV: PCM16 mono, 32 kHz,
4.450 s, SHA-256
2c56dd1b3bc4a965b7281789c059b62703db18a819402832eb23cb920cec74a6. The
baseline contract was fixed: official Ref2VA, FP16 video VAE, FP32 audio VAE,
dense attention, LipForcing, exact audio lock, 25-step res_multistep/simple,
seed 424242, audio/reference .05/.15, gate on, reference steps 0..100, and
score_bias_enabled=false. The four completed prompt IDs were:

- Leo 576x576: c4ffbc38-236c-4b11-95cc-f575e94943cb
- Jude 576x1024: 149b691c-10a7-4204-90eb-076fe618b992
- RDJ low 1248x704: 504c1eca-005b-4966-8836-60f54284233d
- RDJ high 1920x1088: 6e32c28c-7242-428b-bb20-5699a377815d

Each trace contained 180 attention rows, 60 block rows, 396 coupling rows,
832 frame rows, 3 mask rows, and 26 step rows. Early coupling metrics were:

| Case | Gate | Mask mean | Audio RMS | Reference RMS | Cancellation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Leo | .9855 | .8744 | .9927 | 3.4492 | .8119 |
| Jude | .9761 | .8611 | .9746 | 3.3331 | .8113 |
| RDJ low | .9788 | .8612 | .9278 | 3.2490 | .8127 |
| RDJ high | .9824 | .8742 | .9587 | 3.2639 | .8083 |

Global mask mean/active fractions were Leo .11234/13.44%, Jude .09385/11.36%,
RDJ low .03408/4.11%, and RDJ high .02979/3.58%. Target-audio shares were
1.525%, .874%, .591%, and .344%. RDJ low target/reference video rows were
both 27,456; RDJ high had 65,280 target-video rows and 32,256 reference rows.

The operator's broader edge cases must remain in the interpretation: Jude
works with Despacito/Discord and other audios; Rap God works on Leo and the
three nominal 1920x1080 What Makes People Attractive, How to Make Mean Women
Tiptoe, and Let Them cases whose H3 output grid was 1920x1088; RDJ low works
while RDJ high fails; Hemsworth is bad and Chris
Evans is average. Thus audio-only, source-only, and resolution-only causes are
all insufficient.

The four-way trace was not a same-source Jude audio A/B. It proves normal audio
transport, audio lock, early editable rows, gate state, and residual presence,
but it does not prove the exact Jude-plus-Rap-God tensor mechanism. Treat
source-audio-context interaction as the evidence-level summary. Treat
source-conditioned learned mapping only as a hypothesis, never as a confirmed
microscopic root cause. No current-baseline Jude fix is established and no new
inference is scheduled.

## 2026-12-17 corrected high-resolution control matrix

The successful high-resolution controls were nominal `1920x1080` cases with
actual H3 output grid `1920x1088` after 32-pixel alignment: **Let Them**,
**What Makes People Attractive**, and **How to Make Mean Women Tiptoe**. The
operator reports good/very good results for all three on cleaned Rap God,
cleaned Despacito, and Discord. These are not `1504x1088` controls.

The complete quality matrix is: Leo `576x576` + Rap God good; Jude `576x1024`
+ Rap God very bad but Jude + Despacito/Discord good/very good; RDJ low
`1248x704` + Rap God good; RDJ high `1920x1088` + Rap God bad; and all three
nominal `1920x1080` / generated `1920x1088` controls + Rap God good. The
engineering conclusion is source-audio-context interaction; no individual
audio-only, source-only, or resolution-only cause is established.

Artifacts: Rap God baseline/Score Bias 2 at
`runs/ref2va_vhs_three_1920x1088_rapgod_baseline_score_bias2_sequential_20261216_run2/`;
Despacito/Discord Score Bias 2 at
`runs/ref2va_vhs_three_1920x1088_despacito_discord_score_bias2_sequential_20261216/`;
full diagnostic report and retrieved RDJ/Jude outputs at
`runs/ref2va_rapgod_root_cause_diagnostic_20261216/README.md`.

## Jude audio inventory — 2026-12-17

Jude has actually been run at `576x1024` on six audio identities, plus the
same cleaned Rap God content in a seven-case coupling/neutral diagnostic batch:

- cleaned Rap God: `runs/ref2va_resolution_rdj_native_1920x1088_rapgod_20261214/inputs/rdj_rap_god_cleaned_4p45_32k_mono.wav` — baseline, Score Bias 2, and strength/reference/gate variants; **very bad**;
- unclean Rap God: `/Users/yuvraj/Downloads/lip-sync-benchmark/02-jude-480p/input-audio-55.1s-to-59.1s.wav` — baseline and Score Bias 2; **very bad**;
- cleaned Despacito: `runs/ref2va_melband_clean_despacito_full_20261213/dspacito_vocals_from3s_4p45_32k_mono.wav` — baseline and Score Bias 2; **good/very good** by operator review;
- Discord: `runs/ref2va_rdj_audio_fit_20261215/discord_voice_first4p45_32k_mono.wav` — baseline and Score Bias 2; **good/very good** by operator review;
- Chris Evans: `runs/cloud_h3_tom_holland_coupling_short_ab_20261211/inputs/chris_evans_4p45s_32k_mono.wav` — baseline and Score Bias 2 completed;
- cleaned DemoDay15: `runs/ref2va_melband_clean_demoday15_20261213/demoday15_vocals_32k_mono_4p45.wav` — baseline and Score Bias 2 completed.

No separate Jude quality verdict is recorded for the Chris Evans or DemoDay15
arms in the current ledger. Reusable audio already characterized on other
Ref2VA sources includes Tom Cruise, the distinct Emily Rap God clip, Output 8,
Love2, Umbrella, and cleaned man-speak. Exact paths and prior-use context are
in the Jude audio inventory section of
`docs/REF2VA_FRESH_CHAT_HANDOFF_2026-12-16.md` and the complete catalog at
`runs/ref2va_singing_audio_source_catalog_20261213/README.md`.
