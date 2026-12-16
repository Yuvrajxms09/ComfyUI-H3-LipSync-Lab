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

## 2026-12-16 Jude cleaned Rap God coupling batch

The operator explicitly requested a sequential value test on the Jude
Bellingham + canonical cleaned Rap God negative case. The complete ledger is
`runs/ref2va_jude_clean_rapgod_coupling_batch_20261216_padded/README.md`.

The first direct-4.040813-second attempt is retained as a transport failure:
the graph requested the reviewed 4.45-second/107-frame H3 reference while the
runner staged 97 source frames, so Ref2VA returned 90 frames/3.75 seconds.
The corrected batch used the exact canonical waveform plus zero tail padding,
107 frames, and passed the output contract for all seven sequential cases.

Tested on the persistent baseline worker with all production settings fixed:
audio `.05/.10/.20` at reference `.15`, reference `0/.30/1.0` at audio `.05`,
and gate off at `.05/.15`. `.30` produced severe black mouth/teeth artifacts;
`1.0` collapsed the lower face into blocky blur; audio `.10/.20` increased
mouth motion but reduced event localization and increased source-mouth drift;
reference `0` and gate off did not rescue the case. Three matched silence
controls confirmed that stronger audio mostly broadened generic motion.

Decision: no tested strength or gate value fixes Jude + cleaned Rap God. Keep
the production `.05/.15` baseline unchanged. The only next falsifiable probe,
if reopened, is one Ref2VA `audio_routing=nearest` test with `.05/.15`, gate on,
and all other settings fixed; require improved event localization without
neutral/off-event drift.

## 2026-12-16 Jude alternate-audio baseline batch

The operator requested the Jude source with cleaned Despacito and Discord
audio using the persistent baseline only. Both cases completed sequentially
under `runs/ref2va_jude_baseline_audio_batch_20261216/` with the accepted
`.05/.15` coupling, dense native Ref2VA graph, 576x1024, 25 steps, and the
corrected 107-frame/4.458333-second contract. Both manifests prove
`score_bias_enabled=false`.

Outputs:

- cleaned Despacito: `cases/jude_cleaned_despacito_baseline/output/persistent_baseline_01.mp4`, prompt `5835bf53-52f3-45fb-86e5-b4b240af2455`
- Discord: `cases/jude_discord_baseline/output/persistent_baseline_01.mp4`, prompt `384bb160-668d-4c0d-9481-9671728c6147`

Execution verdict: completed and contract-valid. Visual quality verdict is
pending review; do not treat completion as a lipsync success.

## 2026-12-16 Rap God cross-source failure diagnosis

The operator's current visual assessment is broader than the Jude-only entry:
the reviewed non-Rap-God audio cases lip-sync well, while the specific Rap God
excerpt family gets only sparse/partial word alignment on Jude Bellingham, RDJ,
and Chris Hemsworth. Chris Evans is currently assessed as an average/intermediate
result. The operator reports good Rap God lip-sync on Titanic Leo, Let Them, How
to Make Mean Women Tiptoe, and What Makes People Attractive. The defect is
therefore an audio–source interaction, not a universal Rap God failure. This is
a quality assessment of the reviewed cases; it does not claim that every
historical source/audio pair was re-reviewed in one matrix.

The cleaned asset is `rap_god_vocals_32k_mono.wav`, extracted from
`lipsync/song_audios/rap_goddd.mp3`, then transported as a 4.450-second PCM16
mono 32-kHz file with digital-silence padding. The unclean Jude asset is a
different 4.000-second stereo benchmark WAV. Both fail in the operator's
review. The successful Emily Rap God case is a different extracted clip and
does not contradict this track-specific result.

The graph, exact audio lock, and staged audio contract are verified, and the
Jude strength sweep found no rescue: larger audio strength creates broader
motion and more source-mouth drift, while reference `1.0` damages the lower
face. Score Bias 2 increases available audio-key emphasis but cannot repair a
diffuse or poorly aligned learned audio representation, so it produces
stronger mouth/teeth motion without reliable word timing.

The leading diagnosis is therefore a source-dependent learned audio-conditioning
or temporal-representation interaction, not simple perceptual audio difficulty
and not merely insufficient audio strength. The same audio representation can
work on one face/video contract and fail on another because source geometry,
mouth state, reference tokens, and editable LipForcing rows change the way
audio keys become mouth residuals. The RDJ 1920x1088 result has a known
resolution confound; the 704-class RDJ artifacts remain the cleaner comparator.
The new first-two-seconds observation is not explained by audio silence: the
exact cleaned Rap God transport has strong events at H3 frames `6`, `14`, and
`29` (approximately `0.23`, `0.58`, and `1.19` seconds), and the same
byte-identical 4.450-second WAV was used by successful Leo/landscape runs and
failed Jude/RDJ runs. H3 is parallel rather than autoregressive, so this is not
a causal warm-up delay. The code audit points to source-conditioned target
queries, global audio residual routing, post-attention energy gating, moving-
reference subtraction, and per-frame LipForcing row weights as the interacting
mechanisms. The existing trace records native audio/reference attention and
mask metadata but not custom residual/gate norms.

The operator also reports a resolution interaction on RDJ: the same Rap God
case works well at the reviewed 704-class and `960x544` lower-resolution
canvases, but fails at the approximately 1080-short-edge `1920x1088` canvas.
Jude still fails at `576x1024`, so low resolution is not a universal fix. The
failure matrix must therefore treat source identity and resolution jointly;
do not reduce the diagnosis to either “Rap God is bad” or “1080p is bad.”

The full evidence and exactly one next test—an output-neutral packed-audio,
editable-row, native-attention, and custom-residual trace comparison between
successful Leo and failing Jude—are recorded in
`runs/ref2va_rapgod_cross_source_diagnosis_20261216/README.md`.

### Permanent no-repeat lock for the Rap God failure

The Jude cleaned Rap God coupling batch is now a closed negative-result
reference. It already tested audio `.05/.10/.20`, reference `0/.15/.30/1.0`,
energy gate on/off, normalized residuals, and the fixed `25..49` block range.
Higher audio strength only broadened motion and increased source-mouth drift;
reference `.30` damaged the mouth/teeth, reference `1.0` caused lower-face
collapse, and reference `0` or gate-off did not restore timing. Fixed Score Bias
2 increased available audio-key emphasis but did not produce a defensible
timing improvement or solve Jude/RDJ/Hemsworth.

Do not repeat generic audio-strength, reference-strength, gate, routing, block,
or fixed Score Bias 2 sweeps for this failure. Any future work must begin with
the output-neutral trace test in the diagnosis README or introduce a genuinely
new mechanism with one falsifiable hypothesis. Do not alter the accepted `.05/.15`
production baseline based on another unguided parameter result.

## 2026-12-16 output-neutral Leo/Jude trace result

The requested matched trace was completed on the persistent baseline worker,
with the same cleaned Rap God WAV in both cases. The transport is PCM16 mono,
32 kHz, 4.450 seconds, SHA-256
`2c56dd1b3bc4a965b7281789c059b62703db18a819402832eb23cb920cec74a6`.
Leo used `576x576`; Jude used `576x1024`; both used 107 frames, seed `424242`,
25-step `res_multistep`/simple sampling, official Ref2VA, FP16 video VAE,
FP32 audio VAE, dense attention, LipForcing, exact audio lock, `.05/.15`
coupling, energy gate on, global routing, reference steps `0..100`, and
`score_bias_enabled=false`.

- Leo prompt `de0570e2-97e3-4a89-bf55-d085698fd5ef`; run directory
  `runs/ref2va_rapgod_trace_leo_vs_jude_20261216/leo/`.
- Jude prompt `46a43435-38cd-43b1-947d-50b925b940c3`; run directory
  `runs/ref2va_rapgod_trace_leo_vs_jude_20261216/jude/`.
- Both histories completed and both downloaded outputs are present. Trace
  artifacts were retrieved through the run-tag marker using
  `scripts/download_h3_trace.py`.

Strict output-neutral tracing selected blocks `25,37,44,49` and steps `2,12,22`.
It captured mask metadata, total block/segment trajectory residuals, and source
drift. Native cross-stream attention capture was disabled, so no native audio
key-mass or key-time claim is made from this run.

The approximate first-two-second editable-mask results were Leo mean `0.10599`
with `12.08%` active rows and Jude mean `0.09350` with `10.84%` active rows.
Jude has slightly less editable coverage, but not an early all-mask blackout;
the mask remained stable over the captured steps. Mean block residuals showed
the clearest divergence at late block 49: Jude `ref_img` `1.6423` versus Leo
`1.3527` (about 21% higher), while Jude audio was `1.0591` versus Leo `1.0157`
(about 4% higher). These are whole-segment block trajectory metrics, not
isolated custom residuals, and do not prove signed cancellation. Whole-latent
source drift was lower for Jude than Leo in the early buckets, so it is not a
mouth-specific metric or a lipsync score.

Decision: audio transport and early editable-row availability are present. The
trace supports a source-conditioned trajectory/reference interaction, with
slightly lower Jude mask coverage and stronger late reference/video movement,
but it does not identify whether early native audio selection or post-attention
audio/reference cancellation is decisive. The one next test is diagnostic-only
instrumentation of custom audio residual, gate, reference residual, signed
cancellation, and native editable-video-to-audio key mass/time on the same pair.
Do not repeat strength/reference/gate/Score Bias sweeps.


## 2026-12-16 final Rap God root-cause diagnostic

The output-neutral diagnostic matrix is complete under
\`runs/ref2va_rapgod_root_cause_diagnostic_20261216/README.md\`. It used the
same cleaned Rap God PCM16 mono 32-kHz WAV (4.450 s, SHA-256
\`2c56dd1b3bc4a965b7281789c059b62703db18a819402832eb23cb920cec74a6\`) on
four completed persistent-baseline runs:

- successful Titanic Leo, \`576x576\`;
- failing Jude, \`576x1024\`;
- successful RDJ low, \`1248x704\`;
- failing RDJ high, \`1920x1088\`.

All four used the official Ref2VA checkpoint, FP16 video VAE, FP32 audio VAE,
dense attention, 25-step \`res_multistep\`/simple sampling, seed \`424242\`,
LipForcing, exact audio lock, coupling \`.05/.15\`, energy gate on, reference
steps \`0..100\`, and \`score_bias_enabled=false\`. Every history completed and
every trace was retrieved through its server-side marker.

### Conclusion before any future test

This is not an audio transport, duration, audio-lock, or energy-gate bug. The
custom early audio residual and gate are present and nearly the same across
Leo, Jude, RDJ low, and RDJ high. There is no first-two-second audio blackout.
The observed early failure means the model receives the Rap God signal but does
not convert it into the correct mouth latent direction for the failing source
condition.

The evidence separates two mechanisms:

1. **RDJ high has a concrete resolution/packing mismatch.** RDJ low has aligned
   target/reference video grids, each \`27,456\` rows. RDJ high has \`65,280\`
   target-video rows but only \`32,256\` reference rows because the native
   reference canvas remains capped. Audio remains \`356\` rows. The target-audio
   share drops from \`0.591%\` to \`0.344%\`; editable-video attention shifts
   from approximately \`0.68\` target-video mass and \`0.16\` reference mass to
   \`0.76\` target-video mass and \`0.10\` reference mass. This is the direct
   resolution-dependent RDJ failure signature.

2. **Jude is a source-conditioned learned-mapping failure, not merely a
   resolution failure.** Jude's target/reference grids are aligned. It has
   slightly lower global editable mask coverage than Leo and a larger late
   block-49 target/reference trajectory disruption, while its custom audio
   residual is comparable. RDJ low succeeds despite having even lower native
   audio attention than Jude, so scalar audio dilution cannot be the cause.
   Jude's visual queries preserve identity and produce some generic movement,
   but the learned joint-attention path does not reliably map this Rap God
   sequence to phoneme-shaped mouth motion at the correct times.

Qwen vision contributes reference/video vision conditioning and text hidden
states; it is not a phoneme recognizer. H3 exposes audio-VAE latent rows to the
same packed DiT attention system. The current coupling node is a residual
amplitude heuristic, not a learned phoneme-to-mouth mapper. Therefore
\`audio_strength\`, \`reference_strength\`, gate changes, and Score Bias can
alter motion amplitude or attention allocation but cannot repair the missing
source-conditioned mapping.

### Engineering decision

The manager-level root cause is:

> The current Ref2VA model has a source- and resolution-dependent joint-attention
> failure mode. Rap God is correctly encoded and injected, but the learned
> visual-to-audio-to-mouth mapping is unstable for Jude, while high-resolution
> RDJ additionally enters a mismatched target/reference token-grid regime.

Do not repeat current-weight audio-strength, reference-strength, energy-gate,
routing, block-range, or fixed Score Bias 2 sweeps. The previous experiments
already established that higher audio strength broadens motion and source-mouth
drift, reference \`1.0\` damages the lower face, gate-off/reference-zero does not
restore timing, and Score Bias 2 increases movement without defensible word
timing. This is now a permanent no-repeat lock.

The one next falsifiable engineering test, if product work is explicitly
reopened, is a separately scoped trained phoneme/landmark-conditioned audio
adapter with the accepted Ref2VA checkpoint, VAE, attention backend, mask,
seed, and sampling contract fixed. It must improve event-localized mouth timing
on Jude and high-RDJ while preserving matched-neutral upper-face, background,
identity, and lower-face texture metrics. Until such a new mechanism exists,
the dense native Ref2VA baseline remains production.

## Qualification: successful high-resolution Rap God counterexamples

The successful baseline runs named **What Makes People Attractive**, **How to
Make Mean Women Tiptoe**, and **Let Them** used the same cleaned Rap God WAV
at \`1504x1088\`. Their success means high resolution is not a sufficient
failure condition and \`1504x1088\` is not yet a proven universal limit.

Using the current \`adapt_canvas\` rules, those runs still have a larger
target grid than reference grid, but their target video has approximately
51,136 rows versus RDJ high's 65,280. The fixed 356 audio rows therefore
compete with less target-token mass. This makes resolution a context-load
stress factor. It does not explain why some sources remain successful.

The corrected model is a source-conditioned attention-basin failure under
variable packed-context load. RDJ high crosses the failure boundary for that
source; the successful 1504x1088 sources remain in a favorable basin. Jude
fails at 576x1024 with aligned target/reference grids, so Jude cannot be
explained by resolution alone. Its visual queries are incompatible with the
current learned audio-to-mouth mapping for this source.

A single RDJ-only 1504x1088 baseline comparison would be logically useful:
same source, same Rap God WAV, same seed and graph, resolution as the only
changed variable. Improvement would prove that context load contributes to
RDJ's failure; no improvement would show that RDJ source compatibility is
dominant. Either outcome would not diagnose Jude and is not a reason to run
another parameter sweep.

## 2026-12-16 correction: Rap God edge-case ledger

No additional inference is authorized from this section. The observations must
be interpreted as a matrix; no single isolated cause is established.

| Case | Result | Interpretation |
| --- | --- | --- |
| Jude 576x1024 + cleaned Despacito or Discord | Good/very good, per completed baseline batch | Jude is not globally unusable and the source is not sufficient to predict failure |
| Jude 576x1024 + cleaned Rap God | Very bad; only some words align and useful motion is weak in roughly the first two seconds | Rap God-specific Jude failure |
| Jude 576x1024 + unclean Rap God | Also very bad | Cleaning is not the sole cause |
| Leo + cleaned Rap God | Good | Rap God is not globally unusable |
| RDJ low / 704-class + Rap God | Good | RDJ is not globally incompatible with Rap God |
| RDJ 1920x1088 + Rap God | Bad | Resolution/context affects this RDJ case, but is not a universal cause |
| What Makes People Attractive, How to Make Mean Women Tiptoe, and Let Them at 1504x1088 + Rap God | Good | High resolution alone is not sufficient to cause failure |
| Hemsworth + Rap God | Bad; Chris Evans was reported average | The same audio has source-dependent outcomes |

The previous four-way trace used the same cleaned Rap God WAV while changing
source and canvas. It proved that audio transport, exact audio lock, early
editable rows, gate state, and custom residual presence were normal. It did
not compare Jude plus Rap God against Jude plus a known-good audio with the
same output-neutral instrumentation. Therefore it did not prove a specific
Jude-only tensor mechanism.

The global mask numbers do not prove a misplaced mouth mask. The trace shows
an active lower-face region, but not a mouth-landmark measurement. Since the
same Jude source works with other audios, mask weakness or source corruption
alone cannot explain the Rap God-only failure.

The corrected engineering statement is a source-audio-context interaction:
audio-only, source-only, resolution-only, and fixed coupling-parameter causes
are each insufficient. “Source-conditioned learned-mapping failure” is a
hypothesis label, not a confirmed microscopic root cause, and must not be
reported as certainty.

There is no confirmed current-baseline fix for Jude. The prior strength,
reference, gate, and Score Bias experiments did not restore word timing. No
additional inference or parameter sweep is scheduled; this ledger is the
complete documented state until the user explicitly reopens testing.
