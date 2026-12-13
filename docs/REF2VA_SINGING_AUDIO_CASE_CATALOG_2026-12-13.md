# Ref2VA singing/rap input catalog

Date: 2026-12-13

The workspace input package is stored at:

`runs/ref2va_singing_audio_source_catalog_20261213/`

It contains byte-preserving copies of:

- the RDJ Iron Man speaking close-up;
- the accepted Hemsworth portrait source;
- the Titanic Leo acceptance-gate source;
- the historical Tom Holland controlled source;
- `dspacito.wav`;
- `output (8)_extracted.wav`;
- `rap_goddd.mp3`;
- `umbrella_00m20_00m25.wav`.

The local catalog `README.md` and `manifest.json` record the original paths,
copy paths, SHA256 hashes, duration, resolution, frame rate, sample rate, and
channels. The catalog copies were verified byte-for-byte against the original
workspace assets.

## RDJ source

The preferred RDJ candidate is:

`lipsync/Iron Man： Truth is, I am Iron Man - Ace (1080p, h264).mp4`

It is a 5.679-second, 1920x1080, 29.97-fps speaking close-up with embedded
44.1-kHz stereo AAC. It is not yet normalized to the accepted 24-fps H3 source
contract. A future RDJ run must explicitly prepare and record the crop,
duration, frame count, and audio-lock behavior before Modal inference; do not
silently substitute it into the Hemsworth graph.

## Singing/rap evaluation boundary

The four new audios are a separate singing/rap evaluation set, not ordinary
speech acceptance cases. Evaluate sustained vowels, held notes, rapid
syllables, consonant timing, instrumental gaps, mouth aperture, jaw motion,
teeth/tongue, beard or cheek preservation, and dark-mouth texture separately.
Large rhythmic mouth openings alone are not evidence of better lipsync.

The first authorized singing test should use one fixed source and one fixed
audio, the accepted dense Ref2VA settings, a same-seed neutral control, and the
existing exact-audio event-sheet protocol. Do not launch a full source/audio
matrix or strength/prompt sweep merely because these assets are catalogued.
Keep every singing/rap verdict separate from the ordinary-speech baseline and
from the rejected V4 prompt probe.
