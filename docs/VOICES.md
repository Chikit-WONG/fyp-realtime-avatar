# Voice capability and naturalness

English | [简体中文](VOICES.zh-CN.md)

Checked against the retained deployed code/configuration on 2026-10-29. This is an implementation inspection, not a new listening test.

## Current capability

| System | Speech generator | Selection today |
| --- | --- | --- |
| dh-engine r13 | VoxCPM2 service with registered reference speech | Ordinary page has start/end only and uses the configured default. Internal asset registration/preview and voice resolution exist; a user-facing selector has not been delivered or tested. |
| LiveAct r6b / MuseTalk R8c | CosyVoice3 zero-shot reference voice | One fixed startup reference. No accepted voice picker on the historical pages. |
| Public three-model candidate | CosyVoice-300M-SFT | Service reports `speakers` through `/health` and validates the requested built-in speaker. Generated configs currently use `中文女`. |

r13's public WebSocket uses the native default voice. Its internal session route can resolve a registered voice. Do not bypass internal access control or use an invented speaker ID. A cache called “chatterbox-voices” does not mean the running r13 service is Chatterbox.

Code evidence: retained r13 service configuration and gateway `serve_websocket`/`resolve_voice`; retained historical TTS registration; public [TTS service](../services/cosyvoice_server.py) and [config composer](../tools/compose_configs.py).

## Why a voice may sound artificial

A reference can transfer an unhelpful tone or recording style; the speech model may generate flat prosody; independent short sentence/chunk synthesis can sound disjointed; clipping, resampling or buffering may introduce audible artefacts. These are hypotheses to separate, not a diagnosis of this recording. The visual renderer does not alone determine voice quality. A better timbre also does not necessarily fix prosody or continuity.

## r13 improvement scope

1. Preserve the current voice as the baseline. Use only a small permitted library with exact recording transcripts and hashes; do not publish raw reference clips automatically.
2. Generate identical short, long, numerical and emotional sentences with fixed settings. Review pronunciation, timbre, prosody, joins, clipping and silence.
3. Add preview and per-session selection in an independent r13 candidate. Validate the chosen voice before connection. Apply changes on the next conversation, not halfway through streaming audio.
4. Store a non-sensitive voice identifier/config hash in trial evidence. Invalid choices should produce a clear error, not silently switch voice.
5. Compare speech-end to first decoded answer audio, interruption stop and recovery alongside naturalness. Keep voice fixed during pose/queue ablations; treat a TTS model change as a separate experiment.

Deliverable: a working selector, audible samples and measured results. Those are still pending; this document does not claim that voice naturalness has improved.
