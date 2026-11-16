"""Bounded, append-only clients for a future independently qualified voice job.

No model loading, allocation, public catalog activation, credential discovery or
retry. Callers must supply the existing authenticated gateway credential through
its normal environment. CPU fixtures are always labelled; they cannot produce a
receipt accepted by the public catalog packager.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import time
from urllib.parse import urlsplit
import wave

import httpx

SHA = re.compile(r"[a-f0-9]{64}\Z")
VOICE = re.compile(r"voice_[A-Za-z0-9_]{1,80}\Z")
SPEAKER = re.compile(r"spk_[A-Za-z0-9_]{1,96}\Z")
LIMIT = 4 * 1024 * 1024
PROFILES = {
    "female": "An adult woman, a warm clear voice, speaking conversational Mandarin at a relaxed everyday pace",
    "male": "An adult man, a warm clear voice, speaking conversational Mandarin at a relaxed everyday pace",
}
REFERENCE_TEXT = "早上好。别着急，我们先把今天最重要的一件事做好，剩下的慢慢来。"
TEXTS = (
    REFERENCE_TEXT,
    "你想先喝杯水，还是先聊聊今天的安排？",
    "明天下午三点半开会，预算是二百三十八元五角，记得提前十分钟到。",
    "今天辛苦了。没做好也没关系，我们休息一下，再一起想办法。",
    "做好小组项目，可以先确定目标，再把任务分给合适的人，最后定期一起检查进度，遇到问题及时沟通。",
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def unique_json(raw):
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise ValueError("duplicate JSON field")
            out[key] = value
        return out
    return json.loads(raw, object_pairs_hook=pairs)


def save(path, data):
    raw = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    with Path(path).open("xb") as stream:
        stream.write(raw)
    return digest(raw)


def local_url(url):
    parts = urlsplit(url)
    if (parts.scheme != "http" or parts.hostname != "127.0.0.1" or
            parts.username is not None or parts.password is not None or
            parts.path not in ("", "/") or parts.query or parts.fragment or
            parts.port is None or not 1024 <= parts.port <= 65535):
        raise ValueError("an explicit loopback service port is required")
    return url.rstrip("/")


def contained(root, name):
    root = Path(root).resolve()
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError("relative contained path required")
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("symlink is not an immutable input")
    if not current.resolve().is_relative_to(root):
        raise ValueError("path escapes source root")
    return current


def compile_manifest(root, manifest):
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError("nonempty source manifest required")
    rows = []
    for name, expected in manifest.items():
        path = contained(root, name)
        raw = path.read_bytes()
        if not isinstance(expected, str) or not SHA.fullmatch(expected) or digest(raw) != expected:
            raise ValueError("source digest mismatch")
        if path.suffix == ".py":
            compile(raw, str(path), "exec", dont_inherit=True)
        rows.append(dict(path=name, sha256=expected, whole_module_compiled=path.suffix == ".py"))
    return rows


def wav_info(raw, minimum=.5, maximum=30):
    if (not isinstance(raw, bytes) or len(raw) > LIMIT or len(raw) < 44 or
            raw[:4] != b"RIFF" or raw[8:12] != b"WAVE" or
            struct.unpack("<I", raw[4:8])[0] + 8 != len(raw)):
        raise ValueError("incomplete or non-RIFF WAV")
    with wave.open(io.BytesIO(raw), "rb") as sound:
        rate, frames = sound.getframerate(), sound.getnframes()
        if (sound.getnchannels() != 1 or sound.getsampwidth() != 2 or
                sound.getcomptype() != "NONE" or rate not in (16000, 24000, 48000) or
                not minimum <= frames / rate <= maximum):
            raise ValueError("expected bounded mono PCM16 WAV")
        pcm = sound.readframes(frames)
        if len(pcm) != frames * 2:
            raise ValueError("truncated PCM")
    values = [x[0] for x in struct.iter_unpack("<h", pcm)]
    peak = max(abs(x) for x in values)
    rms = math.sqrt(sum(x*x for x in values) / len(values)) / 32768
    # Report measurements; no threshold automatically proves speech or quality.
    return dict(sample_rate=rate, frames=frames, seconds=frames/rate, pcm_sha256=digest(pcm),
                peak=peak/32768, rms=rms, full_scale_samples=sum(abs(x) >= 32767 for x in values))


def reference_request(profile, seed):
    if profile not in PROFILES or type(seed) is not int or seed not in (1001, 1002, 1003):
        raise ValueError("request outside the six planned reference attempts")
    return dict(model="voxcpm2", input="("+PROFILES[profile]+")"+REFERENCE_TEXT,
                voice="default", response_format="wav", stream=False, seed=seed)


def reviewed_reference(raw, review):
    info = wav_info(raw, 5, 30)
    if review.get("reference_sha256") != digest(raw) or review.get("text") != REFERENCE_TEXT:
        raise ValueError("review belongs to another recording")
    for field in ("listened_to_complete_audio", "transcript_matches", "description_not_spoken",
                  "no_truncated_end", "no_clipping_heard", "reference_use_authorized"):
        if review.get(field) is not True:
            raise ValueError("complete listening review is required: " + field)
    if review.get("heard_profile") not in PROFILES or not isinstance(review.get("observations"), str) or not review["observations"].strip():
        raise ValueError("heard profile and listening observations required")
    if info["full_scale_samples"]:
        raise ValueError("full-scale samples require a different reference; preserve this attempt")
    return info


def normalize_reference(source, destination, review, ffmpeg):
    source, destination = Path(source), Path(destination)
    raw = source.read_bytes()
    before = reviewed_reference(raw, review)
    if destination.exists():
        raise FileExistsError("never overwrite a previous normalized reference")
    cmd = [str(ffmpeg), "-nostdin", "-v", "error", "-n", "-i", str(source),
           "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(destination)]
    result = subprocess.run(cmd, capture_output=True, timeout=30)
    proof = dict(command=cmd, exit=result.returncode, stderr=result.stderr.decode("utf-8", errors="replace"),
                 input_sha256=digest(raw), crop=False, trim=False, pad=False, speed_change=False)
    if result.returncode:
        save(destination.with_suffix(".conversion-failed.json"), proof)
        raise ValueError("reference conversion failed; partial output retained")
    after = wav_info(destination.read_bytes(), 5, 30)
    if after["sample_rate"] != 16000 or abs(after["seconds"]-before["seconds"]) > 1/16000:
        save(destination.with_suffix(".conversion-failed.json"), dict(proof, output=after))
        raise ValueError("conversion changed reference duration")
    proof.update(output_sha256=digest(destination.read_bytes()), input=before, output=after)
    save(destination.with_suffix(".conversion.json"), proof)
    return proof


def proxy_completion(raw, speaker, text):
    # The existing proxy can close HTTP 200 normally after swallowing an upstream
    # HTTPError. Require its original success log, not just a complete WAV header.
    marker = ("tts spk=" + speaker + " " + repr(text[:40]) + ": ").encode("utf-8")
    lines = raw.split(b"\n")
    candidates = [line for line in lines if marker in line]
    if len(candidates) != 1 or b"aborted:" in candidates[0]:
        raise ValueError("missing, duplicate or aborted original TTS completion")
    tail = candidates[0].split(marker, 1)[1]
    match = re.fullmatch(rb"first_pcm=(\d+ms) total=(\d+)ms\r?", tail)
    if not match:
        raise ValueError("original proxy did not report generated PCM completion")
    # Serial private audition phase must have exactly one synthesis, not a live
    # request interleaved with it. All unexpected terminal records fail closed.
    terminals = [line for line in lines if b"tts spk=" in line and (b"total=" in line or b"aborted:" in line)]
    if terminals != candidates:
        raise ValueError("concurrent or unrelated synthesis in audition interval")
    return dict(original_line=candidates[0].decode("utf-8"), log_slice_sha256=digest(raw),
                original_success_marker=True, total_ms=int(match[2]))


class AuditionClient:
    """An exclusive serial client. The destination must be new for every phase.

    Live construction is gated outside this class by validated_live(); tests must
    use synthetic_fixture=True, propagated into every receipt without overrides.
    """
    def __init__(self, output, omni_url, gateway_url, token, assets, proxy_log,
                 configuration_sha256, binding, deadline_epoch, *, synthetic_fixture=True):
        self.omni_url, self.gateway_url = local_url(omni_url), local_url(gateway_url)
        if not isinstance(token, str) or not token or "\n" in token or "\r" in token:
            raise ValueError("normal authenticated gateway credential required")
        if not isinstance(configuration_sha256, str) or not SHA.fullmatch(configuration_sha256):
            raise ValueError("bound TTS configuration required")
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.assets, self.proxy_log = Path(assets), Path(proxy_log)
        self.config, self.binding = configuration_sha256, dict(binding)
        self.deadline = deadline_epoch
        self.synthetic_fixture = synthetic_fixture
        self._token = token
        self._client = httpx.Client(trust_env=False, follow_redirects=False)
        save(self.output/"phase.json", dict(binding=self.binding, tts_configuration_sha256=self.config,
             synthetic_fixture=self.synthetic_fixture, epoch=time.time(), public_catalog_activated=False))

    def close(self):
        self._client.close()

    def _remaining(self):
        left = self.deadline-time.time()
        if not 0 < left <= 7200:
            raise TimeoutError("expired or invalid independent job deadline")
        return min(left, 180)

    def _capture(self, attempt, url, *, payload=None, data=None, files=None, authenticated=False):
        attempt.mkdir(exist_ok=False)
        start = time.time()
        safe_request = dict(url=url, json=payload, form=data, has_file=files is not None,
                            authenticated=authenticated, binding=self.binding, epoch=start)
        save(attempt/"request.json", safe_request)
        response_file = attempt/"response.bin"
        receipt = dict(start_epoch=start, synthetic_fixture=self.synthetic_fixture, complete=False)
        try:
            headers = {"Authorization": "Bearer "+self._token} if authenticated else {}
            with self._client.stream("POST", url, json=payload, data=data, files=files,
                                     headers=headers, timeout=httpx.Timeout(self._remaining(), connect=5)) as response:
                receipt.update(status=response.status_code, content_type=response.headers.get("content-type", ""))
                length = response.headers.get("content-length")
                if length is not None and (not length.isdecimal() or int(length) > LIMIT):
                    raise ValueError("invalid or oversized Content-Length")
                received = 0
                with response_file.open("xb") as stream:
                    if response.headers.get("content-encoding", "identity") != "identity":
                        raise ValueError("encoded audio response is not an original WAV body")
                    for chunk in response.iter_raw():
                        self._remaining()
                        received += len(chunk)
                        if received > LIMIT:
                            raise ValueError("response exceeds bounded capture")
                        stream.write(chunk)
                receipt.update(bytes=received, sha256=digest(response_file.read_bytes()))
                if response.status_code != 200:
                    raise ValueError("HTTP request failed: "+str(response.status_code))
                if length is not None and received != int(length):
                    raise ValueError("incomplete HTTP response")
                receipt["complete"] = True
        except Exception as exc:
            # Exception types only: avoid accidentally recording credentials from
            # transport diagnostics. Original response bytes remain inspectable.
            receipt.update(error_type=type(exc).__name__, complete=False)
            raise
        finally:
            receipt["end_epoch"] = time.time()
            if response_file.exists():
                receipt.update(retained_bytes=response_file.stat().st_size,
                               retained_sha256=digest(response_file.read_bytes()))
            save(attempt/"http-receipt.json", receipt)
        return response_file.read_bytes(), receipt

    def references(self):
        results = []
        for profile in PROFILES:
            for seed in (1001, 1002, 1003):
                attempt = self.output/(profile+"-"+str(seed))
                try:
                    raw, response = self._capture(attempt, self.omni_url+"/v1/audio/speech",
                                                  payload=reference_request(profile, seed))
                    if response["content_type"].split(";", 1)[0] not in ("audio/wav", "audio/x-wav", "application/octet-stream"):
                        raise ValueError("reference endpoint returned a non-audio type")
                    info = wav_info(raw, 5, 30)
                    with (attempt/"reference.wav").open("xb") as stream:
                        stream.write(raw)
                    result = dict(profile_intent=profile, seed=seed, sha256=digest(raw), measurement=info,
                                  generation_response_complete=True, listening_review_complete=False,
                                  actual_gender_verified=False, naturalness_improved=None,
                                  synthetic_fixture=self.synthetic_fixture)
                except Exception as exc:
                    result = dict(profile_intent=profile, seed=seed, error_type=type(exc).__name__,
                                  generation_response_complete=False, synthetic_fixture=self.synthetic_fixture)
                # Failed or uncertain attempts are never retried or overwritten.
                save(attempt/"result.json", result)
                results.append(result)
        save(self.output/"reference-results.json", results)
        return results

    def register(self, voice_id, raw, review, name):
        if not isinstance(voice_id, str) or not VOICE.fullmatch(voice_id) or voice_id in ("voice_native_default", "voice_native_hi"):
            raise ValueError("new non-builtin voice id required")
        info = reviewed_reference(raw, review)
        if info["sample_rate"] != 16000:
            raise ValueError("reviewed registration input must be mono 16kHz PCM16")
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 40:
            raise ValueError("bounded display name required")
        if (self.assets/(voice_id+".json")).exists() or (self.assets/(voice_id+".request")).exists():
            raise ValueError("preexisting/uncertain registration needs read-only reconciliation, never POST again")
        attempt = self.output/("register-"+voice_id)
        raw_meta, _ = self._capture(attempt, self.gateway_url+"/internal/voices/"+voice_id,
            data=dict(name=name, lang="zh", prompt_text=REFERENCE_TEXT),
            files={"audio": ("reference.wav", raw, "audio/wav")}, authenticated=True)
        metadata = unique_json(raw_meta)
        stored = contained(self.assets, voice_id+".json").read_bytes()
        meta = unique_json(stored)
        fingerprint = digest(raw+json.dumps([name, "zh", REFERENCE_TEXT], ensure_ascii=False).encode())
        if (meta != metadata or meta.get("voice_id") != voice_id or meta.get("status") != "ready" or
                meta.get("lang") != "zh" or meta.get("backend_mode") != "reference" or
                meta.get("prompt_text") != REFERENCE_TEXT or meta.get("source_fingerprint") != fingerprint or
                not isinstance(meta.get("spk_id"), str) or not SPEAKER.fullmatch(meta["spk_id"]) or
                contained(self.assets, voice_id+".wav").read_bytes() != raw):
            raise ValueError("normal ready registration did not match submitted reference")
        proof = dict(voice_id=voice_id, speaker=meta["spk_id"], asset_sha256=digest(stored),
                     reference_sha256=digest(raw), review=review, synthetic_fixture=self.synthetic_fixture,
                     registered_via_unchanged_authenticated_route=True, public=False)
        save(attempt/"registration.json", proof)
        return proof

    def auditions(self, voice_id, speaker, asset_sha256):
        if not isinstance(voice_id, str) or not VOICE.fullmatch(voice_id) or not SPEAKER.fullmatch(speaker) or not SHA.fullmatch(asset_sha256):
            raise ValueError("bound voice required")
        if voice_id == "voice_native_default":
            if digest(speaker.encode()) != asset_sha256:
                raise ValueError("builtin binding mismatch")
        else:
            raw = contained(self.assets, voice_id+".json").read_bytes()
            meta = unique_json(raw)
            if digest(raw) != asset_sha256 or meta.get("spk_id") != speaker or meta.get("status") != "ready":
                raise ValueError("ready asset changed")
        results = []
        for index, text in enumerate(TEXTS):
            attempt = self.output/(voice_id+"-sentence-"+str(index+1))
            if self.proxy_log.stat().st_size > 64*1024*1024:
                raise ValueError("proxy log exceeds bounded audition input")
            before = self.proxy_log.read_bytes()
            if before and not before.endswith(b"\n"):
                raise ValueError("request begins inside an unfinished original log line")
            try:
                if voice_id != "voice_native_default" and digest(contained(self.assets, voice_id+".json").read_bytes()) != asset_sha256:
                    raise ValueError("voice changed before audition")
                raw, response = self._capture(attempt, self.gateway_url+"/internal/voices/"+voice_id+"/preview",
                                               payload={"text": text}, authenticated=True)
                if response["content_type"].split(";", 1)[0] not in ("audio/wav", "audio/x-wav"):
                    raise ValueError("preview is not WAV")
                info = wav_info(raw, .5, 30)
                after = self.proxy_log.read_bytes()
                if not after.startswith(before):
                    raise ValueError("proxy log replaced or truncated")
                section = after[len(before):]
                with (attempt/"proxy-original.log").open("xb") as stream:
                    stream.write(section)
                completion = proxy_completion(section, speaker, text)
                if voice_id != "voice_native_default" and digest(contained(self.assets, voice_id+".json").read_bytes()) != asset_sha256:
                    raise ValueError("voice changed during audition")
                with (attempt/"audition.wav").open("xb") as stream:
                    stream.write(raw)
                result = dict(voice_id=voice_id, speaker=speaker, lang="zh", text=text,
                    asset_sha256=asset_sha256, audio_sha256=digest(raw), measurement=info,
                    tts_configuration_sha256=self.config, binding=self.binding,
                    synthesis_complete=True, listening_review_complete=False,
                    synthetic_fixture=self.synthetic_fixture, original_proxy_completion=completion,
                    proxy_original_LF_start=before.count(b"\n")+1,
                    preview_original_preempt=True, seed_controlled=False,
                    speed_change=False, ordinary_text_unchanged=True)
            except Exception as exc:
                result = dict(voice_id=voice_id, text=text, error_type=type(exc).__name__,
                              synthesis_complete=False, synthetic_fixture=self.synthetic_fixture)
            save(attempt/"synthesis-receipt.json", result)
            results.append(result)
        save(self.output/(voice_id+"-audition-results.json"), results)
        return results


def validated_live(deployment, ready, qualification, frozen, scope, environ):
    """Validate a future controller's inputs. No existing job is accepted by name.

    This module is not a launcher. Until a new controller actually supplies these
    receipts it cannot be used for GPU synthesis through the production factory.
    """
    source_root = Path(deployment)
    root = source_root.resolve()
    if not root.name.startswith("fyp-r13-voice-") or source_root.is_symlink():
        raise ValueError("new independent voice deployment required")
    binding = ready.get("binding")
    if not isinstance(binding, dict) or set(binding) != {"job", "reservation", "payload_sha256"}:
        raise ValueError("missing job binding")
    if (not re.fullmatch(r"[1-9][0-9]{0,9}", str(binding["job"])) or
            not re.fullmatch(r"r-[0-9a-f]{32}", str(binding["reservation"])) or
            not SHA.fullmatch(str(binding["payload_sha256"]))):
        raise ValueError("invalid job binding")
    if binding != {"job": environ.get("SLURM_JOB_ID"), "reservation": environ.get("DH_RESERVATION"),
                   "payload_sha256": environ.get("DH_PAYLOAD_SHA256")}:
        raise ValueError("job environment mismatch")
    if (scope.get("scope_verified") is not True or scope.get("job") != binding["job"] or
            scope.get("node") != ready.get("node") or scope.get("slurm_step") != ready.get("step")):
        raise ValueError("verified live job/node/step required")
    if (qualification.get("passed") is not True or qualification.get("gpu_used") is not False or
            qualification.get("payload_sha256") != binding["payload_sha256"] or
            frozen.get("payload_sha256") != binding["payload_sha256"]):
        raise ValueError("new qualification and frozen source binding required")
    for name in ("whole_module_compile", "actual_module_imports", "CPU_HTTP_WebRTC", "entry", "source_models",
                 "allocator", "TTS_libraries", "independent_final_audit"):
        if qualification.get(name) is not True:
            raise ValueError("missing qualification: "+name)
    for name in ("service_ready", "owned_gpu_admission", "private_cache_verified", "budget_reserved"):
        if ready.get(name) is not True:
            raise ValueError("missing runtime prerequisite: "+name)
    for name in ("assets", "voice_cache", "proxy_log"):
        path = contained(root, ready[name])
        if not path.exists():
            raise ValueError("missing independently owned runtime path")
    config = contained(root, ready["tts_configuration_path"]).read_bytes()
    if digest(config) != ready.get("tts_configuration_sha256"):
        raise ValueError("TTS configuration changed")
    return binding
