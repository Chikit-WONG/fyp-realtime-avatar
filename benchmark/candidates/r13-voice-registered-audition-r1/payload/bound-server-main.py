"""FastAPI 入口：静态前端 + /ws 音频 WebSocket。

启动示例（mock 全链路，无需模型）:
    uvicorn server.main:app --host 0.0.0.0 --port 8000
真实组件通过环境变量切换，见 server/config.py 与 scripts/start_server.sh。
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import re
import struct
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import CONFIG
from .session import Components, LangBundle, Session

logging.basicConfig(
    level=CONFIG.server.log_level,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("main")
# One LiveAct audio POST every 80 ms would otherwise write ~12 INFO lines/s.
logging.getLogger("httpx").setLevel(logging.WARNING)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

# The public demo is intentionally single-tenant: exactly one live WebSocket
# session may drive ASR/TTS/LiveAct at a time.  The lease is released in the
# endpoint's finally block, including browser crashes and network disconnects.
# An idle holder (opened the page, no mic / no operation) can be replaced.
_ACTIVE_SESSION_SID: str | None = None
_ACTIVE_SESSION: Session | None = None
_ACTIVE_SESSION_GUARD = asyncio.Lock()


def build_components() -> Components:
    m = CONFIG.models
    from .turn.vad import build_vad
    from .turn.smart_turn import build_smart_turn
    from .turn.text_eot import build_text_eot

    # VAD 每会话一个实例（有状态）
    def vad_factory():
        return build_vad(m.vad_impl, onnx=m.silero_onnx)

    # ASR 每会话一个实例（有 cache），模型进程内共享
    asr_final = None
    if m.asr_impl == "funasr":
        from .asr.funasr_stream import FunASRStreaming, load_final_model, load_model, transcribe_final

        load_model(m.asr_model, m.asr_device)  # 预热
        if m.asr_final_model:
            try:
                load_final_model(m.asr_final_model, m.asr_device)
                asr_final = transcribe_final
            except Exception as exc:  # noqa: BLE001
                log.warning("ASR final-pass model unavailable, streaming only: %s", exc)

        def asr_factory():
            return FunASRStreaming(m.asr_model, m.asr_device, m.asr_chunk)
    elif m.asr_impl == "firered":
        from .asr.firered_aed import FireRedASR, load_model as load_firered

        load_firered(m.asr_model, m.firered_asr_root, m.asr_device, m.firered_fast_decode)

        def asr_factory():
            return FireRedASR(m.asr_model, m.firered_asr_root, m.asr_device, m.firered_fast_decode)
    elif m.asr_impl == "whisper":
        # 印地语等：Whisper 整段识别（非流式），ARMED 时预览一次、COMMIT 时定稿一次
        from .asr.whisper_asr import WhisperASR, load_model as load_whisper

        load_whisper(m.asr_whisper_model, m.asr_device)

        def asr_factory():
            return WhisperASR(m.asr_whisper_model, m.asr_device, m.asr_language)
    else:
        from .asr.mock import MockASR

        def asr_factory():
            return MockASR(CONFIG.audio.frame_ms)

    if m.llm_impl == "openai":
        from .llm.qwen_client import QwenClient

        llm = QwenClient(
            m.llm_base_url, m.llm_model, m.llm_api_key, m.llm_max_tokens, m.llm_temperature
        )
    else:
        from .llm.mock import MockLLM

        llm = MockLLM()

    if m.tts_impl in ("cosyvoice", "auk", "chatterbox", "voxcpm"):
        from .tts.cosyvoice_client import CosyVoiceClient

        # AuK / Chatterbox 都是整句生成，读超时要比 CosyVoice 宽。
        tts = CosyVoiceClient(
            m.tts_base_url,
            m.tts_sample_rate,
            timeout=90.0 if m.tts_impl in ("auk", "chatterbox", "voxcpm") else 30.0,
        )
    else:
        from .tts.mock import MockTTS

        tts = MockTTS(m.tts_sample_rate)

    smart_turn = build_smart_turn(m.smart_turn_impl, m.smart_turn_model)
    text_eot = build_text_eot(
        m.text_eot_impl, m.llm_base_url, m.llm_model, m.llm_api_key,
        m.firered_eot_dir, m.firered_eot_model,
        m.namo_eot_dir, m.namo_eot_model,
    )

    log.info(
        "components: vad=%s asr=%s llm=%s model=%s tts=%s smart_turn=%s text_eot=%s",
        m.vad_impl, m.asr_impl, m.llm_impl, m.llm_model, type(tts).__name__,
        type(smart_turn).__name__ if smart_turn else None, type(text_eot).__name__,
    )
    from .session import FragmentCache

    avatar = None
    if m.liveact_enabled:
        from .avatar import LiveActClient

        avatar_id, mask_revision = m.liveact_avatar_id, m.liveact_mask_revision
        settings_path = Path(__file__).resolve().parents[1] / "avatar_settings.json"
        if settings_path.exists():
            try:
                saved = json.loads(settings_path.read_text(encoding="utf-8"))
                if re.fullmatch(r"[0-9a-f]{6,64}", str(saved.get("avatar_id", ""))):
                    avatar_id = str(saved["avatar_id"])
                    mask_revision = int(saved.get("mask_revision") or 0)
                    log.info("avatar_settings.json -> %s rev %s", avatar_id, mask_revision)
            except (OSError, ValueError) as exc:
                log.warning("avatar_settings.json unreadable: %s", exc)
        avatar = LiveActClient(
            m.liveact_base_url,
            avatar_id,
            mask_revision,
            m.liveact_variant,
            m.liveact_resolution,
            m.liveact_stage1_audio_frames,
            prompt=m.liveact_prompt,
            chunk_schedule=m.liveact_chunk_schedule,
        )

    speaker_embedder = None
    if m.speaker_lock:
        from .turn.speaker_lock import load_speaker_embedder

        speaker_embedder = load_speaker_embedder(m.speaker_lock_model)

    return Components(
        vad_factory=vad_factory,
        asr_factory=asr_factory,
        asr_final=asr_final,
        llm=llm,
        tts=tts,
        smart_turn=smart_turn,
        text_eot=text_eot,
        frag_cache=FragmentCache(),
        avatar=avatar,
        speaker_embedder=speaker_embedder,
    )


def build_lang_bundles(comps: Components) -> None:
    """EXTRA_LANGS=hi：在同一进程里再挂一套印地语 ASR/TTS/人设。LLM、数字人共用。"""
    from .config import models_for_lang
    from .persona_store import load_persona_into_config
    from .session import FragmentCache

    for lang in [x.strip().lower() for x in CONFIG.models.extra_langs.split(",") if x.strip()]:
        if lang == CONFIG.models.lang or lang in comps.langs:
            continue
        try:
            m = models_for_lang(CONFIG.models, lang)
        except ValueError as exc:
            log.warning("skip language profile %s: %s", lang, exc)
            continue
        load_persona_into_config(models=m, lang=lang)
        if m.asr_impl == "whisper":
            from .asr.whisper_asr import WhisperASR, load_model as load_whisper

            load_whisper(m.asr_whisper_model, m.asr_device)

            def asr_factory(m=m):
                return WhisperASR(m.asr_whisper_model, m.asr_device, m.asr_language)
        else:
            asr_factory = comps.asr_factory
        if m.tts_impl in ("cosyvoice", "auk", "chatterbox", "voxcpm"):
            from .tts.cosyvoice_client import CosyVoiceClient

            tts = CosyVoiceClient(
                m.tts_base_url,
                sample_rate=m.tts_sample_rate,
                timeout=90.0 if m.tts_impl in ("auk", "chatterbox", "voxcpm") else 30.0,
            )
        else:
            tts = comps.tts
        from .turn.text_eot import build_text_eot

        text_eot = build_text_eot(
            m.text_eot_impl, m.llm_base_url, m.llm_model, m.llm_api_key,
            m.firered_eot_dir, m.firered_eot_model,
            m.namo_eot_dir, m.namo_eot_model,
        )
        comps.langs[lang] = LangBundle(
            lang=lang, models=m, asr_factory=asr_factory, tts=tts, text_eot=text_eot,
            frag_cache=FragmentCache(),
        )
        log.info(
            "language profile %s: asr=%s model=%s tts=%s@%s text_eot=%s",
            lang, m.asr_impl, Path(m.asr_whisper_model).name if m.asr_impl == "whisper" else m.asr_model,
            m.tts_impl, m.tts_base_url, type(text_eot).__name__,
        )


def _lang_bundle(lang: str | None):
    """HTTP 端点按 ?lang= 取语言档；缺省/未知回退进程默认。"""
    if COMPONENTS is None or not lang:
        return None
    return COMPONENTS.langs.get(lang.strip().lower())


def _tts_for(lang: str | None):
    b = _lang_bundle(lang)
    return b.tts if b is not None else (COMPONENTS.tts if COMPONENTS else None)


def _models_for(lang: str | None):
    b = _lang_bundle(lang)
    return b.models if b is not None else CONFIG.models


async def prewarm_openers(comps: Components, cfg) -> None:
    """把常用接话词先合成好放进共享缓存。

    LLM 被要求以这些词开头，命中后「说完 → 出声」里就不含 TTS 首包（~200ms）。
    """
    openers = [s.strip() for s in (cfg.tts_openers or "").split("|") if s.strip()]
    if not openers:
        return
    ok = 0
    for text in openers:
        try:
            chunks = [c async for c in comps.tts.synth(text, spk_id=cfg.tts_default_spk)]
        except Exception as e:  # noqa: BLE001
            log.warning("prewarm %r failed: %s", text, e)
            continue
        sr = getattr(comps.tts, "sample_rate", 24000)
        sec = sum(len(c) for c in chunks) / 2 / sr
        if sec < 0.25:
            log.warning("prewarm %r produced only %.2fs, skipped", text, sec)
            continue
        comps.frag_cache.put(text, chunks, cfg.tts_default_spk)
        ok += 1
    log.info("prewarmed %d/%d openers", ok, len(openers))


async def _start_parked_live(comps: Components) -> None:
    """Start the LiveAct GPU run before any browser connects."""
    live = comps.avatar_live
    if live is None:
        return
    try:
        await live.ensure_started()
        live._mark_warm_if_ready()
        if not live._warm.is_set():
            log.info("waiting for LiveAct parked warmup (need %.2fs video)", live._warm_video_sec())
            try:
                await asyncio.wait_for(live._warm.wait(), timeout=12.0)
            except asyncio.TimeoutError:
                log.warning(
                    "LiveAct parked run %s not warm yet (video %.2fs); serving anyway",
                    live.run_id, live.video_frames / live.fps,
                )
        log.info(
            "LiveAct parked run %s ready warm=%s video=%.2fs fed=%.2fs",
            live.run_id, live._warm.is_set(), live.video_frames / live.fps, live.fed_sec,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        log.warning("LiveAct parked run failed to start: %s", exc)


COMPONENTS: Components | None = None
HLS_CLIENT: httpx.AsyncClient | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global COMPONENTS, HLS_CLIENT
    from .persona_store import load_persona_into_config
    load_persona_into_config()
    COMPONENTS = build_components()
    try:
        build_lang_bundles(COMPONENTS)
    except Exception as e:  # noqa: BLE001
        log.warning("extra language profiles failed: %s", e)
    HLS_CLIENT = httpx.AsyncClient(
        timeout=httpx.Timeout(10.0, connect=2.0),
        limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
    )
    for tts in [COMPONENTS.tts] + [b.tts for b in COMPONENTS.langs.values() if b.tts is not COMPONENTS.tts]:
        if hasattr(tts, "probe"):
            try:
                await tts.probe()
            except Exception as e:  # noqa: BLE001
                log.warning("TTS probe failed (%s): %s", getattr(tts, "base_url", "?"), e)
    parked_task = None
    if COMPONENTS.avatar is not None:
        try:
            # 口型预热要占 LiveAct 的 GPU 队列。别人的会话占着时不能把整个
            # HTTP 启动堵在这里，页面和人设要先能打开。
            prepared = await asyncio.wait_for(COMPONENTS.avatar.prepare(), timeout=15)
            log.info("LiveAct avatar prepared: %s", prepared)
        except asyncio.TimeoutError:
            log.warning("LiveAct avatar preparation still queued after 15s; continuing startup")
        except Exception as e:  # noqa: BLE001
            log.warning("LiveAct avatar preparation failed: %s", e)
        m = CONFIG.models
        if m.liveact_transport == "push" and m.liveact_persistent:
            from .avatar import make_parked_avatar

            sr = int(getattr(COMPONENTS.tts, "sample_rate", m.tts_sample_rate))
            COMPONENTS.avatar_live = make_parked_avatar(
                COMPONENTS.avatar, sr=sr, fps=20, lease=COMPONENTS.liveact_lease,
            )
            parked_task = asyncio.create_task(_start_parked_live(COMPONENTS))
    if CONFIG.models.tts_prewarm_openers:
        try:
            await prewarm_openers(COMPONENTS, CONFIG.models)
        except Exception as e:  # noqa: BLE001
            log.warning("opener prewarm failed: %s", e)
    try:
        await _repair_cloned_voices(COMPONENTS)
    except Exception as e:  # noqa: BLE001
        log.warning("cloned voice repair failed: %s", e)
    yield
    if parked_task is not None and not parked_task.done():
        parked_task.cancel()
        try:
            await parked_task
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            pass
    if COMPONENTS.avatar_live is not None:
        try:
            await COMPONENTS.avatar_live.close()
        except Exception as e:  # noqa: BLE001
            log.warning("LiveAct parked run close failed: %s", e)
        COMPONENTS.avatar_live = None
    if hasattr(tts, "aclose"):
        await tts.aclose()
    if COMPONENTS.avatar is not None:
        await COMPONENTS.avatar.aclose()
    if HLS_CLIENT is not None:
        await HLS_CLIENT.aclose()
        HLS_CLIENT = None


app = FastAPI(title="RoadmapDemo - 实时语音对话", lifespan=lifespan)


@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api.html")
async def api_doc():
    return FileResponse(WEB_DIR / "api.html")



_identity_settings_lock = asyncio.Lock()

@app.get("/api/identity-settings")
async def get_identity_settings():
    if COMPONENTS is None or COMPONENTS.avatar is None:
        raise HTTPException(status_code=503, detail="数字人尚未就绪")
    return {"settings": COMPONENTS.avatar.identity_settings, "limits": {"gain": [0, 0.5], "mix": [0, 1]}, "experimental": True}

@app.post("/api/identity-settings")
async def set_identity_settings(payload: dict):
    from .identity_settings import validate_identity
    try:
        settings = validate_identity(payload)
        if settings["method"] != "off":
            raise ValueError("身份实验已暂停，当前仅测试 1→2→4 分块")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if COMPONENTS is None or COMPONENTS.avatar is None:
        raise HTTPException(status_code=503, detail="数字人尚未就绪")
    async with _identity_settings_lock:
        client = COMPONENTS.avatar
        previous = dict(client.identity_settings)
        if settings == previous:
            return {"settings": settings, "unchanged": True}
        live = COMPONENTS.avatar_live
        async def apply():
            if live is not None:
                await live.finish(force_cancel=True)
            client.identity_settings = settings
            client._prepared = False
            client.identity_path.write_text(json.dumps(settings, ensure_ascii=False, indent=2))
            if live is not None and not live._closed:
                await live._start_locked()
        try:
            if live is not None:
                async with live._lock:
                    await apply()
            else:
                await apply()
        except Exception as exc:
            client.identity_settings = previous
            client._prepared = False
            client.identity_path.write_text(json.dumps(previous, indent=2))
            raise HTTPException(status_code=503, detail="切换失败，设置已恢复；请重连或稍后重试") from exc
        return {"settings": settings, "run_id": live.run_id if live is not None else None, "status": "restarting_stream"}

@app.get("/healthz")
async def healthz():
    return {"ok": True}


# ---------------------------------------------------------------- 对话设置
@app.get("/api/persona")
async def get_persona(lang: str | None = None):
    from .config import (
        PERSONA_MAX_CHARS,
        control_rules,
        persona_style_options,
    )
    from .persona_store import persona_template
    m = _models_for(lang)
    template = persona_template(m.lang)
    return {
        "persona": m.persona,
        "id": f"{m.lang}-{m.persona_style}",
        "default": template["persona"],
        "default_id": template["id"],
        "persona_zh": m.persona_translation,
        "default_zh": template["persona_zh"],
        "style": m.persona_style,
        "default_style": template["style"],
        "style_options": persona_style_options(m.lang),
        "control_rules": control_rules(m.lang),
        "max_chars": PERSONA_MAX_CHARS,
        "lang": m.lang,
    }


@app.post("/api/persona")
async def set_persona(payload: dict, lang: str | None = None):
    """更新默认人设与基础风格。?lang=hi 修改印地语档。"""
    from .persona_store import apply_persona
    b = _lang_bundle(lang)
    if b is not None:
        persona = apply_persona(
            payload.get("persona"),
            translation=payload.get("persona_zh"),
            style=payload.get("style"),
            lang=b.lang,
            models=b.models,
        )
        return {
            "persona": persona,
            "persona_zh": b.models.persona_translation,
            "style": b.models.persona_style,
            "system_prompt": b.models.system_prompt,
            "lang": b.lang,
        }
    persona = apply_persona(
        payload.get("persona"),
        translation=payload.get("persona_zh"),
        style=payload.get("style"),
    )
    return {
        "persona": persona,
        "persona_zh": CONFIG.models.persona_translation,
        "style": CONFIG.models.persona_style,
        "system_prompt": CONFIG.models.system_prompt,
        "lang": CONFIG.models.lang,
    }


# ---------------------------------------------------------------- 形象设置
AVATAR_SETTINGS_PATH = Path(__file__).resolve().parents[1] / "avatar_settings.json"
_AVATAR_ASSETS = {"original.png", "overlay.jpg", "mask.png"}
_avatar_switch_lock = asyncio.Lock()


def _avatar_payload(client) -> dict:
    return {
        "avatar_id": client.avatar_id,
        "mask_revision": client.mask_revision,
        "preview_url": f"/api/avatar-image/{client.avatar_id}/original.png",
        "overlay_url": f"/api/avatar-image/{client.avatar_id}/overlay.jpg?r={client.mask_revision}",
    }


@app.get("/api/avatar-image")
async def get_avatar_image():
    if COMPONENTS is None or COMPONENTS.avatar is None:
        raise HTTPException(status_code=503, detail="数字人尚未就绪")
    return _avatar_payload(COMPONENTS.avatar)


@app.get("/api/avatar-image/{avatar_id}/{asset}")
async def get_avatar_asset(avatar_id: str, asset: str, r: int = 0):
    if asset not in _AVATAR_ASSETS or not re.fullmatch(r"[0-9a-f]{6,64}", avatar_id):
        raise HTTPException(status_code=404, detail="not found")
    if COMPONENTS is None or COMPONENTS.avatar is None or HLS_CLIENT is None:
        raise HTTPException(status_code=503, detail="数字人尚未就绪")
    url = f"{COMPONENTS.avatar.base_url}/api/avatars/{avatar_id}/{asset}"
    resp = await HLS_CLIENT.get(url, params={"r": r} if r else None)
    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail="LiveAct asset unavailable")
    return Response(
        content=resp.content,
        media_type=resp.headers.get("content-type", "application/octet-stream"),
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/avatar-image")
async def upload_avatar_image(image: UploadFile = File(...)):
    """上传形象图 → LiveAct 抠像/准备 → 切换并重开数字人流。"""
    if COMPONENTS is None or COMPONENTS.avatar is None or HLS_CLIENT is None:
        raise HTTPException(status_code=503, detail="数字人尚未就绪")
    raw = await image.read()
    if not raw or len(raw) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="图片为空或超过 20MB")
    client = COMPONENTS.avatar
    base = client.base_url
    # 抠像（BiRefNet, cuda:1）和正在跑的 WAN 在 LiveAct 同一个进程里并发，
    # 2026-09-10 20:53 实测把整个 CUDA context 打成 illegal memory access，
    # 之后所有生成都失败。先停掉直播 run，再让 LiveAct 抠像；抠像失败就用
    # 原形象把流重新拉起来。
    live = COMPONENTS.avatar_live
    stopped_live = False
    if live is not None and live.alive:
        try:
            async with live._lock:
                await live.finish(force_cancel=True)
            stopped_live = True
        except Exception as exc:  # noqa: BLE001
            log.warning("pre-matting live cancel failed: %s", exc)

    async def _restore_stream() -> None:
        if not stopped_live or live is None or live._closed:
            return
        try:
            async with live._lock:
                await live._start_locked()
        except Exception as exc:  # noqa: BLE001
            log.warning("live restart after failed matting failed: %s", exc)

    try:
        try:
            resp = await HLS_CLIENT.post(
                f"{base}/api/avatars",
                files={"image": (image.filename or "avatar.png", raw, image.content_type or "image/png")},
                timeout=httpx.Timeout(60.0, connect=2.0),
            )
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"LiveAct 不可达: {exc}") from exc
        if resp.status_code not in (200, 202):
            detail = resp.json().get("error") if resp.headers.get("content-type", "").startswith("application/json") else resp.text
            raise HTTPException(status_code=400, detail=f"LiveAct 拒绝图片: {detail}")
        avatar = resp.json().get("avatar") or {}
        avatar_id = avatar.get("avatar_id")
        if not avatar_id:
            raise HTTPException(status_code=502, detail="LiveAct 未返回 avatar_id")
        # 等抠像完成（BiRefNet 在 cuda:1，通常几秒）。
        deadline = asyncio.get_running_loop().time() + 90.0
        while True:
            status_resp = await HLS_CLIENT.get(f"{base}/api/avatars/{avatar_id}")
            status = (status_resp.json() or {}).get("avatar") or {}
            if status.get("status") == "ready":
                break
            if status.get("status") == "failed":
                raise HTTPException(status_code=400, detail=f"抠像失败: {status.get('error') or 'unknown'}")
            if asyncio.get_running_loop().time() > deadline:
                raise HTTPException(status_code=504, detail="抠像超时，请稍后重试")
            await asyncio.sleep(0.4)
    except Exception:
        await _restore_stream()
        raise
    revision = int(status.get("revision") or 0)

    async with _avatar_switch_lock:
        previous = (client.avatar_id, client.mask_revision)
        if previous == (avatar_id, revision):
            await _restore_stream()
            return {**_avatar_payload(client), "unchanged": True}
        live = COMPONENTS.avatar_live

        async def apply():
            if live is not None:
                await live.finish(force_cancel=True)
            client.avatar_id = avatar_id
            client.mask_revision = revision
            client._prepared = False
            await client.prepare()
            if live is not None and not live._closed:
                await live._start_locked()

        try:
            if live is not None:
                async with live._lock:
                    await apply()
            else:
                await apply()
        except Exception as exc:  # noqa: BLE001
            log.warning("avatar switch failed, restoring %s: %s", previous, exc)
            client.avatar_id, client.mask_revision = previous
            client._prepared = False
            try:
                await client.prepare()
                if live is not None and not live._closed:
                    async with live._lock:
                        await live._start_locked()
            except Exception as exc2:  # noqa: BLE001
                log.warning("avatar restore failed: %s", exc2)
            raise HTTPException(status_code=503, detail="切换形象失败，已恢复原形象；请稍后重试") from exc
        try:
            AVATAR_SETTINGS_PATH.write_text(
                json.dumps({"avatar_id": avatar_id, "mask_revision": revision}, indent=2),
                encoding="utf-8",
            )
        except OSError as exc:
            log.warning("avatar_settings.json write failed: %s", exc)
        log.info("avatar switched -> %s rev %s", avatar_id, revision)
        return {**_avatar_payload(client), "status": "restarting_stream", "run_id": live.run_id if live else None}


def _pcm16_wav(pcm: bytes, sr: int) -> bytes:
    n = len(pcm)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + n, b"WAVE", b"fmt ", 16,
        1, 1, sr, sr * 2, 2, 16, b"data", n,
    )
    return header + pcm


def _tts_http_error(exc: httpx.HTTPStatusError) -> HTTPException:
    detail = exc.response.text
    try:
        body = exc.response.json()
        detail = body.get("detail", detail)
    except Exception:  # noqa: BLE001
        pass
    return HTTPException(status_code=exc.response.status_code, detail=detail)


def _other_lang_default_spks(lang: str | None) -> set[str]:
    """中文列表不要出现印地语内置音，反之亦然。两边共用同一套 VoxCPM。"""
    preferred = _models_for(lang).tts_default_spk
    others: set[str] = set()
    if CONFIG is None:
        return others
    for spk in (CONFIG.models.tts_default_spk, getattr(CONFIG.models, "hi_tts_default_spk", "")):
        if spk and spk != preferred:
            others.add(spk)
    return others


def _filter_speakers(data: dict, lang: str | None) -> dict:
    preferred = _models_for(lang).tts_default_spk
    hide = _other_lang_default_spks(lang)
    speakers = [item for item in (data.get("speakers") or []) if item.get("id") not in hide]
    out = dict(data)
    out["speakers"] = speakers
    ids = {item.get("id") for item in speakers}
    if preferred in ids:
        out["default"] = preferred
    elif speakers:
        out["default"] = speakers[0].get("id")
    return out


@app.get("/voices")
async def list_voices(lang: str | None = None):
    tts = _tts_for(lang)
    if tts is None or not hasattr(tts, "list_speakers"):
        return {"default": _models_for(lang).tts_default_spk, "speakers": []}
    try:
        data = await tts.list_speakers()
        return _filter_speakers(data, lang)
    except httpx.HTTPStatusError as e:
        raise _tts_http_error(e) from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"TTS speakers unavailable: {e}") from e


@app.post("/voices")
async def create_voice(
    file: UploadFile = File(...),
    name: str = Form(""),
    prompt_text: str = Form(""),
    lang: str | None = None,
):
    if COMPONENTS is None:
        raise HTTPException(status_code=503, detail="server starting")
    tts = _tts_for(lang)
    if not hasattr(tts, "clone"):
        raise HTTPException(status_code=501, detail="TTS backend does not support clone")
    raw = await file.read()
    prepared = await asyncio.to_thread(_prepare_prompt, raw)
    if prepared is None:
        raise HTTPException(status_code=400, detail="无法解码参考音频")
    raw, speech_sec = prepared
    if speech_sec < 1.2:
        raise HTTPException(
            status_code=400,
            detail=f"有效人声太短（{speech_sec:.1f}s），请对着麦克风完整说一句话再克隆",
        )
    text = (prompt_text or "").strip()
    requires_text = _models_for(lang).tts_impl not in ("chatterbox", "voxcpm")
    if not text and requires_text:
        try:
            text = await asyncio.to_thread(_transcribe_prompt, raw)
            if text:
                log.info("clone prompt auto-transcribed: %s", text[:80])
        except Exception as e:  # noqa: BLE001
            log.warning("clone auto-asr failed: %s", e)
    if not text and requires_text:
        raise HTTPException(
            status_code=400,
            detail="没听清参考音频里说的话。请在输入框填上你刚才说的原文，再点克隆。",
        )
    try:
        voice = await tts.clone(
            raw,
            filename=file.filename or "prompt.wav",
            prompt_text=text,
            name=name,
        )
    except httpx.HTTPStatusError as e:
        raise _tts_http_error(e) from e
    voice["prompt_text"] = text
    voice["speech_sec"] = round(speech_sec, 2)
    return voice


@app.delete("/voices/{spk_id}")
async def delete_voice(spk_id: str, lang: str | None = None):
    if COMPONENTS is None:
        raise HTTPException(status_code=503, detail="server starting")
    tts = _tts_for(lang)
    if not hasattr(tts, "delete_speaker"):
        raise HTTPException(status_code=501, detail="TTS backend does not support delete")
    try:
        return await tts.delete_speaker(spk_id)
    except httpx.HTTPStatusError as e:
        raise _tts_http_error(e) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


class VoicePreviewReq(BaseModel):
    spk_id: str
    text: str = ""


@app.post("/voices/preview")
async def preview_voice(req: VoicePreviewReq, lang: str | None = None):
    if COMPONENTS is None:
        raise HTTPException(status_code=503, detail="server starting")
    tts = _tts_for(lang)
    text = (req.text or "").strip() or _models_for(lang).tts_preview_text
    try:
        chunks = [
            c async for c in tts.synth(text, preempt=True, spk_id=req.spk_id)
        ]
    except httpx.HTTPStatusError as e:
        raise _tts_http_error(e) from e
    pcm = b"".join(chunks)
    if not pcm:
        raise HTTPException(status_code=502, detail="preview produced no audio")
    sr = int(getattr(tts, "sample_rate", CONFIG.models.tts_sample_rate))
    return Response(_pcm16_wav(pcm, sr), media_type="audio/wav")


def _transcribe_prompt(raw: bytes) -> str:
    """把上传的参考音频解到 16k，交给 ASR。模型未加载时返回空。"""
    wav = _decode_to_16k(raw)
    if wav is None or wav.size < 16000:
        return ""
    if CONFIG.models.asr_impl == "whisper":
        from .asr.whisper_asr import transcribe_offline as whisper_offline

        return whisper_offline(wav, CONFIG.models.asr_language)
    if CONFIG.models.asr_impl == "firered":
        from .asr.firered_aed import transcribe_offline as firered_offline

        return firered_offline(wav)
    from .asr.funasr_stream import transcribe_offline

    return transcribe_offline(wav)


def _trim_silence_np(wav, sr: int, thresh: float = 0.015, pad_s: float = 0.12):
    import numpy as np

    hop = max(1, int(sr * 0.02))
    if wav.size < hop * 3:
        return wav
    n = wav.size // hop
    frames = wav[: n * hop].reshape(n, hop)
    energy = np.sqrt(np.mean(frames * frames, axis=1))
    mask = energy > thresh
    if not mask.any():
        return wav
    idx = np.flatnonzero(mask)
    start = max(0, int(idx[0]) * hop - int(pad_s * sr))
    end = min(wav.size, (int(idx[-1]) + 1) * hop + int(pad_s * sr))
    return wav[start:end]


def _decode_audio(raw: bytes):
    """返回 (float32 mono, sr)。优先 soundfile，避开新版 torchaudio 对 torchcodec 的依赖。"""
    import numpy as np
    import soundfile as sf

    try:
        wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        return wav.mean(axis=1).astype(np.float32), int(sr)
    except Exception:
        pass
    tmp = Path("/tmp") / f"clone_{uuid.uuid4().hex[:8]}"
    tmp.write_bytes(raw)
    try:
        wav, sr = sf.read(str(tmp), dtype="float32", always_2d=True)
        return wav.mean(axis=1).astype(np.float32), int(sr)
    except Exception:
        return None, 0
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def _resample_16k(wav, sr: int):
    import numpy as np

    if sr == 16000:
        return wav.astype(np.float32)
    if CONFIG.models.tts_impl == "mock":
        # Keep CPU-only mock installs independent of torchaudio.
        samples = wav.astype(np.float32)
        if samples.size == 0:
            return samples
        output_samples = max(1, round(samples.size * 16000 / int(sr)))
        positions = np.arange(output_samples, dtype=np.float64) * int(sr) / 16000
        return np.interp(positions, np.arange(samples.size), samples).astype(np.float32)
    import torch
    import torchaudio

    t = torch.from_numpy(wav.astype(np.float32)).unsqueeze(0)
    out = torchaudio.transforms.Resample(int(sr), 16000)(t)
    return out.squeeze(0).numpy().astype(np.float32)


def _decode_to_16k(raw: bytes):
    wav, sr = _decode_audio(raw)
    if wav is None or sr < 8000:
        return None
    wav = _trim_silence_np(wav, sr)
    return _resample_16k(wav, sr)


def _prepare_prompt(raw: bytes):
    """裁静音后重打包成 16k WAV，返回 (wav_bytes, speech_sec)。"""
    import numpy as np
    import soundfile as sf

    wav, sr = _decode_audio(raw)
    if wav is None or sr < 8000:
        return None
    wav = _trim_silence_np(wav, sr)
    speech_sec = float(wav.size / sr)
    wav16 = _resample_16k(wav, sr)
    buf = io.BytesIO()
    sf.write(buf, wav16, 16000, format="WAV", subtype="PCM_16")
    return buf.getvalue(), speech_sec


async def _repair_cloned_voices(comps: Components) -> None:
    """把上次登记时缺转写的音色补上文本，重新注册。"""
    tts = comps.tts
    if not hasattr(tts, "clone"):
        return
    root = Path(__file__).resolve().parent.parent / "voices"
    if not root.exists():
        return
    for meta_path in sorted(root.glob("*/meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if (meta.get("prompt_text") or "").strip():
            continue
        wav_path = meta_path.parent / "prompt.wav"
        if not wav_path.exists():
            continue
        raw = wav_path.read_bytes()
        try:
            prepared = _prepare_prompt(raw)
            if prepared is None:
                continue
            raw, _sec = prepared
            text = _transcribe_prompt(raw)
            if not text:
                log.warning("cannot repair %s: ASR empty", meta_path.parent.name)
                continue
            voice = await tts.clone(
                raw,
                filename="prompt.wav",
                prompt_text=text,
                name=str(meta.get("name") or meta_path.parent.name),
                spk_id=str(meta.get("id") or meta_path.parent.name),
            )
            log.info("repaired cloned voice %s text=%r", voice.get("id"), text[:40])
        except Exception as e:  # noqa: BLE001
            log.warning("repair %s failed: %s", meta_path.parent.name, e)


@app.get("/avatar/{run_id}/hls/{filename}")
async def avatar_hls(run_id: str, filename: str):
    """Same-origin proxy for LiveAct's muxed audio/video HLS artifacts."""
    if not re.fullmatch(r"[a-z0-9-]+", run_id) or not re.fullmatch(
        r"[A-Za-z0-9_.-]+", filename
    ):
        raise HTTPException(status_code=400, detail="invalid avatar artifact path")
    url = (
        f"{CONFIG.models.liveact_base_url.rstrip('/')}"
        f"/stream/{run_id}/{filename}"
    )
    if HLS_CLIENT is None:
        raise HTTPException(status_code=503, detail="HLS proxy is starting")
    upstream = await HLS_CLIENT.get(url)
    if upstream.status_code != 200:
        raise HTTPException(
            status_code=upstream.status_code, detail="LiveAct artifact unavailable"
        )
    media = (
        "application/vnd.apple.mpegurl"
        if filename.endswith(".m3u8")
        else "video/mp2t"
    )
    return Response(
        upstream.content,
        media_type=media,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    sid = uuid.uuid4().hex[:8]
    global _ACTIVE_SESSION_SID, _ACTIVE_SESSION
    stolen: Session | None = None
    async with _ACTIVE_SESSION_GUARD:
        if _ACTIVE_SESSION_SID is not None:
            holder = _ACTIVE_SESSION
            idle = (time.monotonic() - holder.last_activity) if holder is not None else 0.0
            steal_after = float(CONFIG.server.session_idle_steal_sec)
            if holder is not None and steal_after > 0 and idle >= steal_after:
                log.info(
                    "[%s] stealing idle session %s lang=%s idle=%.1fs",
                    sid, holder.sid, holder.lang, idle,
                )
                stolen = holder
                _ACTIVE_SESSION = None
                _ACTIVE_SESSION_SID = sid
            else:
                log.info(
                    "[%s] rejected: service busy (holder=%s idle=%.1fs)",
                    sid, _ACTIVE_SESSION_SID, idle,
                )
                await ws.send_json({
                    "type": "busy",
                    "message": "当前已有用户正在使用，请稍后再试。",
                })
                await ws.close(code=1013, reason="service busy")
                return
        else:
            _ACTIVE_SESSION_SID = sid

    if stolen is not None:
        try:
            await stolen.send_json({
                "type": "replaced",
                "message": "连接已空闲超时，已让给下一位用户。",
            })
        except Exception:  # noqa: BLE001
            pass
        try:
            await stolen.ws.close(code=1012, reason="replaced")
        except Exception:  # noqa: BLE001
            pass
        try:
            await stolen.close()
        except Exception as exc:  # noqa: BLE001
            log.warning("[%s] steal close failed: %s", stolen.sid, exc)

    session = None
    try:
        assert COMPONENTS is not None
        lang = (ws.query_params.get("lang") or "").strip().lower() or None
        if lang and lang != CONFIG.models.lang and lang not in COMPONENTS.langs:
            log.warning("[%s] unknown language profile %r, using %s", sid, lang, CONFIG.models.lang)
            lang = None
        session = Session(ws, CONFIG, COMPONENTS, sid, lang=lang)
        async with _ACTIVE_SESSION_GUARD:
            if _ACTIVE_SESSION_SID == sid:
                _ACTIVE_SESSION = session
        log.info("[%s] connected%s", sid, f" lang={lang}" if lang else "")
        await session.hello()
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                await session.on_audio(msg["bytes"])
            elif msg.get("text"):
                import json

                try:
                    await session.on_control(json.loads(msg["text"]))
                except Exception as e:  # noqa: BLE001
                    log.warning("[%s] bad control msg: %s", sid, e)
    except WebSocketDisconnect:
        pass
    finally:
        if session is not None:
            await session.close()
        async with _ACTIVE_SESSION_GUARD:
            if _ACTIVE_SESSION_SID == sid:
                _ACTIVE_SESSION_SID = None
                if _ACTIVE_SESSION is session:
                    _ACTIVE_SESSION = None
                log.info("[%s] exclusive lease released", sid)
        log.info("[%s] closed", sid)


app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
