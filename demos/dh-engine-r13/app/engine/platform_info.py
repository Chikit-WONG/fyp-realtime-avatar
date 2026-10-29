"""Authenticated runtime metadata and allowlisted conversation samples."""
import asyncio
import csv
import ctypes
import logging
import os
import shutil
import subprocess
import threading
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import FileResponse

from .platform_assets import authorize

router = APIRouter()
STARTED = time.time()
log = logging.getLogger("engine.platform")

# The repository root VERSION file is the single source of truth; the image also
# ships it at /app/VERSION, so a container reports the version it was built from.
VERSION_PATH = Path(__file__).resolve().parents[1] / "VERSION"


def engine_version() -> str:
    """Return the build version, preferring an explicit override."""
    override = os.getenv("DH_ENGINE_VERSION", "").strip()
    if override:
        return override
    try:
        return VERSION_PATH.read_text(encoding="utf-8").strip() or "unknown"
    except OSError:
        return "unknown"

# Conversation samples the console can send as ready-made voice messages. Each
# entry carries the spoken text plus its Chinese line so an operator who does not
# read Devanagari can still pick the right one.
# Conversation samples the console can send as ready-made voice messages. Each
# entry carries the spoken text plus its Chinese line so an operator who does not
# read Devanagari can still pick the right one.
SAMPLES = {
    "hi_01": {"language": "hi", "text": "नमस्ते, आप कौन हैं?", "translation": "你好！你是谁？", "file": "hi/01.wav"},
    "hi_02": {"language": "hi", "text": "आज मौसम कैसा है?", "translation": "今天天气怎么样？", "file": "hi/02.wav"},
    "hi_03": {"language": "hi", "text": "मुझे हाथ हिलाकर नमस्ते करो।", "translation": "向我挥挥手打个招呼。", "file": "hi/03.wav"},
    "hi_04": {"language": "hi", "text": "मेरे लिए एक दिल बनाओ।", "translation": "给我比个心。", "file": "hi/04.wav"},
    "hi_05": {"language": "hi", "text": "एक छोटा सा मज़ाक सुनाओ।", "translation": "讲个小笑话。", "file": "hi/05.wav"},
    "hi_06": {"language": "hi", "text": "भारत की राजधानी क्या है?", "translation": "印度的首都是哪里？", "file": "hi/06.wav"},
    "hi_07": {"language": "hi", "text": "हाँ में सिर हिलाओ।", "translation": "点点头。", "file": "hi/07.wav"},
    "hi_08": {"language": "hi", "text": "ताली बजाओ!", "translation": "鼓个掌！", "file": "hi/08.wav"},
    "hi_09": {"language": "hi", "text": "मुझे अंगूठा दिखाओ।", "translation": "给我点个赞。", "file": "hi/09.wav"},
    "hi_10": {"language": "hi", "text": "मैं आज बहुत थका हुआ हूँ, कुछ अच्छा बोलो।", "translation": "我今天很累，说点好听的。", "file": "hi/10.wav"},
    "hi_11": {"language": "hi", "text": "मुझे आज नई नौकरी मिल गई, मुझे बधाई दो!", "translation": "我今天找到新工作了，祝贺我吧！", "file": "hi/11.wav"},
    "hi_12": {"language": "hi", "text": "आज मेरा दिन बहुत बुरा था, मुझे थोड़ा दिलासा दो।", "translation": "我今天过得很糟，安慰一下我。", "file": "hi/12.wav"},
    "hi_13": {"language": "hi", "text": "एक चुटकुला सुनो: टमाटर लाल क्यों हुआ? क्योंकि उसने सलाद को कपड़े बदलते देख लिया!", "translation": "听个笑话：番茄为什么脸红？因为它看见沙拉在换衣服！", "file": "hi/13.wav"},
    "hi_14": {"language": "hi", "text": "अरे, मैंने तुम्हारे लिए अचानक एक बड़ा सरप्राइज़ रखा है!", "translation": "嘿，我突然给你准备了一个大惊喜！", "file": "hi/14.wav"},
    "hi_15": {"language": "hi", "text": "किसी ने मेरे छोटे भाई को जानबूझकर बहुत बुरा कहा। यह गलत है ना?", "translation": "有人故意对我弟弟说了很难听的话，这不对吧？", "file": "hi/15.wav"},
    "hi_16": {"language": "hi", "text": "हमारी टीम ने फाइनल जीत लिया! चलो जोरदार जश्न मनाएँ!", "translation": "我们的队伍赢下决赛了！一起好好庆祝吧！", "file": "hi/16.wav"},
    "zh_01": {"language": "zh", "text": "你好，请介绍一下你自己。", "file": "zh/01.wav"},
    "zh_02": {"language": "zh", "text": "今天天气怎么样？", "file": "zh/02.wav"},
}
ROOT = Path(__file__).parent / "assets" / "samples"


def available_languages():
    from .app import CONFIG, existing
    return sorted({CONFIG.models.lang, *getattr(existing.COMPONENTS, "langs", {}).keys()})


def validate_language(language):
    if language not in {"zh", "hi"}:
        raise HTTPException(400, "unsupported language")
    if language not in available_languages():
        raise HTTPException(503, "language profile is not available")
    return language


# GPU telemetry is read through NVML **in this process**. The gateway hosts a
# closed-source Agora SDK with ~170 threads, and forking from a process like that
# is what took the service down on 2026-10-10: ``asyncio.create_subprocess_exec``
# goes through uvloop to libuv's ``uv_spawn``, whose child runs glibc's fork
# handlers; it deadlocked in CPython's ``PyOS_AfterFork_Child`` on a lock another
# thread held, never reached exec, and left the event loop blocked in libuv's read
# of the exec-status pipe (gdb backtrace on gpu1). NVML is a library call, so
# nothing forks; the ``nvidia-smi`` fallback below is kept for hosts where the
# container runtime does not mount the driver library.
NVML_LIBRARIES = ("libnvidia-ml.so.1", "libnvidia-ml.so")
MEBIBYTE = 1024 * 1024
SMI_QUERY = "--query-gpu=index,name,memory.total,memory.used,utilization.gpu"


class _NvmlMemory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


_nvml_lock = threading.Lock()
_nvml_library = None
_nvml_loaded = False


def _nvml():
    """Return the initialized NVML library once per process, else ``None``."""
    global _nvml_library, _nvml_loaded
    with _nvml_lock:
        if _nvml_loaded:
            return _nvml_library
        _nvml_loaded = True
        try:
            last_error = None
            for name in NVML_LIBRARIES:
                try:
                    library = ctypes.CDLL(name)
                except OSError as exc:
                    last_error = exc
                    continue
                break
            else:
                raise last_error
            init = getattr(library, "nvmlInit_v2", None) or getattr(library, "nvmlInit", None)
            if init is None or init() != 0:
                raise OSError("nvmlInit failed")
            _nvml_library = library
        except (OSError, AttributeError) as exc:
            log.debug("NVML unavailable, falling back to nvidia-smi: %s", exc)
        return _nvml_library


def _nvml_gpus():
    """GPU rows straight from NVML, in the shape ``/internal/info`` reports."""
    library = _nvml()
    if library is None:
        return []
    count = ctypes.c_uint()
    if library.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0:
        return []
    rows = []
    for index in range(count.value):
        handle = ctypes.c_void_p()
        if library.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle)) != 0:
            continue
        name = ctypes.create_string_buffer(96)
        if library.nvmlDeviceGetName(handle, name, len(name)) != 0:
            continue
        memory = _NvmlMemory()
        if library.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)) != 0:
            continue
        utilization = _NvmlUtilization()
        library.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(utilization))
        rows.append({"index": index, "name": name.value.decode("utf-8", "replace").strip(),
                     "memory_total_mb": memory.total // MEBIBYTE, "memory_used_mb": memory.used // MEBIBYTE,
                     "utilization_percent": utilization.gpu})
    return rows


def _smi_argv():
    """The ``nvidia-smi`` command line, deliberately with an absolute program path.

    A path (not a bare name) plus ``close_fds=False`` is what makes CPython take
    the ``posix_spawn`` branch of ``subprocess`` — glibc's ``posix_spawn`` uses
    CLONE_VM|CLONE_VFORK and runs no fork handlers — instead of the ``fork()``-
    based ``_posixsubprocess.fork_exec``, which is the deadlock described above.
    Skipping close_fds costs nothing here: PEP 446 already marks the engine's
    descriptors non-inheritable, so the exec'd ``nvidia-smi`` only gets what
    ``subprocess`` hands it. Both properties are asserted by
    ``engine/tests/test_platform_info.py``.
    """
    return [shutil.which("nvidia-smi") or "/usr/bin/nvidia-smi", SMI_QUERY, "--format=csv,noheader,nounits"]


def _smi_gpus():
    """Blocking ``nvidia-smi`` fallback; always called from a worker thread."""
    try:
        finished = subprocess.run(
            _smi_argv(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            close_fds=False, timeout=2, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_smi(finished.stdout)


def parse_smi(output: bytes):
    rows = []
    for row in csv.reader(output.decode("utf-8", "replace").splitlines()):
        if len(row) != 5:
            continue
        try:
            rows.append({"index": int(row[0]), "name": row[1].strip(), "memory_total_mb": int(row[2]),
                         "memory_used_mb": int(row[3]), "utilization_percent": int(row[4])})
        except ValueError:
            continue
    return rows


async def gpu_info():
    """GPU rows for ``/internal/info``; never forks the gateway process."""
    rows = _nvml_gpus()
    if rows:
        return rows
    return await asyncio.to_thread(_smi_gpus)


@router.get("/internal/info")
async def info(authorization: str = Header("")):
    authorize(authorization)
    from . import app as gateway
    return {"version": engine_version(),
            "started_at": datetime.fromtimestamp(STARTED, timezone.utc).isoformat(),
            "uptime_seconds": int(time.time() - STARTED),
            "status": "busy" if gateway._active_sid else "ready",
            "network": {"private_ip": os.getenv("DH_INTERNAL_IP", ""), "public_ip": os.getenv("DH_PUBLIC_IP", "")},
            "gpus": await gpu_info(), "capabilities": {"languages": available_languages(),
                # Every configured language profile clones: CosyVoice for Chinese,
                # Chatterbox (persistent reference voices) for Hindi.
                "voice_clone_languages": available_languages(), "emotion_voice_references": True,
                "emotion_voice_reference_patch": True,
                "rtc": "native", "max_sessions": 1, "observer": True}}


@router.get("/internal/samples")
async def samples(lang: str = "zh", authorization: str = Header("")):
    authorize(authorization)
    if lang not in {"zh", "hi"}:
        raise HTTPException(400, "unsupported language")
    result = []
    for identifier, item in SAMPLES.items():
        if item["language"] != lang or not (ROOT / item["file"]).is_file():
            continue
        with wave.open(str(ROOT / item["file"])) as audio:
            duration = audio.getnframes() / audio.getframerate()
        result.append({"id": identifier, "text": item["text"], "language": lang,
                       "translation": item.get("translation", ""), "duration_seconds": duration})
    return {"language": lang, "samples": result}


@router.get("/internal/samples/{sample_id}.wav")
async def sample(sample_id: str, authorization: str = Header("")):
    authorize(authorization)
    item = SAMPLES.get(sample_id)
    if item is None or not (ROOT / item["file"]).is_file():
        raise HTTPException(404, "sample not found")
    return FileResponse(ROOT / item["file"], media_type="audio/wav", headers={"Cache-Control": "private, max-age=3600"})
