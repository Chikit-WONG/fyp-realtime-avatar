"""人设（对话设置）持久化：persona.json 放在仓库根目录，重启后仍生效。"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from .config import (
    CONFIG,
    PERSONA_MAX_CHARS,
    compose_system_prompt,
    default_persona,
    default_persona_translation,
    normalize_persona_style,
)

log = logging.getLogger(__name__)

PERSONA_PATH = Path(__file__).resolve().parents[1] / CONFIG.models.persona_path


def normalize_persona(text: str | None, lang: str | None = None) -> str:
    return (text or "").strip()[:PERSONA_MAX_CHARS] or default_persona(lang)


def normalize_translation(text: str | None, lang: str | None = None) -> str:
    return (text or "").strip()[: PERSONA_MAX_CHARS * 2] or default_persona_translation(lang)


def persona_template(lang: str | None = None) -> dict:
    """仓库里跟踪的默认人设。页面「恢复默认」和未保存过的新环境都用这一份。"""
    selected = (lang or "zh").lower()
    path = Path(__file__).resolve().parents[1] / (
        "persona.hi.default.json" if selected == "hi" else "persona.default.json"
    )
    data: dict = {}
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, ValueError) as exc:
            log.warning("%s unreadable, using built-in persona: %s", path.name, exc)
    style = normalize_persona_style(
        data.get("style") or "host",
        selected,
    )
    persona_id = str(data.get("id") or f"{selected}-{style}").strip() or f"{selected}-{style}"
    return {
        "id": persona_id,
        "persona": normalize_persona(data.get("persona"), selected),
        "persona_zh": normalize_translation(data.get("persona_zh"), selected),
        "style": style,
    }


def load_persona_into_config(models=None, lang: str | None = None) -> str:
    """启动时读取 persona 文件（若有）并写回配置。models 指定时针对该语言档。"""
    m = models if models is not None else CONFIG.models
    path = PERSONA_PATH if models is None else (Path(__file__).resolve().parents[1] / m.persona_path)
    persona = m.persona
    translation = m.persona_translation
    style = m.persona_style
    # Fresh checkouts contain only the tracked template. A persisted persona
    # always wins, so existing deployments keep their chosen style.
    source = path if path.exists() else path.with_name(f"{path.stem}.default.json")
    if source.exists():
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
            persona = normalize_persona(data.get("persona"), lang or m.lang)
            translation = normalize_translation(data.get("persona_zh"), lang or m.lang)
            style = normalize_persona_style(data.get("style"), lang or m.lang)
        except (OSError, ValueError) as exc:
            log.warning("%s unreadable, using default: %s", source.name, exc)
    apply_persona(
        persona,
        translation=translation,
        style=style,
        persist=False,
        lang=lang,
        models=models,
    )
    return persona


def apply_persona(
    text: str | None,
    *,
    translation: str | None = None,
    style: str | None = None,
    persist: bool = True,
    lang: str | None = None,
    models=None,
) -> str:
    """更新默认人设和基础人物风格；新会话立即生效。

    lang/models 指定时更新的是该语言档的 ModelCfg（写到它自己的 persona 文件）。"""
    m = models if models is not None else CONFIG.models
    selected_lang = lang or m.lang
    persona = normalize_persona(text, selected_lang)
    selected_translation = normalize_translation(
        translation if translation is not None else m.persona_translation,
        selected_lang,
    )
    selected_style = normalize_persona_style(style if style is not None else m.persona_style, selected_lang)
    m.persona = persona
    m.persona_translation = selected_translation
    m.persona_style = selected_style
    m.system_prompt = compose_system_prompt(persona, selected_lang, selected_style)
    path = PERSONA_PATH if models is None else (Path(__file__).resolve().parents[1] / m.persona_path)
    if persist:
        try:
            path.write_text(
                json.dumps(
                    {
                        "persona": persona,
                        "persona_zh": selected_translation,
                        "style": selected_style,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        except OSError as exc:
            log.warning("persona.json write failed: %s", exc)
    return persona
