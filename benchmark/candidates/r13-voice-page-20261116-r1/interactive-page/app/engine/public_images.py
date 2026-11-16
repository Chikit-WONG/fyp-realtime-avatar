"""Explicit demo image catalog; uploads retain the existing bearer authorization.

Catalog reads never prepare a worker. Only listed, fingerprinted images can be
selected by a public conversation. Private platform assets are not enumerated.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import uuid

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError

from . import platform_assets

router = APIRouter()
DEFAULT = "img_native_default"
ID = re.compile(r"img_[A-Za-z0-9_]{1,80}\Z")
SHA = re.compile(r"[a-f0-9]{64}\Z")
MAX_CATALOG = 64 * 1024
MAX_IMAGE = 32 * 1024 * 1024
MAX_IMAGES = 12


def root():
    return Path(os.getenv("DH_PUBLIC_IMAGES_DIR", "/state/public-images"))


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def bounded(path, limit):
    if path.is_symlink():
        raise ValueError("linked asset")
    with path.open("rb") as handle:
        raw = handle.read(limit + 1)
    if not raw or len(raw) > limit:
        raise ValueError("empty or oversized asset")
    return raw


def unique_json(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate field")
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=unique)


def image_bytes(identifier):
    if identifier == DEFAULT:
        from . import app as gateway
        path = gateway.POSTER
    else:
        path = platform_assets.asset_path(identifier, "img", ".png")
    raw = bounded(path, MAX_IMAGE)
    with Image.open(io.BytesIO(raw)) as decoded:
        if decoded.format not in ("JPEG", "PNG") or decoded.width * decoded.height > 16_000_000:
            raise ValueError("unsupported image")
        decoded.verify()
        mime = "image/png" if decoded.format == "PNG" else "image/jpeg"
    return raw, mime


def manifest():
    path = root() / "catalog.json"
    data = unique_json(bounded(path, MAX_CATALOG)) if path.exists() else dict(schema=1, default_image_id=DEFAULT, images=[])
    if (not isinstance(data, dict) or data.get("schema") != 1 or
            not isinstance(data.get("images"), list) or len(data["images"]) > MAX_IMAGES):
        raise ValueError("invalid image catalog")
    return data


def catalog():
    try:
        raw, _mime = image_bytes(DEFAULT)
        rows = {DEFAULT: dict(id=DEFAULT, name="默认形象", sha256=digest(raw))}
        data = manifest()
        seen = set()
        for row in data["images"]:
            if not isinstance(row, dict):
                raise ValueError("invalid image entry")
            identifier = row.get("id")
            if not isinstance(identifier, str) or not ID.fullmatch(identifier) or identifier in seen:
                raise ValueError("invalid image id")
            seen.add(identifier)
            name = row.get("name")
            if not isinstance(name, str) or not 1 <= len(name.strip()) <= 40 or any(ord(c) < 32 for c in name):
                raise ValueError("invalid display name")
            if not isinstance(row.get("sha256"), str) or not SHA.fullmatch(row["sha256"]):
                raise ValueError("missing image fingerprint")
            content, _mime = image_bytes(identifier)
            if digest(content) != row["sha256"]:
                raise ValueError("image changed")
            rows[identifier] = dict(id=identifier, name=name, sha256=row["sha256"])
        default = data.get("default_image_id", DEFAULT)
        if default not in rows:
            raise ValueError("default image unavailable")
        public = []
        for row in rows.values():
            revision = digest(json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8"))
            public.append(dict(id=row["id"], name=row["name"], revision=revision,
                preview_url=f"/api/images/{row['id']}/preview?revision={revision}"))
        return dict(default_image_id=default, images=public)
    except (OSError, ValueError, TypeError, KeyError, UnidentifiedImageError, Image.DecompressionBombError, HTTPException):
        raise HTTPException(503, "形象列表暂时不可用，请重试。")


def select(image_id=None, revision=None):
    if image_id is not None and (not isinstance(image_id, str) or not ID.fullmatch(image_id)):
        raise HTTPException(400, "无效的形象选择。")
    data = catalog()
    identifier = image_id or data["default_image_id"]
    for row in data["images"]:
        if row["id"] == identifier:
            if (image_id is not None and identifier != DEFAULT and revision is None) or (revision is not None and revision != row["revision"]):
                raise HTTPException(409, "形象已更新，请重新选择。")
            return dict(image_id=identifier, revision=row["revision"], preview_url=row["preview_url"])
    raise HTTPException(404, "该形象已不可用，请重新选择。")


def select_query(query):
    for field in ("image_id", "image_revision"):
        if len(query.getlist(field)) > 1:
            raise HTTPException(400, "形象选择参数重复。")
    return select(query.get("image_id"), query.get("image_revision"))


@router.get("/api/images")
def list_images():
    return catalog()


@router.get("/api/images/{image_id}/selection")
def check_selection(image_id: str, revision: str | None = None):
    return select(image_id, revision)


@router.get("/api/images/{image_id}/preview")
def preview(image_id: str, revision: str | None = None):
    choice = select(image_id, revision)
    try:
        raw, mime = image_bytes(image_id)
        # Pin to the same catalog snapshot if an administrator replaces a file.
        if select(image_id, choice["revision"]) != choice:
            raise ValueError("image changed")
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
        raise HTTPException(503, "形象预览暂时不可用。")
    return Response(raw, media_type=mime, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


@router.post("/api/images")
async def upload(image: UploadFile = File(...), name: str = Form(""), authorization: str = Header("")):
    platform_assets.authorize(authorization)
    label = name.strip() or Path(image.filename or "新形象").stem[:40]
    if not 1 <= len(label) <= 40 or any(ord(c) < 32 for c in label):
        raise HTTPException(400, "形象名称应为 1–40 个字符。")
    raw = await platform_assets.read_upload(image)
    try:
        with Image.open(io.BytesIO(raw)) as decoded:
            if decoded.format not in ("PNG", "JPEG") or decoded.width * decoded.height > 16_000_000:
                raise ValueError("unsupported image")
            decoded.load()
            target = io.BytesIO()
            decoded.convert("RGB").save(target, format="PNG")
        content = target.getvalue()
        if len(content) > MAX_IMAGE:
            raise ValueError("image too large")
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
        raise HTTPException(400, "请选择不超过 10 MB、1600 万像素的 PNG 或 JPEG 图片。")
    identifier = "img_u_" + digest(raw)[:32]
    from . import app as gateway
    async with gateway._lease:
        platform_assets.idle()
        # Validate the old list before adding anything; never replace a broken list.
        catalog()
        data = manifest()
        old = next((row for row in data["images"] if row["id"] == identifier), None)
        if old is None and len(data["images"]) >= MAX_IMAGES:
            raise HTTPException(409, "形象列表已满，请联系维护者整理后再上传。")
        path = platform_assets.asset_path(identifier, "img", ".png")
        meta_path = platform_assets.asset_path(identifier, "img", ".json")
        for target_path in (path, meta_path):
            if target_path.is_symlink() or target_path.resolve().parent != platform_assets.root().resolve():
                raise HTTPException(409, "形象存储路径不可用。")
        meta = dict(image_id=identifier, status="stored", source_fingerprint=digest(raw))
        platform_assets.immutable_write(path, content)
        platform_assets.immutable_write(meta_path, json.dumps(meta).encode("utf-8"))
        if old is None:
            data["images"].append(dict(id=identifier, name=label, sha256=digest(content)))
            directory = root(); directory.mkdir(parents=True, exist_ok=True)
            temporary = directory / ("catalog-" + uuid.uuid4().hex + ".tmp")
            try:
                with temporary.open("xb") as handle:
                    handle.write((json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
                os.replace(temporary, directory/"catalog.json")
            finally:
                if temporary.exists():
                    temporary.unlink()
        result = next(row for row in catalog()["images"] if row["id"] == identifier)
    return dict(image=result, status="stored", ready_for_conversation=False)
