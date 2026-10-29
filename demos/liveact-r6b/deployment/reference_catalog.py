"""Immutable, byte-pinned selectable identities and job-scoped idle caches."""
from dataclasses import dataclass
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
from types import MappingProxyType

from reference_anchor import ReferenceAnchor, require_anchor_receipt

ID = re.compile(r'[a-z][a-z0-9_-]{0,31}')
SHA = re.compile(r'[0-9a-f]{64}')
MAX_CATALOG_BYTES = 65536
MAX_IDLE_BYTES = 16 * 1024 * 1024


def ordinary(path):
    path = Path(path)
    if (not path.is_absolute() or not path.is_file() or path.is_symlink()
            or path.resolve() != path or any(parent.is_symlink() for parent in path.parents)):
        raise ValueError('Expected a regular pinned reference file')
    return path


@dataclass(frozen=True)
class Reference:
    id: str
    label: str
    path: Path
    raw: bytes
    anchor: ReferenceAnchor

    @property
    def sha256(self):
        return self.anchor.input_sha256


class ReferenceCatalog:
    def __init__(self, path, digest, default_id, entries):
        self.path = path
        self.sha256 = digest
        self.default_id = default_id
        self.entries = MappingProxyType({entry.id:entry for entry in entries})

    @classmethod
    def load(cls, path):
        path = ordinary(path)
        raw = path.read_bytes()
        if not 0 < len(raw) <= MAX_CATALOG_BYTES:
            raise ValueError('Reference catalog exceeds its size bound')
        value = json.loads(raw)
        if (not isinstance(value, dict) or set(value) != {'schema_version','default_reference_id','references'}
                or type(value['schema_version']) is not int or value['schema_version'] != 1
                or value['default_reference_id'] != 'original'
                or not isinstance(value['references'], list) or not 1 <= len(value['references']) <= 8):
            raise ValueError('Invalid reference catalog schema')
        entries = []; seen = set()
        for item in value['references']:
            if (not isinstance(item, dict) or set(item) != {'id','label','path','sha256'}
                    or not isinstance(item['id'], str) or not ID.fullmatch(item['id']) or item['id'] in seen
                    or not isinstance(item['label'], str) or not 1 <= len(item['label']) <= 80
                    or not isinstance(item['path'], str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*\.(?:png|jpg|jpeg)', item['path'])
                    or not isinstance(item['sha256'], str) or not SHA.fullmatch(item['sha256'])):
                raise ValueError('Invalid or duplicate reference entry')
            target = ordinary(path.parent/item['path'])
            anchor = ReferenceAnchor.load(target, item['sha256'])
            source = target.read_bytes(); anchor.validate_upload(source)
            entries.append(Reference(item['id'], item['label'], target, source, anchor)); seen.add(item['id'])
        if value['default_reference_id'] not in seen:
            raise ValueError('Default original reference is missing')
        return cls(path, hashlib.sha256(raw).hexdigest(), value['default_reference_id'], entries)

    @classmethod
    def from_environment(cls, environment=None):
        environment = os.environ if environment is None else environment
        path = environment.get('FYP_REFERENCE_CATALOG', '')
        if not path:
            raise ValueError('FYP_REFERENCE_CATALOG must identify the pinned catalog')
        return cls.load(Path(path))

    def get(self, reference_id=None):
        selected = self.default_id if reference_id is None else reference_id
        if not isinstance(selected, str) or selected not in self.entries:
            raise ValueError('Unknown reference_id')
        return self.entries[selected]

    def evidence(self, reference):
        return {'reference_id':reference.id, 'reference_sha256':reference.sha256,
                'catalog_sha256':self.sha256}

    def public(self):
        return {'default_reference_id':self.default_id, 'catalog_sha256':self.sha256,
                'references':[{'id':entry.id, 'label':entry.label, 'sha256':entry.sha256,
                    'image_url':'/api/references/'+entry.id+'/image'} for entry in self.entries.values()]}

    def require_receipt(self, reference, receipt):
        evidence = require_anchor_receipt(receipt, reference.sha256)
        for key, value in self.evidence(reference).items():
            if receipt.get(key) != value:
                raise ValueError('Renderer selected a different pinned reference')
        if receipt['reference_rgb_sha256'] != reference.anchor.rgb_sha256:
            raise ValueError('Renderer canonical pixels differ')
        return {**evidence, **self.evidence(reference)}

    def idle_path(self, reference, environment=None):
        environment = os.environ if environment is None else environment
        root = Path(environment.get('FYP_MANUAL_ROOT', ''))
        job = environment.get('SLURM_JOB_ID', '')
        if (not root.is_absolute() or root.resolve() != root or root.is_symlink()
                or not re.fullmatch(r'[1-9][0-9]*', job)
                or self.path != root/'assets/references/catalog.json'):
            raise ValueError('Idle cache must belong to this catalog and allocated job')
        target = root/'results'/job/'reference-idle'/reference.sha256/'clip.json'
        if any(parent.is_symlink() for parent in target.parents):
            raise ValueError('Unsafe idle cache parent')
        return target

    def idle_clip(self, reference, environment=None):
        path = ordinary(self.idle_path(reference, environment))
        raw = path.read_bytes()
        if not 0 < len(raw) <= MAX_IDLE_BYTES:
            raise ValueError('Idle cache exceeds bounded size')
        value = json.loads(raw)
        environment = os.environ if environment is None else environment
        if (not isinstance(value, dict) or type(value.get('schema_version')) is not int or value['schema_version'] != 1
                or value.get('job_id') != environment.get('SLURM_JOB_ID')):
            raise ValueError('Invalid idle cache')
        for key, expected in self.evidence(reference).items():
            if value.get(key) != expected:
                raise ValueError('Idle cache belongs to another reference/catalog')
        if value.get('pose_policy') != 'anchored_reference' or value.get('fps') != 20:
            raise ValueError('Idle cache conditioning/fps differs')
        self.require_receipt(reference,value)
        frames = value.get('frames')
        if (not isinstance(frames, list) or not 2 <= len(frames) <= 120
                or any(not isinstance(frame, str) or not frame for frame in frames)):
            raise ValueError('Invalid bounded idle frames')
        expected = value.get('frames_sha256')
        digest = hashlib.sha256(json.dumps(frames, separators=(',',':')).encode()).hexdigest()
        if expected != digest:
            raise ValueError('Idle cache frames changed')
        # Decode every cached frame before accepting it; only tiny fixed clips
        # are admitted, and no browser-provided image is used as an identity.
        from PIL import Image
        for frame in frames:
            try:
                content = base64.b64decode(frame, validate=True)
                with Image.open(io.BytesIO(content)) as image:
                    if image.format != 'JPEG' or image.size != (320,544):
                        raise ValueError('Idle frame format or dimensions differ')
                    image.verify()
            except Exception as error:
                raise ValueError('Invalid idle frame') from error
        return {**value,'idle_clip_sha256':hashlib.sha256(raw).hexdigest()}
