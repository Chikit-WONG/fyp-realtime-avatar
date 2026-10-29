"""Fixed-avatar pixel anchoring; no model, CUDA, or color arithmetic changes.

The canonical upload is byte pinned. Generated poses remain request evidence,
but cannot become either the VAE image or the CLIP identity in this profile.
"""
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import re
import stat

POSE_POLICY = 'anchored_reference'
CANONICAL_SHA256 = '83f745e79892daf682857aaaf182a9f20748c0f4ffbf03fb527c0ffcf73b76d4'
MAX_IMAGE_BYTES = 4_000_000
BASELINE_POLICY = 'recursive_baseline'


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def image_conditioning(identity_path, pose_path=None, profile=POSE_POLICY):
    """Pure selection: both visual conditioning inputs use the same snapshot."""
    if not isinstance(identity_path, str) or not identity_path:
        raise ValueError('A canonical identity snapshot is required')
    if profile not in {POSE_POLICY, BASELINE_POLICY}:
        raise ValueError('Unknown reference policy')
    if profile == BASELINE_POLICY and (not isinstance(pose_path, str) or not pose_path):
        raise ValueError('Baseline requires its validated pose snapshot')
    return {'img_path': identity_path if profile == POSE_POLICY else pose_path,
            'identity_path': identity_path, 'pose_policy': profile,
            'pose_continuation': profile == BASELINE_POLICY}


@dataclass(frozen=True)
class ReferenceAnchor:
    input_sha256: str
    rgb_sha256: str
    png_bytes: bytes

    @classmethod
    def load(cls, path, expected_sha256=CANONICAL_SHA256):
        """Read and validate once before accepting requests; no mutable fallback."""
        from PIL import Image
        path = Path(path)
        if not re.fullmatch('[0-9a-f]{64}', expected_sha256):
            raise ValueError('Invalid canonical identity SHA256')
        if not stat.S_ISREG(path.lstat().st_mode) or path.is_symlink():
            raise ValueError('Canonical identity must be a regular, non-symlink file')
        raw = path.read_bytes()
        if not 0 < len(raw) <= MAX_IMAGE_BYTES or sha256(raw) != expected_sha256:
            raise ValueError('Canonical identity bytes do not match the pinned avatar')
        with Image.open(io.BytesIO(raw)) as image:
            if image.width * image.height > 16_000_000:
                raise ValueError('Canonical identity is too large')
            rgb = image.convert('RGB')
            pixels = rgb.tobytes()
            output = io.BytesIO()
            rgb.save(output, format='PNG')
        return cls(expected_sha256, sha256(pixels), output.getvalue())

    def validate_upload(self, raw):
        if not isinstance(raw, bytes) or not 0 < len(raw) <= MAX_IMAGE_BYTES:
            raise ValueError('A valid original identity upload is required')
        if sha256(raw) != self.input_sha256:
            raise ValueError('Identity must be the pinned original avatar')

    def save_snapshot(self, path):
        # The job directory is created by the existing bridge. Exclusive create
        # also prevents silently replacing a previous request's identity.
        with Path(path).open('xb') as output:
            output.write(self.png_bytes)
        return str(path)

    def evidence(self, profile=POSE_POLICY, pose_input=None):
        if profile not in {POSE_POLICY, BASELINE_POLICY}:
            raise ValueError('Unknown reference policy')
        if profile == BASELINE_POLICY and not isinstance(pose_input, bytes):
            raise ValueError('Baseline requires the uploaded pose bytes')
        return {'pose_policy': profile, 'pose_continuation': profile == BASELINE_POLICY,
                'reference_input_sha256': self.input_sha256,
                'reference_rgb_sha256': self.rgb_sha256,
                'effective_reference_sha256': (self.input_sha256 if profile == POSE_POLICY
                                               else sha256(pose_input))}


class ValidationPlan:
    """One allocation's predeclared A/B IDs; no freely selectable live policy."""
    def __init__(self, profiles, plan_sha256=None, job_id=None):
        self.profiles = dict(profiles)
        self.consumed = set()
        self.plan_sha256 = plan_sha256
        self.job_id = job_id

    @classmethod
    def from_environment(cls, environment):
        path_text = environment.get('FYP_REFERENCE_VALIDATION_PLAN', '')
        expected = environment.get('FYP_REFERENCE_VALIDATION_SHA256', '')
        if not path_text and not expected:
            return cls({})
        if not path_text or not re.fullmatch('[0-9a-f]{64}', expected):
            raise ValueError('Incomplete validation plan binding')
        job = environment.get('SLURM_JOB_ID', '')
        root = environment.get('FYP_MANUAL_ROOT', '')
        if not re.fullmatch('[0-9]+', job) or not root:
            raise ValueError('Validation plan requires allocation identity')
        path = Path(path_text)
        expected_path = Path(root) / 'results' / job / 'validation-plan.json'
        if not path.is_absolute() or path != expected_path:
            raise ValueError('Validation plan is outside the current job directory')
        if not stat.S_ISREG(path.lstat().st_mode) or path.is_symlink():
            raise ValueError('Validation plan must be a regular, non-symlink file')
        raw = path.read_bytes()
        if len(raw) > 200_000 or sha256(raw) != expected:
            raise ValueError('Validation plan hash mismatch')
        plan = json.loads(raw)
        if (not isinstance(plan, dict)
                or set(plan) != {'schema_version', 'job_id', 'purpose', 'tasks'}
                or type(plan['schema_version']) is not int or plan['schema_version'] != 1
                or plan['job_id'] != job or plan['purpose'] != 'liveact-reference-ablation'
                or not isinstance(plan['tasks'], list) or not 1 <= len(plan['tasks']) <= 128):
            raise ValueError('Invalid validation plan schema or allocation')
        profiles = {}
        for item in plan['tasks']:
            if (not isinstance(item, dict) or set(item) != {'task_id', 'profile'}
                    or not isinstance(item['task_id'], str)
                    or not re.fullmatch('[0-9a-f]{32}', item['task_id'])
                    or item['profile'] not in {POSE_POLICY, BASELINE_POLICY}
                    or item['task_id'] in profiles):
                raise ValueError('Invalid or duplicate validation task')
            profiles[item['task_id']] = item['profile']
        return cls(profiles, expected, job)

    def consume(self, task_id, values, has_file=False, free_policy=False):
        # Called inside the bridge's existing request lock. Consumption is not
        # undone on a malformed/failed request: retries need another planned ID.
        if has_file or free_policy or values not in ([], ['1']):
            raise ValueError('Invalid validation request')
        if not values:
            if task_id in self.profiles:
                raise ValueError('A planned task requires explicit validation')
            return POSE_POLICY
        if task_id not in self.profiles or task_id in self.consumed:
            raise ValueError('Validation task is unplanned or already consumed')
        self.consumed.add(task_id)
        return self.profiles[task_id]


def require_anchor_receipt(receipt, expected_sha256=CANONICAL_SHA256):
    """A gateway must not report anchored behavior from an unpatched renderer."""
    if not isinstance(receipt, dict) or receipt.get('pose_policy') != POSE_POLICY:
        raise ValueError('Renderer did not acknowledge the anchored reference policy')
    if receipt.get('pose_continuation') is not False:
        raise ValueError('Renderer reported generated-pose conditioning')
    for key in ('reference_input_sha256', 'effective_reference_sha256'):
        if receipt.get(key) != expected_sha256:
            raise ValueError('Renderer did not acknowledge the pinned original avatar')
    if not re.fullmatch('[0-9a-f]{64}', receipt.get('reference_rgb_sha256', '')):
        raise ValueError('Renderer omitted the canonical RGB digest')
    return {key: receipt[key] for key in ('pose_policy', 'pose_continuation',
            'reference_input_sha256', 'reference_rgb_sha256', 'effective_reference_sha256')}
