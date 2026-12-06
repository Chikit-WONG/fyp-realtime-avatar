"""Verify and copy the already registered voices into a fresh owned job state."""
import json
from pathlib import Path
import reference_contract as c

CATALOG = 'demo-assets-r2'
TTS_ORIGIN_SHA = 'e6ea43922de3abea70bdafa189c2d4d00d32bbb750eee56a029f8bf241c56775'
SPEAKERS = {'spk_bcec238c7c9543fe', 'spk_e98171a06bb94e90', 'spk_faf2cdcb67e04893'}
VOICES = {'S1': 'voice_r13_844592_s1_d448a8f7', 'R5': 'voice_r13_844592_r5_72af53c4'}
IMAGE = 'img_official_neutral'

def verify(root):
    root = Path(root)
    plan = c.read(root/CATALOG/'plan.json')
    c.need(plan['register_requests'] == plan['preview_requests'] == 0, 'unexpected new registration')
    c.need(plan['original_job'] == '844592', 'reference origin changed')
    c.need(plan['original_reference_image_bytes'] is True, 'image bytes not bound')
    review = root/'listening-review-844592-r1/review.json'
    c.need(c.sha(review) == plan['listening_review_sha256'], 'listening review changed')
    review_data = c.read(review)
    c.need(review_data['audition_reviewed'] is True and review_data['both_voices_retained'] is True, 'missing user listening review')
    reply = root/'listening-review-844592-r1/actual-user-reply.json'
    c.need(c.sha(reply) == review_data['review_reply_sha256'], 'actual listening reply changed')
    c.need(c.sha(root/CATALOG/'voice-catalog.json') == plan['voice_catalog_sha256'], 'voice catalog changed')
    c.need(c.sha(root/CATALOG/'image-catalog.json') == plan['image_catalog_sha256'], 'image catalog changed')
    seen = set()
    for row in plan['copy_files']:
        rel = Path(row['target'])
        c.need(not rel.is_absolute() and rel.parts[0] == 'inputs' and '..' not in rel.parts, 'unsafe input path')
        c.need(rel.as_posix() not in seen, 'duplicate input');seen.add(rel.as_posix())
        file = root/rel
        c.need(file.resolve().is_relative_to(root.resolve()) and not file.is_symlink(), 'linked input')
        c.need(file.stat().st_size == row['bytes'] and c.sha(file) == row['sha256'], 'input changed '+str(rel))
    c.need(len(seen) == 16, 'wrong private input count')
    return plan

def seed(root, state):
    root, state = Path(root), Path(state)
    c.need(state.resolve().is_relative_to(root/'state'), 'foreign state destination')
    plan = verify(root)
    copied = []
    for row in plan['copy_files']:
        rel = Path(row['target']).relative_to('inputs')
        target = state/rel
        c.need(not target.exists(), 'state input already exists: '+str(rel))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((root/row['target']).read_bytes())
        c.need(c.sha(target) == row['sha256'], 'input copy differs')
        copied.append(dict(path=rel.as_posix(),sha256=row['sha256'],bytes=row['bytes']))
    for source, target in [('voice-catalog.json','public-voices/catalog.json'), ('image-catalog.json','public-images/catalog.json')]:
        path = state/target;c.need(not path.exists(),'catalog already exists')
        path.write_bytes((root/CATALOG/source).read_bytes())
    result = dict(passed=True,files=copied,register_requests=0,preview_requests=0,
                  restored_speakers_expected=sorted(SPEAKERS),user_reviewed_voices=VOICES,
                  image_id=IMAGE,source_job_qualification_inherited=False)
    c.save(state/'private-inputs.json',result)
    return result
