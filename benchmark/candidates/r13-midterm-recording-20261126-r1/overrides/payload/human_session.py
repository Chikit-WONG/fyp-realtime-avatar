"""Human-only interaction window for the scheduled midterm demonstration."""
import hashlib
import json
from pathlib import Path
import secrets
import time
import urllib.request

NOT_BEFORE = 1795652400  # 2026-11-26 08:20 Asia/Shanghai
APPOINTMENT = 1795656600  # 2026-11-26 09:30 Asia/Shanghai
SCHEDULER_BEGIN = '2026-11-26T08:20:00'
TURN_PORT = 19378
WEB_PORT = 19380
HUMAN_SECONDS = 3600
JOIN_GRACE = 300
WHITE_SHA = 'd97f89062ba3cda05738b1b11f091bad920058d90a1d958f878551b3c009df33'


def check_start(now):
    if now < NOT_BEFORE:
        raise RuntimeError('Manual session is scheduled no earlier than November 26 08:20 Asia/Shanghai')


def check_release(fields, now):
    # Slurm keeps a future BeginTime when the user hold is released. Verify
    # the persisted scheduler setting before releasing the independently held job.
    if now < NOT_BEFORE and fields.get('EligibleTime') != SCHEDULER_BEGIN:
        raise ValueError('Held job has no verified 08:20 scheduler start restriction')


def browser_turn():
    return 'turn:127.0.0.1:' + str(TURN_PORT) + '?transport=tcp'


def window_end(link_ready, first_join, soft_deadline):
    if first_join is not None and first_join < link_ready:
        raise ValueError('Human connection predates the verified link')
    anchor = max(APPOINTMENT, link_ready) + JOIN_GRACE
    if first_join is not None:
        anchor = min(anchor, first_join)
    return min(anchor + HUMAN_SECONDS, soft_deadline - 15)


def prepare_white(run):
    import reference_contract as contract
    image = (contract.ROOT/'inputs/page-upload/gloria.jpg').read_bytes()
    if hashlib.sha256(image).hexdigest() != WHITE_SHA:
        raise ValueError('White sweater reference changed')
    identifier = 'img_u_' + WHITE_SHA[:32]
    boundary = secrets.token_hex(24)
    form = (
        '--' + boundary + '\r\nContent-Disposition: form-data; name="name"\r\n\r\n白毛衣\r\n--'
        + boundary + '\r\nContent-Disposition: form-data; name="image"; filename="gloria.jpg"\r\n'
        + 'Content-Type: image/jpeg\r\n\r\n'
    ).encode('utf-8') + image + ('\r\n--' + boundary + '--\r\n').encode('ascii')
    req = urllib.request.Request('http://127.0.0.1:' + str(run.base.PORTS['engine']) + '/api/images',
        data=form, headers={'Content-Type': 'multipart/form-data; boundary=' + boundary,
                            'Authorization': 'Bearer ' + run.token}, method='POST')
    with run.opener.open(req, timeout=20) as res:
        result = json.loads(res.read(262144))
    if result['image']['id'] != identifier or result.get('status') != 'stored':
        raise RuntimeError('Gateway did not register the selected appearance')
    return identifier


def serve(run):
    import reference_contract as contract
    check_start(time.time())
    white = prepare_white(run)
    voices = run.request('engine', '/api/voices')
    images = run.request('engine', '/api/images')
    if not {'S1', 'R5'} <= {v.get('name') for v in voices['voices']}:
        raise RuntimeError('Reviewed voice list incomplete')
    if not {white, 'img_official_neutral'} <= {i.get('id') for i in images['images']}:
        raise RuntimeError('Two selectable appearances required')
    ready = time.time()
    contract.save(run.root/'human-service-ready.json', dict(
        binding=run.binding, private_ip=run.private, engine_port=run.base.PORTS['engine'],
        turn_port=run.base.PORTS['turn'], windows_turn_port=TURN_PORT, windows_http_port=WEB_PORT,
        soft_deadline=run.deadline, epoch=ready, image_ids=[white, 'img_official_neutral'],
        voices=['R5','S1'], initiated_human_media=False))
    link = run.root/'human-link-ready.json'
    first = None
    linked = None
    # Leave room for cleanup even if the Windows client disconnects.
    while time.time() < run.deadline - 20:
        run.alive()
        if linked is None and link.is_file():
            proof = contract.read(link)
            if proof.get('binding') != run.binding or proof.get('transport_verified') is not True:
                raise ValueError('Unbound Windows media admission')
            linked = proof['epoch']
            if not ready <= linked <= time.time() + 2:
                raise ValueError('Invalid link verification time')
            run.event('human-link-ready', latest_end=window_end(linked, None, run.deadline))
        if linked is not None:
            if first is None and run.request('engine','/healthz').get('active') is True:
                first = time.time()
                contract.save(run.root/'human-first-connection.json', dict(binding=run.binding,
                    epoch=first, scheduled_end=window_end(linked, first, run.deadline)))
            if time.time() >= window_end(linked, first, run.deadline):
                break
        time.sleep(2)
    run.event('human-window-ended', link_verified=linked is not None, observed_connection=first is not None)
