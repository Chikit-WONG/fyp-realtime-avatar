import zlib
import pytest
from engine.tests.dit_lab.check_native_source_indices import check


def records():
    code = zlib.crc32(b'run') & 65535
    frames = [{'marker': {'runCode':code, 'index':i}} for i in (4,5)]
    events = []
    for i in (4,5):
        events += [dict(stage='source',run='run',index=i,pts_ms=i*50),
                   dict(stage='emitted',run='run',index=i,source_pts_ms=i*50)]
    return frames, events


def test_matches_native_source():
    assert check(*records())['unique_source_records'] == 2


@pytest.mark.parametrize('defect', ('repeat', 'missing_emission', 'duplicate_emission', 'bad_pts', 'unknown_run', 'unreadable'))
def test_rejects_broken_source_contract(defect):
    frames,events=records()
    if defect=='repeat':frames.append(frames[0])
    elif defect=='missing_emission':events.pop()
    elif defect=='duplicate_emission':events.append(events[-1])
    elif defect=='bad_pts':events[0]['pts_ms']+=1
    elif defect=='unknown_run':frames[0]['marker']['runCode']+=1
    elif defect=='unreadable':frames[0]['marker']=None
    with pytest.raises(AssertionError):check(frames,events)
