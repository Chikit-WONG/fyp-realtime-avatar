"""Small-batch LAV1 framing shared with the existing browser parser."""
import json
import struct

FPS=20
RATE=48000
FRAME_SAMPLES=2400
MAX_SPEECH_SAMPLES=60*RATE
MAX_FRAMES=60*FPS+FPS


def encode_control(packet):
    if not isinstance(packet,dict) or not isinstance(packet.get('type'),str) or packet['type']=='media':
        raise ValueError('Expected control record')
    header=json.dumps(packet,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
    if len(header)>262144:raise ValueError('Control record too large')
    return b'LAV1'+struct.pack('>II',len(header),0)+header


def encode_media(metadata,jpegs,pcm):
    if not 1<=len(jpegs)<=4 or any(not isinstance(x,bytes) or not 0<len(x)<=4*1024*1024 for x in jpegs):
        raise ValueError('One to four bounded real JPEG frames required')
    if not isinstance(pcm,bytes) or len(pcm)!=len(jpegs)*FRAME_SAMPLES*2:
        raise ValueError('Exact20fps/48k PCM frame duration required')
    if metadata.get('fps')!=FPS or metadata.get('sample_rate')!=RATE or metadata.get('type')!='media':
        raise ValueError('Invalid model media clock')
    if not isinstance(metadata.get('generation_id'),int) or isinstance(metadata['generation_id'],bool):
        raise ValueError('Generation identity required')
    header={**metadata,'__wire':dict(frame_lengths=list(map(len,jpegs)),audio_length=len(pcm),audio_encoding='pcm-s16le')}
    raw=json.dumps(header,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
    payload=b''.join(jpegs)+pcm
    return b'LAV1'+struct.pack('>II',len(raw),len(payload))+raw+payload


def decode_for_test(raw):
    """CPU contract helper; no JPEG/audio inference or playback claims."""
    if raw[:4]!=b'LAV1' or len(raw)<12:raise ValueError('Bad LAV1')
    n,p=struct.unpack('>II',raw[4:12])
    if len(raw)!=12+n+p:raise ValueError('Truncated record')
    meta=json.loads(raw[12:12+n]);payload=raw[12+n:]
    return meta,payload
