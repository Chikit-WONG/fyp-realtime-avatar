"""Experimental browser-leg framing. Exact JPEG/PCM bytes, no re-encoding."""
import base64,json,re,struct
MIME='application/vnd.liveact.media-v1'
MAGIC=b'LAV1'
MAX_HEADER=262144
MAX_PAYLOAD=64*1024*1024
MAX_FRAMES=128

def accepts_binary(enabled,accept):
    # Binary is explicit opt-in, never selected by */*. A disabled server keeps
    # the legacy JSON behavior, which the proposed client also advertises.
    if enabled!='1' or not isinstance(accept,str) or len(accept)>4096:return False
    preferences={MIME:0.0,'application/x-ndjson':0.0}
    for item in accept.split(','):
        parts=[x.strip().lower() for x in item.split(';')];kind=parts[0]
        if kind not in preferences:continue
        q=1.0;valid=True;seen=False
        for parameter in parts[1:]:
            if not parameter.startswith('q=') or seen or re.fullmatch(r'(?:0(?:\.\d{0,3})?|1(?:\.0{0,3})?)',parameter[2:]) is None:
                valid=False;break
            seen=True;q=float(parameter[2:])
        if valid:preferences[kind]=max(preferences[kind],q)
    return preferences[MIME]>0 and preferences[MIME]>=preferences['application/x-ndjson']

async def wire_chunks(lines,binary):
    try:
        async for line in lines:yield encode_line(line) if binary else line
    finally:
        close=getattr(lines,'aclose',None)
        if close is not None:await close()

def media_response(lines,enabled,accept):
    from starlette.responses import StreamingResponse
    binary=accepts_binary(enabled,accept)
    return StreamingResponse(wire_chunks(lines,binary),media_type=MIME if binary else 'application/x-ndjson',
        headers={'Cache-Control':'no-store','Vary':'Accept'})

def encode_line(line):
    packet=json.loads(line)
    if not isinstance(packet,dict) or not isinstance(packet.get('type'),str) or '__wire' in packet:
        raise ValueError('Invalid media record')
    payload=[];metadata=dict(packet)
    if packet['type']=='media':
        frames=packet.get('frames');audio=packet.get('audio')
        if not isinstance(frames,list) or not 1<=len(frames)<=MAX_FRAMES or not isinstance(audio,str):
            raise ValueError('Invalid media frames/audio')
        total=0
        for frame in frames:
            if not isinstance(frame,str) or len(frame)>((4*1024*1024+2)//3)*4:raise ValueError('Encoded JPEG bound exceeded')
            raw_frame=base64.b64decode(frame,validate=True)
            if not raw_frame or len(raw_frame)>4*1024*1024:raise ValueError('Invalid bounded JPEG length')
            total+=len(raw_frame)
            if total>MAX_PAYLOAD:raise ValueError('Combined JPEG bound exceeded before payload concatenation')
            payload.append(raw_frame)
        if len(audio)>((1024*1024+2)//3)*4:raise ValueError('Encoded PCM bound exceeded')
        pcm=base64.b64decode(audio,validate=True)
        if len(pcm)%2 or len(pcm)>1024*1024:raise ValueError('Invalid bounded PCM16 length')
        if total+len(pcm)>MAX_PAYLOAD:raise ValueError('Combined media bound exceeded before payload concatenation')
        metadata.pop('frames');metadata.pop('audio')
        metadata['__wire']={'frame_lengths':[len(frame) for frame in payload],'audio_length':len(pcm),'audio_encoding':'pcm-s16le'}
        payload.append(pcm)
    raw=b''.join(payload)
    header=json.dumps(metadata,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf8')
    if not 1<=len(header)<=MAX_HEADER or len(raw)>MAX_PAYLOAD:raise ValueError('Record bound exceeded')
    return MAGIC+struct.pack('>II',len(header),len(raw))+header+raw
