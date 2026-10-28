"""Small framed PCM contract: explicit format, end marker and sample count.

This is an integration contract, not a claimed latency improvement. It avoids
silently interpreting a broken HTTP response as successful speech completion.
"""
import json
import struct

HEADER=struct.Struct('!cI')
MAX_RECORD_BYTES=1024*1024


class ProtocolError(ValueError):
    pass


def record(kind,body):
    if kind not in (b'M',b'A',b'E',b'X') or len(body)>MAX_RECORD_BYTES:
        raise ProtocolError('Invalid record')
    return HEADER.pack(kind,len(body))+body


def metadata(request_id,sample_rate):
    return record(b'M',json.dumps({'version':1,'request_id':request_id,'format':'pcm_s16le','channels':1,'sample_rate':sample_rate}).encode())


def completed(samples):
    return record(b'E',struct.pack('!Q',samples))


class PCMDecoder:
    def __init__(self,request_id,sample_rate,max_seconds=60):
        if not request_id or not isinstance(sample_rate,int) or sample_rate<=0:
            raise ValueError('Invalid audio contract')
        self.request_id=request_id;self.sample_rate=sample_rate
        self.max_samples=int(sample_rate*max_seconds)
        self.buffer=bytearray();self.started=False;self.ended=False;self.samples=0

    def feed(self,data):
        self.buffer.extend(data);output=[]
        while len(self.buffer)>=HEADER.size:
            kind,length=HEADER.unpack(self.buffer[:HEADER.size])
            if length>MAX_RECORD_BYTES:raise ProtocolError('Oversized record')
            if len(self.buffer)<HEADER.size+length:break
            body=bytes(self.buffer[HEADER.size:HEADER.size+length]);del self.buffer[:HEADER.size+length]
            if self.ended:raise ProtocolError('Data after completion')
            if kind==b'M':
                if self.started:raise ProtocolError('Duplicate metadata')
                try: info=json.loads(body)
                except (ValueError,UnicodeError) as e:raise ProtocolError('Invalid metadata') from e
                if not isinstance(info,dict) or info!={'version':1,'request_id':self.request_id,'format':'pcm_s16le','channels':1,'sample_rate':self.sample_rate}:
                    raise ProtocolError('Audio format or request identity mismatch')
                self.started=True
            elif kind==b'A':
                if not self.started or not body or len(body)%2:raise ProtocolError('Invalid PCM payload')
                self.samples+=len(body)//2
                if self.samples>self.max_samples:raise ProtocolError('Audio exceeds configured duration')
                output.append(body)
            elif kind==b'E':
                if not self.started or len(body)!=8 or struct.unpack('!Q',body)[0]!=self.samples:
                    raise ProtocolError('Completion sample count mismatch')
                self.ended=True
            elif kind==b'X':raise ProtocolError('Synthesis service reported failure')
            else:raise ProtocolError('Unknown record type')
        return output

    def finish(self):
        if self.buffer or not self.started or not self.ended:
            raise ProtocolError('Truncated audio stream or missing completion marker')
