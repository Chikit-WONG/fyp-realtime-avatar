"""Freeze input recordings from the same public SFT engine, using a second speaker."""
import argparse,hashlib,json,sys,uuid,wave
from pathlib import Path
from adapters.tts_http_client import SpeechRequest,readiness
TEXTS={'short':'用一句话解释人工智能。','long':'请介绍三个适合大学生的学习方法，每个方法举一个例子。',
       'barge':'等一下，先停止。请只告诉我一个学习方法。','recovery':'现在请用一句话告诉我怎样安排明天的学习。',
       'vision':'画面中蓝色正方形上写的数字是什么？','backchannel':'嗯嗯。'}
def main():
    p=argparse.ArgumentParser();p.add_argument('--url',default='http://127.0.0.1:18231');p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    info=readiness(args.url,22050,timeout=10);speaker='中文男'
    if speaker not in info['speakers']:raise ValueError('Public SFT Chinese male speaker unavailable')
    args.output.mkdir(parents=True,exist_ok=True);manifest=args.output/'manifest.json'
    if manifest.exists():
        result=json.loads(manifest.read_text())
        for row in result['fixtures']:assert hashlib.sha256((args.output/(row['id']+'.wav')).read_bytes()).hexdigest()==row['sha256']
        print('Existing fixture hashes verified; not re-synthesized');return
    rows=[]
    for key,text in TEXTS.items():
        path=args.output/(key+'.wav')
        if path.exists():raise FileExistsError('Incomplete previous fixture set requires explicit inspection')
        request=SpeechRequest(args.url,uuid.uuid4().hex,22050,30,60)
        pcm=b''.join(request.chunks(text,speaker))
        with wave.open(str(path),'wb') as wav:wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(22050);wav.writeframes(pcm)
        rows.append({'id':key,'text':text,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'samples':len(pcm)//2,'sample_rate':22050})
    manifest.write_text(json.dumps({'fixtures':rows,'source':'public CosyVoice-300M-SFT built-in speaker','speaker':speaker,'human_recording':False},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
