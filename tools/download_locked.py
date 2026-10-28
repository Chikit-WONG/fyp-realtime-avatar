"""Fetch public model files from a mirror; accept only the locked official content.

Network location is not provenance. Every accepted byte stream is checked against
the immutable upstream lock. This tool neither imports a model nor requests GPUs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import threading
import time
from urllib.parse import urlencode
from urllib.request import Request, ProxyHandler, build_opener


def relative(value):
    p=PurePosixPath(value)
    if not value or p.is_absolute() or '..' in p.parts or '\\' in value or ':' in value:
        raise ValueError('Unsafe model path')
    return p


def digest_file(path, item):
    if path.stat().st_size!=item['size']: return False
    h=hashlib.sha256() if 'sha256' in item else hashlib.sha1()
    if 'sha256' not in item: h.update(f"blob {item['size']}\0".encode())
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()==item.get('sha256',item.get('git_blob_sha1'))


def fetch_file(url, target, item, opener, deadline):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if digest_file(target,item): return 'already_verified'
        raise ValueError('Existing final file does not match lock; preserved for inspection')
    part=target.with_name(target.name+'.part')
    for attempt in range(3):
        if time.monotonic()>=deadline: raise TimeoutError('Download hard deadline')
        start=part.stat().st_size if part.exists() else 0
        if start>item['size']: raise ValueError('Oversized partial file')
        if start==item['size']:
            if digest_file(part,item): part.replace(target);return 'verified'
            raise ValueError('Partial content checksum mismatch; preserved')
        headers={'User-Agent':'PublicAvatarFYP/1.0','Accept-Encoding':'identity'}
        if start: headers['Range']=f'bytes={start}-'
        try:
            with opener.open(Request(url,headers=headers),timeout=30) as response:
                if start and response.status==206:
                    content_range=response.headers.get('Content-Range','')
                    if not content_range.startswith(f'bytes {start}-') or not content_range.endswith('/'+str(item['size'])):
                        raise ValueError('Unexpected resume range')
                    mode='ab'
                elif response.status==200:
                    mode='wb';start=0
                else: raise ValueError('Unexpected HTTP status')
                count=start
                with part.open(mode) as output:
                    while True:
                        if time.monotonic()>=deadline: raise TimeoutError('Download hard deadline')
                        chunk=response.read(1024*1024)
                        if not chunk: break
                        count+=len(chunk)
                        if count>item['size']: raise ValueError('Response exceeds locked file size')
                        output.write(chunk)
            if part.stat().st_size<item['size']: raise ConnectionError('Incomplete download; keep partial for resume')
            if not digest_file(part,item): raise ValueError('Downloaded content does not match locked checksum')
            part.replace(target)
            return 'verified'
        except ValueError: raise
        except Exception:
            if attempt==2: raise
            time.sleep(1+attempt)
    raise RuntimeError('Download did not complete')


def run(manifest, mirrors, root, receipt, seconds=3600):
    root=root.resolve();root.mkdir(parents=True,exist_ok=True)
    deadline=time.monotonic()+seconds
    opener=build_opener(ProxyHandler({}))
    write_lock=threading.Lock();results=[]
    def report():
        payload={'complete':len(results)==sum(len(m['files']) for m in manifest['models']),
                 'verified_files':sum(r['status'] in ('verified','already_verified') for r in results),
                 'files':sorted(results,key=lambda r:(r['repo'],r['path'])),
                 'gpu_requested':False,'inference_started':False}
        payload['passed']=payload['complete'] and all(r['status'] in ('verified','already_verified') for r in results)
        receipt.parent.mkdir(parents=True,exist_ok=True)
        tmp=receipt.with_suffix('.tmp');tmp.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n');tmp.replace(receipt)
    def download(task):
        model,item=task
        result={'repo':model['repo'],'path':item['path'],'size':item['size'],'status':'unavailable'}
        try:
            if model.get('private') or model.get('gated'): raise ValueError('Only public ungated sources accepted')
            target=root/relative(model['model_subdir'])/relative(item['path'])
            if not target.resolve().is_relative_to(root): raise ValueError('Target escapes model directory')
            repos=mirrors.get(model['repo'],[])
            for repo in repos:
                if not re.fullmatch(r'[\w.-]+/[\w.-]+',repo): raise ValueError('Invalid mirror repository')
                url='https://modelscope.cn/api/v1/models/'+repo+'/repo?'+urlencode({'Revision':'master','FilePath':item['path']})
                try:
                    status=fetch_file(url,target,item,opener,deadline)
                    result.update(status=status,mirror_repo=repo,upstream_revision=model['revision'])
                    break
                except ValueError: raise
                except Exception as exc: result['error']=type(exc).__name__
            if result['status']!='unavailable': result.pop('error',None)
        except Exception as exc:
            result.update(status='failed',error=type(exc).__name__,detail=str(exc)[:160])
        with write_lock:
            results.append(result);report()
        return result
    report()
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(download,[(m,f) for m in manifest['models'] for f in m['files']]))
    return all(r['status'] in ('verified','already_verified') for r in results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--mirrors',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True)
    p.add_argument('--seconds',type=int,default=3600)
    args=p.parse_args()
    if not 1<=args.seconds<=7200: p.error('seconds must be in 1..7200')
    raise SystemExit(0 if run(json.loads(args.manifest.read_text()),json.loads(args.mirrors.read_text()),args.root,args.receipt,args.seconds) else 2)
