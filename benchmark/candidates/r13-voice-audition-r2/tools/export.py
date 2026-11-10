"""Once-only terminal reference evidence export, all file SHA checks required."""
import hashlib,importlib.util,json,subprocess,tarfile
from pathlib import Path
H=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('reference_operator',H/'operator.py');op=importlib.util.module_from_spec(sp);sp.loader.exec_module(op)

def main():
    b=op.binding();settled=op.c.read(H/'settlement.json')
    op.c.need(settled['binding']==b and settled['gpu_released'],'once-only settlement required first')
    root=H.parents[1]/'output'/H.name/('job-'+b['job']);root.mkdir(parents=True,exist_ok=True)
    receipt_path=root/'receipt-final.json'
    if receipt_path.exists():
        r=op.c.read(receipt_path)
        op.c.need(r['binding']==b and op.c.sha(root/'export-final.tar.gz')==r['sha256'],'export binding/archive mismatch')
        for name,digest in r['files'].items():op.c.need(op.c.sha(root/name)==digest,'exported file changed '+name)
        print(json.dumps(dict(already_exported=True,path=str(root),files=len(r['files']))));return
    op.remote('terminal',b)
    r=op.remote('export',b,timeout=240)
    dest=root/'export-final.tar.gz'
    if dest.exists():op.c.need(op.c.sha(dest)==r['sha256'],'partial/mismatched download retained')
    else:
        ssh=op.stage.transport().SSH
        subprocess.run(['scp','-q',*ssh[2:-1],ssh[-1]+':'+r['archive'],str(dest)],check=True,timeout=500)
    op.c.need(op.c.sha(dest)==r['sha256'],'archive SHA mismatch')
    with tarfile.open(dest) as tar:
        members=tar.getmembers();op.c.need(len(members)==len(r['files']) and len({m.name for m in members})==len(members),'archive member conflict')
        for member in members:
            path=root/member.name
            op.c.need(member.isfile() and member.name in r['files'] and path.resolve().is_relative_to(root.resolve()),'unsafe archive member')
            raw=tar.extractfile(member).read();op.c.need(hashlib.sha256(raw).hexdigest()==r['files'][member.name],'file SHA mismatch')
            path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():op.c.need(path.read_bytes()==raw,'existing evidence differs')
            else:
                with path.open('xb') as f:f.write(raw)
    op.c.save(receipt_path,r)
    with (root/'settlement.json').open('xb') as f:f.write((H/'settlement.json').read_bytes())
    print(json.dumps(dict(path=str(root),files=len(r['files']),archive_sha256=r['sha256'])))
if __name__=='__main__':main()
