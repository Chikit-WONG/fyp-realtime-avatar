"""Bounded CPU linker/integrity proof; never initializes CUDA or loads a model."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P))
from tts_link import INPUTS,LIBRARY_CONTAINER,TOOLKIT_CONTAINER,validate_link_libraries

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def describe(p):
    p=Path(p)
    return dict(path=str(p),exists=p.exists(),is_file=p.is_file(),is_symlink=p.is_symlink(),resolved=str(p.resolve()))

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--build",action="store_true");a=ap.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    assert os.environ["CUDA_HOME"]==TOOLKIT_CONTAINER
    assert os.environ["FLASHINFER_CUDA_ARCH_LIST"]=="9.0a"
    assert "/stubs" not in os.environ["LD_LIBRARY_PATH"]
    paths=dict(legacy=[describe(Path(TOOLKIT_CONTAINER)/name) for name in INPUTS],
        project=[describe(Path(LIBRARY_CONTAINER)/name) for name in INPUTS],epoch=time.time())
    # Preserve path evidence even if an integrity check fails before compilation.
    Path("/state/tts-link-paths.json").write_text(json.dumps(paths,indent=2)+"\n")
    manifest=json.loads((P/"tts-link-libraries.json").read_text())
    libraries=validate_link_libraries(Path(LIBRARY_CONTAINER),manifest)
    code='extern "C" int cudaRuntimeGetVersion(int*); extern "C" int cuDriverGetVersion(int*); int proof(int*x){return cudaRuntimeGetVersion(x)+cuDriverGetVersion(x);}'
    args=["c++","-x","c++","-","-shared","-fPIC","-Wl,--no-undefined","-L/__fyp_missing_cuda__","-L/__fyp_missing_stubs__","-lcudart","-lcuda","-o","/dev/null"]
    negative=dict(os.environ);negative.pop("LIBRARY_PATH",None)
    fail=subprocess.run(args,input=code,capture_output=True,text=True,env=negative,timeout=30)
    assert fail.returncode and "cannot find -lcudart" in fail.stderr and "cannot find -lcuda" in fail.stderr
    good=subprocess.run(args,input=code,capture_output=True,text=True,timeout=30)
    assert good.returncode==0,good.stderr
    import torch
    assert not torch.cuda.is_initialized()
    from flashinfer.jit.sampling import gen_sampling_module
    spec=gen_sampling_module()
    if a.build:spec.build()
    artifact=spec.get_library_path()
    assert artifact.is_file() and artifact.resolve().is_relative_to(P.parent/"compile-cache")
    proof=dict(passed=True,gpu_used=False,cuda_initialized=torch.cuda.is_initialized(),
        libraries=libraries,regular_project_inputs=True,paths=paths,
        artifact=str(artifact),artifact_sha256=sha(artifact),
        negative_control_failed=True,positive_link_passed=True,torch_version=torch.__version__,epoch=time.time())
    assert not proof["cuda_initialized"]
    if not a.build:
        expected=json.loads((P.parent/"tts-link-qualified.json").read_text())
        for k in ("libraries","artifact","artifact_sha256","regular_project_inputs"):assert proof[k]==expected[k],k
    Path("/state/tts-link-runtime.json").write_text(json.dumps(proof,indent=2)+"\n")
    print(json.dumps(proof))
if __name__=="__main__":main()
