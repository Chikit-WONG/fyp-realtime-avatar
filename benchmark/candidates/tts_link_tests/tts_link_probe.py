"""CPU link proof; never initializes CUDA or executes a model."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
P=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--build",action="store_true");a=ap.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    assert os.environ["CUDA_HOME"]=="/opt/fyp-cuda-link"
    assert os.environ["FLASHINFER_CUDA_ARCH_LIST"]=="9.0a"
    assert "/stubs" not in os.environ["LD_LIBRARY_PATH"]
    libs=[Path("/opt/fyp-cuda-link/lib64/libcudart.so"),Path("/opt/fyp-cuda-link/lib64/stubs/libcuda.so")]
    assert all(p.is_file() for p in libs)
    # Force references; a successful empty DSO could otherwise drop the dependencies.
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
    # The runtime gate verifies the exact CPU-built sampling object before loading any model.
    proof=dict(passed=True,gpu_used=False,cuda_initialized=torch.cuda.is_initialized(),
        libraries={str(p):sha(p) for p in libs},artifact=str(artifact),artifact_sha256=sha(artifact),
        negative_control_failed=True,positive_link_passed=True,torch_version=torch.__version__,
        epoch=time.time())
    assert not proof["cuda_initialized"]
    if not a.build:
        expected=json.loads((P.parent/"tts-link-qualified.json").read_text())
        for k in ("libraries","artifact","artifact_sha256"):assert proof[k]==expected[k],k
    Path("/state/tts-link-runtime.json").write_text(json.dumps(proof,indent=2)+"\n")
    print(json.dumps(proof))
if __name__=="__main__":main()
