"""SHA-locked regular CUDA linker inputs; driver stubs remain link-time only."""
import hashlib
from pathlib import Path
TOOLKIT_HOST="/data/apps/cuda/12.8"
TOOLKIT_CONTAINER="/opt/fyp-cuda-link"
LIBRARY_CONTAINER="/opt/fyp-cuda-libs"
INPUTS={
    "lib64/libcudart.so":(728800,"218eec4c8385a32e258a0235be4d449986844f2d0de3430052f0924e6fe60f71"),
    "lib64/libcudart.so.12":(728800,"218eec4c8385a32e258a0235be4d449986844f2d0de3430052f0924e6fe60f71"),
    "lib64/stubs/libcuda.so":(66272,"055e044be132c1e3037739a194b137072fe6117aaeccd63eb86ffd53c20a15e8"),
}
def experiment_root(root):
    root=Path(root)
    assert root.is_absolute() and root.name=="fyp-r13-voice-registered-audition-20261111-r1"
    assert ".." not in root.parts
    return root

def toolkit_bind(role,root):
    if role!="voxcpm-omni":return []
    root=experiment_root(root)
    return [TOOLKIT_HOST+":"+TOOLKIT_CONTAINER+":ro",
            str(root/"payload/cuda-link-libs")+":"+LIBRARY_CONTAINER+":ro"]

def validate_link_libraries(directory,manifest):
    directory=Path(directory)
    assert directory.is_dir() and not directory.is_symlink(),"invalid library root"
    assert set(manifest)==set(INPUTS),"unexpected library manifest"
    result={}
    for name,(size,digest) in INPUTS.items():
        row=manifest[name]
        assert row["bytes"]==size and row["sha256"]==digest,"unapproved library identity: "+name
        p=directory/name
        assert p.is_file() and not p.is_symlink(),"missing/non-regular library: "+name
        assert all(not parent.is_symlink() for parent in p.parents if parent!=directory and directory in parent.parents),"symlink directory: "+name
        assert p.resolve().is_relative_to(directory.resolve()),"external library: "+name
        assert p.stat().st_size==size and hashlib.sha256(p.read_bytes()).hexdigest()==digest,"library content mismatch: "+name
        result[str(p)]=digest
    return result

def configure(role,env,root):
    if role!="voxcpm-omni":return env
    root=experiment_root(root)
    env.update(CUDA_HOME=TOOLKIT_CONTAINER,
        LIBRARY_PATH=LIBRARY_CONTAINER+"/lib64:"+LIBRARY_CONTAINER+"/lib64/stubs",
        FLASHINFER_WORKSPACE_BASE=str(root/"compile-cache/voxcpm"),
        FLASHINFER_CUDA_ARCH_LIST="9.0a",MAX_JOBS="2")
    env["PATH"]=TOOLKIT_CONTAINER+"/bin:"+env["PATH"]
    env["LD_LIBRARY_PATH"]=LIBRARY_CONTAINER+"/lib64:"+env["LD_LIBRARY_PATH"]
    assert "/stubs" not in env["LD_LIBRARY_PATH"]
    return env
