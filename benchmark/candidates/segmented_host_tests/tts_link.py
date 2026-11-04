"""Explicit read-only CUDA toolkit and private FlashInfer workspace for TTS."""
from pathlib import Path
TOOLKIT_HOST="/data/apps/cuda/12.8"
TOOLKIT_CONTAINER="/opt/fyp-cuda-link"
def toolkit_bind(role):
    return [TOOLKIT_HOST+":"+TOOLKIT_CONTAINER+":ro"] if role=="voxcpm-omni" else []
def configure(role, env, root):
    if role!="voxcpm-omni":return env
    root=Path(root)
    assert root.is_absolute() and root.name=="fyp-r13-segmented-host-20261105-r2"
    env.update(CUDA_HOME=TOOLKIT_CONTAINER,
        LIBRARY_PATH=TOOLKIT_CONTAINER+"/lib64:"+TOOLKIT_CONTAINER+"/lib64/stubs",
        FLASHINFER_WORKSPACE_BASE=str(root/"compile-cache/voxcpm"),
        FLASHINFER_CUDA_ARCH_LIST="9.0a",MAX_JOBS="2")
    env["PATH"]=TOOLKIT_CONTAINER+"/bin:"+env["PATH"]
    # Stubs are link-time only; real driver resolution stays in Apptainer's --nv path.
    env["LD_LIBRARY_PATH"]=TOOLKIT_CONTAINER+"/lib64:"+env["LD_LIBRARY_PATH"]
    assert "/stubs" not in env["LD_LIBRARY_PATH"]
    return env
