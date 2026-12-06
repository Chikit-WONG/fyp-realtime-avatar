import torch

from lightx2v.models.video_encoders.hf.wan.vae import WanVAE as LightVAE

from .model_hybrid_aggressive import WanVAE as FlashVAEDStudent


def _as_torch_device(device):
    if isinstance(device, torch.device):
        return device
    if isinstance(device, int):
        return torch.device(f"cuda:{device}")
    return torch.device(device)


class FlashVAEDWan:
    """Original Wan 2.1 encoder + Flash-VAED-Wan 2.1 decoder.

    Flash-VAED is decoder-only and stays in the original Wan latent space,
    matching LightVAE's encode/decode contract used by generate.py.
    """

    def __init__(self, student_path, teacher_path, dtype, device, parallel=False):
        self.teacher = LightVAE(
            vae_path=teacher_path,
            dtype=dtype,
            device=device,
            use_lightvae=False,
            parallel=parallel,
        )
        student_device = _as_torch_device(device)
        self.student = FlashVAEDStudent(
            vae_pth=student_path,
            device=student_device,
            dtype=dtype,
        )
        self.device = self.teacher.device
        self.model = self.student.model

    def encode(self, video, *args, **kwargs):
        return self.teacher.encode(video, *args, **kwargs)

    def decode(self, zs):
        out = self.student.decode(zs)
        if isinstance(out, list):
            out = out[0]
        if out.ndim == 4:
            out = out.unsqueeze(0)
        return out
