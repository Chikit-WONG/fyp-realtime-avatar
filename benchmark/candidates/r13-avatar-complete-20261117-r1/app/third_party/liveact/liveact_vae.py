"""Shared LiveAct VAE backends used by demo.py and the pipeline worker.

Modes match SoulX-LiveAct/generate.py:
  default    original Wan2.1_VAE.pth
  light_tae  lightx2v/lighttaew2_1.pth
  light_vae  lightx2v/lightvaew2_1.pth
  flash_vae  original encoder + Flash-VAED decoder
"""

from __future__ import annotations

import os
from types import SimpleNamespace


VAE_MODES = ("default", "light_tae", "light_vae", "flash_vae")
VAE_MODE_FLAGS = {
    "light_tae": "use_light_tae",
    "light_vae": "use_light_vae",
    "flash_vae": "use_flash_vae",
}


_LightTAE = None


def _light_tae_class():
    global _LightTAE
    if _LightTAE is not None:
        return _LightTAE
    from lightx2v.models.video_encoders.hf.wan.vae_tiny import WanVAE_tiny

    class LightTAE(WanVAE_tiny):
        """WanVAE_tiny wrapper that matches LiveAct's encode/decode contract."""

        def __init__(self, *args, **kwargs):
            requested_device = kwargs.get("device", "cuda")
            super().__init__(*args, **kwargs)
            if isinstance(requested_device, int):
                requested_device = f"cuda:{requested_device}"
            self.device = torch_device(requested_device)
            self.taehv = self.taehv.to(self.device)
            self.model = self.taehv

        def encode(self, video, *args, **kwargs):
            """video: one video with shape [1, C, T, H, W] in [-1, 1]."""
            import torch

            video = video.add(1).mul(0.5)
            video = video.transpose(1, 2).contiguous()
            latents = self.encode_video(video)

            if self.need_scaled:
                latents_mean = torch.as_tensor(
                    self.latents_mean, device=latents.device, dtype=latents.dtype
                ).view(1, 1, self.z_dim, 1, 1)
                latents_std = torch.as_tensor(
                    self.latents_std, device=latents.device, dtype=latents.dtype
                ).view(1, 1, self.z_dim, 1, 1)
                latents = (latents - latents_mean) / latents_std

            return latents[0].transpose(0, 1).contiguous()

    _LightTAE = LightTAE
    return LightTAE


def torch_device(device):
    import torch

    if isinstance(device, torch.device):
        return device
    if isinstance(device, int):
        return torch.device(f"cuda:{device}")
    return torch.device(device)


def normalize_vae_mode(value, *, field="LIVEACT_VAE_MODE"):
    mode = str(value or "default").strip().lower() or "default"
    if mode not in VAE_MODES:
        allowed = ", ".join(VAE_MODES)
        raise ValueError(f"{field} must be one of {allowed}, got {value!r}")
    return mode


def resolve_vae_mode(args=None, environ=None):
    """Resolve the active VAE backend from CLI flags, --vae_mode, or env."""
    environ = os.environ if environ is None else environ
    args = SimpleNamespace() if args is None else args
    selected = [
        mode
        for mode, flag in VAE_MODE_FLAGS.items()
        if getattr(args, flag, False)
    ]
    if len(selected) > 1:
        raise ValueError(
            "use only one of --use_light_tae, --use_light_vae, --use_flash_vae"
        )
    explicit = getattr(args, "vae_mode", None)
    if explicit not in (None, ""):
        explicit = normalize_vae_mode(explicit, field="--vae_mode")
        if selected and selected[0] != explicit:
            raise ValueError(
                f"--vae_mode={explicit} conflicts with --{VAE_MODE_FLAGS[selected[0]]}"
            )
        return explicit
    if selected:
        return selected[0]
    return normalize_vae_mode(
        environ.get("LIVEACT_VAE_MODE", "default"),
        field="LIVEACT_VAE_MODE",
    )


def vae_cli_flags(mode):
    mode = normalize_vae_mode(mode)
    if mode == "default":
        return []
    return [f"--{VAE_MODE_FLAGS[mode]}"]


def resolve_vae_paths(ckpt_dir, mode="default"):
    mode = normalize_vae_mode(mode)
    ckpt_dir = os.path.abspath(ckpt_dir)
    default_path = os.path.join(ckpt_dir, "Wan2.1_VAE.pth")
    if mode == "light_tae":
        return {
            "mode": mode,
            "vae_path": os.path.join(ckpt_dir, "lightx2v", "lighttaew2_1.pth"),
            "teacher_path": None,
        }
    if mode == "light_vae":
        return {
            "mode": mode,
            "vae_path": os.path.join(ckpt_dir, "lightx2v", "lightvaew2_1.pth"),
            "teacher_path": None,
        }
    if mode == "flash_vae":
        student_path = os.path.join(ckpt_dir, "flash_vaed", "Flash_VAED_Wan.pth")
        if not os.path.isfile(student_path):
            fallback = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "flash_vaed",
                "Flash_VAED_Wan.pth",
            )
            if os.path.isfile(fallback):
                student_path = fallback
        return {
            "mode": mode,
            "vae_path": student_path,
            "teacher_path": default_path,
        }
    return {
        "mode": mode,
        "vae_path": default_path,
        "teacher_path": None,
    }


def build_liveact_vae(ckpt_dir, device, world_size=1, mode="default"):
    from lightx2v.models.video_encoders.hf.wan.vae import WanVAE as LightVAE
    import torch

    paths = resolve_vae_paths(ckpt_dir, mode)
    mode = paths["mode"]
    dtype = torch.bfloat16
    if mode == "light_tae":
        vae = _light_tae_class()(
            vae_path=paths["vae_path"],
            dtype=dtype,
            device=device,
            need_scaled=True,
        )
    elif mode == "light_vae":
        vae = LightVAE(
            vae_path=paths["vae_path"],
            dtype=dtype,
            device=device,
            use_lightvae=True,
            parallel=(world_size > 1),
        )
    elif mode == "flash_vae":
        from flash_vaed import FlashVAEDWan

        vae = FlashVAEDWan(
            student_path=paths["vae_path"],
            teacher_path=paths["teacher_path"],
            dtype=dtype,
            device=device,
            parallel=(world_size > 1),
        )
    else:
        vae = LightVAE(
            vae_path=paths["vae_path"],
            dtype=dtype,
            device=device,
            use_lightvae=False,
            parallel=(world_size > 1),
        )
    vae.model.eval()
    return vae, paths
