import host_step_trace as _fyp_host_step
import os
from pathlib import Path
from liveact_experiments.model_storage import configure_model_storage

configure_model_storage()

import argparse
import collections
import copy
from dataclasses import replace
import concurrent.futures
import threading
import time
import socket
import boundary_trace as _fyp_boundary
import struct
import pickle
import subprocess
import shutil
import json
import gc
import datetime
import hashlib
import io
import sys
import numpy as np
import torch
import torch._dynamo
import torch.distributed as dist
import torchaudio
import torchaudio.transforms as T
from torchvision import transforms
from PIL import Image
from flask import Flask, render_template_string, send_from_directory, jsonify, request, render_template

from liveact_vae import VAE_MODES, build_liveact_vae, resolve_vae_mode
from util_liveact import center_rescale_crop_keep_ratio, get_embedding, get_msk, get_audio_emb
from wan.modules.clip import CLIPModel
from wan.modules.t5 import T5EncoderModel
from src.audio_analysis.wav2vec2 import Wav2Vec2Model
from transformers import Wav2Vec2FeatureExtractor
from fp8_gemm import FP8GemmOptions, enable_fp8_gemm
from liveact_experiments import (
    PrecomputeCacheKey,
    RunMetrics,
    get_chunk_plan,
    get_variant,
    prepared_step_cache_key,
    require_sequence_parallel_runtime,
)
from liveact_experiments.artifacts import ArtifactManifest
from liveact_experiments.audio_diagnostics import AudioDiagnosticSink
from liveact_experiments.stream_audio_snapshot import try_stream_audio_features
from liveact_experiments.audio_first_frame import LEGACY_MUTED, get_first_frame_audio_spec
from liveact_experiments.masking import (
    RoiSelection,
    build_mask_profiles_with_diagnostics,
    choose_roi,
    load_alpha,
)
from liveact_experiments.indexed_tokens import (
    indexed_token_footprint,
    select_indexed_tokens,
)
from liveact_experiments.media import (
    ffmpeg_audio_duration_limit_args,
    inline_jpeg_event_fields,
    validate_final_mp4_audio,
)
from liveact_experiments.provenance import collect_git_metadata
from liveact_experiments.source_timing import trace as trace_source_timing

# BEGIN independent decode phase diagnostics
"""Bounded host-only diagnostic trace. Never controls CUDA, ownership or release."""
import itertools
import json
import os
import threading
import time

_FYP_DECODE_IDS = itertools.count(1)

def _fyp_decode_trace(run, generation, stage_index, stage, producer, archive):
    if os.environ.get('LIVEACT_DECODE_PHASE_TRACE', '0') != '1':
        return None
    return dict(trace_id=f'{os.getpid()}:{next(_FYP_DECODE_IDS)}',
                pid=os.getpid(), run=run, worker_generation=generation,
                source_generation=None, stage=stage_index,
                first_frame=int(stage.output_frames.start),
                last_frame=int(stage.output_frames.end)-1,
                frames=int(stage.frame_count),
                producer_id=id(producer) if producer is not None else None,
                archive=bool(archive), marks=[], dropped_marks=0)

def _fyp_decode_mark(trace, name):
    if trace is not None:
        if len(trace['marks']) < 32:
            trace['marks'].append(dict(name=name, perf=time.perf_counter(),
                                      thread=threading.get_ident()))
        else:
            trace['dropped_marks'] += 1

def _fyp_decode_finish(future, trace):
    if trace is None:
        return
    # Registered after the original gate-clear callback. No wait or CUDA call.
    try:
        _fyp_decode_mark(trace, 'future_callback_after_original_gate_clear')
        error=None if future.cancelled() else future.exception()
        trace['outcome']='cancelled' if future.cancelled() else 'failed' if error else 'complete'
        trace['error']=type(error).__name__ if error else None
        print('[FypDecodePhase] '+json.dumps(trace,separators=(',',':')),flush=True)
    except Exception:
        # Diagnostics must not change original Future/error/cleanup behavior.
        pass

# END independent decode phase diagnostics
from liveact_experiments.runtime import (
    DecodeHistory,
    advance_denoise_step,
    audio_window_start,
    compact_full_frame_kv_prefix,
    compact_full_frame_kv_prefix_indexed,
    composite_rgb,
    crop_latent_roi,
    first_audio_sensitive_segment_stage,
    first_usable_continuous_segment_stage,
    rewind_stream_features,
    lock_latent_background,
    roi_latent_bounds,
    roi_token_bounds,
    resolve_stage_roi_mode,
    restore_kv_prefix,
    scatter_latent_roi,
    snapshot_kv_prefix,
    stage_noise_block,
    stage_count_for_audio,
    y_latent_slice,
)
from liveact_experiments.web_api import ExperimentApi
from liveact_experiments.kv_anchor import (
    SlotTracker as KvSlotTracker,
    apply_rebase as kv_apply_rebase,
    dual_anchor_at_boundary,
    anchor_prefetch_requires_fence,
    copies_preserve_compression as kv_copies_preserve_compression,
    enabled as kv_anchor_enabled,
    latent_for_frame as kv_latent_for_frame,
    plan_for_anchor as kv_plan_for_anchor,
)
from liveact_experiments.stream_prompt_hold import StreamPromptHold
from liveact_experiments.flex_plan import (
    RuntimeFlexChunkPlan, resolve_chunk_plan, normalize_chunk_schedule,
    validate_flexible_variant, noise_segments,
)
import queue
from datetime import timedelta
import errno

# ================= 1. 全局环境与配置 =================

gc.collect()
torch.cuda.empty_cache()
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
torch.backends.cudnn.allow_tf32 = True

# The experiment intentionally exercises four temporal shapes (T=1/5/6/8)
# plus full/KV-only/ROI attention scopes.  PyTorch's default per-frame limit
# of eight specializations is too small for that matrix and silently falls
# back to eager after warmup.  Keep enough specializations for the fixed
# experiment buckets; the effective limits are recorded in every run.
DYNAMO_RECOMPILE_LIMIT = 1024
DYNAMO_ACCUMULATED_RECOMPILE_LIMIT = 4096
# A live run adds a second device and every cache offset to the specialization
# matrix.  With the default per-code cache of eight entries Dynamo evicts and
# recompiles continuously (measured ~141 recompiles in three minutes), which is
# what made turn windows stutter.  Keep the whole matrix resident.
DYNAMO_CACHE_SIZE_LIMIT = 1024
DYNAMO_ACCUMULATED_CACHE_SIZE_LIMIT = 2048
torch._dynamo.config.recompile_limit = max(
    int(torch._dynamo.config.recompile_limit), DYNAMO_RECOMPILE_LIMIT
)
if hasattr(torch._dynamo.config, "cache_size_limit"):
    torch._dynamo.config.cache_size_limit = max(
        int(torch._dynamo.config.cache_size_limit), DYNAMO_CACHE_SIZE_LIMIT
    )
if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
    torch._dynamo.config.accumulated_cache_size_limit = max(
        int(torch._dynamo.config.accumulated_cache_size_limit),
        DYNAMO_ACCUMULATED_CACHE_SIZE_LIMIT,
    )
if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
    torch._dynamo.config.accumulated_recompile_limit = max(
        int(torch._dynamo.config.accumulated_recompile_limit),
        DYNAMO_ACCUMULATED_RECOMPILE_LIMIT,
    )


def _dynamo_unique_graph_count():
    """Return the process-wide compiled graph count, or None if unavailable."""

    try:
        stats = torch._dynamo.utils.counters.get('stats', {})
        value = stats.get('unique_graphs')
        return int(value) if value is not None else None
    except (AttributeError, TypeError, ValueError):
        return None


app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_ROOT = os.path.join(BASE_DIR, "uploads")
HLS_ROOT = os.path.join(BASE_DIR, "hls_output")
M3U8_NAME = "live.m3u8"
task_queue = queue.Queue()
preparation_queue = queue.Queue()
cancelled_runs = set()
cancelled_runs_lock = threading.Lock()


class RunCancelled(RuntimeError):
    pass


def request_run_cancel(run_id):
    with cancelled_runs_lock:
        cancelled_runs.add(str(run_id))


def is_run_cancelled(run_id):
    with cancelled_runs_lock:
        return str(run_id) in cancelled_runs


def clear_run_cancel(run_id):
    with cancelled_runs_lock:
        cancelled_runs.discard(str(run_id))

os.makedirs(UPLOAD_ROOT, exist_ok=True)
os.makedirs(HLS_ROOT, exist_ok=True)

# 状态变量
streaming_active = False
streaming_lock = threading.Lock()
task_status_map = {}
task_status_lock = threading.Lock()
experiment_api = None


# ================= 2. 辅助工具函数 =================

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def resample_audio(audio, sr, fps):
    rate = 25 / fps
    if abs(rate - 1.0) < 1e-6:
        y = audio
    else:
        # TorchAudio's SoX extension is optional and was absent on the
        # dedicated host.  Phase-vocoder time stretching keeps pitch stable
        # and works for both completed and growing PCM without libsox.so.
        n_fft, hop_length = 512, 128
        window = torch.hann_window(
            n_fft, device=audio.device, dtype=audio.dtype
        )
        spectrum = torch.stft(
            audio, n_fft, hop_length=hop_length, window=window,
            return_complex=True,
        )
        phase_advance = torch.linspace(
            0, torch.pi * hop_length, spectrum.shape[-2],
            device=audio.device, dtype=audio.dtype,
        )[..., None]
        stretched = torchaudio.functional.phase_vocoder(
            spectrum, rate=rate, phase_advance=phase_advance
        )
        y = torch.istft(
            stretched, n_fft, hop_length=hop_length, window=window,
            length=max(1, round(audio.shape[-1] / rate)),
        )
    resampler = T.Resample(sr, 16000).to(audio.device)
    return resampler(y) * 3.0, 16000


class StreamAudioFeatureCache:
    """Incremental wav2vec features for a growing PCM stream.

    The naive path re-reads, re-stretches and re-encodes *all* audio on every
    stage, so per-stage cost grows with conversation length (0.1 s of GPU time
    plus 5 GB of activations at 10 minutes).  Here only a bounded trailing
    window is encoded per stage.  Frames whose right context was still being
    padded with zeros (the last ``settle_sec``) are recomputed next time, which
    matches what the full recompute used to do for them; older frames keep the
    features they were first given.
    """

    def __init__(self, sample_rate, fps, *, context_sec=4.0, settle_sec=0.6):
        # Worker profiles are applied after module import. Resolve the flag
        # when the run cache is created, then keep its semantics for the run.
        self.enabled = os.environ.get('LIVEACT_STREAM_AUDIO_INCREMENTAL', '0') == '1'
        self.sample_rate = int(sample_rate)
        self.fps = int(fps)
        self.samples_per_frame = self.sample_rate // self.fps
        self.context_frames = max(int(context_sec * self.fps), 1)
        self.settle_frames = max(int(settle_sec * self.fps), 1)
        self.pcm = np.zeros(0, dtype=np.int16)
        self.read_offset = 0
        self.embedding = None
        self.stable_frames = 0
        self.silence_features = collections.OrderedDict()
        self.last_encode_samples = 0
        self.stale_snapshots = 0
        self.silence_hits = 0
        self.silence_misses = 0
        self.silence_verified = set()

    # Manual mode remains opt-in: windowed encoding changes features because
    # wav2vec attends globally. Explicit profiles can opt in before cache creation.
    @property
    def incremental(self):
        return self.enabled and self.sample_rate % self.fps == 0

    def _encode(self, waveform, encode):
        # Identical all-zero windows have identical model input. Cache features,
        # never video frames, and keep consumer mutations outside the cache.
        if (not self.incremental
                or os.environ.get('LIVEACT_STREAM_SILENCE_CACHE', '0') != '1'
                or np.any(waveform)):
            return encode(waveform)
        key = (waveform.shape, waveform.dtype.str)
        if key in self.silence_features:
            features = self.silence_features.pop(key)
            self.silence_features[key] = features
            if (os.environ.get('LIVEACT_STREAM_SILENCE_CACHE_VERIFY', '0') == '1'
                    and key not in self.silence_verified):
                actual = encode(waveform)
                torch.testing.assert_close(actual, features, rtol=0, atol=0)
                self.silence_verified.add(key)
                print(f'[SilenceFeatureCache] verified samples={waveform.size}', flush=True)
            self.silence_hits += 1
            if self.silence_hits % 32 == 0:
                print(f'[SilenceFeatureCache] hits={self.silence_hits} '
                      f'misses={self.silence_misses} entries={len(self.silence_features)}', flush=True)
            return features.clone()
        features = encode(waveform)
        self.silence_misses += 1
        self.silence_features[key] = features.detach().clone()
        while len(self.silence_features) > 8:
            oldest, _ = self.silence_features.popitem(last=False)
            self.silence_verified.discard(oldest)
        return features

    def rewind_to_file(self, path, file_bytes=None):
        if file_bytes is None:
            file_bytes = os.path.getsize(path)
        self.pcm, self.read_offset, reset = rewind_stream_features(
            self.pcm, self.read_offset, file_bytes
        )
        if reset:
            # RoadmapDemo truncates the idle tail at every speech start.  Keep
            # features for frames that still lie entirely before the cut; a
            # full re-encode of minutes of history would stall that stage.
            kept_frames = max(
                0, self.pcm.size // self.samples_per_frame - self.settle_frames
            )
            if self.incremental and self.embedding is not None and kept_frames > 0:
                self.stable_frames = min(self.stable_frames, kept_frames)
                self.embedding = self.embedding[: self.stable_frames]
            else:
                self.embedding = None
                self.stable_frames = 0

    def _read_new(self, path):
        with open(path, 'rb') as stream:
            stream.seek(self.read_offset)
            data = stream.read()
        if data:
            usable = len(data) - (len(data) % 2)
            self.read_offset += usable
            if usable:
                self.pcm = np.concatenate(
                    [self.pcm, np.frombuffer(data[:usable], dtype=np.int16)]
                )
        return self.pcm.size / self.sample_rate

    def update(self, path, required_sec, encode, *, refresh=True):
        """Return ``(embedding, available_sec)`` covering at least ``required_sec``.

        ``encode(float32_waveform_1d) -> [frames, layers, dim]`` runs the
        stretch + wav2vec pipeline at the caller's sample rate.
        """
        if refresh:
            self.rewind_to_file(path)
            available_sec = self._read_new(path)
        else:
            available_sec = self.pcm.size / self.sample_rate
        spf = self.samples_per_frame
        required_frames = max(int(np.ceil(required_sec * self.fps)), 1)
        real_frames = self.pcm.size // spf
        target_frames = max(required_frames, real_frames)
        # An idle backlog can arrive as one 20-30 s burst after a reply; the
        # stage only needs its own window, so encoding the whole backlog here
        # costs ~0.5 s in a single stage.  Cap the encode at what this stage
        # needs plus a lookahead; the rest is picked up by later stages.
        encode_ahead = float(
            os.environ.get('LIVEACT_STREAM_AUDIO_ENCODE_AHEAD_SEC', '0') or 0
        )
        if encode_ahead > 0 and self.incremental:
            target_frames = min(
                target_frames,
                required_frames + max(1, int(round(encode_ahead * self.fps))),
            )

        if not self.incremental:
            # Legacy behaviour: encode everything received so far.
            pcm = self.pcm
            required_samples = max(int(np.ceil(required_sec * self.sample_rate)), 1)
            if pcm.size < required_samples:
                pcm = np.pad(pcm, (0, required_samples - pcm.size))
            self.last_encode_samples = pcm.size
            self.embedding = self._encode(pcm.astype(np.float32) / 32768.0, encode)
            return self.embedding, available_sec

        # Frames already encoded with at least settle_sec of real audio after
        # them keep their features; everything from there on is (re)encoded.
        start_frame = self.stable_frames
        if self.embedding is None or self.embedding.shape[0] < start_frame:
            start_frame = 0
        # Encode with left context so the first new frames do not see a hard
        # stream start; those context frames are discarded afterwards.
        encode_start = max(0, start_frame - self.context_frames)
        begin = encode_start * spf
        end = target_frames * spf
        pcm = self.pcm[begin:end]
        if pcm.size < end - begin:
            pcm = np.pad(pcm, (0, (end - begin) - pcm.size))
        self.last_encode_samples = pcm.size
        chunk = self._encode(pcm.astype(np.float32) / 32768.0, encode)
        skip = start_frame - encode_start
        chunk = chunk[skip: skip + (target_frames - start_frame)]
        if self.embedding is None or start_frame == 0:
            self.embedding = chunk
        else:
            self.embedding = torch.cat([self.embedding[:start_frame], chunk], dim=0)
        # A bounded encode has its own right edge even when more PCM exists.
        # Keep that edge provisional so the next window recomputes its context.
        final_frames = max(0, min(real_frames, target_frames) - self.settle_frames)
        self.stable_frames = min(final_frames, self.embedding.shape[0])
        return self.embedding, available_sec


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def update_task_status(task_id, **kwargs):
    with task_status_lock:
        if task_id not in task_status_map:
            task_status_map[task_id] = {}
        task_status_map[task_id].update(kwargs)
        task_status_map[task_id]["updated_at"] = time.time()


def get_task_status(task_id):
    with task_status_lock:
        data = task_status_map.get(task_id)
        return dict(data) if data is not None else None


# ================= 3. 分布式推理引擎类 =================

class DistributedVideoEngine:
    def __init__(self, args):
        self.args = args
        self.rank = int(os.getenv("RANK", 0))
        self.world_size = int(os.getenv("WORLD_SIZE", 1))
        self.local_rank = int(os.getenv("LOCAL_RANK", 0))
        self.device = self.local_rank
        self.width, self.height = [int(x) for x in args.size.split('*')]
        self.use_dist = self.world_size > 1
        self.git_metadata = collect_git_metadata(BASE_DIR)
        from liveact_experiments.optimization_policy import configure, validate_worker
        configure(args, os.environ)
        capabilities = {index: torch.cuda.get_device_capability(index)
                        for index in range(torch.cuda.device_count())}
        validate_worker(args, os.environ, self.world_size, self.device, capabilities)
        if os.environ.get('LIVEACT_STREAM_STEP0') == '1':
            try:
                import sageattention
            except ImportError:
                pass  # The model retains its existing non-Sage fallback.
            else:
                from liveact_experiments.cuda_graph import check_sage_stream_support
                auxiliary = int(os.environ.get('LIVEACT_STREAM_STEP0_DEVICE', 'cuda:1').split(':')[1])
                for device_index in (self.device, auxiliary):
                    with torch.cuda.device(device_index):
                        check_sage_stream_support(torch.device(f'cuda:{device_index}'))

        self.video_save_root = os.path.abspath(getattr(args, "video_save_path", "./generated_videos"))
        os.makedirs(self.video_save_root, exist_ok=True)

        if not dist.is_initialized() and self.world_size>1:
            torch.cuda.set_device(self.device)
            dist.init_process_group(backend="nccl", init_method="env://", rank=self.rank, world_size=self.world_size)

        # 多卡时触发：发送python消息，防止长时间不操作，nccl超时异常
        self.control_pg = dist.new_group(backend="gloo") if self.use_dist else None

        if self.world_size>1:
            from xfuser.core.distributed import init_distributed_environment, initialize_model_parallel
            init_distributed_environment(rank=self.rank, world_size=self.world_size)
            initialize_model_parallel(sequence_parallel_degree=self.world_size, ring_degree=1,
                                      ulysses_degree=self.world_size)

        # 加载核心生成模型 (Wan2.1)
        if self.world_size>1:
            from model_liveact.model_memory_sp import WanModel
        else:
            from model_liveact.model_memory import WanModel
        self.wan_i2v_model = WanModel.from_pretrained(
            args.ckpt_dir,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=False,
            local_files_only=True,
        )
        self.wan_i2v_model = self.wan_i2v_model.to(dtype=torch.bfloat16)

        gemm_precision = getattr(args, 'gemm_precision', 'fp8')
        if gemm_precision == 'fp4':
            from fp4_gemm import FP4GemmOptions, enable_fp4_gemm
            enable_fp4_gemm(
                self.wan_i2v_model, options=FP4GemmOptions(),
                module_filter=lambda name, module: 'blocks.' in name,
            )
        elif gemm_precision == 'fp8':
            enable_fp8_gemm(self.wan_i2v_model, options=FP8GemmOptions())
        print(f'[DiT] gemm_precision={gemm_precision}', flush=True)
        if args.block_offload:
            for name, child in self.wan_i2v_model.named_children():
                if name != 'blocks':
                    child.to(self.device)
            self.wan_i2v_model.enable_block_offload(
                onload_device=torch.device(f"cuda:{self.device}"),
            )
        else:
            self.wan_i2v_model = self.wan_i2v_model.to(self.device)
        if gemm_precision == 'fp4' and not args.block_offload:
            # Calibrate weights eagerly, before Dynamo or CUDA stream capture.
            # Lazy CPU-to-GPU calibration is a model-initialization operation.
            from fp4_gemm import FP4Linear
            for module in self.wan_i2v_model.modules():
                if isinstance(module, FP4Linear):
                    module.materialize_fp4_weight(torch.device(f'cuda:{self.device}'))
        self.wan_i2v_model.freqs = self.wan_i2v_model.freqs.to(self.device)
        self.wan_i2v_model.eval()
        if not args.no_compile:
            self.wan_i2v_model = torch.compile(
                self.wan_i2v_model,
                mode=getattr(args, 'compile_mode', 'max-autotune-no-cudagraphs'),
                backend="inductor",
                dynamic=False,
            )
        if getattr(args, 'cuda_graph_dit', False):
            if args.no_compile or args.block_offload or self.world_size != 1:
                raise ValueError('--cuda_graph_dit requires compiled single-GPU inference without block offload')
            if getattr(args, 'compile_mode', '') not in {'default', 'max-autotune-no-cudagraphs'}:
                raise ValueError('--cuda_graph_dit requires a compile mode without CUDA Graph Trees')
            from liveact_experiments.cuda_graph import GraphedDiT, check_sage_stream_support
            from model_liveact.model_memory import USE_SAGEATTN
            if USE_SAGEATTN:
                check_sage_stream_support(torch.device(f'cuda:{self.device}'))
            self.wan_i2v_model = GraphedDiT(self.wan_i2v_model)

        # 采样参数
        self.vae_stride = (4, 8, 8)
        self.patch_size = (1, 2, 2)
        self.timesteps = [torch.tensor([_]).to(self.device, dtype=torch.float32) for _ in
                          [1000.0, 937.5, 833.33333333, 0.0]]
        self.max_denoise_steps = 3
        self.precompute_cache = {}
        self.static_condition_cache = {}
        self.precompute_status = {}
        self.precompute_lock = threading.RLock()
        self.compile_shape_ms = {}

        # 加载辅件 (VAE / CLIP / T5 / Audio)
        self.transform = transforms.Compose([
            transforms.Lambda(lambda pil_image: center_rescale_crop_keep_ratio(pil_image, (self.height, self.width))),
            transforms.ToTensor(),
            transforms.Resize((self.height, self.width)),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])])
        self.vae_mode = resolve_vae_mode(args)
        self.vae, self.vae_paths = build_liveact_vae(
            args.ckpt_dir,
            device=self.device,
            world_size=self.world_size,
            mode=self.vae_mode,
        )
        print(
            f"[VAE] mode={self.vae_mode} path={self.vae_paths['vae_path']}",
            flush=True,
        )
        self.pipeline_vae = None
        self.pipeline_vae_device = None
        self.pipeline_vae_process = None
        self.pipeline_vae_socket = None
        self.pipeline_vae_log = None

        self.clip = CLIPModel(
            checkpoint_path=os.path.join(args.ckpt_dir, 'models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth'),
            tokenizer_path=os.path.join(args.ckpt_dir, 'xlm-roberta-large'), dtype=torch.bfloat16, device=self.device)

        self.text_encoder = T5EncoderModel(text_len=512, dtype=torch.bfloat16,
                                           device='cpu' if args.t5_cpu else self.device,
                                           checkpoint_path=os.path.join(args.ckpt_dir,
                                                                        'models_t5_umt5-xxl-enc-bf16.pth'),
                                           tokenizer_path=os.path.join(args.ckpt_dir, 'google/umt5-xxl'))

        self.audio_encoder = Wav2Vec2Model.from_pretrained(
            args.wav2vec_dir, local_files_only=True, torch_dtype=torch.bfloat16
        ).to(self.device, dtype=torch.bfloat16).eval()
        # Optional second copy for the *streaming* encoder.  The steady stage
        # spends 20-220 ms per chunk in wav2vec on the DiT card while the
        # step-0 producer leaves ~160 ms of slack on the auxiliary card.
        self.stream_audio_device = None
        _audio_dev = os.environ.get('LIVEACT_AUDIO_ENCODE_DEVICE', '').strip()
        if _audio_dev:
            _dev = torch.device(_audio_dev)
            if _dev.type == 'cuda' and _dev.index != self.device:
                import copy as _copy
                self.stream_audio_encoder = _copy.deepcopy(self.audio_encoder).to(
                    _dev, dtype=torch.bfloat16
                ).eval()
                self.stream_audio_device = _dev
                print(f'[Audio] streaming encoder on {_dev}', flush=True)
        if self.stream_audio_device is None:
            self.stream_audio_encoder = self.audio_encoder
        self.wav2vec_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(args.wav2vec_dir,
                                                                                  local_files_only=True)

        torch.cuda.empty_cache()
        # 初始化KV Cache
        self.blksz_lst = [6, 8]
        self.frame_len = (self.height // (self.patch_size[1] * self.vae_stride[1])) * (
                    self.width // (self.patch_size[2] * self.vae_stride[2]))
        self.kv_cache_pool = {}
        self.kv_tokens_per_latent = self.frame_len
        self.kv_cache = self._allocate_kv_cache(self.frame_len)
        self.kv_cache_pool[self.frame_len] = self.kv_cache
        for n in range(40):
            self.wan_i2v_model.blocks[n].self_attn.init_kvidx(self.frame_len, self.world_size)

        # 编译加速
        self.vae.model.eval()
        # self.vae.encode = torch.compile(self.vae.encode)
        self.vae.decode = torch.compile(self.vae.decode)

        # 预热
        print("开始预热")
        start_time = time.perf_counter()
        self._warmup()
        print(f"Total Warmup time {time.perf_counter() - start_time:.4f}s")
        self.pipeline_step0 = None
        if getattr(args, 'pipeline_step0_device', None):
            if (self.world_size != 1 or gemm_precision != 'fp4' or not args.fp8_kv_cache
                    or args.no_compile or not getattr(args, 'cuda_graph_dit', False)):
                raise ValueError('--pipeline_step0_device requires single-rank FP4, FP8 KV, and --cuda_graph_dit')
            step0_device = torch.device(args.pipeline_step0_device)
            if step0_device.type != 'cuda' or step0_device.index in (None, self.device):
                raise ValueError('--pipeline_step0_device must identify a second CUDA device')
            if args.pipeline_vae_device:
                raise ValueError('step0 and VAE pipelines cannot be combined in this profile')
            from liveact_experiments.step0_pipeline import StepZeroPrefetch
            self.pipeline_step0 = StepZeroPrefetch(
                args.ckpt_dir, step0_device, self.width, self.height,
                getattr(args, 'compile_mode', 'max-autotune-no-cudagraphs'),
                source_model=self.wan_i2v_model._orig_mod,
            )

        # Per-stage (streaming) step-0 pipeline.  The offline profile above owns
        # a whole uploaded clip; a live run grows one stage at a time, so this
        # producer consumes submissions in stage order and keeps its own KV ring
        # aligned with the live run.
        self.stream_step0 = None
        self._stream_prefetch_index = None
        if os.environ.get('LIVEACT_STREAM_STEP0', '0') == '1':
            if (self.world_size != 1 or not args.fp8_kv_cache
                    or (gemm_precision != 'fp4' and not (gemm_precision == 'fp8'
                        and os.environ.get('LIVEACT_HOPPER_FP8_STEP0', '0') == '1'))):
                raise ValueError(
                    'LIVEACT_STREAM_STEP0 requires single-rank FP4 and FP8 KV'
                )
            stream_device = torch.device(
                os.environ.get('LIVEACT_STREAM_STEP0_DEVICE', 'cuda:1')
            )
            if stream_device.type != 'cuda' or stream_device.index in (None, self.device):
                raise ValueError(
                    'LIVEACT_STREAM_STEP0_DEVICE must identify a second CUDA device'
                )
            if (args.pipeline_vae_device
                    and torch.device(args.pipeline_vae_device).index == stream_device.index
                    and os.environ.get('LIVEACT_ALLOW_SHARED_VAE', '0') != '1'):
                raise ValueError('step0 stream and VAE pipelines cannot share a device')
            from liveact_experiments.step0_stream import StreamingStepZero
            stream_graph = (
                bool(getattr(args, 'cuda_graph_dit', False))
                and os.environ.get('LIVEACT_STREAM_STEP0_GRAPH', '0') == '1'
            )
            self.stream_step0 = StreamingStepZero(
                args.ckpt_dir, stream_device, self.width, self.height,
                getattr(args, 'compile_mode', 'max-autotune-no-cudagraphs'),
                graph=stream_graph,
                precision=gemm_precision,
                source_model=getattr(self.wan_i2v_model, '_orig_mod', self.wan_i2v_model),
            )

        if args.pipeline_vae_device:
            if self.world_size != 1:
                raise ValueError('pipeline VAE requires the single-rank LiveAct worker')
            pipeline_device = torch.device(args.pipeline_vae_device)
            if pipeline_device.type != 'cuda' or pipeline_device.index is None:
                raise ValueError('pipeline VAE device must be an explicit CUDA device')
            if pipeline_device.index == self.device:
                raise ValueError('pipeline VAE device must differ from the Wan device')
            if pipeline_device.index >= torch.cuda.device_count():
                raise ValueError('pipeline VAE CUDA device is not visible')
            print(f"[PipelineVAE] starting isolated decoder on {pipeline_device}", flush=True)
            self.pipeline_vae_socket = (
                f'/tmp/liveact-pipeline-vae-{os.getpid()}.sock'
            )
            from liveact_experiments.worker_logging import open_pipeline_vae_log
            self.pipeline_vae_log = open_pipeline_vae_log(args.artifact_root)
            worker_log_path = self.pipeline_vae_log.name
            worker_command = [
                sys.executable,
                os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    'pipeline_vae_worker.py',
                ),
                '--socket', self.pipeline_vae_socket,
                '--vae-path', self.vae_paths['vae_path'],
                '--vae-mode', self.vae_mode,
                '--ckpt-dir', args.ckpt_dir,
                '--device', str(pipeline_device),
                '--height', str(self.height),
                '--width', str(self.width),
            ]
            if self.vae_paths.get('teacher_path'):
                worker_command += ['--teacher-path', self.vae_paths['teacher_path']]
            if args.no_compile:
                worker_command.append('--no-compile')
            # Opt-in fast super-resolution of decoded frames (push transport):
            # LIVEACT_SR_SCALE=2 LIVEACT_SR_WEIGHTS=/path/realesr-general-x4v3.pth
            sr_scale = int(os.environ.get('LIVEACT_SR_SCALE', '0') or 0)
            if sr_scale > 1:
                worker_command += [
                    '--sr-scale', str(sr_scale),
                    '--sr-weights', os.environ.get('LIVEACT_SR_WEIGHTS', ''),
                    '--sr-kind', os.environ.get('LIVEACT_SR_KIND', 'compact'),
                ]
                print(f"[PipelineVAE] super-resolution x{sr_scale} enabled", flush=True)
            if os.environ.get('LIVEACT_BG_LOCK', '0') == '1':
                worker_command.append('--bg-lock')
                print("[PipelineVAE] background colour lock enabled", flush=True)
            self.pipeline_vae_process = subprocess.Popen(
                worker_command,
                stdout=self.pipeline_vae_log,
                stderr=subprocess.STDOUT,
            )
            # A cold worker compiles one decoder graph per temporal shape, so the
            # first start after a cache clear can outlast a fixed deadline.
            worker_startup_timeout = float(
                os.environ.get('LIVEACT_VAE_STARTUP_TIMEOUT_SEC', '180') or 180
            )
            deadline = time.monotonic() + worker_startup_timeout
            worker_status = None
            while time.monotonic() < deadline:
                if self.pipeline_vae_process.poll() is not None:
                    raise RuntimeError(
                        'pipeline VAE worker exited during startup; '
                        f'see {worker_log_path}'
                    )
                if os.path.exists(self.pipeline_vae_socket):
                    try:
                        worker_status = self._pipeline_vae_call({'op': 'ping'})
                        break
                    except (ConnectionError, OSError):
                        pass
                time.sleep(0.25)
            if not worker_status or worker_status.get('status') != 'ready':
                raise RuntimeError(
                    'pipeline VAE worker startup timed out after '
                    f'{worker_startup_timeout:.0f}s; raise '
                    'LIVEACT_VAE_STARTUP_TIMEOUT_SEC if the first compile is '
                    f'still running (see {worker_log_path})'
                )
            self.compile_shape_ms.update(worker_status.get('warmup_ms') or {})
            self.pipeline_vae = True
            self.pipeline_vae_device = pipeline_device

    def _allocate_kv_cache(self, tokens_per_latent, capacity_latents=14):
        if self.world_size > 1 and tokens_per_latent != self.frame_len:
            raise ValueError("compact ROI cache is only supported by the single-GPU worker")
        capacity = tokens_per_latent * capacity_latents // self.world_size
        dtype = torch.float8_e4m3fn if self.args.fp8_kv_cache else torch.bfloat16
        scale_shape = (1, capacity, 40, 1)
        cache = {
            step_index: {
                layer_id: {
                    'k': torch.zeros(
                        [1, capacity, 40, 128], dtype=dtype, device=self.device
                    ),
                    'v': torch.zeros(
                        [1, capacity, 40, 128], dtype=dtype, device=self.device
                    ),
                    'k_scale': torch.ones(
                        scale_shape, dtype=torch.float32, device=self.device
                    ) if self.args.fp8_kv_cache else None,
                    'v_scale': torch.ones(
                        scale_shape, dtype=torch.float32, device=self.device
                    ) if self.args.fp8_kv_cache else None,
                    'mean_memory': False,
                    'offload_cache': False,
                    'fp8_kv_cache': self.args.fp8_kv_cache,
                }
                for layer_id in range(40)
            }
            # Flex is restricted to the two-step V execution; the legacy pool
            # keeps its third slot for the older three-step variants.
            for step_index in range(2 if capacity_latents == 15 else self.max_denoise_steps)
        }

        if getattr(self.args, 'cuda_graph_dit', False):
            for layers in cache.values():
                for layer in layers.values():
                    layer['static_address'] = True
        return cache

    def _select_kv_cache(self, tokens_per_latent, capacity_latents=14):
        tokens_per_latent = int(tokens_per_latent)
        if tokens_per_latent <= 0:
            raise ValueError("tokens_per_latent must be positive")
        pool_key = tokens_per_latent if capacity_latents == 14 else (tokens_per_latent, capacity_latents)
        obsolete = [
            key for key in self.kv_cache_pool
            if (key[0] if isinstance(key, tuple) else key) == tokens_per_latent
            and key != pool_key
        ]
        if obsolete:
            if getattr(getattr(self, 'args', None), 'cuda_graph_dit', False):
                self.wan_i2v_model.clear_graphs()
            # This method is called by the serialized model worker. Decode
            # futures own latents, not K/V. Prepared step snapshots clone their
            # tensors; any DiT graphs were cleared above, so neither pins this pool.
            # Release BEFORE allocation to avoid temporarily doubling residency.
            torch.cuda.synchronize(self.device)
            for key in obsolete:
                if self.kv_cache is self.kv_cache_pool[key]:
                    self.kv_cache = None
                del self.kv_cache_pool[key]
            gc.collect()
            torch.cuda.empty_cache()
        cache = self.kv_cache_pool.get(pool_key)
        if cache is None:
            cache = self._allocate_kv_cache(tokens_per_latent, capacity_latents)
            self.kv_cache_pool[pool_key] = cache
        self.kv_cache = cache
        self.kv_tokens_per_latent = tokens_per_latent
        return cache

    @staticmethod
    def _kv_cache_storage_bytes(cache):
        """Return exact tensor storage for one selected cache.

        ``kv_bytes_allocated`` predates FP8 scale tensors and intentionally
        remains the selected-cache K/V payload used by existing comparison
        reports.  The additional fields below make resident pool storage and
        FP8 scale overhead explicit instead of implying that a stage-0 cache
        disappears when Variant O switches to its compact cache.
        """

        payload_bytes = 0
        scale_bytes = 0
        for step_cache in cache.values():
            for layer_cache in step_cache.values():
                for name in ('k', 'v'):
                    tensor = layer_cache.get(name)
                    if tensor is not None:
                        payload_bytes += tensor.numel() * tensor.element_size()
                for name in ('k_scale', 'v_scale'):
                    tensor = layer_cache.get(name)
                    if tensor is not None:
                        scale_bytes += tensor.numel() * tensor.element_size()
        return {
            'payload_bytes': int(payload_bytes),
            'scale_bytes': int(scale_bytes),
            'total_bytes': int(payload_bytes + scale_bytes),
        }

    def _record_kv_storage_metrics(self, metrics):
        selected = self._kv_cache_storage_bytes(self.kv_cache)
        pool_entries = {
            str(tokens): self._kv_cache_storage_bytes(cache)
            for tokens, cache in self.kv_cache_pool.items()
        }
        pool_payload = sum(entry['payload_bytes'] for entry in pool_entries.values())
        pool_scales = sum(entry['scale_bytes'] for entry in pool_entries.values())
        # Backwards-compatible metric: active/selected raw K/V payload only.
        metrics.set_counter('kv_bytes_allocated', selected['payload_bytes'])
        metrics.set_counter('kv_bytes_selected_payload', selected['payload_bytes'])
        metrics.set_counter('kv_scale_bytes_selected', selected['scale_bytes'])
        metrics.set_counter('kv_bytes_selected_total', selected['total_bytes'])
        # Truthful process residency: every cache pool tensor remains allocated.
        metrics.set_counter('kv_bytes_pool_payload', pool_payload)
        metrics.set_counter('kv_scale_bytes_pool', pool_scales)
        metrics.set_counter('kv_bytes_resident_total', pool_payload + pool_scales)
        metrics.set_counter('kv_cache_pool_count', len(pool_entries))
        metrics.metadata['kv_storage_accounting'] = {
            'legacy_kv_bytes_allocated_scope': (
                'selected_cache_kv_payload_excluding_fp8_scales'
            ),
            'selected_tokens_per_latent': int(self.kv_tokens_per_latent),
            'pool_entries_by_tokens_per_latent': pool_entries,
            'resident_pool_includes_inactive_caches': True,
        }

    def _variant_timesteps(self, variant):
        return [
            torch.tensor([value], device=self.device, dtype=torch.float32)
            for value in variant.timesteps
        ]

    def _reset_kv_cache(self):
        """Reset values and remove per-stage metadata before every independent run."""
        for step_cache in self.kv_cache.values():
            for layer_cache in step_cache.values():
                layer_cache['k'].zero_()
                layer_cache['v'].zero_()
                if layer_cache.get('k_scale') is not None:
                    layer_cache['k_scale'].fill_(1.0)
                if layer_cache.get('v_scale') is not None:
                    layer_cache['v_scale'].fill_(1.0)
                for key in (
                    'valid_tokens', 'write_start', 'write_end', 'active_range_fp8',
                    'compress_source_tokens',
                ):
                    layer_cache.pop(key, None)

    def _configure_cache_stage(self, step_index, stage, tokens_per_latent, *, active_range_fp8=True):
        write_range = stage.cache_write_tokens(tokens_per_latent)
        valid_range = stage.cache_valid_tokens(tokens_per_latent)
        # Frames resident before this stage writes; ConvKV compression needs
        # all 14 of them even when the stage itself only rewrites a few slots.
        valid_before = getattr(stage, 'cache_valid_before_latents', 0) * tokens_per_latent
        for layer_cache in self.kv_cache[step_index].values():
            layer_cache['write_start'] = write_range.start
            layer_cache['write_end'] = write_range.end
            layer_cache['valid_tokens'] = valid_range.end
            layer_cache['active_range_fp8'] = bool(active_range_fp8)
            layer_cache['compress_source_tokens'] = valid_before
        if hasattr(self, '_speed_anchor'):
            self._speed_anchor.configure(step_index, stage.role == 'steady')


    def _publish(self, run_id, event, **payload):
        if self.rank == 0 and experiment_api is not None and run_id:
            experiment_api.publish(run_id, event, **payload)

    def _publish_frames(self, run_id, rgb, stage, fps, first_frame_index=None, stage_index=None):
        """Hand a decoded chunk to the push transport (JPEG encoded off-thread)."""
        if self.rank != 0 or experiment_api is None or not run_id:
            return
        frames = rgb.numpy() if hasattr(rgb, 'numpy') else rgb
        if first_frame_index is None:
            first_frame_index = int(stage.output_frames.start)
        experiment_api.publish_frames(
            run_id,
            frames,
            first_frame_index=int(first_frame_index),
            fps=float(fps),
            stage_index=stage_index,
        )

    @staticmethod
    def _socket_recv_object(connection):
        header = connection.recv(8)
        if not header:
            raise ConnectionError('pipeline VAE worker closed the connection')
        while len(header) < 8:
            part = connection.recv(8 - len(header))
            if not part:
                raise ConnectionError("pipeline VAE response header ended early")
            header += part
        remaining = struct.unpack('!Q', header)[0]
        chunks = []
        while remaining:
            chunk = connection.recv(min(remaining, 4 * 1024 * 1024))
            if not chunk:
                raise ConnectionError('pipeline VAE response ended early')
            chunks.append(chunk)
            remaining -= len(chunk)
        return pickle.loads(b''.join(chunks))

    def _pipeline_vae_call(self, request_value):
        return self._pipeline_vae_exchange(request_value, on_prefix=None)

    def _pipeline_vae_exchange(self, request_value, on_prefix):
        """Original exchange with opt-in, bounded host transport observation."""
        _bt = _fyp_boundary.begin(request_value.get('_fyp_boundary'), 'client')
        _error = None
        try:
            _fyp_boundary.mark(_bt, 'request_pickle_start')
            payload = pickle.dumps(request_value, protocol=pickle.HIGHEST_PROTOCOL)
            _fyp_boundary.mark(_bt, 'request_pickle_done')
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                _fyp_boundary.mark(_bt, 'connect_start')
                connection.connect(self.pipeline_vae_socket)
                _fyp_boundary.mark(_bt, 'connect_done')
                connection.sendall(struct.pack('!Q', len(payload)))
                connection.sendall(payload)
                _fyp_boundary.mark(_bt, 'request_send_done')
                response = self._socket_recv_object(connection)
                _fyp_boundary.mark(_bt, 'first_response_received')
                if response.get('error'):
                    raise RuntimeError(response['error'])
                if response.get('partial'):
                    _fyp_boundary.mark(_bt, 'prefix_callback_start')
                    if on_prefix is not None:
                        on_prefix(response)
                    _fyp_boundary.mark(_bt, 'prefix_callback_done')
                    response = self._socket_recv_object(connection)
                    _fyp_boundary.mark(_bt, 'final_response_received')
                    if response.get('error'):
                        raise RuntimeError(response['error'])
                else:
                    _fyp_boundary.mark(_bt, 'final_response_received')
            _fyp_boundary.mark(_bt, 'socket_closed')
            return response
        except BaseException as _exc:
            _error = type(_exc).__name__
            raise
        finally:
            _fyp_boundary.finish(_bt, _error)

    def close_pipeline_vae(self):
        process = self.pipeline_vae_process
        if process is None:
            return
        try:
            if process.poll() is None and self.pipeline_vae_socket:
                self._pipeline_vae_call({'op': 'stop'})
                process.wait(timeout=10)
        except Exception:
            if process.poll() is None:
                process.terminate()
        if self.pipeline_vae_log is not None:
            self.pipeline_vae_log.close()
        self.pipeline_vae_process = None

    def _write_first_frame_rgb(self, rgb_tensor, path):
        started = time.perf_counter()
        output = io.BytesIO()
        Image.fromarray(rgb_tensor[0].numpy()).save(
            output, format='JPEG', quality=90, optimize=False
        )
        payload = output.getvalue()
        with open(path, 'wb') as handle:
            handle.write(payload)
        return {
            'device_to_host_ms': 0.0,
            'jpeg_encode_ms': (time.perf_counter() - started) * 1000,
            'jpeg_bytes': len(payload),
            **inline_jpeg_event_fields(payload),
        }

    def _tensor_to_rgb_u8(self, video_tensor):
        return (
            ((video_tensor.squeeze(0).permute(1, 2, 3, 0) + 1.0) * 127.5)
            .clamp(0, 255)
            .to(torch.uint8)
            .contiguous()
            .cpu()
        )

    def _output_size_arg(self):
        """ffmpeg ``-s`` for decoded frames; the pipeline VAE worker may upscale."""
        scale = int(os.environ.get('LIVEACT_SR_SCALE', '0') or 0)
        if scale > 1 and self.pipeline_vae is not None:
            return f'{self.width * scale}x{self.height * scale}'
        return f'{self.width}x{self.height}'

    def _write_first_frame(self, video_tensor, path):
        started = time.perf_counter()
        first = self._tensor_to_rgb_u8(video_tensor[:, :, :1])[0].numpy()
        d2h_finished = time.perf_counter()
        output = io.BytesIO()
        Image.fromarray(first).save(output, format='JPEG', quality=90, optimize=False)
        payload = output.getvalue()
        with open(path, 'wb') as handle:
            handle.write(payload)
        return {
            'device_to_host_ms': (d2h_finished - started) * 1000,
            'jpeg_encode_ms': (time.perf_counter() - d2h_finished) * 1000,
            'jpeg_bytes': len(payload),
            **inline_jpeg_event_fields(payload),
        }

    def _mask_tensors(self, params, cond_image, variant):
        """Return purpose-specific masks and a compile-bucket ROI selection."""
        if params.get('mask_path'):
            alpha_img = center_rescale_crop_keep_ratio(
                Image.open(params['mask_path']).convert('L'),
                (self.height, self.width),
            )
            alpha_np = torch.from_numpy(np.asarray(alpha_img, dtype=np.float32) / 255.0).to(self.device)
        else:
            alpha_np = torch.ones((self.height, self.width), device=self.device)
        profiles_np, profile_diagnostics = build_mask_profiles_with_diagnostics(
            alpha_np.detach().cpu().numpy(),
            profile=variant.mask_profile,
        )
        semantic_alpha = torch.from_numpy(profiles_np['semantic']).to(self.device)
        lock_alpha = torch.from_numpy(profiles_np['lock']).to(self.device)
        composite_alpha = torch.from_numpy(profiles_np['composite']).to(self.device)
        alpha_rgb = composite_alpha[None, None, None]
        alpha_latent = torch.nn.functional.interpolate(
            lock_alpha[None, None],
            size=(self.height // self.vae_stride[1], self.width // self.vae_stride[2]),
            mode='bilinear',
            align_corners=False,
        )[0, 0]
        semantic_latent = torch.nn.functional.interpolate(
            semantic_alpha[None, None],
            size=(self.height // self.vae_stride[1], self.width // self.vae_stride[2]),
            mode='bilinear',
            align_corners=False,
        )[0, 0]
        ref_target_masks = semantic_latent.unsqueeze(0).repeat(3, 1, 1).to(torch.bfloat16)
        indexed_selection = None
        if variant.spatial_token_layout == 'indexed':
            full_grid_size = (self.height // 16, self.width // 16)
            indexed_selection = select_indexed_tokens(
                profiles_np['compute'],
                lock_mask=profiles_np['lock'],
                full_grid_size=full_grid_size,
                threshold=0.10,
                halo_tokens=0,
                min_reduction=(0.12 if full_grid_size == (45, 26) else 0.125),
                world_size=self.world_size,
                forced_fallback_reason=(
                    f"mask_profile:{profile_diagnostics.get('reason') or 'not_ready'}"
                    if profile_diagnostics.get('status') != 'ready'
                    else None
                ),
            )
            if not indexed_selection.fallback:
                active_latent_footprint = torch.from_numpy(
                    indexed_token_footprint(
                        indexed_selection.spatial_indices,
                        full_grid_size=full_grid_size,
                        output_grid_size=tuple(alpha_latent.shape),
                    )
                ).to(device=self.device, dtype=alpha_latent.dtype)
                outside_alpha = alpha_latent * (1.0 - active_latent_footprint)
                profile_diagnostics = dict(profile_diagnostics)
                profile_diagnostics.update({
                    'indexed_lock_alpha_outside_active_max_before_zero': float(
                        outside_alpha.max().item()
                    ),
                    'indexed_lock_alpha_outside_active_hard_zeroed': True,
                })
                alpha_latent = alpha_latent * active_latent_footprint
            roi = RoiSelection(
                0,
                0,
                self.width,
                self.height,
                full_grid_size[0],
                full_grid_size[1],
                indexed_selection.active_tokens / indexed_selection.full_tokens,
                indexed_selection.fallback,
                diagnostics=indexed_selection.diagnostics,
            )
        else:
            roi = choose_roi(
                profiles_np['compute'],
                width=self.width,
                height=self.height,
                halo_cells=(
                    0
                    if variant.roi_strategy == 'border_strip_v3'
                    else 1
                    if variant.roi_strategy == 'independent_bucket_v2'
                    else 2
                ),
                strategy=variant.roi_strategy,
                lock_alpha=profiles_np['lock'],
                mask_diagnostics=profile_diagnostics,
            )
        coverages = {
            name: float((value >= 0.1).mean())
            for name, value in profiles_np.items()
        }
        return (
            ref_target_masks,
            alpha_latent,
            alpha_rgb,
            roi,
            coverages,
            profile_diagnostics,
            indexed_selection,
        )

    def _warmup(self):
        if getattr(self.args, 'defer_warmup', False):
            print('[Warmup] deferred to the requested chunk plan', flush=True)
            return
        print(f"[Warmup][Rank {self.rank}] start", flush=True)

        if dist.is_initialized():
            dist.barrier()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(self.device)

        try:
            with torch.no_grad():
                frame_num_init = (sum(self.blksz_lst) - 1) * 4 + 1
                # 1. 准备假图像
                cond_image = torch.randn(
                    1, 3, 1, self.height, self.width,
                    device=self.device, dtype=torch.bfloat16
                ).clamp_(-1, 1)
                # 2. CLIP
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    clip_context = self.clip.visual(cond_image)

                # 3. 假音频
                dummy_audio = torch.randn(16000 * 6)
                audio_embedding = get_embedding(
                    dummy_audio,
                    self.wav2vec_feature_extractor,
                    self.audio_encoder,
                    device=self.device)
                # 4. init y
                ref_target_masks = torch.ones(
                    3,
                    self.height // self.vae_stride[1],
                    self.width // self.vae_stride[2],
                    device=self.device,
                    dtype=torch.bfloat16)

                video_frames_placeholder = torch.zeros(
                    1,
                    cond_image.shape[1],
                    frame_num_init - cond_image.shape[2],
                    self.height,
                    self.width,
                    device=self.device,
                    dtype=torch.bfloat16)

                padding_frames = torch.concat([cond_image, video_frames_placeholder], dim=2)

                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = self.vae.encode(padding_frames).to(self.device).unsqueeze(0)

                msk = get_msk(frame_num_init, cond_image, self.vae_stride, self.device)
                y = torch.concat([msk, y], dim=1)

                # 5. prompt
                context = [
                    self.text_encoder(
                        texts="A person is speaking naturally.",
                        device='cpu' if self.args.t5_cpu else self.device
                    )[0].to(self.device, dtype=torch.bfloat16)
                ]

                # 6. 完全按原逻辑跑，只是 iter_total_num = 2
                iter_total_num = 2
                pre_latent = None

                for iteration in range(iter_total_num):
                    compile_started = time.perf_counter()
                    audio_start_idx = 0 if iteration == 0 else (iteration - 1) * self.blksz_lst[-1] * self.vae_stride[0]
                    audio_end_idx = audio_start_idx + frame_num_init

                    audio_embs = get_audio_emb(audio_embedding, audio_start_idx, audio_end_idx, self.device)

                    y_cut = y[:, :, :frame_num_init // 4 + 1, ...]
                    f_idx = 0 if iteration == 0 else 1
                    latent = torch.randn(
                        16,
                        self.blksz_lst[f_idx],
                        self.height // self.vae_stride[1],
                        self.width // self.vae_stride[2],
                        dtype=torch.bfloat16,
                        device=self.device
                    )

                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        for i in range(len(self.timesteps) - 1):
                            timestep = self.timesteps[i]
                            arg_c = {
                                'context': context,
                                'clip_fea': clip_context,
                                'ref_target_masks': ref_target_masks,
                                'audio': audio_embs,
                                'y': y_cut[:, :, sum(self.blksz_lst[:f_idx]):sum(self.blksz_lst[:f_idx + 1])],
                                'start_idx': sum(self.blksz_lst[:f_idx]) * self.frame_len,
                                'end_idx': sum(self.blksz_lst[:f_idx + 1]) * self.frame_len,
                                'update_cache': iteration > 1
                            }

                            noise_pred = self.wan_i2v_model(
                                [latent],
                                t=timestep,
                                kv_cache=self.kv_cache[i],
                                skip_audio=False if i in [1, 2] else True,
                                **arg_c
                            )[0]

                            dt = (self.timesteps[i] - self.timesteps[i + 1]) / 1000
                            latent = latent + (-noise_pred) * dt[0]

                        if iteration == 0:
                            _videos = self.vae.decode(latent)
                        else:
                            combined_latent = torch.concat([pre_latent[:, -3:], latent], dim=1)
                            _videos = self.vae.decode(combined_latent)[:, :, 9:]

                        pre_latent = latent
                    torch.cuda.synchronize(self.device)
                    self.compile_shape_ms[str(self.blksz_lst[f_idx])] = (
                        time.perf_counter() - compile_started
                    ) * 1000
                    print(f"[Warmup][Rank {self.rank}] iteration {iteration + 1}/2 done", flush=True)

                # T=1/T=5 belongs only to the single-GPU experimental path.
                # The untouched sequence-parallel reference model supports the
                # original native 6/8-latent cache layout only.
                if self.world_size == 1:
                    self._reset_kv_cache()
                    micro_plan = get_chunk_plan('micro')
                    micro_latents = []
                    for micro_index in range(2):
                        compile_started = time.perf_counter()
                        stage = micro_plan.stage(micro_index)
                        latent = torch.randn(
                            16,
                            stage.latent_count,
                            self.height // self.vae_stride[1],
                            self.width // self.vae_stride[2],
                            dtype=torch.bfloat16,
                            device=self.device,
                        )
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            for step_index in range(3):
                                self._configure_cache_stage(step_index, stage, self.frame_len)
                                write = stage.cache_write_tokens(self.frame_len)
                                noise_pred = self.wan_i2v_model(
                                    [latent],
                                    t=self.timesteps[step_index],
                                    kv_cache=self.kv_cache[step_index],
                                    skip_audio=step_index == 0,
                                    context=context,
                                    clip_fea=clip_context,
                                    ref_target_masks=ref_target_masks,
                                    audio=audio_embs,
                                    y=y_cut[:, :, y_latent_slice(stage)],
                                    start_idx=write.start,
                                    end_idx=write.end,
                                    update_cache=False,
                                    roi_mode='full',
                                    temporal_start=stage.cache_write_latents.start,
                                )[0]
                                dt = (self.timesteps[step_index] - self.timesteps[step_index + 1]) / 1000
                                latent = latent + (-noise_pred) * dt[0]
                            micro_latents.append(latent)
                            decode_input = latent if micro_index == 0 else torch.concat(micro_latents, dim=1)
                            _videos = self.vae.decode(decode_input)
                        torch.cuda.synchronize(self.device)
                        self.compile_shape_ms[str(stage.latent_count)] = (
                            time.perf_counter() - compile_started
                        ) * 1000
                        print(
                            f"[Warmup][Rank {self.rank}] compiled T={stage.latent_count}", flush=True
                        )

                    # ``dynamic=False`` may specialize Python integer cache
                    # offsets even when T stays 1.  Exercise every six-micro
                    # bootstrap offset before accepting interactive requests.
                    six_micro_plan = get_chunk_plan('six_micro')
                    self._reset_kv_cache()
                    audio_on_stage = six_micro_plan.stage(0)
                    audio_on_latent = torch.randn(
                        16,
                        1,
                        self.height // self.vae_stride[1],
                        self.width // self.vae_stride[2],
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    compile_started = time.perf_counter()
                    self._configure_cache_stage(0, audio_on_stage, self.frame_len)
                    audio_on_write = audio_on_stage.cache_write_tokens(self.frame_len)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        audio_on_noise_pred = self.wan_i2v_model(
                            [audio_on_latent],
                            t=self.timesteps[0],
                            kv_cache=self.kv_cache[0],
                            skip_audio=False,
                            context=context,
                            clip_fea=clip_context,
                            ref_target_masks=ref_target_masks,
                            audio=audio_embs,
                            y=y_cut[:, :, y_latent_slice(audio_on_stage)],
                            start_idx=audio_on_write.start,
                            end_idx=audio_on_write.end,
                            update_cache=False,
                            roi_mode='full',
                            temporal_start=0,
                        )[0]
                    torch.cuda.synchronize(self.device)
                    self.compile_shape_ms['1@0_audio_on'] = (
                        time.perf_counter() - compile_started
                    ) * 1000
                    for offset_index in range(1, 6):
                        compile_started = time.perf_counter()
                        stage = six_micro_plan.stage(offset_index)
                        latent = torch.randn(
                            16,
                            1,
                            self.height // self.vae_stride[1],
                            self.width // self.vae_stride[2],
                            dtype=torch.bfloat16,
                            device=self.device,
                        )
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            for step_index in range(3):
                                self._configure_cache_stage(
                                    step_index, stage, self.frame_len
                                )
                                write = stage.cache_write_tokens(self.frame_len)
                                noise_pred = self.wan_i2v_model(
                                    [latent],
                                    t=self.timesteps[step_index],
                                    kv_cache=self.kv_cache[step_index],
                                    skip_audio=step_index == 0,
                                    context=context,
                                    clip_fea=clip_context,
                                    ref_target_masks=ref_target_masks,
                                    audio=audio_embs,
                                    y=y_cut[:, :, y_latent_slice(stage)],
                                    start_idx=write.start,
                                    end_idx=write.end,
                                    update_cache=False,
                                    roi_mode='full',
                                    temporal_start=stage.cache_write_latents.start,
                                )[0]
                                dt = (
                                    self.timesteps[step_index]
                                    - self.timesteps[step_index + 1]
                                ) / 1000
                                latent = latent + (-noise_pred) * dt[0]
                            _videos = self.vae.decode(latent)
                        torch.cuda.synchronize(self.device)
                        self.compile_shape_ms[f'1@{offset_index}'] = (
                            time.perf_counter() - compile_started
                        ) * 1000
                        print(
                            f"[Warmup][Rank {self.rank}] compiled T=1 offset={offset_index}",
                            flush=True,
                        )

                    # Low-latency steady plans write the cache tail slot by
                    # slot ([6,10) then [10,14) for K=4).  ``dynamic=False``
                    # specializes on these integer offsets and on the
                    # ``update_cache`` branch, so exercise one full fill cycle
                    # plus the first compressing stage for each plan.
                    for steady_plan_name in ('micro_steady4', 'micro_steady2'):
                        steady_plan = get_chunk_plan(steady_plan_name)
                        self._reset_kv_cache()
                        prefix_count = len(steady_plan.initialization_latents)
                        first_steady = prefix_count
                        last_steady = prefix_count + steady_plan.steady_fills_per_cycle
                        for stage_index in range(first_steady, last_steady + 1):
                            compile_started = time.perf_counter()
                            stage = steady_plan.stage(stage_index)
                            latent = torch.randn(
                                16,
                                stage.latent_count,
                                self.height // self.vae_stride[1],
                                self.width // self.vae_stride[2],
                                dtype=torch.bfloat16,
                                device=self.device,
                            )
                            with torch.autocast('cuda', dtype=torch.bfloat16):
                                for step_index in range(3):
                                    self._configure_cache_stage(
                                        step_index, stage, self.frame_len
                                    )
                                    write = stage.cache_write_tokens(self.frame_len)
                                    noise_pred = self.wan_i2v_model(
                                        [latent],
                                        t=self.timesteps[step_index],
                                        kv_cache=self.kv_cache[step_index],
                                        skip_audio=step_index == 0,
                                        context=context,
                                        clip_fea=clip_context,
                                        ref_target_masks=ref_target_masks,
                                        audio=audio_embs,
                                        y=y_cut[:, :, y_latent_slice(stage)],
                                        start_idx=write.start,
                                        end_idx=write.end,
                                        update_cache=stage.compress_before,
                                        roi_mode='full',
                                        temporal_start=stage.cache_write_latents.start,
                                    )[0]
                                    dt = (
                                        self.timesteps[step_index]
                                        - self.timesteps[step_index + 1]
                                    ) / 1000
                                    latent = latent + (-noise_pred) * dt[0]
                            torch.cuda.synchronize(self.device)
                            slot_key = (
                                f'{stage.latent_count}@{stage.cache_write_latents.start}'
                                + ('_compress' if stage.compress_before else '')
                            )
                            self.compile_shape_ms[slot_key] = (
                                time.perf_counter() - compile_started
                            ) * 1000
                            print(
                                f"[Warmup][Rank {self.rank}] compiled {steady_plan_name} "
                                f"T={stage.latent_count} slot={stage.cache_write_latents.start} "
                                f"compress={stage.compress_before}",
                                flush=True,
                            )

                    # Six-micro decoding grows its temporal context from
                    # T=1 to T=2/T=3/T=4 before staying at T=4.  Compile these
                    # VAE shapes during service preparation so the measured
                    # bootstrap-complete timestamp never hides a cold decoder
                    # graph in stage 1-3.
                    # T=5 / T=7 are the 3-latent-context decodes of the K=2 /
                    # K=4 steady plans.
                    for decode_latents in (2, 3, 4, 5, 7):
                        compile_started = time.perf_counter()
                        decode_probe = torch.randn(
                            16,
                            decode_latents,
                            self.height // self.vae_stride[1],
                            self.width // self.vae_stride[2],
                            dtype=torch.bfloat16,
                            device=self.device,
                        )
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            _videos = self.vae.decode(decode_probe)
                        torch.cuda.synchronize(self.device)
                        self.compile_shape_ms[f'vae_T{decode_latents}'] = (
                            time.perf_counter() - compile_started
                        ) * 1000
                        print(
                            f"[Warmup][Rank {self.rank}] compiled VAE T={decode_latents}",
                            flush=True,
                        )

                del cond_image, clip_context, dummy_audio, audio_embedding
                del ref_target_masks, video_frames_placeholder, padding_frames
                del y, msk, context, audio_embs, y_cut, latent, pre_latent, _videos
                if 'combined_latent' in locals():
                    del combined_latent
                if 'noise_pred' in locals():
                    del noise_pred
                if 'micro_latents' in locals():
                    del micro_latents
                if 'decode_probe' in locals():
                    del decode_probe
                if 'audio_on_latent' in locals():
                    del audio_on_latent
                if 'audio_on_noise_pred' in locals():
                    del audio_on_noise_pred

                # torch.cuda.empty_cache()
                torch.cuda.synchronize(self.device)

            if dist.is_initialized():
                dist.barrier()

            print(f"[Warmup][Rank {self.rank}] done", flush=True)
        except Exception as e:
            print(f"[Warmup][Rank {self.rank}] failed: {e}", flush=True)
            raise

    def _precompute_key(self, params, variant, plan):
        return PrecomputeCacheKey(
            model_revision='1bcdef1d8941edf2a9a6e1d21f5657f0a69fcd37',
            prompt=params.get('main_prompt') or params.get('prompt') or 'A person is speaking naturally.',
            seed=int(params.get('seed', self.args.seed)),
            resolution=(self.height, self.width),
            mask_revision=(
                f"{params.get('avatar_id', 'legacy')}:{params.get('mask_revision', 0)}:"
                f"{variant.mask_profile}:{variant.roi_strategy}:{variant.background_profile}"
            ),
            chunk_plan=plan.name,
        )

    def _run_chunk_plan(self, params, variant):
        default_schedule = getattr(self.args, 'chunk_schedule', None) if variant.code == 'V' else None
        schedule = params.get('chunk_schedule', default_schedule)
        plan = resolve_chunk_plan(schedule, variant)
        validate_flexible_variant(plan, variant, self.world_size)
        if variant.code == 'V':
            params['chunk_schedule'] = list(normalize_chunk_schedule(schedule) or (1, 5, 2))
        return plan

    def _warmup_flexible_plan(self, plan, variant, static, audio_embedding, params, *, reference_only=False):
        """Exercise actual full blocks through spill compression before first use.

        This is deliberately lazy: default V startup pays no flex compilation
        cost. It runs on the serialized GPU worker and never publishes frames.
        """
        if not getattr(plan, 'is_flexible', False) or self.args.no_compile:
            return 0.0
        active_range = bool(params.get('kv_active_range', True))
        anchor = getattr(self, '_speed_anchor', None)
        reference_shapes = tuple(
            (tuple(bank[0][0].shape), tuple(bank[0][1].shape))
            for bank in anchor.banks.values()) if anchor is not None else ()
        signature = (plan.name, self.height, self.width, active_range, reference_shapes)
        warmed = getattr(self, '_flex_warmed', set())
        if signature in warmed:
            return 0.0
        started = time.perf_counter()
        timesteps = self._variant_timesteps(variant)
        audio = get_audio_emb(audio_embedding, 0, plan.condition_frames, self.device)
        history = DecodeHistory()
        spatial_shape = (self.height // self.vae_stride[1], self.width // self.vae_stride[2])
        # Include a complete post-compression cycle; compiling T alone misses
        # integer write offsets, active lengths and the overflow-copy branch.
        count = plan.compression_start_stage_index + plan.steady_fills_per_cycle + 1
        try:
            warmup_stages = list(plan.stages(count))
            # Per-turn 2+2 may begin at either phase of the four-latent tail.
            # Compile all four half-stage write offsets now; otherwise the
            # first real turn pays several seconds of torch.compile latency.
            if plan.steady_latents == 4:
                for arm_at in (len(plan.initialization_latents), len(plan.initialization_latents) + 1):
                    runtime_plan = RuntimeFlexChunkPlan(plan)
                    if arm_at:
                        runtime_plan.stage(arm_at - 1)
                    runtime_plan.request_burst()
                    warmup_stages.extend((
                        runtime_plan.stage(arm_at),
                        runtime_plan.stage(arm_at + 1),
                    ))
                # First mouth can be one latent (4 frames). Compile that shape
                # at the same phases, or the first real turn pays torch.compile.
                for arm_at in (len(plan.initialization_latents), len(plan.initialization_latents) + 1):
                    runtime_plan = RuntimeFlexChunkPlan(plan)
                    if arm_at:
                        runtime_plan.stage(arm_at - 1)
                    runtime_plan.request_burst((1, 4))
                    warmup_stages.append(runtime_plan.stage(arm_at))
            for stage in (() if reference_only else warmup_stages):
                latent = self._initial_noise(stage, params.get('seed', self.args.seed),
                                             spatial_shape, initial_noise_field=static['initial_noise_field'],
                                             flexible=True)
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    for step_index in ((1,) if self.pipeline_step0 is not None else range(2)):
                        self._configure_cache_stage(step_index, stage, self.frame_len, active_range_fp8=active_range)
                        write = stage.cache_write_tokens(self.frame_len)
                        predicted = self.wan_i2v_model(
                            [latent], t=timesteps[step_index], kv_cache=self.kv_cache[step_index],
                            skip_audio=step_index == 0, context=static['context'], clip_fea=static['clip_context'],
                            ref_target_masks=static['ref_target_masks'], audio=audio,
                            y=static['y'][:, :, y_latent_slice(stage)], start_idx=write.start,
                            end_idx=write.end, update_cache=stage.compress_before, roi_mode='full',
                            temporal_start=stage.cache_write_latents.start,
                        )[0]
                        latent = latent - predicted * ((timesteps[step_index] - timesteps[step_index + 1]) / 1000)[0]
                    decode_input, _ = history.decode_input(stage, latent, torch.concat)
                    # The separate VAE worker already prewarms T=1,3,5,7;
                    # serial mode must cover these same shapes here.
                    if self.pipeline_vae is None:
                        self.vae.decode(decode_input)
            if os.environ.get('LIVEACT_DIT_WARM_ALL_PHASES', '0') == '1':
                from liveact_experiments.dit_warmup import prime
                prime(self, plan, variant, static, audio, timesteps, active_range)
            torch.cuda.synchronize(self.device)
        finally:
            self._reset_kv_cache()
        warmed.add(signature)
        self._flex_warmed = warmed
        elapsed = (time.perf_counter() - started) * 1000
        self.compile_shape_ms[plan.name] = elapsed
        return elapsed

    def _prepared_step_cache_digest(self, key, variant):
        """Isolate GPU-resident precomputed steps across execution variants.

        Static avatar conditions are deliberately reusable for variants with
        the same documented input key.  The denoised latent is not: F/G/H/I
        can use different spatial token sets and background-lock semantics even
        though they share the micro chunk plan.  Hash the full execution scope
        so a preparation can never be consumed by a shape-incompatible run.
        """
        return prepared_step_cache_key(key, variant)

    def _prepare_static_conditions(self, params, variant):
        image = Image.open(params['img_path']).convert('RGB')
        cond_image = self.transform(image).unsqueeze(1).unsqueeze(0).to(self.device, torch.bfloat16)
        plan = self._run_chunk_plan(params, variant)
        full_spatial_shape = (
            self.height // self.vae_stride[1],
            self.width // self.vae_stride[2],
        )
        initial_noise_field = self._build_initial_noise_field(
            params.get('seed', self.args.seed)
        )
        background_initial_noise_field = self._build_initial_noise_field(
            int(params.get('seed', self.args.seed)) + 99991
        )
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            clip_context = self.clip.visual(cond_image)
            (
                ref_target_masks,
                alpha_latent,
                alpha_rgb,
                roi,
                mask_coverages,
                mask_profile_diagnostics_record,
                indexed_selection,
            ) = self._mask_tensors(params, cond_image, variant)
            indexed_spatial_indices = (
                torch.tensor(
                    indexed_selection.spatial_indices,
                    dtype=torch.long,
                    device=self.device,
                )
                if indexed_selection is not None and not indexed_selection.fallback
                else None
            )

            frame_num_init = getattr(plan, 'condition_frames', 53)
            video_frames_placeholder = torch.zeros(
                1,
                cond_image.shape[1],
                frame_num_init - cond_image.shape[2],
                self.height,
                self.width,
                device=self.device,
                dtype=torch.bfloat16,
            )
            padding_frames = torch.concat([cond_image, video_frames_placeholder], dim=2)
            encoded_y = self.vae.encode(padding_frames).to(self.device).unsqueeze(0)
            background_reference_latents = None
            background_fixed_noise = None
            if variant.background_profile == 'reference_video_v2':
                repeated_reference = cond_image.expand(
                    -1, -1, frame_num_init, -1, -1
                ).contiguous()
                background_reference_latents = self.vae.encode(
                    repeated_reference
                ).to(self.device)
                background_generator = torch.Generator(device=f'cuda:{self.device}')
                background_generator.manual_seed(
                    int(params.get('seed', self.args.seed)) + 99991
                )
                background_fixed_noise = torch.randn(
                    background_reference_latents.shape,
                    dtype=background_reference_latents.dtype,
                    device=self.device,
                    generator=background_generator,
                )
            msk = get_msk(frame_num_init, cond_image, self.vae_stride, self.device)
            y = torch.concat([msk, encoded_y], dim=1)
            context = [
                self.text_encoder(
                    texts=params.get('main_prompt') or params.get('prompt') or 'A person is speaking naturally.',
                    device='cpu' if self.args.t5_cpu else self.device,
                )[0].to(self.device, dtype=torch.bfloat16)
            ]
        return {
            'cond_image': cond_image,
            'clip_context': clip_context,
            'ref_target_masks': ref_target_masks,
            'alpha_latent': alpha_latent,
            'alpha_rgb': alpha_rgb,
            'roi': roi,
            'y': y,
            'reference_latent': encoded_y[0, :, :1],
            'background_reference_latents': background_reference_latents,
            'background_fixed_noise': background_fixed_noise,
            'initial_noise_field': initial_noise_field,
            'background_initial_noise_field': background_initial_noise_field,
            'mask_coverages': mask_coverages,
            'mask_profile_diagnostics': mask_profile_diagnostics_record,
            'indexed_token_selection': indexed_selection,
            'indexed_spatial_indices': indexed_spatial_indices,
            'context': context,
            'frame_num_init': frame_num_init,
            'flexible_noise': getattr(plan, 'is_flexible', False),
        }

    def _stage_background_tensors(
        self,
        static,
        stage,
        seed,
        spatial_shape,
        latent_bounds=None,
    ):
        """Return a deterministic background anchor pair for one cache write."""
        reference_video = static.get('background_reference_latents')
        fixed_video_noise = static.get('background_fixed_noise')
        if reference_video is None or fixed_video_noise is None:
            reference = static['reference_latent'].expand(
                -1, stage.latent_count, -1, -1
            )
            fixed_noise = self._initial_noise(
                stage,
                int(seed) + 99991,
                spatial_shape,
                latent_bounds=latent_bounds,
                initial_noise_field=static.get('background_initial_noise_field'),
                flexible=static.get('flexible_noise', False),
            )
            return reference, fixed_noise
        write = stage.cache_write_latents
        reference = reference_video[:, write.start:write.end]
        fixed_noise = fixed_video_noise[:, write.start:write.end]
        if reference.shape[1] != stage.latent_count:
            raise ValueError('background reference does not match stage latent count')
        return reference, fixed_noise

    def _initial_noise(
        self,
        stage,
        seed,
        spatial_shape,
        *,
        latent_bounds=None,
        initial_noise_field=None,
        flexible=False,
    ):
        """Generate noise invariant to chunk grouping and ROI crop shape."""

        full_spatial_shape = (
            self.height // self.vae_stride[1],
            self.width // self.vae_stride[2],
        )
        generation_shape = full_spatial_shape if latent_bounds is not None else spatial_shape
        if flexible:
            pieces = []
            for block_seed, block_latents, lo, hi in noise_segments(
                stage.generated_latents.start, stage.latent_count, seed
            ):
                if block_latents == 6 and initial_noise_field is not None:
                    block = initial_noise_field
                else:
                    generator = torch.Generator(device=f'cuda:{self.device}')
                    generator.manual_seed(block_seed)
                    block = torch.randn(16, block_latents, *generation_shape,
                                        dtype=torch.bfloat16, device=self.device, generator=generator)
                pieces.append(block[:, lo:hi])
            noise = torch.cat(pieces, dim=1)
            return crop_latent_roi(noise, latent_bounds) if latent_bounds is not None else noise
        block_seed, block_latents, local_start, local_end = stage_noise_block(
            stage, int(seed)
        )
        if stage.generated_latents.start < 6 and initial_noise_field is not None:
            block = initial_noise_field
            if tuple(block.shape) != (
                16,
                6,
                full_spatial_shape[0],
                full_spatial_shape[1],
            ):
                raise ValueError('cached initial noise field has the wrong shape')
        else:
            generator = torch.Generator(device=f'cuda:{self.device}')
            generator.manual_seed(block_seed)
            block = torch.randn(
                16,
                block_latents,
                generation_shape[0],
                generation_shape[1],
                dtype=torch.bfloat16,
                device=self.device,
                generator=generator,
            )
        noise = block[:, local_start:local_end]
        if latent_bounds is not None:
            noise = crop_latent_roi(noise, latent_bounds)
        if tuple(noise.shape[-2:]) != tuple(spatial_shape):
            raise ValueError('initial noise does not match requested spatial shape')
        return noise

    def _stream_prefetch_next(self, next_index, plan, static, params,
                              flexible_plan, spatial_shape, latent_bounds,
                              stream_prompt_path, last_prompt_mtime, next_context=None,
                              kv_tracker=None):
        """Submit stage ``next_index``'s step 0 before the current stage ends."""
        if (next_context is None and stream_prompt_path and os.path.exists(stream_prompt_path)
                and os.path.getmtime(stream_prompt_path) > last_prompt_mtime):
            # The next stage will pick up a new prompt; wait for that boundary
            # instead of computing step 0 against the outgoing one.
            return
        from liveact_experiments.playback_rewind import replenish_supported_cadence
        replenish_supported_cadence(plan, next_index)
        if kv_anchor_enabled() and experiment_api is not None:
            anchor = experiment_api._stream_kv_anchor.get(params.get('run_id'))
            if anchor is not None:
                if kv_tracker is None:
                    return False
                # Previewing a runtime schedule must not reserve the stage or
                # consume its burst when we decide not to submit it.
                try:
                    preview = getattr(plan, 'preview_stage', plan.stage)(next_index)
                except Exception:  # Match the ordinary not-yet-plannable stage path.
                    return False
                if anchor_prefetch_requires_fence(kv_tracker, preview, anchor):
                    return False
        try:
            next_stage = plan.stage(next_index)
        except Exception:  # the plan has not grown to this stage yet
            return
        noise = self._initial_noise(
            next_stage, params.get('seed', self.args.seed), spatial_shape,
            latent_bounds=latent_bounds,
            initial_noise_field=static.get('initial_noise_field'),
            flexible=flexible_plan,
        )
        if '_shot_prefetch_hold' in static:
            from shot_runtime import prefetch_version
            static = prefetch_version(self, static, static['_shot_prefetch_hold'], next_index)
        self.stream_step0.submit(
            next_index, next_stage, noise,
            static['context'] if next_context is None else next_context,
            active_range_fp8=bool(params.get('kv_active_range', True)),
            shot_version=static.get('_shot_version', 0),
        )
        self._stream_prefetch_index = next_index
        return True

    def _build_initial_noise_field(self, seed):
        """Build the shared native six-latent noise field for bootstrap stages.

        Chunk plans only slice this field; avatar preparation must retain the
        complete block so micro and six-micro stages can consume later slices.
        """

        full_spatial_shape = (
            self.height // self.vae_stride[1],
            self.width // self.vae_stride[2],
        )
        generator = torch.Generator(device=f'cuda:{self.device}')
        generator.manual_seed(int(seed))
        return torch.randn(
            16,
            6,
            full_spatial_shape[0],
            full_spatial_shape[1],
            dtype=torch.bfloat16,
            device=self.device,
            generator=generator,
        )

    def prepare_first_step(self, params):
        """Precompute a variant's audio-independent first WAN step in GPU RAM."""
        preparation_id = params['preparation_id']
        from shot_runtime import clear_run_anchor
        clear_run_anchor(self)
        variant = get_variant(params['variant'])
        require_sequence_parallel_runtime(variant, self.world_size)
        plan = self._run_chunk_plan(params, variant)
        from liveact_experiments.optimization_policy import validate_run
        validate_run(variant, plan, os.environ)
        if getattr(plan, 'is_flexible', False):
            variant = replace(variant, precompute_steps=0)
        key = self._precompute_key(params, variant, plan)
        prepared_step_digest = self._prepared_step_cache_digest(key, variant)
        with self.precompute_lock:
            self.precompute_status[preparation_id] = {
                'status': 'running',
                'cache_key': prepared_step_digest if variant.precompute_steps else key.digest,
                'static_cache_key': key.digest,
            }
        started = time.perf_counter()
        try:
            if variant.precompute_steps not in (0, 1):
                raise ValueError(f"unsupported precompute step count: {variant.precompute_steps}")
            static = self._prepare_static_conditions(params, variant)
            static_prepare_ms = (time.perf_counter() - started) * 1000
            with self.precompute_lock:
                self.static_condition_cache[key.digest] = {
                    'static': static,
                    'created_epoch_ms': time.time_ns() / 1_000_000,
                    'prepare_ms': static_prepare_ms,
                }
                while len(self.static_condition_cache) > 8:
                    oldest_static = min(
                        self.static_condition_cache,
                        key=lambda item: self.static_condition_cache[item]['created_epoch_ms'],
                    )
                    del self.static_condition_cache[oldest_static]
            if variant.precompute_steps == 0 or getattr(plan, 'is_flexible', False):
                with self.precompute_lock:
                    self.precompute_status[preparation_id] = {
                        'status': 'ready',
                        'cache_key': key.digest,
                        'prepare_ms': static_prepare_ms,
                        'static_prepare_ms': static_prepare_ms,
                        'static_only': True,
                    }
                return
            stage = plan.stage(0)
            indexed_selection = static.get('indexed_token_selection')
            roi_mode = resolve_stage_roi_mode(
                variant.roi_mode,
                variant.stage_scope_policy,
                stage.index,
                roi_full_frame=bool(static['roi'].full_frame),
            )
            token_bounds = roi_token_bounds(static['roi'])
            if roi_mode == 'all':
                ly0, lx0, ly1, lx1 = roi_latent_bounds(static['roi'])
                spatial_shape = (ly1 - ly0, lx1 - lx0)
            else:
                spatial_shape = (self.height // self.vae_stride[1], self.width // self.vae_stride[2])
            stage_latent_bounds = (ly0, lx0, ly1, lx1) if roi_mode == 'all' else None
            latent = self._initial_noise(
                stage,
                params.get('seed', self.args.seed),
                spatial_shape,
                latent_bounds=stage_latent_bounds,
                initial_noise_field=static.get('initial_noise_field'),
            )
            y_stage = static['y'][:, :, y_latent_slice(stage)]
            masks = static['ref_target_masks']
            alpha_latent = static['alpha_latent']
            reference_latent, fixed_noise = self._stage_background_tensors(
                static,
                stage,
                params.get('seed', self.args.seed),
                spatial_shape,
                latent_bounds=stage_latent_bounds,
            )
            if roi_mode == 'all':
                y_stage = y_stage[:, :, :, ly0:ly1, lx0:lx1]
                masks = masks[:, ly0:ly1, lx0:lx1]
                alpha_latent = alpha_latent[ly0:ly1, lx0:lx1]
                reference_latent = crop_latent_roi(
                    reference_latent, (ly0, lx0, ly1, lx1)
                )
                if fixed_noise.shape[-2:] != reference_latent.shape[-2:]:
                    fixed_noise = crop_latent_roi(
                        fixed_noise, (ly0, lx0, ly1, lx1)
                    )
            tokens_per_latent = (
                indexed_selection.active_tokens
                if roi_mode == 'indexed'
                else static['roi'].token_height * static['roi'].token_width
                if roi_mode in {'kv', 'all'}
                else self.frame_len
            )
            self._select_kv_cache(tokens_per_latent)
            self._reset_kv_cache()
            if roi_mode == 'full':
                precompute_roi_kwargs = {'roi_mode': 'full'}
            elif roi_mode == 'indexed':
                precompute_roi_kwargs = {
                    'roi_mode': 'indexed',
                    'active_spatial_indices': static['indexed_spatial_indices'],
                    'full_grid_size': (self.height // 16, self.width // 16),
                }
            else:
                precompute_roi_kwargs = {
                    'roi_mode': roi_mode,
                    'roi_bounds': token_bounds,
                    'full_grid_size': (self.height // 16, self.width // 16),
                }
            self._configure_cache_stage(0, stage, tokens_per_latent)
            write = stage.cache_write_tokens(tokens_per_latent)
            timesteps = self._variant_timesteps(variant)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                noise_pred = self.wan_i2v_model(
                    [latent],
                    t=timesteps[0],
                    kv_cache=self.kv_cache[0],
                    skip_audio=True,
                    context=static['context'],
                    clip_fea=static['clip_context'],
                    ref_target_masks=masks,
                    audio=None,
                    y=y_stage,
                    start_idx=write.start,
                    end_idx=write.end,
                    update_cache=False,
                    temporal_start=stage.cache_write_latents.start,
                    **precompute_roi_kwargs,
                )[0]
                dt = (timesteps[0] - timesteps[1]) / 1000
                background_kwargs = {}
                if variant.background_lock:
                    background_kwargs = {
                        'alpha': alpha_latent[None, None].to(latent.dtype),
                        'reference_latent': reference_latent,
                        'fixed_noise': fixed_noise,
                        'next_timestep': float(timesteps[1].item()),
                    }
                latent = advance_denoise_step(
                    latent, noise_pred, dt[0], **background_kwargs
                )
            torch.cuda.synchronize(self.device)
            entry = {
                'key': prepared_step_digest,
                'static_cache_key': key.digest,
                'latent': latent.detach(),
                'kv_step0': snapshot_kv_prefix(self.kv_cache[0]),
                'static': static,
                'created_epoch_ms': time.time_ns() / 1_000_000,
                'prepare_ms': (time.perf_counter() - started) * 1000,
            }
            with self.precompute_lock:
                self.precompute_cache[prepared_step_digest] = entry
                # Bound GPU-resident preparations without writing any raw latent to disk.
                while len(self.precompute_cache) > 4:
                    oldest = min(self.precompute_cache, key=lambda item: self.precompute_cache[item]['created_epoch_ms'])
                    del self.precompute_cache[oldest]
                self.precompute_status[preparation_id] = {
                    'status': 'ready',
                    'cache_key': prepared_step_digest,
                    'static_cache_key': key.digest,
                    'prepare_ms': entry['prepare_ms'],
                    'static_prepare_ms': static_prepare_ms,
                    'static_only': False,
                }
        except Exception as exc:
            with self.precompute_lock:
                self.precompute_status[preparation_id] = {'status': 'failed', 'error': str(exc)}
            raise

    def _denoise_one_step(self, *, step_index, latent, audio, stage, variant, timesteps, tokens_per_latent, static, y_stage, model_masks, alpha_latent, reference_latent, fixed_noise, roi_model_kwargs, first_frame_audio_kwargs, diagnostic_sink, metrics, stage_index, active_range_fp8, record=True, _fyp_phase_scope=None):
        """One WAN step. Step 0 of variant V skips audio and can run before the window arrives."""
        _fyp_host_trace = _fyp_host_step.begin(self, _fyp_phase_scope, stage, stage_index, step_index)
        try:
            _fyp_host_step.mark(_fyp_host_trace, 'configure_start')
            self._configure_cache_stage(step_index, stage, tokens_per_latent, active_range_fp8=active_range_fp8)
            _fyp_host_step.mark(_fyp_host_trace, 'configure_end')
            write = stage.cache_write_tokens(tokens_per_latent)
            _fyp_host_step.mark(_fyp_host_trace, 'pre_sync_start')
            torch.cuda.synchronize(self.device)
            _fyp_host_step.mark(_fyp_host_trace, 'pre_sync_end')
            step_started = time.perf_counter()
            _fyp_host_step.mark(_fyp_host_trace, 'original_timer_start', step_started)
            capture_stage0_causal_boundary = diagnostic_sink is not None and stage_index == 0 and (stage.latent_count == 1) and (step_index == variant.denoise_steps - 1)
            step_first_frame_audio_kwargs = {} if self.use_dist else {**first_frame_audio_kwargs, 'audio_diagnostic_sink': diagnostic_sink if capture_stage0_causal_boundary else None}
            update_cache = bool(stage.compress_before)
            if step_index != 0 and getattr(self, '_kv_anchor_skip_compact', False):
                update_cache = False
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                profile_this = os.environ.get('LIVEACT_PROFILE_STEPS') == '1' and step_index == variant.denoise_steps - 1 and (stage.latent_count >= 4) and (not getattr(self, '_profiled_once', False))
                if profile_this:
                    from torch.profiler import ProfilerActivity, profile
                    self._profiled_once = True
                    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
                        _fyp_host_step.mark(_fyp_host_trace, 'model_start')
                        noise_pred = self.wan_i2v_model([latent], t=timesteps[step_index], kv_cache=self.kv_cache[step_index], skip_audio=step_index not in variant.audio_step_indices, context=static['context'], clip_fea=static['clip_context'], ref_target_masks=model_masks, audio=audio, y=y_stage, start_idx=write.start, end_idx=write.end, update_cache=update_cache, **roi_model_kwargs, **step_first_frame_audio_kwargs, **{} if self.use_dist else {'temporal_start': stage.cache_write_latents.start})[0]
                        _fyp_host_step.mark(_fyp_host_trace, 'model_return')
                    print('[Profile] stage', stage_index, 'latents', stage.latent_count, '\n' + prof.key_averages().table(sort_by='cuda_time_total', row_limit=30), flush=True)
                else:
                    _fyp_host_step.mark(_fyp_host_trace, 'model_start')
                    noise_pred = self.wan_i2v_model([latent], t=timesteps[step_index], kv_cache=self.kv_cache[step_index], skip_audio=step_index not in variant.audio_step_indices, context=static['context'], clip_fea=static['clip_context'], ref_target_masks=model_masks, audio=audio, y=y_stage, start_idx=write.start, end_idx=write.end, update_cache=update_cache, **roi_model_kwargs, **step_first_frame_audio_kwargs, **{} if self.use_dist else {'temporal_start': stage.cache_write_latents.start})[0]
                    _fyp_host_step.mark(_fyp_host_trace, 'model_return')
                if capture_stage0_causal_boundary:
                    diagnostic_sink.capture_tensor('stage0_noise_pred', noise_pred, metadata={'step_index': step_index, 'timestep': float(timesteps[step_index].item())})
                dt = (timesteps[step_index] - timesteps[step_index + 1]) / 1000
                background_kwargs = {}
                if variant.background_lock:
                    background_kwargs = {'alpha': alpha_latent[None, None].to(latent.dtype), 'reference_latent': reference_latent, 'fixed_noise': fixed_noise, 'next_timestep': float(timesteps[step_index + 1].item())}
                _fyp_host_step.mark(_fyp_host_trace, 'advance_start')
                latent = advance_denoise_step(latent, noise_pred, dt[0], **background_kwargs)
                _fyp_host_step.mark(_fyp_host_trace, 'advance_return')
                if capture_stage0_causal_boundary:
                    diagnostic_sink.capture_tensor('stage0_post_step_latent', latent, metadata={'step_index': step_index, 'next_timestep': float(timesteps[step_index + 1].item())})
            _fyp_host_step.mark(_fyp_host_trace, 'tail_sync_start')
            torch.cuda.synchronize(self.device)
            _fyp_host_step.mark(_fyp_host_trace, 'tail_sync_end')
            wan_elapsed_ms = (time.perf_counter() - step_started) * 1000
            _fyp_host_step.mark(_fyp_host_trace, 'original_timer_end', step_started + wan_elapsed_ms / 1000)
            if record:
                metrics.record_wan_step(step_index, wan_elapsed_ms)
                metrics.add_timing(f'wan_stage_{stage_index}_step_{step_index}', wan_elapsed_ms)
            _fyp_host_step.mark(_fyp_host_trace, 'function_return_ready')
            return (latent, wan_elapsed_ms)
        except BaseException as _fyp_host_error:
            _fyp_host_step.fail(_fyp_host_trace, type(_fyp_host_error).__name__)
            raise
        finally:
            _fyp_host_step.finish(_fyp_host_trace, _fyp_phase_scope)

    def generate_experiment(self, params):
        from identity_runtime import identity_run
        with identity_run(self, params):
            return self._generate_experiment_impl(params)

    def _generate_experiment_impl(self, params):
        """Run one auditable canonical/follow-up experiment and emit JPEG first."""
        global streaming_active
        run_id = params['run_id']
        if is_run_cancelled(run_id):
            raise RunCancelled('run cancelled before generation')
        variant = get_variant(params['variant'])
        require_sequence_parallel_runtime(variant, self.world_size)
        plan = self._run_chunk_plan(params, variant)
        from liveact_experiments.optimization_policy import validate_run
        validate_run(variant, plan, os.environ)
        flexible_plan = getattr(plan, 'is_flexible', False)
        if flexible_plan:
            variant = replace(variant, precompute_steps=0)
        first_frame_audio_mode = get_first_frame_audio_spec(
            params.get('first_frame_audio_mode')
        ).name
        audio_diagnostics = bool(params.get('audio_diagnostics', False))
        if first_frame_audio_mode != LEGACY_MUTED and (
            self.world_size != 1 or plan.stage(0).latent_count != 1
        ):
            raise ValueError(
                'non-legacy first-frame audio modes require a single-card one-latent-first plan'
            )
        if flexible_plan and first_frame_audio_mode != LEGACY_MUTED:
            raise ValueError('flex schedules currently support legacy-muted first-frame audio only')
        if audio_diagnostics and (self.world_size != 1 or not self.args.no_compile):
            raise ValueError(
                'audio diagnostics require a single-card worker started with --no_compile'
            )
        if self.pipeline_step0 is not None:
            if (variant.code != 'V' or not flexible_plan or params.get('streaming_audio', False)
                    or variant.roi_mode != 'full' or variant.background_lock
                    or params.get('stream_prompt_path') or params.get('stream_chunk_burst_path')
                    or (params.get('identity') or {}).get('method', 'off') != 'off'
                    or hasattr(self, '_speed_anchor')):
                raise ValueError('step0 pipeline requires fixed-prompt uploaded audio, flexible V, full frame, and identity off')
        artifact_dir = os.path.abspath(params['artifact_dir'])
        task_hls_dir = os.path.join(artifact_dir, 'hls')
        final_video_path = os.path.join(artifact_dir, 'video.mp4')
        first_frame_path = os.path.join(artifact_dir, 'first-frame.jpg')
        metrics_path = os.path.join(artifact_dir, 'metrics.json')
        os.makedirs(task_hls_dir, exist_ok=True)
        metrics = RunMetrics(
            run_id=run_id,
            variant_code=variant.code,
            resolution=(self.width, self.height),
            fps=float(params.get('fps', 20)),
            cold=None,
            metadata={
                'quality_status': 'unreviewed',
                'gemm_precision': getattr(self.args, 'gemm_precision', 'fp8'),
                'compile_mode': getattr(self.args, 'compile_mode', 'max-autotune-no-cudagraphs'),
                'cuda_graph_dit': getattr(self.args, 'cuda_graph_dit', False),
                'vae_mode': self.vae_mode,
                **self.git_metadata,
                'model_revision': '1bcdef1d8941edf2a9a6e1d21f5657f0a69fcd37',
                'wav2vec_revision': '3991242c806928916fff4a8c0e4f76acf661b743',
                'lightx2v_revision': '231e2307f15b9eb60fe3f877f7eed945c8d8d717',
                'sageattention_revision': 'eb615cf6cf4d221338033340ee2de1c37fbdba4a',
                'birefnet_revision': '99c33412e3f58e1f33187abdc8c435c645243690',
                'chunk_plan': plan.to_dict(
                    stage_count=max(4, len(plan.initialization_latents) + 2)
                ),
                'chunk_schedule': params.get('chunk_schedule'),
                'variant': variant.to_dict(),
                'compile_shape_ms': self.compile_shape_ms,
                'preparation_costs': dict(params.get('preparation_costs') or {}),
                'dynamo_recompile_limit': int(torch._dynamo.config.recompile_limit),
                'dynamo_accumulated_recompile_limit': int(
                    getattr(
                        torch._dynamo.config,
                        'accumulated_recompile_limit',
                        DYNAMO_ACCUMULATED_RECOMPILE_LIMIT,
                    )
                ),
                'kv_active_range': bool(params.get('kv_active_range', True)),
                'first_frame_audio_experiment': {
                    'mode': first_frame_audio_mode,
                    'scope': 'additional_specialized_mode',
                    'variant_code_unchanged': True,
                    'audio_diagnostics': audio_diagnostics,
                    'diagnostic_only_not_for_latency': audio_diagnostics,
                    'latency_valid': not audio_diagnostics,
                },
                'audio_playback_contract': {
                    'source': 'uploaded_input_audio',
                    'realtime_hls_audio': (
                        params.get('browser_audio_mode') == 'uploaded_audio_master'
                        and not params.get('streaming_audio', False)
                    ),
                    'browser_audio_clock': True,
                    'isolated_first_frame_audio_sensitive': False,
                    'final_mp4_audio_codec': 'aac',
                },
            },
        )
        hls_process = None
        save_process = None
        stream_archive = True
        hls_audio_read_fd = None
        hls_audio_write_fd = None
        hls_audio_thread = None
        hls_audio_stop = threading.Event()
        hls_audio_errors = []
        decode_executor = None
        step0_session = None
        decode_futures = []
        rewind_controller = rewind_main = None
        shot_run_static = None
        diagnostic_sink = None
        diagnostic_finalized = False
        if audio_diagnostics and self.rank == 0:
            diagnostic_sink = AudioDiagnosticSink(
                os.path.join(artifact_dir, 'audio-diagnostics'),
                metadata={
                    'run_id': run_id,
                    'variant': variant.code,
                    'resolution': [self.width, self.height],
                    'first_frame_audio_mode': first_frame_audio_mode,
                    'input_audio_sha256': file_sha256(params['audio_path']),
                },
            )
        run_started = time.perf_counter()
        compile_graphs_before = (
            0 if self.args.no_compile else _dynamo_unique_graph_count()
        )

        def finalize_diagnostics():
            nonlocal diagnostic_finalized
            if diagnostic_sink is None or diagnostic_finalized:
                return None
            path = diagnostic_sink.finalize()
            diagnostic_finalized = True
            metrics.metadata['audio_diagnostics_manifest'] = os.path.relpath(
                path, artifact_dir
            ).replace(os.sep, '/')
            return path

        def close_process(process):
            if process is None:
                return
            if process.stdin:
                process.stdin.close()
            return_code = process.wait()
            if return_code:
                raise RuntimeError(f"ffmpeg exited with code {return_code}")

        def write_video(process, rgb_tensor):
            if process is None or process.stdin is None:
                return
            process.stdin.write(rgb_tensor.numpy().tobytes())
            process.stdin.flush()

        try:
            self._publish(run_id, 'preparing', stage='audio')
            audio_started = time.perf_counter()
            streaming_audio = bool(params.get('streaming_audio', False))
            stream_pcm_path = params.get('stream_pcm_path')
            stream_done_path = params.get('stream_done_path')
            stream_audio_sr = int(params.get('stream_audio_sample_rate') or 24000)
            stream_stage1_audio_frames = int(
                params.get('stream_stage1_audio_frames') or 53
            )
            stream_features = StreamAudioFeatureCache(
                stream_audio_sr, int(params.get('fps', 20))
            )
            if streaming_audio:
                metrics.metadata['stream_audio_features'] = {
                    'incremental': stream_features.incremental,
                    'silence_cache_configured': os.environ.get('LIVEACT_STREAM_SILENCE_CACHE', '0') == '1',
                }
                print(f"[StreamAudioFeatures] run={run_id} "
                      f"incremental={stream_features.incremental} "
                      f"silence_cache={os.environ.get('LIVEACT_STREAM_SILENCE_CACHE', '0')}", flush=True)
            audio_ori, sr_ori = torchaudio.load(params['audio_path'])
            audio_resampled, _ = resample_audio(audio_ori, sr_ori, int(params.get('fps', 20)))
            audio_embedding = get_embedding(
                audio_resampled[0], self.wav2vec_feature_extractor, self.audio_encoder, device=self.device
            )
            placeholder_audio_duration = audio_ori.size(1) / sr_ori
            audio_duration = 0.0 if streaming_audio else placeholder_audio_duration
            final_duration_args = ffmpeg_audio_duration_limit_args(
                placeholder_audio_duration if streaming_audio else audio_duration
            )
            metrics.metadata['audio_playback_contract'][
                'final_mp4_duration_limit_seconds'
            ] = audio_duration
            metrics.add_timing('audio_prepare', (time.perf_counter() - audio_started) * 1000)

            key = self._precompute_key(params, variant, plan)
            prepared_step_digest = self._prepared_step_cache_digest(key, variant)
            with self.precompute_lock:
                prepared = (
                    self.precompute_cache.get(prepared_step_digest)
                    if variant.precompute_steps and not flexible_plan else None
                )
                static_cached = self.static_condition_cache.get(key.digest)
            if prepared:
                static = prepared['static']
                metrics.metadata['precompute'] = {
                    'cache_hit': True,
                    'cache_key': prepared_step_digest,
                    'static_cache_key': key.digest,
                    'prepare_ms': prepared['prepare_ms'],
                }
            elif static_cached:
                static = static_cached['static']
                metrics.metadata['precompute'] = {
                    'cache_hit': False,
                    'static_cache_hit': True,
                    'cache_key': key.digest,
                    'prepare_ms': static_cached['prepare_ms'],
                    'required_for_claim': bool(variant.precompute_steps),
                }
            else:
                static_started = time.perf_counter()
                static = self._prepare_static_conditions(params, variant)
                metrics.add_timing('avatar_condition_prepare', (time.perf_counter() - static_started) * 1000)
                metrics.metadata['precompute'] = {
                    'cache_hit': False,
                    'static_cache_hit': False,
                    'cache_key': key.digest,
                    'required_for_claim': bool(variant.precompute_steps),
                }

            # Shot updates belong to one run, never the avatar static cache.
            static = dict(static)
            shot_run_static = static
            shot_frames = {}
            from shot_runtime import remember_frame
            roi = static['roi']
            indexed_selection = static.get('indexed_token_selection')
            token_bounds = roi_token_bounds(roi)
            latent_bounds = roi_latent_bounds(roi)
            full_grid_size = (self.height // 16, self.width // 16)
            stage0_roi_mode = resolve_stage_roi_mode(
                variant.roi_mode,
                variant.stage_scope_policy,
                0,
                roi_full_frame=bool(roi.full_frame),
            )
            post_stage0_roi_mode = resolve_stage_roi_mode(
                variant.roi_mode,
                variant.stage_scope_policy,
                1,
                roi_full_frame=bool(roi.full_frame),
            )
            compact_tokens_per_latent = (
                indexed_selection.active_tokens
                if indexed_selection is not None and not indexed_selection.fallback
                else roi.token_height * roi.token_width
            )
            stage0_tokens_per_latent = (
                compact_tokens_per_latent
                if stage0_roi_mode in {'kv', 'all', 'indexed'} else self.frame_len
            )
            post_stage0_tokens_per_latent = (
                compact_tokens_per_latent
                if post_stage0_roi_mode in {'kv', 'all', 'indexed'} else self.frame_len
            )
            transition_after_stage0 = (
                variant.stage_scope_policy == 'full_stage0_then_person_roi'
                and stage0_roi_mode == 'full'
                and post_stage0_roi_mode in {'all', 'indexed'}
                and post_stage0_tokens_per_latent < self.frame_len
            )
            first_frame_audio_kwargs = {} if self.use_dist else {
                'first_frame_audio_mode': first_frame_audio_mode,
            }
            tokens_per_latent = stage0_tokens_per_latent
            self._select_kv_cache(tokens_per_latent, plan.cache_capacity_latents if flexible_plan else 14)
            self._reset_kv_cache()
            # Both denoising steps use the same identity prior. The auxiliary
            # producer receives only its step-matched bank, never step 1's K/V.
            if os.environ.get('LIVEACT_EXTRA_REFERENCE_LATENTS', '0') == '2':
                if stage0_roi_mode != 'full' or post_stage0_roi_mode != 'full':
                    raise ValueError('Two-reference service supports full-frame generation only')
                from step_anchor import prepare_service_reference
                prepare_service_reference(self, static, variant, params)
                metrics.metadata['extra_reference'] = dict(latents=2, scope='steady_only', output_frames=0)

            if self.stream_step0 is not None:
                self._stream_prefetch_index = None
                self.stream_step0.start_run(
                    plan.cache_capacity_latents,
                    static['y'], static['clip_context'], static['ref_target_masks'],
                    variant.timesteps,
                    reference_bank=(self._speed_anchor.banks[variant.timesteps[0]]
                                    if hasattr(self, '_speed_anchor') else None),
                )
                metrics.metadata['stream_step0'] = {
                    'enabled': True,
                    'device': str(self.stream_step0.device),
                    'prefetch_depth': 1,
                }

            if flexible_plan:
                warmup_ms = self._warmup_flexible_plan(plan, variant, static, audio_embedding, params)
                metrics.metadata['flex_schedule'] = {
                    **plan.to_cache_dict(), 'denoise_steps': 2, 'precompute_steps': 0,
                    'warmup_ms': warmup_ms, 'validation_status': 'experimental',
                }
            from shot_runtime import warm_native_mode, write_capabilities
            # Deferring compilation trades faster startup for a potentially
            # long stall on the first relocation; preserve the warmed default.
            defer_relocation = os.environ.get('LIVEACT_DEFER_RELOCATION_WARMUP', '0') == '1'
            if (streaming_audio and not variant.background_lock and flexible_plan
                    and not defer_relocation):
                warm_native_mode(self, plan, variant, static, audio_embedding, params)
            write_capabilities(artifact_dir, self, stage0_roi_mode, post_stage0_roi_mode,
                               motion_allowed=streaming_audio and not variant.background_lock)
            if prepared is not None and self.stream_step0 is None:
                prepared_kv = prepared.get('kv_step0')
                if prepared_kv is None:
                    raise RuntimeError('prepared first step is missing its KV prefix')
                restore_kv_prefix(self.kv_cache[0], prepared_kv)
            torch.cuda.reset_peak_memory_stats(self.device)
            metrics.set_counter('tokens_per_latent', post_stage0_tokens_per_latent)
            metrics.set_counter('full_tokens_per_latent', self.frame_len)
            metrics.set_counter('stage0_tokens_per_latent', stage0_tokens_per_latent)
            metrics.set_counter(
                'post_stage0_tokens_per_latent', post_stage0_tokens_per_latent
            )
            metrics.set_counter('roi_coverage_ppm', round(roi.coverage * 1_000_000))
            metrics.set_counter('roi_token_height', roi.token_height)
            metrics.set_counter('roi_token_width', roi.token_width)
            metrics.set_counter('roi_x0', roi.x0)
            metrics.set_counter('roi_y0', roi.y0)
            post_stage0_reduction = 1.0 - (
                post_stage0_tokens_per_latent / float(self.frame_len)
            )
            minimum_claim_reduction = (
                indexed_selection.min_reduction
                if indexed_selection is not None
                else 0.125
            )
            metrics.set_counter(
                'post_stage0_token_reduction_ppm',
                round(post_stage0_reduction * 1_000_000),
            )
            roi_selection = dict(roi.diagnostics or {})
            selector_fallback = bool(roi_selection.get('fallback', roi.full_frame))
            metrics.set_counter(
                'roi_selector_fallback_count', int(selector_fallback)
            )
            for edge_name in ('top', 'left', 'right', 'bottom'):
                edge_touch = roi_selection.get('edge_touch')
                touched = (
                    bool(edge_touch.get(edge_name))
                    if isinstance(edge_touch, dict)
                    else False
                )
                metrics.set_counter(
                    f'roi_person_touches_{edge_name}_edge', int(touched)
                )
            for diagnostic_name in (
                'cropped_token_rows_top',
                'cropped_token_rows_bottom',
                'cropped_token_columns_left',
                'cropped_token_columns_right',
            ):
                diagnostic_value = roi_selection.get(diagnostic_name, 0)
                if isinstance(diagnostic_value, (int, float)) and not isinstance(
                    diagnostic_value, bool
                ):
                    metrics.set_counter(
                        f'roi_{diagnostic_name}', diagnostic_value
                    )
            for mask_name, coverage in static.get('mask_coverages', {}).items():
                metrics.set_counter(
                    f'mask_{mask_name}_coverage_ppm',
                    round(float(coverage) * 1_000_000),
                )
            metrics.metadata['mask_profile_diagnostics'] = dict(
                static.get('mask_profile_diagnostics') or {}
            )
            metrics.metadata['roi_selection'] = roi_selection
            if indexed_selection is not None:
                metrics.metadata['indexed_token_selection'] = dict(
                    indexed_selection.diagnostics
                )
                metrics.set_counter(
                    'indexed_required_tokens_per_latent',
                    indexed_selection.required_tokens,
                )
                metrics.set_counter(
                    'indexed_bucket_padding_tokens_per_latent',
                    indexed_selection.padded_tokens,
                )
            metrics.metadata['stage_scope_execution'] = {
                'policy': variant.stage_scope_policy,
                'stage0_roi_mode': stage0_roi_mode,
                'post_stage0_roi_mode': post_stage0_roi_mode,
                'transition_after_stage0': transition_after_stage0,
                'post_stage0_token_reduction_ratio': post_stage0_reduction,
                'minimum_claim_token_reduction_ratio': minimum_claim_reduction,
                'token_acceleration_claim_eligible': bool(
                    transition_after_stage0
                    and not selector_fallback
                    and post_stage0_reduction >= minimum_claim_reduction
                ),
                'fallback_reason': roi_selection.get('fallback_reason'),
                'full_frame_mask_fallback': bool(
                    variant.stage_scope_policy
                    == 'full_stage0_then_person_roi'
                    and roi.full_frame
                ),
                'background_kv_retained_in_active_attention_after_transition': (
                    False if transition_after_stage0 else None
                ),
                'inactive_full_cache_storage_retained_after_transition': (
                    True if transition_after_stage0 else None
                ),
                'inactive_full_cache_used_after_transition': (
                    False if transition_after_stage0 else None
                ),
            }
            self._record_kv_storage_metrics(metrics)

            fps = int(params.get('fps', 20))
            # Emit independently decodable 250 ms fragments.  The old
            # one-second GOP/HLS segment added a full second of packaging
            # latency after frames were already decoded.
            hls_segment_frames = max(1, round(fps * 0.25))
            hls_segment_seconds = hls_segment_frames / fps
            # Roadmap streaming previously sent HLS video and PCM audio over
            # two independent browser clocks.  Mux the growing PCM stream into
            # HLS so lip motion and sound share one media timeline.
            hls_with_audio = bool(
                streaming_audio
                or params.get('browser_audio_mode') == 'uploaded_audio_master'
            )
            # Push clients read frames from the event stream. A persistent run
            # can live for hours, so its HLS and MP4 copies only fill the disk
            # and block the generation thread on ffmpeg pipes.
            stream_archive = not streaming_audio or os.environ.get(
                'LIVEACT_STREAM_ARCHIVE', '1'
            ).strip() != '0'
            hls_command = [
                'ffmpeg', '-y', '-loglevel', 'warning', '-f', 'rawvideo', '-vcodec', 'rawvideo',
                '-pix_fmt', 'rgb24', '-s', self._output_size_arg(), '-r', str(fps), '-i', 'pipe:0',
            ]
            if not stream_archive:
                pass
            elif streaming_audio:
                hls_audio_read_fd, hls_audio_write_fd = os.pipe()
                hls_command += [
                    '-thread_queue_size', '1024',
                    '-f', 's16le', '-ar', str(stream_audio_sr), '-ac', '1',
                    '-i', f'pipe:{hls_audio_read_fd}',
                    '-map', '0:v:0', '-map', '1:a:0', '-c:a', 'aac',
                    '-b:a', '64k', '-af', 'aresample=async=1:first_pts=0',
                ]
            elif hls_with_audio:
                hls_command += [
                    '-thread_queue_size', '1024', '-i', params['audio_path'],
                    '-map', '0:v:0', '-map', '1:a:0', '-c:a', 'aac', '-b:a', '64k',
                    '-af', 'aresample=async=1:first_pts=0', '-shortest',
                ]
            else:
                hls_command += ['-an', '-map', '0:v:0']
            hls_command += [
                # At 256x416, veryfast adds negligible CPU time while cutting
                # the HLS payload substantially at the same CRF/visual quality.
                '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'veryfast', '-crf', '23',
                '-tune', 'zerolatency', '-g', str(hls_segment_frames),
                '-keyint_min', str(hls_segment_frames), '-sc_threshold', '0',
                '-f', 'hls', '-hls_time', str(hls_segment_seconds),
                '-hls_list_size', '0', '-hls_segment_type', 'mpegts',
                '-hls_flags', 'independent_segments', os.path.join(task_hls_dir, M3U8_NAME),
            ]
            stream_silent_video_path = os.path.join(artifact_dir, 'video-silent.mp4')
            if streaming_audio:
                save_command = [
                    'ffmpeg', '-y', '-loglevel', 'warning', '-f', 'rawvideo', '-vcodec', 'rawvideo',
                    '-pix_fmt', 'rgb24', '-s', self._output_size_arg(), '-r', str(fps), '-i', 'pipe:0',
                    '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'ultrafast',
                    '-movflags', '+faststart', stream_silent_video_path,
                ]
            else:
                save_command = [
                    'ffmpeg', '-y', '-loglevel', 'warning', '-f', 'rawvideo', '-vcodec', 'rawvideo',
                    '-pix_fmt', 'rgb24', '-s', self._output_size_arg(), '-r', str(fps), '-i', 'pipe:0',
                    '-i', params['audio_path'], '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'libx264',
                    '-pix_fmt', 'yuv420p', '-preset', 'ultrafast', '-c:a', 'aac', '-b:a', '192k',
                    '-af', 'aresample=async=1:first_pts=0', *final_duration_args,
                    '-shortest', '-movflags', '+faststart', final_video_path,
                ]
            if self.rank == 0 and stream_archive:
                hls_process = subprocess.Popen(
                    hls_command,
                    stdin=subprocess.PIPE,
                    bufsize=0,
                    pass_fds=(
                        (hls_audio_read_fd,)
                        if hls_audio_read_fd is not None else ()
                    ),
                )
                if hls_audio_read_fd is not None:
                    os.close(hls_audio_read_fd)
                    hls_audio_read_fd = None

                    def pump_stream_audio_to_hls(write_fd=hls_audio_write_fd):
                        try:
                            # A cancelled run may leave no .done marker. Keep
                            # pipe backpressure interruptible as well as EOF.
                            os.set_blocking(write_fd, False)
                            with open(stream_pcm_path, 'rb', buffering=0) as source:
                                while not hls_audio_stop.is_set():
                                    # Sample completion before reading: a final
                                    # append between EOF and .done must be read.
                                    source_finished = os.path.exists(stream_done_path)
                                    block = source.read(256 * 1024)
                                    if block:
                                        view = memoryview(block)
                                        while view and not hls_audio_stop.is_set():
                                            try:
                                                written = os.write(write_fd, view)
                                            except BlockingIOError:
                                                hls_audio_stop.wait(0.01)
                                                continue
                                            view = view[written:]
                                        continue
                                    if source_finished:
                                        break
                                    hls_audio_stop.wait(0.01)
                        except Exception as exc:
                            if not hls_audio_stop.is_set():
                                hls_audio_errors.append(exc)
                        finally:
                            try:
                                os.close(write_fd)
                            except OSError:
                                pass

                    hls_audio_thread = threading.Thread(
                        target=pump_stream_audio_to_hls,
                        name='liveact-hls-audio',
                        daemon=True,
                    )
                    hls_audio_thread.start()
                    # The pump alone owns this fd after a successful start.
                    # Avoid closing a reused descriptor again in run cleanup.
                    hls_audio_write_fd = None
                save_process = subprocess.Popen(save_command, stdin=subprocess.PIPE, bufsize=0)

            timesteps = self._variant_timesteps(variant)
            stage_count = stage_count_for_audio(plan, audio_duration, fps) if not streaming_audio else 0
            if self.pipeline_step0 is not None:
                records = [(plan.stage(index), self._initial_noise(
                    plan.stage(index), params.get('seed', self.args.seed),
                    (self.height // 8, self.width // 8),
                    initial_noise_field=static.get('initial_noise_field'), flexible=True,
                )) for index in range(stage_count)]

                def verify_step0(stage, noise, received):
                    # Verify the split against serial evaluation on the main
                    # GPU, through a complete compression cycle, before timing.
                    with torch.cuda.device(self.device), torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                        self._configure_cache_stage(0, stage, self.frame_len)
                        write = stage.cache_write_tokens(self.frame_len)
                        prediction = self.wan_i2v_model(
                            [noise], t=timesteps[0], kv_cache=self.kv_cache[0], skip_audio=True,
                            context=static['context'], clip_fea=static['clip_context'],
                            ref_target_masks=static['ref_target_masks'], audio=None,
                            y=static['y'][:, :, y_latent_slice(stage)],
                            start_idx=write.start, end_idx=write.end,
                            update_cache=stage.compress_before, roi_mode='full',
                            temporal_start=stage.cache_write_latents.start,
                        )[0]
                        reference = advance_denoise_step(noise, prediction,
                            ((timesteps[0] - timesteps[1]) / 1000)[0])
                        transferred = received.to(self.device)
                        torch.testing.assert_close(transferred, reference, rtol=0, atol=0)
                        maximum = float((transferred - reference).abs().max().item())
                    return {'stage': stage.index, 'max_abs': maximum}

                step0_session = self.pipeline_step0.prepare(
                    plan, records, static, variant.timesteps, verify=verify_step0,
                )
                metrics.metadata['step0_pipeline'] = {
                    'enabled': True, 'device': str(self.pipeline_step0.device),
                    'prefetch_depth': 2, 'prepare_ms': step0_session.prepare_ms,
                    'two_steps_preserved': True, 'audio_independent_step': 0,
                    'serial_parity_at_initial_warmup': step0_session.verification,
                }
                metrics.add_timing('pipeline_step0_prepare', step0_session.prepare_ms)
            decode_history = DecodeHistory()
            # KV-anchor experiment state (see liveact_experiments/kv_anchor.py).
            from liveact_experiments import playback_rewind as rewind_impl
            kv_tracker = KvSlotTracker() if kv_anchor_enabled() or rewind_impl.enabled() else None
            kv_latent_ring: dict[int, object] = {}
            kv_decode_anchor: int | None = None
            kv_precompress_slots: dict[int, int] = {}
            first_frame_emitted = False
            hls_announced = False
            audio_segment_announced = False
            usable_segment_announced = False
            # A micro plan's isolated one-latent JPEG is deliberately not
            # labelled audio-sensitive.  The first auditable continuous
            # segment is the 20-frame completion emitted by stage 1.  Native
            # plans emit a 21-frame audio-conditioned segment at stage 0.
            first_audio_segment_stage = first_audio_sensitive_segment_stage(plan)
            first_usable_segment_stage = first_usable_continuous_segment_stage(plan)

            last_chunk_emit_at = None
            decode_device = self.pipeline_vae_device or torch.device(
                f'cuda:{self.device}'
            )
            # The dual-device path is deliberately limited to the current
            # production-quality two-step variant.  ROI/cache-transition
            # variants still perform post-stage mutations below the decode
            # block and cannot safely take the early continue yet.
            pipeline_decode = (
                self.pipeline_vae is not None
                and variant.code in {'F', 'S', 'T', 'U', 'V', 'W'}
            )
            metrics.metadata['pipeline_vae'] = {
                'enabled': pipeline_decode,
                'vae_mode': self.vae_mode,
                'vae_path': self.vae_paths.get('vae_path'),
                'wan_device': f'cuda:{self.device}',
                'decode_device': str(decode_device),
                'decoder_compile': True if pipeline_decode else None,
                'process_isolated': True if pipeline_decode else None,
                'overlap': 'next_wan_with_previous_vae' if pipeline_decode else None,
            }
            if pipeline_decode:
                decode_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix='liveact-vae',
                )

            stage_prompt_labels = {}  # stage_index -> 该块起始时生效的提示（chunk 事件里回报）

            def decode_and_emit(
                stage_index,
                stage,
                stage_started,
                decode_input,
                drop_frames,
                shot_revision,
                shot_cond_image,
                service_started=None,
                step0_ms=None,
                _fyp_trace=None,
            ):
                nonlocal first_frame_emitted, hls_announced
                nonlocal audio_segment_announced, usable_segment_announced
                nonlocal last_chunk_emit_at

                _fyp_decode_mark(_fyp_trace, 'task_started')
                prefix_frames = 0
                if pipeline_decode:
                    transfer_started = time.perf_counter()
                    latent_bits = (
                        decode_input.contiguous().view(torch.uint16)
                        .cpu().numpy()
                    )
                    host_transfer_ms = (
                        time.perf_counter() - transfer_started
                    ) * 1000

                    _fyp_decode_mark(_fyp_trace, 'latent_host_copy_done')

                    def _emit_prefix(packet):
                        _fyp_decode_mark(_fyp_trace, 'prefix_callback_start')
                        nonlocal prefix_frames
                        prefix = packet.get('rgb')
                        if prefix is None or len(prefix) == 0 or self.rank != 0:
                            return
                        prefix_frames = int(prefix.shape[0])
                        prefix_tensor = torch.from_numpy(prefix)
                        remember_frame(shot_frames, stage_index, prefix_tensor[-1].clone())
                        trace_source_timing(
                            'frames_ready', run_id=run_id, stage_index=stage_index,
                            first_index=int(stage.output_frames.start),
                            last_index=int(stage.output_frames.start) + prefix_frames - 1,
                            fps=fps, frame_part='prefix',
                        )
                        self._publish_frames(
                            run_id, prefix_tensor, stage, fps,
                            first_frame_index=int(stage.output_frames.start),
                            stage_index=stage_index,
                        )
                        write_video(hls_process, prefix_tensor)
                        write_video(save_process, prefix_tensor)
                        self._publish(
                            run_id, 'chunk',
                            index=stage_index, role=stage.role,
                            frames=prefix_frames,
                            latent_count=stage.latent_count,
                            partial=True,
                            elapsed_ms=float(packet.get('decode_ms') or 0),
                            prompt=stage_prompt_labels.get(stage_index, ''),
                        )
                        metrics.add_timing(
                            'early_vae_prefix', float(packet.get('decode_ms') or 0),
                        )
                        _fyp_decode_mark(_fyp_trace, 'prefix_callback_end')

                    _fyp_decode_mark(_fyp_trace, 'exchange_start')
                    response = self._pipeline_vae_exchange({
                        **_fyp_boundary.request_fields(_fyp_trace),
                        'op': 'decode',
                        # New runs (including avatar uploads) own a fresh colour reference.
                        'background_reference_id': (
                            f"{run_id}:shot:{shot_revision}"
                            if shot_revision else run_id
                        ),
                        'latent_bits': latent_bits,
                        'drop_frames': drop_frames,
                        # Context stages already have frames to drop; the first
                        # kept frames are this chunk's opening mouth.
                        'early_emit': drop_frames >= 9,
                        # New latents only. The worker skips the context when
                        # its cache already ends on those same latents.
                        'fresh_latents': (
                            int(stage.latent_count) if drop_frames >= 9 else 0
                        ),
                    }, on_prefix=_emit_prefix)
                    _fyp_decode_mark(_fyp_trace, 'final_response_received')
                    metrics.metadata['background_color_lock'] = {
                        'enabled': response.get('background_reference_id') is not None,
                        'reference_id': response.get('background_reference_id'),
                        'reference_policy': 'per_run',
                        'warmup_frames_seen': response.get('background_reference_frames', 0),
                        'corrected_stages': response.get('background_corrected_stages', 0),
                    }
                    metrics.add_timing(
                        'pipeline_vae_transfer',
                        host_transfer_ms + float(response['transfer_ms']),
                    )
                    vae_elapsed_ms = float(response['decode_ms'])
                    if response.get('sr_ms'):
                        metrics.add_timing('pipeline_vae_sr', float(response['sr_ms']))
                    rgb = torch.from_numpy(response['rgb'])
                    videos = None
                    emitted_frames = int(rgb.shape[0]) + prefix_frames
                else:
                    vae_started = time.perf_counter()
                    with torch.no_grad(), torch.autocast(
                        'cuda', dtype=torch.bfloat16
                    ):
                        videos = self.vae.decode(decode_input)
                        if drop_frames:
                            videos = videos[:, :, drop_frames:]
                        if variant.background_lock:
                            reference_rgb = shot_cond_image.to(
                                decode_device
                            ).expand(
                                -1, -1, videos.shape[2], -1, -1
                            )
                            alpha_rgb = static['alpha_rgb'].to(
                                decode_device
                            ).expand(
                                -1, 1, videos.shape[2], -1, -1
                            )
                            videos = composite_rgb(
                                videos,
                                reference_rgb,
                                alpha_rgb.to(videos.dtype),
                            )
                    torch.cuda.synchronize(self.device)
                    vae_elapsed_ms = (
                        time.perf_counter() - vae_started
                    ) * 1000
                    emitted_frames = int(videos.shape[2])
                if emitted_frames != stage.frame_count:
                    raise RuntimeError(
                        f'VAE emitted {emitted_frames} frames for stage '
                        f'{stage_index}; chunk plan requires {stage.frame_count}'
                    )
                metrics.add_timing('vae_decode', vae_elapsed_ms)
                metrics.add_timing(
                    f'vae_stage_{stage_index}', vae_elapsed_ms
                )

                if self.rank != 0:
                    return
                if not first_frame_emitted:
                    jpeg_metrics = (
                        self._write_first_frame_rgb(rgb, first_frame_path)
                        if pipeline_decode
                        else self._write_first_frame(videos, first_frame_path)
                    )
                    metrics.add_timing(
                        'device_to_host', jpeg_metrics['device_to_host_ms']
                    )
                    metrics.add_timing(
                        'jpeg_encode', jpeg_metrics['jpeg_encode_ms']
                    )
                    emit_epoch_ms = time.time_ns() / 1_000_000
                    server_ttff_ms = (
                        time.perf_counter() - run_started
                    ) * 1000
                    metrics.add_timing('server_emit', server_ttff_ms)
                    metrics.metadata['server_emit_epoch_ms'] = emit_epoch_ms
                    self._publish(
                        run_id,
                        'first_frame',
                        url=f'/api/runs/{run_id}/first-frame.jpg',
                        fallback_url=f'/api/runs/{run_id}/first-frame.jpg',
                        preferred_transport='sse_inline_base64',
                        inline_jpeg_base64=jpeg_metrics[
                            'inline_jpeg_base64'
                        ],
                        inline_jpeg_encoding=jpeg_metrics[
                            'inline_jpeg_encoding'
                        ],
                        inline_jpeg_mime_type=jpeg_metrics[
                            'inline_jpeg_mime_type'
                        ],
                        inline_jpeg_bytes=jpeg_metrics[
                            'inline_jpeg_bytes'
                        ],
                        server_emit_epoch_ms=emit_epoch_ms,
                        server_ttff_ms=server_ttff_ms,
                        jpeg_bytes=jpeg_metrics['jpeg_bytes'],
                    )
                    first_frame_emitted = True
                if not pipeline_decode:
                    d2h_started = time.perf_counter()
                    rgb = self._tensor_to_rgb_u8(videos)
                    metrics.add_timing(
                        'device_to_host_chunk',
                        (time.perf_counter() - d2h_started) * 1000,
                    )
                _fyp_decode_mark(_fyp_trace, 'response_and_first_frame_processing_done')
                if os.environ.get(
                    'LIVEACT_E2E_EXPORT_RGB_CHUNKS', '0'
                ) == '1':
                    chunk_root = os.path.join(
                        artifact_dir, 'stage1-rgb-chunks'
                    )
                    os.makedirs(chunk_root, exist_ok=True)
                    controller = experiment_api._playback_rewinds.get(run_id) if experiment_api else None
                    if controller is not None:
                        chunk_root = os.path.join(chunk_root, f'revision-{controller.generation}')
                        os.makedirs(chunk_root, exist_ok=True)
                    chunk_name = f'chunk_{stage_index:02d}'
                    rgb_path = os.path.join(
                        chunk_root, chunk_name + '.rgb'
                    )
                    rgb_partial = rgb_path + '.partial'
                    with open(rgb_partial, 'wb') as stream:
                        stream.write(rgb.numpy().tobytes())
                    os.replace(rgb_partial, rgb_path)
                    metadata_path = os.path.join(
                        chunk_root, chunk_name + '.json'
                    )
                    metadata_partial = metadata_path + '.partial'
                    with open(
                        metadata_partial, 'w', encoding='utf-8'
                    ) as stream:
                        json.dump(
                            {
                                'stage_index': stage_index,
                                'role': stage.role,
                                'frames': int(rgb.shape[0]),
                                'height': int(rgb.shape[1]),
                                'width': int(rgb.shape[2]),
                                'ready_epoch_ns': time.time_ns(),
                            },
                            stream,
                            sort_keys=True,
                        )
                    os.replace(metadata_partial, metadata_path)
                _fyp_decode_mark(_fyp_trace, 'rgb_dump_done_or_disabled')
                rest_origin = int(stage.output_frames.start) + prefix_frames
                if int(rgb.shape[0]) > 0:
                    trace_source_timing(
                        'frames_ready', run_id=run_id, stage_index=stage_index,
                        first_index=rest_origin,
                        last_index=rest_origin + int(rgb.shape[0]) - 1,
                        fps=fps, frame_part='remainder' if prefix_frames else 'whole',
                    )
                    _fyp_decode_mark(_fyp_trace, 'remainder_publish_start')
                    self._publish_frames(
                        run_id, rgb, stage, fps, first_frame_index=rest_origin,
                        stage_index=stage_index,
                    )
                    _fyp_decode_mark(_fyp_trace, 'remainder_publish_returned')
                    write_video(hls_process, rgb)
                    _fyp_decode_mark(_fyp_trace, 'hls_write_done_or_disabled')
                    write_video(save_process, rgb)
                    _fyp_decode_mark(_fyp_trace, 'archive_write_done_or_disabled')
                emitted_at = time.perf_counter()
                if int(rgb.shape[0]) > 0:
                    remember_frame(shot_frames, stage_index, rgb[-1].clone())
                if last_chunk_emit_at is not None:
                    metrics.add_timing(
                        'chunk_emit_interval',
                        (emitted_at - last_chunk_emit_at) * 1000,
                    )
                last_chunk_emit_at = emitted_at
                if stage_index > 5 and stage_index % 8 == 6:
                    sample = {k: v[-1] for k, v in metrics.timings_ms.items() if v and (k in {'stream_audio_encode', 'stream_audio_wait', 'early_step0', 'vae_decode', 'pipeline_vae_transfer', 'pipeline_vae_sr', 'jpeg_encode'} or k.startswith(f'wan_stage_{stage_index}_'))}
                    sample.update(run_id=run_id, stage=stage_index, wan_compiled=hasattr(self.wan_i2v_model, '_orig_mod'))
                    print('[LatencyProbe] ' + json.dumps(sample), flush=True)
                hls_ready = os.path.isfile(
                    os.path.join(task_hls_dir, M3U8_NAME)
                )
                chunk_ms = (emitted_at - stage_started) * 1000
                metrics.add_timing('stage_elapsed', chunk_ms)
                metrics.add_timing(
                    f'stage_elapsed_{stage_index}', chunk_ms
                )
                if stage_index == len(plan.initialization_latents) - 1:
                    metrics.add_timing(
                        'bootstrap_complete',
                        (emitted_at - run_started) * 1000,
                    )
                if stage.role == 'steady':
                    metrics.add_timing('steady_chunk', chunk_ms)
                self._publish(
                    run_id,
                    'chunk',
                    index=stage_index,
                    role=stage.role,
                    frames=stage.frame_count - prefix_frames,
                    latent_count=stage.latent_count,
                    generated_latents=stage.generated_latents.to_dict(),
                    cache_write_latents=stage.cache_write_latents.to_dict(),
                    compress_before=stage.compress_before,
                    denoise_steps=variant.denoise_steps - (variant.precompute_steps if stage_index == 0 and prepared is not None else 0),
                    elapsed_ms=chunk_ms,
                    budget_protocol=1 if service_started is not None else 0,
                    service_ms=(emitted_at-service_started)*1000 if service_started is not None else None,
                    service_frames=stage.frame_count,
                    step0_ms=step0_ms,
                    hls_ready=hls_ready,
                    prompt=stage_prompt_labels.pop(stage_index, ''),
                )
                if (
                    stage_index == first_audio_segment_stage
                    and not audio_segment_announced
                ):
                    audio_segment_epoch_ms = time.time_ns() / 1_000_000
                    audio_segment_ready_ms = (
                        time.perf_counter() - run_started
                    ) * 1000
                    metrics.add_timing(
                        'audio_sensitive_segment_ready',
                        audio_segment_ready_ms,
                    )
                    is_usable_continuous_segment = (
                        stage_index == first_usable_segment_stage
                    )
                    audio_claim_scope = (
                        'first_usable_continuous_audio_conditioned_segment'
                        if is_usable_continuous_segment
                        else 'first_audio_conditioned_subchunk'
                    )
                    metrics.metadata['audio_sensitive_segment'] = {
                        'stage_index': stage_index,
                        'frames': stage.frame_count,
                        'server_epoch_ms': audio_segment_epoch_ms,
                        'first_frame_excluded': (
                            plan.stage(0).frame_count == 1
                        ),
                        'claim_scope': audio_claim_scope,
                        'usable_continuous_segment': (
                            is_usable_continuous_segment
                        ),
                    }
                    self._publish(
                        run_id,
                        'audio_sensitive_segment_ready',
                        stage_index=stage_index,
                        frames=stage.frame_count,
                        server_epoch_ms=audio_segment_epoch_ms,
                        elapsed_ms=audio_segment_ready_ms,
                        first_frame_excluded=(
                            plan.stage(0).frame_count == 1
                        ),
                        claim_scope=audio_claim_scope,
                        usable_continuous_segment=(
                            is_usable_continuous_segment
                        ),
                        message=(
                            '首个连续音频条件片段已写入；'
                            '1-latent 首帧不计作音频响应'
                            if plan.stage(0).frame_count == 1
                            else '首个连续音频条件片段已写入'
                        ),
                    )
                    audio_segment_announced = True
                if (
                    stage_index == first_usable_segment_stage
                    and not usable_segment_announced
                ):
                    usable_segment_epoch_ms = time.time_ns() / 1_000_000
                    usable_segment_ready_ms = (
                        time.perf_counter() - run_started
                    ) * 1000
                    metrics.add_timing(
                        'usable_continuous_segment_ready',
                        usable_segment_ready_ms,
                    )
                    metrics.metadata['usable_continuous_segment'] = {
                        'stage_index': stage_index,
                        'cumulative_frames': stage.output_frames.end,
                        'server_epoch_ms': usable_segment_epoch_ms,
                        'claim_scope': 'complete_21_frame_bootstrap_span' if not flexible_plan else 'covers_native_bootstrap_span',
                    }
                    self._publish(
                        run_id,
                        'usable_continuous_segment_ready',
                        stage_index=stage_index,
                        cumulative_frames=stage.output_frames.end,
                        server_epoch_ms=usable_segment_epoch_ms,
                        elapsed_ms=usable_segment_ready_ms,
                        claim_scope='complete_21_frame_bootstrap_span' if not flexible_plan else 'covers_native_bootstrap_span',
                        message=(f'已写入 {stage.output_frames.end} 帧，覆盖原生起步片段' if flexible_plan else '首个完整 21 帧连续音画片段已写入'),
                    )
                    usable_segment_announced = True
                if hls_ready and not hls_announced:
                    self._publish(
                        run_id,
                        'hls_ready',
                        url=f'/stream/{run_id}/{M3U8_NAME}',
                        muxed_hls=hls_with_audio,
                    )
                    hls_announced = True

                _fyp_decode_mark(_fyp_trace, 'task_body_end')

            stage_indices = range(stage_count) if not streaming_audio else range(4096)
            if streaming_audio and flexible_plan:
                from liveact_experiments.flex_plan import RuntimeFlexChunkPlan
                plan = RuntimeFlexChunkPlan(plan)
            stream_prompt_path = params.get('stream_prompt_path')
            stream_chunk_burst_path = params.get('stream_chunk_burst_path')
            last_chunk_burst_mtime = 0.0
            last_prompt_mtime = 0.0
            if stream_prompt_path and os.path.exists(stream_prompt_path):
                last_prompt_mtime = os.path.getmtime(stream_prompt_path)
            # 限次提示：{"prompt","stages","after","skip"} —— 空过 skip 个
            # 即将开始的块，再用 prompt 计 stages 块，然后自动切回 after。
            prompt_hold = StreamPromptHold()
            current_prompt_label = str(params.get('main_prompt') or '')[:60]
            prompt_hold.current = str(params.get('main_prompt') or '')
            prompt_lookahead = bool(streaming_audio and params.get('prompt_lookahead',
                os.environ.get('LIVEACT_PROMPT_LOOKAHEAD', '1') == '1'))
            if streaming_audio and not prompt_lookahead:
                raise ValueError('frame-budget candidate requires atomic prompt lookahead')
            prompt_reservation = None
            early_step_audio_checked = False
            held_audio_embs = None
            # Prompt text is often reused for listening and short actions.
            # Cache only its T5 encoding, never generated latents or KV state:
            # those also depend on audio, prior frames and the current stage.
            #
            # Off by default this is exactly the per-call cache the worker has
            # always had: a dict, 8 entries, FIFO, rebuilt for every turn.
            # `LIVEACT_PROMPT_CACHE=1` keeps it on the worker as an LRU instead:
            # the same small set of texts (mapped actions, the shot/keep shells,
            # the listening cue bag, the base prompt) comes back turn after
            # turn, and a miss is a full 512-token UMT5-XXL encoder forward on
            # the DiT's card, in front of that stage's denoise steps (measured
            # 60.5 ms per miss, against 94 hits in the same acceptance window).
            cache_enabled = os.environ.get('LIVEACT_PROMPT_CACHE', '0').strip().lower() in {
                '1', 'true', 'yes', 'on'}
            cache_entries = max(8, int(os.environ.get('LIVEACT_PROMPT_CACHE_ENTRIES', '128')))
            cache_log = os.environ.get('LIVEACT_PROMPT_CACHE_LOG', '1').strip().lower() in {
                '1', 'true', 'yes', 'on'}
            if cache_enabled:
                prompt_cache = getattr(self, '_prompt_context_cache', None)
                if prompt_cache is None:
                    prompt_cache = collections.OrderedDict()
                    self._prompt_context_cache = prompt_cache
                cache_stats = getattr(self, '_prompt_cache_stats', None)
                if cache_stats is None:
                    cache_stats = {'hit': 0, 'miss': 0, 'spend_ms': 0.0, 'at': time.monotonic()}
                    self._prompt_cache_stats = cache_stats
            else:
                prompt_cache = {}
                cache_stats = None

            def _prompt_cache_stats_line():
                # Periodic summary so an acceptance run can read hit/miss state
                # from the worker log alone, without exec'ing into the container.
                now = time.monotonic()
                if cache_stats is None or not cache_log or now - cache_stats['at'] < 60:
                    return
                print(
                    f"[PromptCache] stats window={now - cache_stats['at']:.0f}s "
                    f"hits={cache_stats['hit']} misses={cache_stats['miss']} "
                    f"spend_ms={cache_stats['spend_ms']:.0f} "
                    f"entries={len(prompt_cache)}/{cache_entries} "
                    f"texts={list(prompt_cache)[-3:]!r}",
                    flush=True,
                )
                cache_stats['at'] = now

            def _encode_prompt(text):
                cached = prompt_cache.get(text)
                if cached is not None:
                    if cache_stats is not None:
                        cache_stats['hit'] += 1
                        prompt_cache.move_to_end(text)
                        _prompt_cache_stats_line()
                    return cached
                encode_started = time.perf_counter()
                encoded = self.text_encoder(
                    texts=text,
                    device='cpu' if self.args.t5_cpu else self.device,
                )[0].to(self.device, dtype=torch.bfloat16)
                if cache_stats is None:             # the per-call cache, unchanged
                    if len(prompt_cache) >= 8:
                        prompt_cache.pop(next(iter(prompt_cache)))
                    prompt_cache[text] = encoded
                    return encoded
                encode_ms = (time.perf_counter() - encode_started) * 1000
                cache_stats['miss'] += 1
                cache_stats['spend_ms'] += encode_ms
                prompt_cache[text] = encoded
                prompt_cache.move_to_end(text)
                while len(prompt_cache) > cache_entries:
                    prompt_cache.popitem(last=False)
                if cache_log:
                    print(
                        f"[PromptCache] miss {encode_ms:.1f} ms "
                        f"(hit={cache_stats['hit']} miss={cache_stats['miss']} "
                        f"entries={len(prompt_cache)}/{cache_entries}) "
                        f"sha1={hashlib.sha1(text.encode()).hexdigest()[:8]} len={len(text)} "
                        f"text={text[:80]!r}",
                        flush=True,
                    )
                _prompt_cache_stats_line()
                return encoded

            def _preview_prompt(hold, seen_mtime, frame_count):
                from shot_runtime import is_prepared
                from liveact_experiments.playback_rewind import preview_frame_budget
                command = None
                refreshed_mtime = seen_mtime
                if stream_prompt_path and os.path.exists(stream_prompt_path):
                    candidate_mtime = os.path.getmtime(stream_prompt_path)
                    if candidate_mtime > seen_mtime:
                        try:
                            raw = Path(stream_prompt_path).read_text(encoding='utf-8').strip()
                            command = json.loads(raw) if raw.startswith('{') else raw
                            refreshed_mtime = candidate_mtime
                        except (OSError, ValueError) as exc:
                            print(f"[Generate][{run_id}] prompt read failed: {exc}", flush=True)
                command_id = command.get('command_id', '') if isinstance(command, dict) else hold.command_id
                try:
                    selected, event = preview_frame_budget(hold, frame_count, command,
                        anchor_ready=is_prepared(static, command_id))
                except (ValueError, TypeError):
                    if command is None:
                        raise
                    # Reject malformed commands using the existing validated machine.
                    # The current frame clock still must be internally consistent.
                    selected, event = preview_frame_budget(hold, frame_count,
                        anchor_ready=is_prepared(static, hold.command_id))
                    refreshed_mtime = seen_mtime
                return selected, event, refreshed_mtime

            warmed_shot_command = None

            def _warm_shot_prompts(hold):
                nonlocal warmed_shot_command
                if not hold.lock or warmed_shot_command == hold.command_id:
                    return
                # Do this at admission, rather than first encoding the stable
                # prompt at the shot fence. These are text tensors only.
                for text in dict.fromkeys([hold.after, hold.settle_prompt, *(p['prompt'] for p in hold.phases)]):
                    if text:
                        _encode_prompt(text)
                warmed_shot_command = hold.command_id

            if streaming_audio and stream_prompt_path and prompt_lookahead:
                experiment_api.begin_prompt_state(run_id)

            def _publish_prompt_state(hold, stage, stage_index, event, prefetched):
                if not hold.command_id:
                    return
                if hold.terminal and hold.terminal_end_index is None:
                    hold.terminal_end_index = int(stage.output_frames.end)
                status = {
                    'command_id': hold.command_id, 'phase': hold.phase_index,
                    'latent_count': int(stage.latent_count),
                    'prompt_sha1': hashlib.sha1(hold.current.encode()).hexdigest(),
                    'terminal': hold.terminal, 'stage_index': stage_index,
                    'first_index': int(stage.output_frames.start),
                    'end_index': hold.terminal_end_index or int(stage.output_frames.end),
                    'prefetched': prefetched,
                    'relocation_version': 1,
                    'relocation_status': getattr(hold, 'relocation_status',
                        'moving' if hold.lock or hold.identity else ''),
                }
                budget = getattr(hold, '_fyp_frame_budget', None)
                if budget is not None:
                    status['frame_budget'] = dict(kind=budget.kind, requested=budget.requested_frames,
                        emitted=budget.emitted_frames, remaining=budget.remaining_frames,
                        overshoot=budget.overshoot_frames, unit=budget.unit_frames)
                status_path = Path(stream_prompt_path).with_name('stream_prompt_state.json')
                # Progress uses the first terminal block, so later terminal
                # stages do not need disk writes or per-stage idle logs.
                signature = (hold.command_id, hold.phase_index, hold.terminal,
                             hold.stages_left, hold.skip_left,
                             budget.emitted_frames if budget is not None else None)
                if getattr(prompt_hold, '_published_signature', None) != signature:
                    try:
                        status_tmp = status_path.with_suffix('.tmp')
                        status_tmp.write_text(json.dumps(status), encoding='utf-8')
                        status_tmp.replace(status_path)
                        experiment_api.publish_prompt_state(run_id, status)
                        print(f"[ActionPlan][{run_id}] {json.dumps(status)}", flush=True)
                        hold._published_signature = signature
                    except OSError as exc:
                        print(f"[Generate][{run_id}] prompt state publish failed: {exc}", flush=True)

            from liveact_experiments import playback_rewind as rewind_impl
            rewind_controller = None
            rewind_main = None
            if (rewind_impl.enabled() and streaming_audio and flexible_plan
                    and not self.use_dist and variant.code == 'V'
                    and bool(params.get('kv_active_range', True))
                    and not stream_archive and kv_tracker is not None
                    and self.stream_step0 is not None and not self.stream_step0.graph
                    and abs(float(fps)-20.) < 1e-9):
                self.stream_step0.enable_playback_rewind_async().result(timeout=30)
                rewind_main = rewind_impl.journal()
                rewind_controller = rewind_impl.Controller(rewind_main, self.stream_step0)
                rewind_controller.audio_wait_poll = True
                experiment_api._playback_rewinds[run_id] = rewind_controller
                stage_indices = rewind_impl.StageCursor(4096)

            def apply_playback_rewind(job):
                nonlocal plan, decode_history, kv_tracker, kv_latent_ring
                nonlocal kv_precompress_slots, kv_decode_anchor, held_audio_embs
                nonlocal prompt_hold, prompt_reservation, last_prompt_mtime, last_chunk_burst_mtime
                restore_started = time.perf_counter()
                models_mutated = False
                try:
                    if getattr(job, 'head_only', False):
                        raise ValueError('head replacement requires initial PCM wait')
                    idle_boundary = getattr(job, 'idle_boundary', False)
                    interrupt_restart = getattr(job,'interrupt_restart',False)
                    if interrupt_restart:
                        from liveact_experiments.idle_interrupt import require_restart
                        require_restart(job,stage_index)
                    if idle_boundary:
                        if (getattr(job,'mode','interrupt') != 'interrupt'
                                or getattr(job,'audio_wait',None) != 'initial'
                                or getattr(job,'idle_wait_index',None) != stage_index):
                            raise ValueError('idle interrupt requires original PCM wait')
                        from liveact_experiments.idle_interrupt import require_idle
                        with experiment_api._stream_audio_lock:
                            idle_state = require_idle(rewind_controller,Path(stream_pcm_path).stat().st_size,
                                stream_audio_sr,finished=Path(stream_done_path).exists(),wait_index=stage_index)
                        if job.stage > stage_index or job.first_frame > idle_state['first_frame']:
                            raise ValueError('idle interrupt boundary advanced')
                    owned_action=getattr(job,'owned_action',None)
                    if prompt_hold.stages_left is not None or prompt_hold.pending or prompt_hold.lock:
                        if owned_action is None:
                            raise ValueError('finite prompt now owns boundary')
                    entry = rewind_main.entries.get(job.stage)
                    if entry is None or not (entry.metadata.get('eligible') or
                            (getattr(job, 'gesture_history', False) and rewind_impl.gesture_checkpoint(entry.metadata))):
                        raise ValueError('rewind prefix expired')
                    if (entry.metadata['shot_revision'] != int(params.get('_shot_revision', 0))
                            or entry.metadata['shot_version'] != static.get('_shot_version', 0)):
                        raise ValueError('scene changed after rewind reservation')
                    release_spec=None
                    if owned_action is not None:
                        with experiment_api._stream_prompt_lock:
                            rewind_impl.owned_action_file(Path(stream_prompt_path).parent,owned_action)
                        release_spec=rewind_impl.owned_release_plan(prompt_hold,entry.metadata,owned_action,job.prompt)
                    restart_prime = None
                    if interrupt_restart:
                        restart_prime = rewind_impl.interrupt_prime_preview(
                            entry.metadata['plan'], job.stage, job.first_frame, float(fps),
                            static['frame_num_init'], stream_stage1_audio_frames, stream_audio_sr)
                    for future in decode_futures:
                        future.result(timeout=30)
                    decode_futures.clear()
                    experiment_api._frame_encoder.submit(lambda: None).result(timeout=30)
                    # Producer undo executes on its owning CUDA thread,
                    # after any old prefetched result; no GPU0 step0 is touched.
                    if self.stream_step0 is not None:
                        self.stream_step0.rewind_async(job.stage).result(timeout=30)
                        models_mutated = True
                    state = rewind_main.restore(rewind_impl.cache_view(
                        self.kv_cache, (0,) if self.stream_step0 is not None else ()), job.stage)
                    plan = state['plan']
                    if hasattr(plan, '_burst'):
                        plan._burst.clear()
                    opening_rewind = getattr(job, 'mode', 'interrupt') == 'opening'
                    if opening_rewind or idle_boundary or interrupt_restart:
                        plan = rewind_impl.restore_opening_plan(plan, job.stage)
                    padding_sec = 0.0 if opening_rewind or idle_boundary or interrupt_restart else 3.0
                    if restart_prime is not None:
                        padding_sec = restart_prime['appended_samples'] / stream_audio_sr
                    decode_history = state['decode_history']
                    kv_tracker = state['kv_tracker']
                    kv_latent_ring = state['kv_latent_ring']
                    kv_precompress_slots = state['kv_precompress_slots']
                    kv_decode_anchor = None
                    held_audio_embs = state['held_audio_embs']
                    static['context'] = state['context']
                    prompt_hold = state['prompt_hold']
                    prompt_reservation = None
                    self._stream_prefetch_index = None
                    last_prompt_mtime = 0.0
                    last_chunk_burst_mtime = 0.0
                    cut_sec = job.first_frame / float(fps)
                    keep_bytes = round(cut_sec * stream_audio_sr) * 2
                    with experiment_api._stream_audio_lock:
                        with open(stream_pcm_path, 'r+b') as pcm:
                            if pcm.seek(0, 2) < keep_bytes:
                                raise RuntimeError('rewind PCM prefix disappeared')
                            pcm.truncate(keep_bytes)
                            pcm.seek(keep_bytes)
                            pcm.write(bytes((restart_prime['appended_samples'] if restart_prime is not None else round(padding_sec * stream_audio_sr)) * 2))
                        experiment_api._stream_rewind_bytes[run_id] = keep_bytes
                        experiment_api._stream_consumed_until[run_id] = cut_sec
                        experiment_api._stream_kv_anchor.pop(run_id, None)
                    if stream_prompt_path:
                        prompt_path = Path(stream_prompt_path)
                        tmp = prompt_path.with_suffix('.rewind.tmp')
                        with experiment_api._stream_prompt_lock:
                            tmp.write_text(json.dumps(release_spec or {'prompt': job.prompt}), encoding='utf-8')
                            tmp.replace(prompt_path)
                    rewind_controller.generation = job.generation
                    marker = json.dumps(dict(token=job.token, generation=job.generation,
                                             first_frame=job.first_frame, mode=getattr(job,'mode','interrupt'))).encode()
                    from liveact_experiments.events import pack_frame
                    experiment_api.runs.require(run_id).frames.push([
                        pack_frame(0xFFFFFFFE, round(cut_sec*1000), 0, 0, marker)])
                    result = dict(accepted=True, generation=job.generation,
                                  first_frame=job.first_frame, keep_seconds=cut_sec,
                                  total_audio_seconds=cut_sec+padding_sec, mode=getattr(job,'mode','interrupt'),
                                  restore_ms=(time.perf_counter()-restore_started)*1000,
                                  audio_wait=getattr(job, 'audio_wait', None))
                    if idle_boundary:
                        result['idle_boundary'] = True
                    if interrupt_restart:
                        result['interrupt_restart'] = True
                        result['restart_prime'] = restart_prime
                        result['total_audio_seconds'] = restart_prime['total_samples'] / stream_audio_sr
                    if getattr(job, 'gesture_history', False):
                        result['gesture_history'] = True
                        result['gesture_history_used'] = not entry.metadata.get('eligible', False)
                    if release_spec is not None:
                        result['owned_action'] = dict(owned_action, release_stages=release_spec['stages'],historical_command=state['prompt_hold'].command_id)
                    rewind_controller.complete(job, result)
                    stage_indices.seek(job.stage)
                    print(f'[PlaybackRewind][{run_id}] {json.dumps(result)}', flush=True)
                    return True
                except ValueError as exc:
                    print(f'[PlaybackRewindRejected][{run_id}] '+json.dumps(dict(
                        error=str(exc),audio_wait=getattr(job,'audio_wait',None),
                        stage=job.stage,owner_stage=stage_index,fatal=models_mutated)),flush=True)
                    rewind_controller.complete(job, result={'fatal': models_mutated}, error=str(exc))
                    if models_mutated:
                        raise RuntimeError('partial model rewind') from exc
                except BaseException as exc:
                    rewind_controller.complete(job, result={'fatal': True}, error=str(exc))
                    raise  # Partial cross-device restoration must fail closed.
                return False

            for stage_index in stage_indices:
                if rewind_controller is not None:
                    job = rewind_controller.take()
                    if job is not None:
                        job.audio_wait = 'stage'
                    if job is not None and apply_playback_rewind(job):
                        continue
                rewind_tracker_before = copy.deepcopy(kv_tracker) if rewind_main is not None else None
                if is_run_cancelled(run_id):
                    raise RunCancelled(f'run cancelled before stage {stage_index}')
                stage_started = time.perf_counter()
                service_started = None
                if (
                    stream_chunk_burst_path
                    and os.path.exists(stream_chunk_burst_path)
                ):
                    try:
                        burst_mtime = os.path.getmtime(stream_chunk_burst_path)
                        if burst_mtime > last_chunk_burst_mtime:
                            burst_spec = json.loads(open(
                                stream_chunk_burst_path, encoding='utf-8'
                            ).read())
                            plan.request_burst(burst_spec.get('chunks', [2, 2]))
                            last_chunk_burst_mtime = burst_mtime
                            print(
                                f"[Generate][{run_id}] stage {stage_index} runtime chunk burst "
                                f"{burst_spec.get('chunks', [2, 2])} "
                                f"turn={burst_spec.get('turn_seq')}", flush=True,
                            )
                    except Exception as exc:
                        print(f"[Generate][{run_id}] chunk burst refresh failed: {exc}", flush=True)
                from liveact_experiments.playback_rewind import replenish_supported_cadence
                replenish_supported_cadence(plan, stage_index)
                stage = plan.stage(stage_index)
                if stage.role == 'steady':
                    print('[FypCadence] '+json.dumps(dict(stage=stage_index, first_frame=stage.output_frames.start, frames=stage.frame_count, pending=list(plan._burst))),flush=True)
                if kv_tracker is not None:
                    if stage.compress_before:
                        kv_precompress_slots = dict(kv_tracker.latent_slot)
                    kv_tracker.note_stage(stage)
                    if self.stream_step0 is not None:
                        # Main step0 KV is unused on GPU0. Fence the owning
                        # producer before a stage that has not been prefetched.
                        with experiment_api._stream_audio_lock:
                            anchor_frame = experiment_api._stream_kv_anchor.get(run_id)
                        status, resolved, rebase_plan = dual_anchor_at_boundary(
                            kv_tracker, stage, self.stream_step0, self.kv_cache,
                            tokens_per_latent, anchor_frame,
                            prefetched=self._stream_prefetch_index == stage_index,
                            pre_slots=kv_precompress_slots)
                        if status in ('applied', 'missing'):
                            with experiment_api._stream_audio_lock:
                                if experiment_api._stream_kv_anchor.get(run_id) == anchor_frame:
                                    experiment_api._stream_kv_anchor.pop(run_id, None)
                        if status == 'applied' and rebase_plan['copies']:
                            kv_decode_anchor = resolved
                        if anchor_frame is not None:
                            print(f'[KVAnchor][{run_id}] dual fence stage={stage_index} '
                                  f'anchor={anchor_frame} status={status} resolved={resolved} '
                                  f'copies={rebase_plan["copies"] if rebase_plan else []}', flush=True)
                isolated_first_jpeg = (
                    stage_index == 0 and stage.frame_count == 1
                )
                if streaming_audio and stream_prompt_path and prompt_lookahead:
                    previous_text = prompt_hold.current
                    prefetched_prompt = prompt_reservation is not None
                    if prefetched_prompt:
                        reserved_index, selected, reserved_context, seen_mtime, event = prompt_reservation
                        if reserved_index != stage_index or self._stream_prefetch_index != stage_index:
                            raise RuntimeError('prompt reservation does not match prefetched step0')
                        from liveact_experiments.playback_rewind import assert_reserved_frames
                        assert_reserved_frames(selected, stage.frame_count)
                        prompt_hold = selected
                        static['context'] = reserved_context
                        last_prompt_mtime = seen_mtime
                        prompt_reservation = None
                    else:
                        prompt_hold, event, last_prompt_mtime = _preview_prompt(prompt_hold, last_prompt_mtime, stage.frame_count)
                        if prompt_hold.current != previous_text:
                            static['context'] = [_encode_prompt(prompt_hold.current)]
                    current_prompt_label = prompt_hold.current[:60]
                    if prompt_hold.current != previous_text:
                        print(f"[Generate][{run_id}] stage {stage_index} prompt -> {prompt_hold.current[:80]} "
                              f"(lookahead={prefetched_prompt} event={event})", flush=True)
                    from shot_runtime import boundary as shot_boundary
                    _warm_shot_prompts(prompt_hold)
                    shot_boundary(self, static, variant, params, prompt_hold, event,
                                  stage, stage_index, stream_prompt_path, shot_frames, decode_futures)
                    _publish_prompt_state(prompt_hold, stage, stage_index, event, prefetched_prompt)
                    stage_prompt_labels[stage_index] = current_prompt_label
                if (
                    streaming_audio
                    and stream_prompt_path
                    and not prompt_lookahead
                    and os.path.exists(stream_prompt_path)
                ):
                    try:
                        prompt_mtime = os.path.getmtime(stream_prompt_path)
                        # A prefetched step0 has already committed its context.
                        # Admit a new command only at an unprefetched boundary.
                        if (prompt_mtime > last_prompt_mtime
                                and self._stream_prefetch_index != stage_index):
                            raw_prompt = open(
                                stream_prompt_path, encoding='utf-8'
                            ).read().strip()
                            last_prompt_mtime = prompt_mtime
                            if raw_prompt.startswith('{'):
                                spec = json.loads(raw_prompt)
                                immediate = prompt_hold.set_spec(
                                    str(spec.get('prompt') or ''),
                                    spec.get('stages'),
                                    str(spec.get('after') or ''),
                                    spec.get('skip') or 0,
                                    phases=spec.get('phases'),
                                    command_id=str(spec.get('command_id') or ''),
                                    lock=spec.get('lock') or '', identity=spec.get('identity') or 'native',
                                    reference=spec.get('reference') or 'generated',
                                )
                                skip_n = max(0, int(spec.get('skip') or 0))
                            else:
                                immediate = prompt_hold.set_spec(raw_prompt)
                                skip_n = 0
                            if immediate:
                                static['context'] = [_encode_prompt(immediate)]
                                current_prompt_label = immediate[:60]
                            extra = ''
                            if immediate and prompt_hold.stages_left is not None:
                                extra = f" (for {prompt_hold.stages_left} stage(s))"
                            if skip_n:
                                extra = f" (skip {skip_n})" + extra
                            shown = (
                                prompt_hold.pending[0] if prompt_hold.pending
                                else immediate
                            )
                            if shown:
                                print(
                                    f"[Generate][{run_id}] stage {stage_index} prompt -> {shown[:80]}{extra}",
                                    flush=True,
                                )
                    except Exception as exc:
                        print(
                            f"[Generate][{run_id}] prompt refresh failed: {exc}",
                            flush=True,
                        )
                    from shot_runtime import is_prepared
                    prompt_hold.anchor_ready = is_prepared(static, prompt_hold.command_id)
                    changed, event = prompt_hold.advance()
                    if changed:
                        static['context'] = [_encode_prompt(changed)]
                        current_prompt_label = changed[:60]
                        if event == "revert":
                            tag = " (auto revert)"
                        elif event == "apply" and prompt_hold.stages_left is not None:
                            tag = f" (for {prompt_hold.stages_left + 1} stage(s))"
                        else:
                            tag = ""
                        print(
                            f"[Generate][{run_id}] stage {stage_index} prompt -> {changed[:80]}{tag}",
                            flush=True,
                        )
                    from shot_runtime import boundary as shot_boundary
                    _warm_shot_prompts(prompt_hold)
                    shot_boundary(self, static, variant, params, prompt_hold, event,
                                  stage, stage_index, stream_prompt_path, shot_frames, decode_futures)
                    if prompt_hold.command_id:
                        if prompt_hold.terminal and prompt_hold.terminal_end_index is None:
                            prompt_hold.terminal_end_index = int(stage.output_frames.end)
                        status = {
                            'command_id': prompt_hold.command_id,
                            'phase': prompt_hold.phase_index,
                            'latent_count': int(stage.latent_count),
                            'prompt_sha1': hashlib.sha1(prompt_hold.current.encode()).hexdigest(),
                            'terminal': prompt_hold.terminal,
                            'relocation_version': 1,
                            'relocation_status': getattr(prompt_hold, 'relocation_status',
                                'moving' if prompt_hold.lock or prompt_hold.identity else ''),
                            'stage_index': stage_index,
                            'first_index': int(stage.output_frames.start),
                            'end_index': prompt_hold.terminal_end_index or int(stage.output_frames.end),
                        }
                        status_path = Path(stream_prompt_path).with_name('stream_prompt_state.json')
                        status_tmp = status_path.with_suffix('.tmp')
                        status_tmp.write_text(json.dumps(status), encoding='utf-8')
                        status_tmp.replace(status_path)
                        if changed or not prompt_hold.terminal:
                            print(f"[ActionPlan][{run_id}] {json.dumps(status)}", flush=True)
                    stage_prompt_labels[stage_index] = current_prompt_label
                roi_mode = resolve_stage_roi_mode(
                    variant.roi_mode,
                    variant.stage_scope_policy,
                    stage_index,
                    roi_full_frame=bool(roi.full_frame),
                )
                if self.use_dist:
                    roi_model_kwargs = {}
                elif roi_mode == 'full':
                    roi_model_kwargs = {'roi_mode': 'full'}
                elif roi_mode == 'indexed':
                    if indexed_selection is None or indexed_selection.fallback:
                        raise RuntimeError(
                            'indexed stage reached without an active fail-closed selection'
                        )
                    roi_model_kwargs = {
                        'roi_mode': 'indexed',
                        'active_spatial_indices': static['indexed_spatial_indices'],
                        'full_grid_size': full_grid_size,
                    }
                else:
                    roi_model_kwargs = {
                        'roi_mode': roi_mode,
                        'roi_bounds': token_bounds,
                        'full_grid_size': full_grid_size,
                    }
                expected_stage_tokens = (
                    compact_tokens_per_latent
                    if roi_mode in {'kv', 'all', 'indexed'} else self.frame_len
                )
                if expected_stage_tokens != tokens_per_latent:
                    raise RuntimeError(
                        'stage spatial scope changed before its KV cache was migrated'
                    )
                if roi_mode == 'all':
                    ly0, lx0, ly1, lx1 = latent_bounds
                    spatial_shape = (ly1 - ly0, lx1 - lx0)
                else:
                    spatial_shape = (self.height // self.vae_stride[1], self.width // self.vae_stride[2])

                use_precomputed = (
                    stage_index == 0 and prepared is not None and self.stream_step0 is None
                )
                stage_latent_bounds = latent_bounds if roi_mode == 'all' else None
                latent = prepared['latent'].clone() if use_precomputed else self._initial_noise(
                    stage,
                    params.get('seed', self.args.seed),
                    spatial_shape,
                    latent_bounds=stage_latent_bounds,
                    initial_noise_field=static.get('initial_noise_field'),
                    flexible=flexible_plan,
                )
                noise_latent = latent
                y_stage = static['y'][:, :, y_latent_slice(stage)]
                model_masks = static['ref_target_masks']
                alpha_latent = static['alpha_latent']
                reference_latent, fixed_noise = self._stage_background_tensors(
                    static,
                    stage,
                    params.get('seed', self.args.seed),
                    spatial_shape,
                    latent_bounds=stage_latent_bounds,
                )
                reference_full_latent = reference_latent
                if roi_mode == 'all':
                    y_stage = y_stage[:, :, :, ly0:ly1, lx0:lx1]
                    model_masks = model_masks[:, ly0:ly1, lx0:lx1]
                    alpha_latent = alpha_latent[ly0:ly1, lx0:lx1]
                    reference_latent = crop_latent_roi(
                        reference_latent, (ly0, lx0, ly1, lx1)
                    )
                    if fixed_noise.shape[-2:] != reference_latent.shape[-2:]:
                        fixed_noise = crop_latent_roi(
                            fixed_noise, (ly0, lx0, ly1, lx1)
                        )
                early_latent = None
                early_step0_ms = 0.0
                self._kv_anchor_skip_compact = False
                verify_snap = None
                active_range_fp8 = bool(params.get('kv_active_range', True))
                step_kwargs = dict(
                    _fyp_phase_scope=(run_id, rewind_controller),
                    stage=stage, variant=variant, timesteps=timesteps,
                    tokens_per_latent=tokens_per_latent, static=static,
                    y_stage=y_stage, model_masks=model_masks, alpha_latent=alpha_latent,
                    reference_latent=reference_latent, fixed_noise=fixed_noise,
                    roi_model_kwargs=roi_model_kwargs,
                    first_frame_audio_kwargs=first_frame_audio_kwargs,
                    diagnostic_sink=diagnostic_sink, metrics=metrics,
                    stage_index=stage_index, active_range_fp8=active_range_fp8,
                )
                if rewind_main is not None and stage.role == 'steady':
                    retain, eligible = rewind_impl.journal_admission(prompt_hold, kv_decode_anchor,
                        os.getenv('LIVEACT_GESTURE_REWIND_HISTORY', '0') == '1')
                    if not retain:
                        rewind_main.clear()
                    else:
                        history = copy.copy(decode_history)
                        history.initialization = list(decode_history.initialization)
                        history.previous_steady = (decode_history.previous_steady.clone()
                            if decode_history.previous_steady is not None else None)
                        rewind_main.capture(rewind_impl.cache_view(self.kv_cache,
                            (0,) if self.stream_step0 is not None else ()), stage, tokens_per_latent,
                            dict(eligible=eligible, gesture_history=not eligible, plan=copy.deepcopy(plan), decode_history=history,
                                 kv_tracker=rewind_tracker_before, kv_latent_ring=dict(kv_latent_ring),
                                 kv_precompress_slots=dict(kv_precompress_slots),
                                 held_audio_embs=held_audio_embs, context=list(static['context']),
                                 prompt_hold=copy.deepcopy(prompt_hold),
                                 shot_revision=int(params.get('_shot_revision', 0)),
                                 shot_version=static.get('_shot_version', 0)))
                        metrics.add_timing('playback_rewind_journal_host', getattr(rewind_main,'last_capture_ms',0.))
                        metrics.set_counter('playback_rewind_journal_bytes',rewind_main.bytes)
                # Submit before waiting for this stage's audio: step 0 does not
                # read audio, so the auxiliary device computes it while the
                # stream window is still filling.
                if (self.stream_step0 is not None and streaming_audio
                        and 0 not in variant.audio_step_indices
                        and self._stream_prefetch_index != stage_index):
                    self.stream_step0.submit(
                        stage_index, stage, noise_latent, static['context'],
                        active_range_fp8=active_range_fp8,
                        shot_version=static.get('_shot_version', 0),
                    )
                if streaming_audio and not isolated_first_jpeg:
                    # LiveAct conditions generation on a complete overlapping
                    # audio window.  Partial-tail stages (K=1/2/4 and split
                    # init) only need the slots they write plus 6-frame right
                    # context; waiting for the full 53-frame window would
                    # block on audio that belongs to later stages.
                    from liveact_experiments.playback_rewind import required_stream_audio_frame
                    required_audio_sec = required_stream_audio_frame(
                        plan,stage_index,static['frame_num_init'],stream_stage1_audio_frames) / float(fps)
                    def _encode_stream_audio(waveform):
                        audio_ori = torch.from_numpy(waveform)[None]
                        audio_resampled, _ = resample_audio(
                            audio_ori, stream_audio_sr, fps
                        )
                        return get_embedding(
                            audio_resampled[0], self.wav2vec_feature_extractor,
                            self.stream_audio_encoder,
                            device=self.stream_audio_device or self.device,
                        )

                    if os.environ.get('LIVEACT_LISTEN_BUDGET', '0') == '1':
                        self._publish(run_id, 'audio_window', budget_protocol=1, rewind_wait_poll=True,
                                      index=stage_index,
                                      first_frame=int(stage.output_frames.start),
                                      end_frame=int(stage.output_frames.end),
                                      required_audio_sec=required_audio_sec)
                    wait_started = time.perf_counter()
                    rewound_while_waiting = False
                    wait_signature = None
                    wait_published_at = 0.
                    if rewind_controller is not None:
                        rewind_controller.head_wait = None
                    while True:
                        if rewind_controller is not None:
                            job = rewind_controller.take()
                            if job is not None:
                                job.audio_wait = 'initial'
                            if job is not None and getattr(job, 'head_only', False):
                                from liveact_experiments.head_audio import apply as apply_head_audio
                                apply_head_audio(job,rewind_controller,experiment_api,run_id,
                                    stage_index,stage,prompt_hold.current,self.stream_step0,
                                    decode_futures,stream_pcm_path,stream_audio_sr,float(fps),
                                    finite=prompt_hold.stages_left is not None or bool(prompt_hold.pending) or bool(prompt_hold.lock))
                                wait_signature = None
                                continue
                            if job is not None and apply_playback_rewind(job):
                                rewound_while_waiting = True
                                break
                        snapshot = try_stream_audio_features(
                            experiment_api, run_id, stream_features, stream_pcm_path,
                            stream_done_path, stream_audio_sr, required_audio_sec,
                            _encode_stream_audio,
                        )
                        if snapshot is not None:
                            if rewind_controller is not None:
                                rewind_controller.head_wait = None
                            audio_embedding = snapshot.embedding
                            available_sec = snapshot.available_sec
                            stream_finished = snapshot.finished
                            audio_bytes_ready_at = encode_started = snapshot.ready_at
                            service_started = snapshot.ready_at
                            metrics.add_timing('stream_audio_buffered_sec',
                                              max(0.0, available_sec - required_audio_sec))
                            metrics.add_timing('stream_audio_available_sec', available_sec)
                            metrics.add_timing('stream_audio_required_sec', required_audio_sec)
                            if stream_finished:
                                metrics.set_counter('stream_audio_tail_shortfall_sec',
                                                    max(0.0, required_audio_sec - available_sec))
                            break
                        if is_run_cancelled(run_id):
                            raise RunCancelled(f"run cancelled while waiting for stage {stage_index} audio")
                        if os.environ.get('LIVEACT_LISTEN_BUDGET', '0') == '1':
                            from liveact_experiments.listen_state import pcm_wait_state
                            state = pcm_wait_state(stage_index, self.stream_step0, decode_futures,
                                                   getattr(experiment_api, '_last_frame_future', None))
                            if rewind_controller is not None:
                                rewind_controller.head_wait = dict(state,index=stage_index,
                                    first_frame=int(stage.output_frames.start),end_frame=int(stage.output_frames.end),
                                    required_audio_sec=required_audio_sec,prompt=prompt_hold.current,
                                    finite=prompt_hold.stages_left is not None or bool(prompt_hold.pending) or bool(prompt_hold.lock),
                                    generation=rewind_controller.generation,observed=time.monotonic())
                            signature = tuple(state.values())
                            if signature != wait_signature or time.perf_counter()-wait_published_at >= .2:
                                self._publish(run_id, 'audio_window', budget_protocol=1,
                                              rewind_wait_poll=rewind_controller is not None,
                                              index=stage_index,
                                              first_frame=int(stage.output_frames.start),
                                              end_frame=int(stage.output_frames.end),
                                              required_audio_sec=required_audio_sec, **state)
                                wait_signature = signature
                                wait_published_at = time.perf_counter()
                        # Step 0 does not read this chunk's audio. Run it while
                        # the window is still filling; step 1 still waits.
                        if (
                            early_latent is None
                            and 0 not in variant.audio_step_indices
                            and not use_precomputed
                            and self.stream_step0 is None
                        ):
                            if (
                                os.environ.get('LIVEACT_VERIFY_EARLY_STEP') == '1'
                                and not early_step_audio_checked
                            ):
                                verify_snap = snapshot_kv_prefix(self.kv_cache[0])
                            latent, early_step0_ms = self._denoise_one_step(
                                step_index=0, latent=noise_latent,
                                audio=held_audio_embs, record=verify_snap is None,
                                **step_kwargs,
                            )
                            early_latent = latent
                            metrics.add_timing('early_step0', early_step0_ms)
                            trace_source_timing(
                                'denoise_step_complete', run_id=run_id,
                                stage_index=stage_index,
                                first_index=int(stage.output_frames.start),
                                last_index=int(stage.output_frames.end) - 1,
                                fps=fps, step_index=0,
                                elapsed_ms=round(early_step0_ms, 3),
                                dynamo_unique_graphs=_dynamo_unique_graph_count(),
                            )
                            print(
                                f"[Generate][{run_id}] stage {stage_index} "
                                f"early step0 {early_step0_ms:.0f} ms during audio wait",
                                flush=True,
                            )
                        else:
                            time.sleep(0.01)
                    if stream_finished:
                        stage_count = stage_count_for_audio(plan, available_sec, fps)
                        if stage_index >= stage_count:
                            break
                    if rewound_while_waiting:
                        continue
                    metrics.add_timing(
                        'stream_audio_encode',
                        (time.perf_counter() - encode_started) * 1000,
                    )
                    metrics.add_timing(
                        'stream_audio_wait',
                        max(0.0, (time.perf_counter() - wait_started) * 1000 - early_step0_ms),
                    )
                    trace_source_timing(
                        'audio_available', run_id=run_id, stage_index=stage_index,
                        first_index=int(stage.output_frames.start),
                        last_index=int(stage.output_frames.end) - 1, fps=fps,
                        required_audio_sec=required_audio_sec,
                        available_audio_sec=available_sec,
                        stream_finished=stream_finished,
                        wait_ms=round((time.perf_counter() - wait_started) * 1000, 3),
                        pcm_wait_ms=round((audio_bytes_ready_at - wait_started) * 1000, 3),
                        audio_encode_ms=round((time.perf_counter() - encode_started) * 1000, 3),
                        audio_incremental=stream_features.incremental,
                        audio_encode_window_sec=stream_features.last_encode_samples / stream_audio_sr,
                        audio_stale_snapshots=stream_features.stale_snapshots,
                        silence_cache_hits=stream_features.silence_hits,
                    )
                    audio_duration = available_sec
                    if os.environ.get('LIVEACT_LISTEN_BUDGET', '0') == '1':
                        self._publish(run_id, 'audio_window', budget_protocol=1, rewind_wait_poll=True,
                                      index=stage_index, ready=True,
                                      first_frame=int(stage.output_frames.start),
                                      end_frame=int(stage.output_frames.end),
                                      required_audio_sec=required_audio_sec)
                if self.stream_step0 is not None and early_latent is None:
                    self._stream_prefetch_index = None
                    noise_pred, step0_wait_ms, step0_compute_ms = self.stream_step0.take(
                        stage_index, self.device,
                    )
                    if (os.environ.get('LIVEACT_STREAM_STEP0_VERIFY') == '1'
                            and stage_index == 0):
                        # GPU0's step-0 cache is unused in this mode, so it can
                        # hold the serial reference for a one-off parity check.
                        reference_write = stage.cache_write_tokens(tokens_per_latent)
                        self._configure_cache_stage(
                            0, stage, tokens_per_latent,
                            active_range_fp8=active_range_fp8,
                        )
                        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                            reference_pred = self.wan_i2v_model(
                                [noise_latent], t=timesteps[0],
                                kv_cache=self.kv_cache[0], skip_audio=True,
                                context=static['context'],
                                clip_fea=static['clip_context'],
                                ref_target_masks=model_masks, audio=None,
                                y=y_stage, start_idx=reference_write.start,
                                end_idx=reference_write.end,
                                update_cache=stage.compress_before,
                                roi_mode='full',
                                temporal_start=stage.cache_write_latents.start,
                            )[0]
                        max_abs = float((reference_pred - noise_pred).abs().max().item())
                        metrics.metadata['stream_step0_max_abs'] = max_abs
                        print(
                            f"[Generate][{run_id}] stream step0 parity max_abs {max_abs:.3e}",
                            flush=True,
                        )
                    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                        dt = (timesteps[0] - timesteps[1]) / 1000
                        background_kwargs = {}
                        if variant.background_lock:
                            background_kwargs = {
                                'alpha': alpha_latent[None, None].to(noise_latent.dtype),
                                'reference_latent': reference_latent,
                                'fixed_noise': fixed_noise,
                                'next_timestep': float(timesteps[1].item()),
                            }
                        early_latent = advance_denoise_step(
                            noise_latent, noise_pred, dt[0], **background_kwargs
                        )
                    early_step0_ms = step0_compute_ms
                    metrics.add_timing('stream_step0_wait', step0_wait_ms)
                    metrics.add_timing('stream_step0_compute', step0_compute_ms)
                    print(
                        f"[Generate][{run_id}] stage {stage_index} stream step0 "
                        f"wait {step0_wait_ms:.0f} ms compute {step0_compute_ms:.0f} ms",
                        flush=True,
                    )
                    # Step 0 of the next stage is audio-independent: hand it to
                    # the auxiliary device now so it overlaps this stage's step 1
                    # and decode.  A pending prompt change falls back to a
                    # same-stage submit, keeping prompt semantics exact.
                    if not prompt_lookahead and not prompt_hold.changes_next_stage():
                        self._stream_prefetch_next(
                            stage_index + 1, plan, static, params, flexible_plan,
                            spatial_shape, latent_bounds,
                            stream_prompt_path, last_prompt_mtime,
                            kv_tracker=kv_tracker,
                        )
                if (self.stream_step0 is not None and streaming_audio and prompt_lookahead):
                    # Reserve the entire next admission, including its T5 context.
                    # Do not mutate this stage's context or advance its counters.
                    from liveact_experiments.playback_rewind import replenish_supported_cadence
                    replenish_supported_cadence(plan, stage_index + 1)
                    next_frame_count = plan.preview_stage(stage_index + 1).frame_count
                    selected, next_event, next_mtime = _preview_prompt(prompt_hold, last_prompt_mtime, next_frame_count)
                    next_context = static['context']
                    if selected.current != prompt_hold.current:
                        next_context = [_encode_prompt(selected.current)]
                    next_static = static
                    if next_event == "lock":
                        # Queue the reference fence only after stage/noise validation.
                        next_static = {**static, '_shot_prefetch_hold': selected}
                    submitted = self._stream_prefetch_next(
                        stage_index + 1, plan, next_static, params, flexible_plan,
                        spatial_shape, latent_bounds, stream_prompt_path, next_mtime,
                        next_context=next_context, kv_tracker=kv_tracker,
                    )
                    if submitted:
                        from liveact_experiments.playback_rewind import assert_reserved_frames
                        assert_reserved_frames(selected, plan.stage(stage_index + 1).frame_count)
                        prompt_reservation = (stage_index + 1, selected, next_context, next_mtime, next_event)
                        if selected.current != prompt_hold.current:
                            print(f"[PromptLookahead][{run_id}] "
                                  f"stage={stage_index + 1} command={selected.command_id} "
                                  f"phase={selected.phase_index} "
                                  f"sha1={hashlib.sha1(selected.current.encode()).hexdigest()}", flush=True)
                audio_start = audio_window_start(plan, stage_index)
                audio_embs = get_audio_emb(
                    audio_embedding, audio_start, audio_start + static['frame_num_init'], self.device
                )
                if verify_snap is not None:
                    restore_kv_prefix(self.kv_cache[0], verify_snap)
                    latent_with_audio, _ = self._denoise_one_step(
                        step_index=0, latent=noise_latent, audio=audio_embs, **step_kwargs,
                    )
                    max_abs = float((early_latent - latent_with_audio).abs().max().item())
                    metrics.metadata['early_step0_max_abs'] = max_abs
                    early_step_audio_checked = True
                    print(
                        f"[Generate][{run_id}] early step0 audio-none vs audio-tensor "
                        f"max_abs {max_abs:.3e}",
                        flush=True,
                    )
                    latent = latent_with_audio
                elif early_latent is not None:
                    latent = early_latent
                online_start = 1 if early_latent is not None else (
                    variant.precompute_steps if use_precomputed else 0
                )
                if hasattr(self, '_speed_anchor') and stage_index < 6:
                    print('REF2_STAGE ' + json.dumps(dict(run_id=run_id, stage=stage_index,
                        latents=stage.latent_count, enabled=stage.role == 'steady', references=2)), flush=True)
                audio_committed = False
                rewound_in_resync = False
                for step_index in range(online_start, variant.denoise_steps):
                    if (
                        streaming_audio and not isolated_first_jpeg
                        and step_index in variant.audio_step_indices
                        and not audio_committed
                    ):
                        # Step 0 ignores audio. If a speech splice rewound the
                        # silence already sampled, wait for the new PCM and
                        # run the audio step on that instead of the next stage.
                        resync_started = time.perf_counter()
                        resynced = False
                        while True:
                            if rewind_controller is not None:
                                job = rewind_controller.take()
                                if job is not None:
                                    job.audio_wait = 'resync'
                                if job is not None and apply_playback_rewind(job):
                                    rewound_in_resync = True
                                    break
                            with experiment_api._stream_audio_lock:
                                pending = run_id in experiment_api._stream_rewind_bytes
                                if not pending:
                                    experiment_api._stream_consumed_until[run_id] = max(
                                        experiment_api._stream_consumed_until.get(run_id, 0.0),
                                        stage.output_frames.end / float(fps),
                                    )
                                    break
                            snapshot = try_stream_audio_features(
                                experiment_api, run_id, stream_features, stream_pcm_path,
                                stream_done_path, stream_audio_sr, required_audio_sec,
                                _encode_stream_audio,
                                claim_until=stage.output_frames.end / float(fps),
                            )
                            if snapshot is not None:
                                audio_embedding = snapshot.embedding
                                available_sec = snapshot.available_sec
                                resynced = True
                                break
                            if is_run_cancelled(run_id):
                                raise RunCancelled(
                                    f"run cancelled while resyncing stage {stage_index} audio"
                                )
                            time.sleep(0.01)
                        if rewound_in_resync:
                            break
                        if resynced:
                            audio_embs = get_audio_emb(
                                audio_embedding, audio_start,
                                audio_start + static['frame_num_init'],
                                self.device,
                            )
                            print(
                                f"[Generate][{run_id}] stage {stage_index} "
                                f"audio resync "
                                f"{(time.perf_counter() - resync_started) * 1000:.0f} ms",
                                flush=True,
                            )
                        # Consume a pending KV anchor on the first audio
                        # step after begin_turn, whether or not a splice
                        # forced a resync: in the stream-step0 shape the
                        # plain path (no rewind pending) is the common one.
                        if kv_tracker is not None and self.stream_step0 is None:
                            anchor_frame = experiment_api._stream_kv_anchor.get(run_id)
                            if anchor_frame is not None:
                                anchor_latent = kv_latent_for_frame(
                                    anchor_frame, plan.temporal_stride)
                                # The main cache folds at its step-1 forward,
                                # after this point. A compressing stage writes
                                # the pair where that fold moves it behind the
                                # write slot. The window is the raw tail, so a
                                # 4-latent burst does not demand latents that
                                # compression has already summarised.
                                resolved, rebase_plan = kv_plan_for_anchor(
                                    kv_tracker, anchor_latent, stage,
                                    precompress=bool(
                                        stage.compress_before
                                        and self.stream_step0 is not None),
                                    pre_slots=kv_precompress_slots,
                                )
                                if rebase_plan is None:
                                    experiment_api._stream_kv_anchor.pop(run_id, None)
                                    print(
                                        f"[KVAnchor][{run_id}] stage {stage_index} "
                                        f"anchor latent {anchor_latent} not resident; "
                                        "keeping generated history", flush=True)
                                elif not kv_copies_preserve_compression(
                                        rebase_plan["copies"], stage.compress_before):
                                    # Leave the anchor pending. Copying into
                                    # the summary source band mixes it with
                                    # unrebased neighbors on the next fold.
                                    print(
                                        f"[KVAnchor][{run_id}] stage {stage_index} "
                                        f"anchor_frame={anchor_frame} "
                                        f"defer copies={rebase_plan['copies']} "
                                        f"compress={stage.compress_before}",
                                        flush=True)
                                else:
                                    experiment_api._stream_kv_anchor.pop(run_id, None)
                                    updated = kv_apply_rebase(
                                        self.kv_cache, rebase_plan["copies"],
                                        tokens_per_latent)
                                    if rebase_plan["copies"]:
                                        kv_tracker.commit_rebase(rebase_plan, stage)
                                        kv_decode_anchor = resolved
                                        if early_latent is not None:
                                            # Step 0 already ran on the
                                            # pre-rebase cache. Recompute it
                                            # so this frame's latent matches
                                            # the tail attention will read.
                                            # A compressing stage folds during
                                            # this pass; the audio step must
                                            # not fold the same cache again.
                                            latent, recompute_ms = self._denoise_one_step(
                                                step_index=0, latent=noise_latent,
                                                audio=audio_embs, record=False,
                                                **step_kwargs)
                                            if stage.compress_before:
                                                self._kv_anchor_skip_compact = True
                                            print(
                                                f"[KVAnchor][{run_id}] stage {stage_index} "
                                                f"recomputed step0 {recompute_ms:.0f} ms",
                                                flush=True)
                                    print(
                                        f"[KVAnchor][{run_id}] stage {stage_index} "
                                        f"anchor_frame={anchor_frame} "
                                        f"anchor_latent={anchor_latent} "
                                        f"resolved_latent={resolved} "
                                        f"copies={rebase_plan['copies']} "
                                        f"layers={updated}", flush=True)
                        audio_committed = True
                    if step0_session is not None and step_index == 0:
                        latent, step_elapsed_ms, producer_ms = step0_session.get(stage_index, self.device)
                        metrics.record_wan_step(0, step_elapsed_ms)
                        metrics.add_timing(f'wan_stage_{stage_index}_step_0', step_elapsed_ms)
                        metrics.add_timing('pipeline_step0_compute', producer_ms)
                        metrics.add_timing('pipeline_step0_wait', step_elapsed_ms)
                    else:
                        latent, step_elapsed_ms = self._denoise_one_step(
                            step_index=step_index, latent=latent, audio=audio_embs, **step_kwargs,
                        )
                    trace_source_timing(
                        'denoise_step_complete', run_id=run_id,
                        stage_index=stage_index,
                        first_index=int(stage.output_frames.start),
                        last_index=int(stage.output_frames.end) - 1,
                        fps=fps, step_index=step_index,
                        elapsed_ms=round(step_elapsed_ms, 3),
                        dynamo_unique_graphs=_dynamo_unique_graph_count(),
                    )
                if rewound_in_resync:
                    continue
                held_audio_embs = audio_embs
                trace_source_timing(
                    'denoise_complete', run_id=run_id, stage_index=stage_index,
                    first_index=int(stage.output_frames.start),
                    last_index=int(stage.output_frames.end) - 1, fps=fps,
                )

                if roi_mode == 'all':
                    latent_for_decode = scatter_latent_roi(
                        reference_full_latent, latent, (ly0, lx0, ly1, lx1)
                    )
                else:
                    latent_for_decode = latent
                if kv_tracker is not None:
                    for offset in range(stage.latent_count):
                        kv_latent_ring[stage.generated_latents.start + offset] = (
                            latent_for_decode[:, offset:offset + 1].clone()
                        )
                    while len(kv_latent_ring) > 32:
                        kv_latent_ring.pop(min(kv_latent_ring))
                    if kv_decode_anchor is not None:
                        context = [
                            kv_latent_ring.get(kv_decode_anchor - 2 + index)
                            for index in range(3)
                        ]
                        if all(item is not None for item in context):
                            decode_history.previous_steady = torch.concat(
                                context, dim=1)
                        kv_decode_anchor = None
                if pipeline_decode:
                    decode_input, drop_frames = decode_history.decode_input(
                        stage, latent_for_decode, torch.concat
                    )
                    _fyp_trace = _fyp_decode_trace(run_id, getattr(rewind_controller, 'generation', None), stage_index, stage, self.stream_step0, stream_archive)
                    if _fyp_trace is not None and os.environ.get('LIVEACT_COLOUR_PHASE_TRACE', '0') == '1':
                        _fyp_trace['rank'] = self.rank
                    _fyp_decode_mark(_fyp_trace, 'submitted_before_original_gate_set')
                    # Keep the step-0 producer off the decode device while the
                    # decoder owns it.
                    if self.stream_step0 is not None:
                        self.stream_step0.decode_busy.set()
                    future = decode_executor.submit(
                        decode_and_emit,
                        stage_index,
                        stage,
                        stage_started,
                        decode_input,
                        drop_frames,
                        int(params.get('_shot_revision', 0)),
                        static['cond_image'],
                        service_started,
                        early_step0_ms if self.stream_step0 is not None else None,
                        _fyp_trace=_fyp_trace,
                    )
                    if self.stream_step0 is not None:
                        future.add_done_callback(
                            lambda _future: self.stream_step0.decode_busy.clear()
                        )
                    future.add_done_callback(lambda _future, _trace=_fyp_trace: _fyp_decode_finish(_future, _trace))
                    decode_futures.append(future)
                    # Main-model scratch capture is serialized here between
                    # forwards, while the independent decoder can emit this
                    # chunk and step0 can work on the other model/device.
                    from shot_runtime import prepare_ahead as shot_prepare_ahead
                    shot_prepare_ahead(self, static, variant, params, prompt_hold,
                                       stage_index + 1, shot_frames)
                    if stage_index == len(plan.initialization_latents) - 1:
                        prefix_ends = [
                            plan.stage(index).output_frames.end
                            for index in range(len(plan.initialization_latents))
                        ]
                        metrics.metadata['boundary_check_frames'] = sorted(
                            {
                                0,
                                *prefix_ends,
                                *(max(value - 1, 0) for value in prefix_ends),
                            }
                        )
                    continue
                decode_input, drop_frames = decode_history.decode_input(
                    stage, latent_for_decode, torch.concat
                )
                torch.cuda.synchronize(self.device)
                vae_started = time.perf_counter()
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    videos = self.vae.decode(decode_input)
                    if drop_frames:
                        videos = videos[:, :, drop_frames:]
                    if variant.background_lock:
                        reference_rgb = static['cond_image'].expand(-1, -1, videos.shape[2], -1, -1)
                        alpha_rgb = static['alpha_rgb'].expand(-1, 1, videos.shape[2], -1, -1)
                        videos = composite_rgb(videos, reference_rgb, alpha_rgb.to(videos.dtype))
                if int(videos.shape[2]) != stage.frame_count:
                    raise RuntimeError(
                        f'VAE emitted {videos.shape[2]} frames for stage {stage_index}; '
                        f'chunk plan requires {stage.frame_count}'
                    )
                torch.cuda.synchronize(self.device)
                vae_elapsed_ms = (time.perf_counter() - vae_started) * 1000
                metrics.add_timing('vae_decode', vae_elapsed_ms)
                metrics.add_timing(f'vae_stage_{stage_index}', vae_elapsed_ms)

                if self.rank == 0:
                    if not first_frame_emitted:
                        jpeg_metrics = self._write_first_frame(videos, first_frame_path)
                        metrics.add_timing('device_to_host', jpeg_metrics['device_to_host_ms'])
                        metrics.add_timing('jpeg_encode', jpeg_metrics['jpeg_encode_ms'])
                        emit_epoch_ms = time.time_ns() / 1_000_000
                        server_ttff_ms = (time.perf_counter() - run_started) * 1000
                        metrics.add_timing('server_emit', server_ttff_ms)
                        metrics.metadata['server_emit_epoch_ms'] = emit_epoch_ms
                        self._publish(
                            run_id,
                            'first_frame',
                            url=f'/api/runs/{run_id}/first-frame.jpg',
                            fallback_url=f'/api/runs/{run_id}/first-frame.jpg',
                            preferred_transport='sse_inline_base64',
                            inline_jpeg_base64=jpeg_metrics['inline_jpeg_base64'],
                            inline_jpeg_encoding=jpeg_metrics['inline_jpeg_encoding'],
                            inline_jpeg_mime_type=jpeg_metrics['inline_jpeg_mime_type'],
                            inline_jpeg_bytes=jpeg_metrics['inline_jpeg_bytes'],
                            server_emit_epoch_ms=emit_epoch_ms,
                            server_ttff_ms=server_ttff_ms,
                            jpeg_bytes=jpeg_metrics['jpeg_bytes'],
                        )
                        first_frame_emitted = True
                    d2h_started = time.perf_counter()
                    rgb = self._tensor_to_rgb_u8(videos)
                    remember_frame(shot_frames, stage_index, rgb[-1].clone())
                    metrics.add_timing('device_to_host_chunk', (time.perf_counter() - d2h_started) * 1000)
                    if os.environ.get('LIVEACT_E2E_EXPORT_RGB_CHUNKS', '0') == '1':
                        chunk_root = os.path.join(artifact_dir, 'stage1-rgb-chunks')
                        os.makedirs(chunk_root, exist_ok=True)
                        controller = experiment_api._playback_rewinds.get(run_id) if experiment_api else None
                        if controller is not None:
                            chunk_root = os.path.join(chunk_root, f'revision-{controller.generation}')
                            os.makedirs(chunk_root, exist_ok=True)
                        chunk_name = f'chunk_{stage_index:02d}'
                        rgb_path = os.path.join(chunk_root, chunk_name + '.rgb')
                        rgb_partial = rgb_path + '.partial'
                        with open(rgb_partial, 'wb') as stream:
                            stream.write(rgb.numpy().tobytes())
                        os.replace(rgb_partial, rgb_path)
                        metadata_path = os.path.join(chunk_root, chunk_name + '.json')
                        metadata_partial = metadata_path + '.partial'
                        with open(metadata_partial, 'w', encoding='utf-8') as stream:
                            json.dump(
                                {
                                    'stage_index': stage_index,
                                    'role': stage.role,
                                    'frames': int(rgb.shape[0]),
                                    'height': int(rgb.shape[1]),
                                    'width': int(rgb.shape[2]),
                                    'ready_epoch_ns': time.time_ns(),
                                },
                                stream,
                                sort_keys=True,
                            )
                        os.replace(metadata_partial, metadata_path)
                    trace_source_timing(
                        'frames_ready', run_id=run_id, stage_index=stage_index,
                        first_index=int(stage.output_frames.start),
                        last_index=int(stage.output_frames.end) - 1,
                        fps=fps, frame_part='whole',
                    )
                    self._publish_frames(run_id, rgb, stage, fps, stage_index=stage_index)
                    write_video(hls_process, rgb)
                    write_video(save_process, rgb)
                    hls_ready = os.path.isfile(os.path.join(task_hls_dir, M3U8_NAME))
                    chunk_ms = (time.perf_counter() - stage_started) * 1000
                    metrics.add_timing('stage_elapsed', chunk_ms)
                    metrics.add_timing(f'stage_elapsed_{stage_index}', chunk_ms)
                    if os.environ.get('LIVEACT_STAGE_TIMING') == '1':
                        def _last(name):
                            values = metrics.timings_ms.get(name)
                            return values[-1] if values else 0.0
                        print(
                            f'[StageTiming] stage={stage_index} '
                            f'latents={stage.latent_count} role={stage.role} '
                            f'elapsed={chunk_ms:.0f} '
                            f'wait={_last("stream_audio_wait"):.0f} '
                            f'encode={_last("stream_audio_encode"):.0f} '
                            f'step1={_last(f"wan_stage_{stage_index}_step_1"):.0f} '
                            f'vae={_last("vae_decode"):.0f} '
                            f'jpeg={_last("jpeg_encode"):.0f} '
                            f'avail={_last("stream_audio_available_sec"):.2f} '
                            f'need={_last("stream_audio_required_sec"):.2f} '
                            f'slack={_last("stream_audio_buffered_sec"):.2f}',
                            flush=True,
                        )
                    if stage_index == len(plan.initialization_latents) - 1:
                        metrics.add_timing(
                            'bootstrap_complete',
                            (time.perf_counter() - run_started) * 1000,
                        )
                    if stage.role == 'steady':
                        metrics.add_timing('steady_chunk', chunk_ms)
                    self._publish(
                        run_id,
                        'chunk',
                        index=stage_index,
                        role=stage.role,
                        frames=stage.frame_count,
                        latent_count=stage.latent_count,
                        generated_latents=stage.generated_latents.to_dict(),
                        cache_write_latents=stage.cache_write_latents.to_dict(),
                        compress_before=stage.compress_before,
                        denoise_steps=variant.denoise_steps - (variant.precompute_steps if stage_index == 0 and prepared is not None else 0),
                        elapsed_ms=chunk_ms,
                        budget_protocol=1 if service_started is not None else 0,
                        service_ms=(time.perf_counter()-service_started)*1000 if service_started is not None else None,
                        service_frames=stage.frame_count,
                        step0_ms=early_step0_ms if self.stream_step0 is not None else None,
                        hls_ready=hls_ready,
                    )
                    if stage_index == first_audio_segment_stage and not audio_segment_announced:
                        audio_segment_epoch_ms = time.time_ns() / 1_000_000
                        audio_segment_ready_ms = (time.perf_counter() - run_started) * 1000
                        metrics.add_timing(
                            'audio_sensitive_segment_ready', audio_segment_ready_ms
                        )
                        is_usable_continuous_segment = (
                            stage_index == first_usable_segment_stage
                        )
                        audio_claim_scope = (
                            'first_usable_continuous_audio_conditioned_segment'
                            if is_usable_continuous_segment
                            else 'first_audio_conditioned_subchunk'
                        )
                        metrics.metadata['audio_sensitive_segment'] = {
                            'stage_index': stage_index,
                            'frames': stage.frame_count,
                            'server_epoch_ms': audio_segment_epoch_ms,
                            'first_frame_excluded': plan.stage(0).frame_count == 1,
                            'claim_scope': audio_claim_scope,
                            'usable_continuous_segment': is_usable_continuous_segment,
                        }
                        self._publish(
                            run_id,
                            'audio_sensitive_segment_ready',
                            stage_index=stage_index,
                            frames=stage.frame_count,
                            server_epoch_ms=audio_segment_epoch_ms,
                            elapsed_ms=audio_segment_ready_ms,
                            first_frame_excluded=plan.stage(0).frame_count == 1,
                            claim_scope=audio_claim_scope,
                            usable_continuous_segment=is_usable_continuous_segment,
                            message=(
                                '首个连续音频条件片段已写入；1-latent 首帧不计作音频响应'
                                if plan.stage(0).frame_count == 1
                                else '首个连续音频条件片段已写入'
                            ),
                        )
                        audio_segment_announced = True
                    if stage_index == first_usable_segment_stage and not usable_segment_announced:
                        usable_segment_epoch_ms = time.time_ns() / 1_000_000
                        usable_segment_ready_ms = (time.perf_counter() - run_started) * 1000
                        metrics.add_timing(
                            'usable_continuous_segment_ready', usable_segment_ready_ms
                        )
                        metrics.metadata['usable_continuous_segment'] = {
                            'stage_index': stage_index,
                            'cumulative_frames': stage.output_frames.end,
                            'server_epoch_ms': usable_segment_epoch_ms,
                            'claim_scope': 'complete_21_frame_bootstrap_span' if not flexible_plan else 'covers_native_bootstrap_span',
                        }
                        self._publish(
                            run_id,
                            'usable_continuous_segment_ready',
                            stage_index=stage_index,
                            cumulative_frames=stage.output_frames.end,
                            server_epoch_ms=usable_segment_epoch_ms,
                            elapsed_ms=usable_segment_ready_ms,
                            claim_scope='complete_21_frame_bootstrap_span' if not flexible_plan else 'covers_native_bootstrap_span',
                            message=(f'已写入 {stage.output_frames.end} 帧，覆盖原生起步片段' if flexible_plan else '首个完整 21 帧连续音画片段已写入'),
                        )
                        usable_segment_announced = True
                    if hls_ready and not hls_announced:
                        self._publish(
                            run_id,
                            'hls_ready',
                            url=f'/stream/{run_id}/{M3U8_NAME}',
                        )
                        hls_announced = True
                if transition_after_stage0 and stage_index == 0:
                    torch.cuda.synchronize(self.device)
                    transition_started = time.perf_counter()
                    full_frame_cache = self.kv_cache
                    if tokens_per_latent != self.frame_len:
                        raise RuntimeError(
                            'stage-0 cache transition requires a full-frame source cache'
                        )
                    compact_cache = self._select_kv_cache(
                        post_stage0_tokens_per_latent
                    )
                    if compact_cache is full_frame_cache:
                        raise RuntimeError(
                            'stage-0 cache transition did not select a distinct compact cache'
                        )
                    self._reset_kv_cache()
                    transition_diagnostics = []
                    for step_index in range(variant.denoise_steps):
                        if post_stage0_roi_mode == 'indexed':
                            transition_diagnostics.append(
                                compact_full_frame_kv_prefix_indexed(
                                    full_frame_cache[step_index],
                                    compact_cache[step_index],
                                    full_grid_size=full_grid_size,
                                    spatial_indices=indexed_selection.spatial_indices,
                                    valid_latents=1,
                                )
                            )
                        else:
                            transition_diagnostics.append(
                                compact_full_frame_kv_prefix(
                                    full_frame_cache[step_index],
                                    compact_cache[step_index],
                                    full_grid_size=full_grid_size,
                                    roi_bounds=token_bounds,
                                    valid_latents=1,
                                )
                            )
                    torch.cuda.synchronize(self.device)
                    transition_ms = (
                        time.perf_counter() - transition_started
                    ) * 1000
                    metrics.add_timing('stage0_cache_transition', transition_ms)
                    metrics.set_counter(
                        'cache_transition_removed_tokens_per_latent',
                        self.frame_len - post_stage0_tokens_per_latent,
                    )
                    metrics.set_counter(
                        'cache_transition_background_kv_tokens_retained', 0
                    )
                    metrics.metadata['stage_scope_execution'].update({
                        'transition_ms': transition_ms,
                        'denoise_step_migrations': transition_diagnostics,
                    })
                    tokens_per_latent = post_stage0_tokens_per_latent
                    self._record_kv_storage_metrics(metrics)
                if stage_index == len(plan.initialization_latents) - 1:
                    prefix_ends = [
                        plan.stage(index).output_frames.end
                        for index in range(len(plan.initialization_latents))
                    ]
                    metrics.metadata['boundary_check_frames'] = sorted(
                        {0, *prefix_ends, *(max(value - 1, 0) for value in prefix_ends)}
                    )

            if pipeline_decode:
                for future in decode_futures:
                    future.result()
                decode_executor.shutdown(wait=True)
                decode_executor = None

            if hls_audio_thread is not None:
                hls_audio_thread.join(timeout=10)
                if hls_audio_thread.is_alive():
                    raise RuntimeError('timed out while muxing streaming audio into HLS')
                if hls_audio_errors:
                    raise RuntimeError(
                        f'failed to mux streaming audio into HLS: {hls_audio_errors[0]}'
                    )

            if self.rank == 0:
                close_process(hls_process)
                close_process(save_process)
                if streaming_audio:
                    with open(stream_pcm_path, 'rb') as stream:
                        final_pcm_bytes = stream.read()
                    final_pcm = np.frombuffer(
                        final_pcm_bytes, dtype=np.int16
                    ).copy()
                    if final_pcm.size == 0:
                        raise RuntimeError('streaming run finished without PCM audio')
                    final_audio_tensor = torch.from_numpy(
                        final_pcm.astype(np.float32) / 32768.0
                    )[None]
                    torchaudio.save(
                        params['audio_path'], final_audio_tensor, stream_audio_sr,
                        encoding='PCM_S', bits_per_sample=16,
                    )
                    audio_duration = final_pcm.size / float(stream_audio_sr)
                    final_duration_args = ffmpeg_audio_duration_limit_args(
                        audio_duration
                    )
                    if stream_archive:
                        subprocess.run(
                            [
                                'ffmpeg', '-y', '-loglevel', 'warning',
                                '-i', stream_silent_video_path,
                                '-i', params['audio_path'],
                                '-map', '0:v:0', '-map', '1:a:0',
                                '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
                                '-af', 'aresample=async=1:first_pts=0',
                                *final_duration_args, '-shortest',
                                '-movflags', '+faststart', final_video_path,
                            ],
                            check=True,
                        )
                        try:
                            os.remove(stream_silent_video_path)
                        except OSError:
                            pass
                    metrics.metadata['audio_playback_contract'][
                        'final_mp4_duration_limit_seconds'
                    ] = audio_duration
                final_video_media = (
                    validate_final_mp4_audio(final_video_path) if stream_archive else None
                )
                metrics.metadata['final_video_media'] = final_video_media
                finalize_diagnostics()
                metrics.set_counter('peak_vram_bytes', torch.cuda.max_memory_allocated(self.device))
                driver_lines = subprocess.run(
                    ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                    check=False,
                    capture_output=True,
                    text=True,
                ).stdout.splitlines()
                metrics.metadata.update({
                    'gpu': torch.cuda.get_device_name(self.device),
                    'torch': torch.__version__,
                    'cuda': torch.version.cuda,
                    'driver': driver_lines[0].strip() if driver_lines else None,
                    'world_size': self.world_size,
                    'kv_dtype': str(next(iter(self.kv_cache[0].values()))['k'].dtype),
                    'measured_stages': stage_count,
                })
                compile_graphs_after = (
                    0 if self.args.no_compile else _dynamo_unique_graph_count()
                )
                if self.args.no_compile:
                    metrics.cold = False
                    compile_state = 'compile_disabled'
                elif (
                    compile_graphs_before is not None
                    and compile_graphs_after is not None
                ):
                    metrics.cold = compile_graphs_after > compile_graphs_before
                    compile_state = 'new_graphs' if metrics.cold else 'no_new_graphs'
                else:
                    metrics.cold = None
                    compile_state = 'unknown'
                if step0_session is not None:
                    metrics.set_counter('step0_peak_vram_bytes', int(
                        torch.cuda.max_memory_allocated(self.pipeline_step0.device)))
                metrics.metadata['run_compile_state'] = {
                    'status': compile_state,
                    'unique_graphs_before': compile_graphs_before,
                    'unique_graphs_after': compile_graphs_after,
                    'new_graph_count': (
                        compile_graphs_after - compile_graphs_before
                        if compile_graphs_before is not None
                        and compile_graphs_after is not None
                        else None
                    ),
                }
                browser_metrics_path = os.path.join(artifact_dir, 'browser-metrics.json')
                if os.path.isfile(browser_metrics_path):
                    with open(browser_metrics_path, 'r', encoding='utf-8') as handle:
                        browser_samples = json.load(handle)
                    for sample in browser_samples:
                        metrics.add_timing('browser_ttff', float(sample['browser_ttff_ms']))
                        metrics.add_timing('browser_decode', float(sample.get('decode_ms', 0.0)))
                        metrics.add_timing('browser_paint', float(sample.get('paint_ms', 0.0)))
                        if sample.get('run_request_to_accepted_ms') is not None:
                            metrics.add_timing(
                                'run_request_to_accepted',
                                float(sample['run_request_to_accepted_ms']),
                            )
                        if sample.get('audio_playback_start_ms') is not None:
                            metrics.add_timing(
                                'audio_playback_start',
                                float(sample['audio_playback_start_ms']),
                            )
                        if sample.get('first_complete_use_ms') is not None:
                            metrics.add_timing(
                                'first_complete_use',
                                float(sample['first_complete_use_ms']),
                            )
                        if sample.get('network_segment_available'):
                            offset = float((sample.get('clock') or {}).get('offset_ms', 0.0))
                            server_on_client_clock = metrics.metadata['server_emit_epoch_ms'] - offset
                            received_epoch = sample.get('jpeg_received_epoch_ms')
                            network_ms = (
                                float(received_epoch) - server_on_client_clock
                                if received_epoch is not None else -1.0
                            )
                            if network_ms >= 0:
                                metrics.add_timing('network', network_ms)
                with open(metrics_path, 'w', encoding='utf-8') as handle:
                    handle.write(metrics.to_json())
                manifest = ArtifactManifest(
                    run_id=run_id,
                    variant_code=variant.code,
                    metadata={
                        'first_frame_audio_mode': first_frame_audio_mode,
                        'chunk_schedule': params.get('chunk_schedule'),
                        'chunk_plan': plan.to_cache_dict(),
                        'denoise_steps': variant.denoise_steps,
                        'precompute_steps': variant.precompute_steps,
                        'diagnostic_only_not_for_latency': audio_diagnostics,
                        'stage_scope_policy': variant.stage_scope_policy,
                        'stage_scope_execution': dict(
                            metrics.metadata.get('stage_scope_execution') or {}
                        ),
                    },
                )
                for name, role, media_type in (
                    ('first-frame.jpg', 'first_frame', 'image/jpeg'),
                    ('video.mp4', 'video', 'video/mp4'),
                    ('metrics.json', 'metrics', 'application/json'),
                    ('config.json', 'config', 'application/json'),
                    ('input_audio.wav', 'input_audio', 'audio/wav'),
                    ('input_avatar.png', 'input_avatar', 'image/png'),
                    (f"mask-r{params.get('mask_revision', 0)}.png", 'mask', 'image/png'),
                ):
                    if name == 'video.mp4' and not stream_archive:
                        continue
                    manifest.add_path(artifact_dir, name, role=role, media_type=media_type)
                diagnostic_root = os.path.join(artifact_dir, 'audio-diagnostics')
                if os.path.isdir(diagnostic_root):
                    for root, _, names in os.walk(diagnostic_root):
                        for name in sorted(names):
                            relative = os.path.relpath(
                                os.path.join(root, name), artifact_dir
                            )
                            manifest.add_path(
                                artifact_dir,
                                relative,
                                role=(
                                    'audio_diagnostics_manifest'
                                    if name == 'diagnostic-manifest.json'
                                    else 'audio_diagnostic_tensor'
                                ),
                                media_type=(
                                    'application/json'
                                    if name.endswith('.json')
                                    else 'application/octet-stream'
                                ),
                            )
                if os.path.isfile(browser_metrics_path):
                    manifest.add_path(
                        artifact_dir,
                        'browser-metrics.json',
                        role='browser_metrics',
                        media_type='application/json',
                    )
                for hls_name in sorted(os.listdir(task_hls_dir)):
                    relative = os.path.join('hls', hls_name)
                    if os.path.isfile(os.path.join(artifact_dir, relative)):
                        manifest.add_path(
                            artifact_dir,
                            relative,
                            role='hls_playlist' if hls_name.endswith('.m3u8') else 'hls_segment',
                            media_type='application/vnd.apple.mpegurl' if hls_name.endswith('.m3u8') else 'video/mp2t',
                        )
                with open(os.path.join(artifact_dir, 'manifest.json'), 'w', encoding='utf-8') as handle:
                    handle.write(manifest.to_json())
                self._publish(
                    run_id,
                    'completed',
                    video_url=f'/api/runs/{run_id}/video.mp4' if final_video_media else None,
                    metrics_url=f'/api/runs/{run_id}/metrics.json',
                    manifest_url=f'/api/runs/{run_id}/manifest.json',
                    final_video_audio={
                        'present': True,
                        'codec': 'aac',
                        'stream_count': final_video_media['audio_stream_count'],
                        'av_start_delta_seconds': final_video_media['av_start_delta_seconds'],
                        'av_duration_delta_seconds': final_video_media['av_duration_delta_seconds'],
                        'av_sync_within_250ms': final_video_media['av_sync_within_250ms'],
                    } if final_video_media else {'present': False},
                    first_frame_audio_mode=first_frame_audio_mode,
                    diagnostic_only_not_for_latency=audio_diagnostics,
                    cold=metrics.cold,
                    compile_shape_ms=dict(self.compile_shape_ms),
                    preparation_costs=dict(
                        metrics.metadata.get('preparation_costs') or {}
                    ),
                )
        except Exception as exc:
            cancelled = isinstance(exc, RunCancelled)
            print(
                f"[Experiment][{run_id}] {'cancelled' if cancelled else 'failed'}: {exc}",
                flush=True,
            )
            if self.rank == 0:
                for process in (hls_process, save_process):
                    if process is not None:
                        try:
                            process.kill()
                        except Exception:
                            pass
                self._publish(
                    run_id,
                    'cancelled' if cancelled else 'failed',
                    **({'reason': str(exc)} if cancelled else {'error': str(exc)}),
                )
            if not cancelled:
                raise
        finally:
            if rewind_controller is not None:
                with rewind_controller.lock:
                    pending = rewind_controller.pending
                    if pending is not None:
                        rewind_controller.complete(pending, result={'fatal': True}, error='run stopped')
                experiment_api._playback_rewinds.pop(run_id, None)
            if rewind_main is not None:
                rewind_main.clear()
            if shot_run_static is not None:
                from shot_runtime import discard_preparation
                discard_preparation(shot_run_static)
            hls_audio_stop.set()
            if hls_audio_thread is not None and hls_audio_thread.ident is not None:
                hls_audio_thread.join(timeout=1.0)
            if step0_session is not None:
                step0_session.close()
            if self.stream_step0 is not None:
                self.stream_step0.close_run()
            for audio_fd in (hls_audio_read_fd, hls_audio_write_fd):
                if audio_fd is not None:
                    try:
                        os.close(audio_fd)
                    except OSError:
                        pass
            if decode_executor is not None:
                decode_executor.shutdown(wait=True, cancel_futures=True)
            try:
                finalize_diagnostics()
            except Exception as finalize_exc:
                print(
                    f"[Experiment][{run_id}] failed to finalize audio diagnostics: "
                    f"{finalize_exc}",
                    flush=True,
                )
            if self.rank == 0:
                streaming_active = False
                if not stream_archive and params.get('stream_pcm_path'):
                    try:
                        os.remove(params['stream_pcm_path'])
                    except OSError:
                        pass
            clear_run_cancel(run_id)

    def generate_and_push(self, params):
        global streaming_active

        if params.get('kind') == 'run' and params.get('variant'):
            return self.generate_experiment(params)

        prompt_list = params['prompt_list']
        fps = int(params['fps'])
        img_path = params['img_path']
        audio_path = params['audio_path']
        task_id = params['task_id']
        main_prompt = params['main_prompt']
        stream_with_audio = bool(params.get('stream_with_audio', False))

        task_hls_dir = os.path.join(HLS_ROOT, task_id)
        final_video_path = os.path.join(self.video_save_root, f"{task_id}.mp4")

        hls_ffmpeg_process = None
        save_ffmpeg_process = None
        stats = {}

        def close_proc(proc, name="ffmpeg"):
            if proc is None:
                return
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                ret = proc.wait()
                if ret != 0:
                    print(f"[{name}] exited with code {ret}", flush=True)
            except Exception as e:
                print(f"[{name}] wait failed: {e}", flush=True)

        def write_chunk_bytes(proc, chunk_bytes, name="ffmpeg"):
            if proc is None or proc.stdin is None:
                return
            try:
                proc.stdin.write(chunk_bytes)
                proc.stdin.flush()
            except BrokenPipeError:
                raise RuntimeError(f"{name} stdin broken pipe")
            except Exception as e:
                raise RuntimeError(f"write to {name} failed: {e}")

        def tensor_chunk_to_rgb_bytes(video_tensor):
            """
            video_tensor: [1, 3, T, H, W] in [-1, 1]
            return:
                chunk_bytes: 整个 chunk 的连续 rgb24 bytes
                num_frames: 这个 chunk 的帧数
            """
            video_u8 = (
                ((video_tensor.squeeze(0).permute(1, 2, 3, 0) + 1.0) * 127.5)
                .clamp(0, 255)
                .to(torch.uint8)
                .contiguous()
                .cpu()
            )  # [T, H, W, C], uint8
            num_frames = video_u8.shape[0]
            chunk_bytes = video_u8.numpy().tobytes()
            return chunk_bytes, num_frames

        try:
            if self.rank == 0:
                update_task_status(
                    task_id,
                    status="running",
                    stage="preparing",
                    message="开始预处理",
                    generated_chunks=0,
                    is_done=False,
                    error=None,
                    stream_ready=False,
                )

            # 1. 音频特征预处理
            if self.rank == 0:
                start_time = time.perf_counter()

            audio_ori, sr_ori = torchaudio.load(audio_path)
            audio_resampled, _ = resample_audio(audio_ori, sr_ori, fps)
            audio_embedding = get_embedding(
                audio_resampled[0],
                self.wav2vec_feature_extractor,
                self.audio_encoder,
                device=self.device
            )
            audio_len_sec = audio_ori.size(1) / sr_ori
            final_duration_args = ffmpeg_audio_duration_limit_args(audio_len_sec)

            if self.rank == 0:
                stats['audio_proc'] = time.perf_counter() - start_time
                update_task_status(task_id, stage="audio_ready", message="音频加载完成")

            # 2. Rank0 启动 ffmpeg
            if self.rank == 0:
                start_time = time.perf_counter()

                if os.path.exists(task_hls_dir):
                    shutil.rmtree(task_hls_dir)
                os.makedirs(task_hls_dir, exist_ok=True)

                if os.path.exists(final_video_path):
                    os.remove(final_video_path)

                # ---------- HLS ffmpeg ----------
                hls_ffmpeg_cmd = [
                    'ffmpeg',
                    '-y',
                    '-loglevel', 'warning',

                    # rawvideo input
                    '-f', 'rawvideo',
                    '-vcodec', 'rawvideo',
                    '-pix_fmt', 'rgb24',
                    '-s', self._output_size_arg(),
                    '-r', str(fps),
                    '-i', 'pipe:0',
                ]

                if stream_with_audio:
                    hls_ffmpeg_cmd += [
                        '-thread_queue_size', '1024',
                        '-i', audio_path,
                        '-map', '0:v:0',
                        '-map', '1:a:0',
                        '-c:a', 'aac',
                        '-b:a', '192k',
                        '-af', 'aresample=async=1:first_pts=0',
                        '-shortest',
                    ]
                else:
                    hls_ffmpeg_cmd += [
                        '-an',
                        '-map', '0:v:0',
                    ]

                hls_ffmpeg_cmd += [
                    '-c:v', 'libx264',
                    '-pix_fmt', 'yuv420p',
                    '-preset', 'ultrafast',
                    '-tune', 'zerolatency',

                    # 250 ms GOP/segment，避免推理完成后仍被 1 秒 HLS 封包阻塞
                    '-g', str(max(1, round(fps * 0.25))),
                    '-keyint_min', str(max(1, round(fps * 0.25))),
                    '-sc_threshold', '0',

                    '-f', 'hls',
                    '-hls_time', str(max(1, round(fps * 0.25)) / fps),
                    '-hls_list_size', '5',
                    '-hls_segment_type', 'mpegts',
                    '-hls_flags', 'delete_segments+append_list+independent_segments',
                    os.path.join(task_hls_dir, M3U8_NAME)
                ]

                print(f"[Generate][{task_id}] hls_ffmpeg_cmd = {' '.join(map(str, hls_ffmpeg_cmd))}", flush=True)
                hls_ffmpeg_process = subprocess.Popen(
                    hls_ffmpeg_cmd,
                    stdin=subprocess.PIPE,
                    bufsize=0
                )

                # ---------- 保存 mp4 ffmpeg ----------
                # 直接带音频保存，不再先写 silent.mp4 再二次 mux
                save_ffmpeg_cmd = [
                    'ffmpeg',
                    '-y',
                    '-loglevel', 'warning',

                    '-f', 'rawvideo',
                    '-vcodec', 'rawvideo',
                    '-pix_fmt', 'rgb24',
                    '-s', self._output_size_arg(),
                    '-r', str(fps),
                    '-i', 'pipe:0',

                    '-thread_queue_size', '1024',
                    '-i', audio_path,

                    '-map', '0:v:0',
                    '-map', '1:a:0',

                    '-c:v', 'libx264',
                    '-pix_fmt', 'yuv420p',
                    '-preset', 'ultrafast',
                    '-c:a', 'aac',
                    '-b:a', '192k',
                    '-af', 'aresample=async=1:first_pts=0',
                    *final_duration_args,
                    '-shortest',
                    '-movflags', '+faststart',
                    final_video_path
                ]

                print(f"[Generate][{task_id}] save_ffmpeg_cmd = {' '.join(map(str, save_ffmpeg_cmd))}", flush=True)
                save_ffmpeg_process = subprocess.Popen(
                    save_ffmpeg_cmd,
                    stdin=subprocess.PIPE,
                    bufsize=0
                )

                stats['ffmpeg_proc'] = time.perf_counter() - start_time
                update_task_status(task_id, stage="ffmpeg_ready", message="推流器已启动")

            # 3. 图像 / 条件
            if self.rank == 0:
                start_time = time.perf_counter()

            image = Image.open(img_path).convert("RGB")
            cond_image = self.transform(image).unsqueeze(1).unsqueeze(0).to(self.device, torch.bfloat16)

            if self.rank == 0:
                stats['image_proc'] = time.perf_counter() - start_time

            if self.rank == 0:
                start_time = time.perf_counter()

            with torch.no_grad():
                clip_context = self.clip.visual(cond_image)

            if self.rank == 0:
                stats['clip_proc'] = time.perf_counter() - start_time

            if self.rank == 0:
                start_time = time.perf_counter()

            torch.manual_seed(self.args.seed)
            ref_target_masks = torch.ones(
                3,
                self.height // self.vae_stride[1],
                self.width // self.vae_stride[2],
                device=self.device,
                dtype=torch.bfloat16
            )
            frame_num_init = (sum(self.blksz_lst) - 1) * 4 + 1
            msk = get_msk(frame_num_init, cond_image, self.vae_stride, self.device)
            video_frames_placeholder = torch.zeros(
                1,
                cond_image.shape[1],
                frame_num_init - cond_image.shape[2],
                self.height,
                self.width,
                device=self.device,
                dtype=torch.bfloat16
            )
            padding_frames = torch.concat([cond_image, video_frames_placeholder], dim=2)
            y = self.vae.encode(padding_frames).to(self.device).unsqueeze(0)
            y = torch.concat([msk, y], dim=1)

            if self.rank == 0:
                stats['init_y'] = time.perf_counter() - start_time

            if self.rank == 0:
                start_time = time.perf_counter()

            edit_prompts = {}
            if prompt_list:
                for edit_prompt in prompt_list:
                    key = (edit_prompt[0], edit_prompt[1])
                    edit_prompts[key] = [
                        self.text_encoder(
                            texts=edit_prompt[2],
                            device='cpu' if self.args.t5_cpu else self.device
                        )[0].to(self.device, dtype=torch.bfloat16)
                    ]

            context_0 = [
                self.text_encoder(
                    texts=main_prompt,
                    device='cpu' if self.args.t5_cpu else self.device
                )[0].to(self.device, dtype=torch.bfloat16)
            ]

            if self.rank == 0:
                stats['prompt_init'] = time.perf_counter() - start_time

            print("\n" + "=" * 30)
            print(f"Task {task_id} Pre-processing Report:")
            for stage, duration in stats.items():
                print(f" - {stage:20}: {duration:.4f}s")
            print("=" * 30 + "\n")

            # 4. 主循环
            iter_total_num = int(audio_len_sec / (self.vae_stride[0] * self.blksz_lst[-1] / fps)) + 1
            pre_latent = None

            if self.rank == 0:
                update_task_status(
                    task_id,
                    status="running",
                    stage="generating",
                    message=f"计划生成 {iter_total_num} 个 chunk",
                    total_chunks=iter_total_num,
                    generated_chunks=0,
                    is_done=False,
                )

            for iteration in range(iter_total_num):
                if self.rank == 0:
                    start_time = time.perf_counter()

                cached_context = context_0
                if prompt_list:
                    for k, v in edit_prompts.items():
                        if k[0] <= iteration <= k[1]:
                            cached_context = v
                            break

                audio_start_idx = 0 if iteration == 0 else (iteration - 1) * self.blksz_lst[-1] * self.vae_stride[0]
                audio_end_idx = audio_start_idx + frame_num_init
                audio_embs = get_audio_emb(audio_embedding, audio_start_idx, audio_end_idx, self.device)

                y_cut = y[:, :, :frame_num_init // 4 + 1, ...]
                f_idx = 0 if iteration == 0 else 1

                latent = torch.randn(
                    16,
                    self.blksz_lst[f_idx],
                    self.height // self.vae_stride[1],
                    self.width // self.vae_stride[2],
                    dtype=torch.bfloat16,
                    device=self.device
                )

                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    for i in range(len(self.timesteps) - 1):
                        timestep = self.timesteps[i]
                        arg_c = {
                            'context': cached_context,
                            'clip_fea': clip_context,
                            'ref_target_masks': ref_target_masks,
                            'audio': audio_embs,
                            'y': y_cut[:, :, sum(self.blksz_lst[:f_idx]):sum(self.blksz_lst[:f_idx + 1])],
                            'start_idx': sum(self.blksz_lst[:f_idx]) * self.frame_len,
                            'end_idx': sum(self.blksz_lst[:f_idx + 1]) * self.frame_len,
                            'update_cache': iteration > 1
                        }
                        noise_pred = self.wan_i2v_model(
                            [latent],
                            t=timestep,
                            kv_cache=self.kv_cache[i],
                            skip_audio=False if i in [1, 2] else True,
                            **arg_c
                        )[0]
                        dt = (self.timesteps[i] - self.timesteps[i + 1]) / 1000
                        latent = latent + (-noise_pred) * dt[0]

                    if iteration == 0:
                        _videos = self.vae.decode(latent)
                    else:
                        combined_latent = torch.concat([pre_latent[:, -3:], latent], dim=1)
                        _videos = self.vae.decode(combined_latent)[:, :, 9:]

                    pre_latent = latent

                if self.rank == 0:
                    # 这里改成“整个 chunk 一次写入”
                    chunk_bytes, num_frames_this_chunk = tensor_chunk_to_rgb_bytes(_videos)

                    write_chunk_bytes(hls_ffmpeg_process, chunk_bytes, name="hls_ffmpeg")
                    write_chunk_bytes(save_ffmpeg_process, chunk_bytes, name="save_ffmpeg")

                    m3u8_path = os.path.join(task_hls_dir, M3U8_NAME)
                    update_task_status(
                        task_id,
                        status="running",
                        stage="generating",
                        message=f"已生成 {iteration + 1}/{iter_total_num} 个 chunk",
                        total_chunks=iter_total_num,
                        generated_chunks=iteration + 1,
                        is_done=False,
                        stream_ready=os.path.exists(m3u8_path),
                    )

                    print(
                        f"生成完成 {iteration + 1}/{iter_total_num}, "
                        f"frames={num_frames_this_chunk}, "
                        f"一个chunk耗时:{time.perf_counter() - start_time:.4f}s",
                        flush=True
                    )

            # 5. 收尾
            if self.rank == 0:
                update_task_status(
                    task_id,
                    status="running",
                    stage="finalizing",
                    message="视频生成完成，正在封装最终文件",
                    is_done=False,
                )

                close_proc(hls_ffmpeg_process, name="hls_ffmpeg")
                close_proc(save_ffmpeg_process, name="save_ffmpeg")

                print(f"[Save] 最终视频已保存到: {final_video_path}", flush=True)

                update_task_status(
                    task_id,
                    status="finished",
                    stage="finished",
                    message="生成完成",
                    total_chunks=iter_total_num,
                    generated_chunks=iter_total_num,
                    is_done=True,
                    stream_ready=True,
                    error=None,
                    final_video_path=final_video_path,
                )

        except Exception as e:
            print(f"[Generate] 生成失败: {e}", flush=True)

            if self.rank == 0:
                try:
                    close_proc(hls_ffmpeg_process, name="hls_ffmpeg")
                    close_proc(save_ffmpeg_process, name="save_ffmpeg")
                except Exception:
                    pass

                update_task_status(
                    task_id,
                    status="failed",
                    stage="failed",
                    message=f"生成失败: {e}",
                    is_done=True,
                    error=str(e),
                )
                streaming_active = False
            raise

        finally:
            if self.rank == 0:
                streaming_active = False


# ================= 4. Flask 路由 (与前端对接) =================
def control_loop_rank0():
    global streaming_active

    while True:
        try:
            params = task_queue.get(timeout=1.0)
        except queue.Empty:
            params = None

        if engine.use_dist:
            payload = [params]
            dist.broadcast_object_list(payload, src=0, group=engine.control_pg)

        if params is None:
            continue

        try:
            if params.get('kind') == 'prepare':
                engine.prepare_first_step(params)
            else:
                update_task_status(
                    params['task_id'],
                    status="running",
                    stage="starting",
                    message="任务开始执行"
                )
                engine.generate_and_push(params)
        except Exception as exc:
            print(f"[Worker] task failed but queue remains alive: {exc}", flush=True)
        finally:
            if params.get('kind') != 'prepare':
                streaming_active = False


def control_loop_rank_other():
    if not engine.use_dist:
        return
    while True:
        payload = [None]
        dist.broadcast_object_list(payload, src=0, group=engine.control_pg)
        params = payload[0]

        if params is None:
            continue

        if params.get('kind') == 'prepare':
            engine.prepare_first_step(params)
        else:
            engine.generate_and_push(params)
        torch.cuda.empty_cache()
        gc.collect()


def enqueue_experiment(params):
    global streaming_active
    with streaming_lock:
        if streaming_active:
            raise RuntimeError("GPU worker is busy; live runs are serialized")
        streaming_active = True
    task_queue.put(params)


def enqueue_preparation(params):
    with engine.precompute_lock:
        engine.precompute_status.setdefault(
            params['preparation_id'],
            {'status': 'queued'},
        )
    task_queue.put(params)


@app.route('/api/runs/<run_id>/cancel', methods=['POST'])
def cancel_experiment_run(run_id):
    if experiment_api is None:
        return jsonify({"status": "error", "message": "experiment API unavailable"}), 503
    record = experiment_api.runs.get(run_id)
    if record is None:
        return jsonify({"status": "not_found", "run_id": run_id}), 404
    if record.status in {"completed", "failed", "cancelled"}:
        return jsonify({"status": record.status, "run_id": run_id})
    request_run_cancel(run_id)
    return jsonify({"status": "cancel_requested", "run_id": run_id}), 202


@app.route('/')
def index():
    return render_template('index.html', stream_resolution=engine.args.size.replace('*', 'x'))


@app.route('/start_stream', methods=['POST'])
def start_stream():
    global streaming_active

    if streaming_active:
        return jsonify({"status": "error", "message": "GPU 任务繁忙，请稍后再试"}), 429

    task_id = request.form.get('task_id')
    main_prompt = (request.form.get('main_prompt') or '').strip()
    prompt_json = request.form.get('prompt_json') or '[]'
    fps = request.form.get('fps')
    prompt_list = json.loads(prompt_json)

    stream_with_audio = str(request.form.get('stream_with_audio', 'false')).lower() in ('1', 'true', 'yes', 'on')
    img_file = request.files.get('img_file')
    audio_file = request.files.get('audio_file')
    if not task_id:
        return jsonify({"status": "error", "message": "缺少 task_id"}), 400
    if not img_file or not audio_file:
        return jsonify({"status": "error", "message": "缺少图片或音频文件"}), 400
    if not fps:
        return jsonify({"status": "error", "message": "缺少 fps"}), 400
    task_upload_dir = os.path.join(UPLOAD_ROOT, task_id)
    os.makedirs(task_upload_dir, exist_ok=True)
    img_path = os.path.join(task_upload_dir, "input.png")
    audio_path = os.path.join(task_upload_dir, "input.wav")
    img_file.save(img_path)
    audio_file.save(audio_path)
    params = {
        'task_id': task_id,
        'prompt_list': prompt_list,
        'main_prompt': main_prompt,
        'fps': int(fps),
        'img_path': img_path,
        'audio_path': audio_path,
        'stream_with_audio': stream_with_audio, }

    update_task_status(
        task_id,
        status="queued",
        stage="queued",
        message="任务已入队，等待执行",
        total_chunks=None,
        generated_chunks=0,
        is_done=False,
        stream_ready=False,
        error=None,
        stream_with_audio=stream_with_audio, )

    try:
        enqueue_experiment(params)
    except RuntimeError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 429
    return jsonify({
        "status": "success",
        "task_id": task_id,
        "stream_with_audio": stream_with_audio
    })


@app.route('/stream/<task_id>/<path:filename>')
def serve_hls(task_id, filename):
    if experiment_api is not None:
        record = experiment_api.runs.get(task_id)
        if record is not None:
            return send_from_directory(record.directory / 'hls', filename)
    return send_from_directory(os.path.join(HLS_ROOT, task_id), filename)


@app.route('/task_status/<task_id>', methods=['GET'])
def task_status(task_id):
    data = get_task_status(task_id)
    if data is None:
        return jsonify({
            "status": "not_found",
            "message": "task_id 不存在"
        }), 404
    return jsonify(data)


@app.route('/api/preparations/<preparation_id>', methods=['GET'])
def preparation_status(preparation_id):
    with engine.precompute_lock:
        status = engine.precompute_status.get(preparation_id)
    if status is None:
        return jsonify(error='preparation not found'), 404
    return jsonify(preparation_id=preparation_id, **status)


@app.route('/api/runs/<run_id>/manifest.json', methods=['GET'])
def run_manifest(run_id):
    if experiment_api is None:
        return jsonify(error='experiment API is unavailable'), 503
    directory = experiment_api.resolve_run_directory(run_id)
    if directory is None:
        return jsonify(error='run not found'), 404
    path = directory / 'manifest.json'
    if not path.is_file():
        return jsonify(error='manifest is not ready'), 404
    return send_file(path, mimetype='application/json', conditional=True)


# ================= 5. 分布式启动 =================


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", type=str, required=True)
    parser.add_argument("--wav2vec_dir", type=str, required=True)
    parser.add_argument("--t5_cpu", action="store_true")
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-schedule", type=str, default=None,
                        help="V whole-block schedule: 1,2; 1,5,2; or 1,2,4 (last repeats)")
    parser.add_argument(
        "--size", type=str, default="720*416",
        help="The area (width*height) of the generated video. For the I2V task, the aspect ratio of the output video will follow that of the input image.")
    parser.add_argument("--video_save_path", type=str, default="./generated_videos",
                        help="Directory to save final generated videos.")
    parser.add_argument(
        "--fp8_kv_cache",
        action="store_true",
        default=False,
        help="Whether to store kv cache in FP8 and dequantize to BF16 on use.")
    parser.add_argument(
        "--block_offload",
        action="store_true",
        default=False,
        help="Whether to offload WanModel blocks to CPU between block forwards.")
    parser.add_argument("--no_compile", action="store_true", help="Disable torch.compile for debugging only.")
    parser.add_argument('--pipeline_step0_device', default=None,
                        help='Second CUDA device for bounded audio-independent step0 prefetch.')
    parser.add_argument('--cuda_graph_dit', action='store_true',
                        help='Capture DiT forwards with stable KV state for low launch overhead.')
    parser.add_argument('--defer_warmup', action='store_true',
                        help='Defer DiT compilation to the first requested plan instead of prewarming all plans.')
    parser.add_argument('--gemm_precision', choices=('fp8', 'fp4', 'bf16'), default='fp8',
                        help='DiT linear precision; FP4 requires a compatible Blackwell kernel.')
    parser.add_argument('--compile_mode', default='max-autotune-no-cudagraphs',
                        choices=('default', 'max-autotune-no-cudagraphs'))
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--artifact_root", type=str, default="./experiment_runs")
    parser.add_argument("--gallery_root", type=str, default="./gallery")
    parser.add_argument(
        "--mask_model_dir",
        type=str,
        default="/data/models/liveact/BiRefNet_lite-matting",
    )
    parser.add_argument("--mask_device", type=str, default="cuda:1")
    parser.add_argument(
        "--pipeline_vae_device",
        type=str,
        default=None,
        help=(
            "Optional second CUDA device used by an asynchronous VAE decoder "
            "while Wan generates the next latent chunk."
        ),
    )
    parser.add_argument(
        "--vae_mode",
        type=str,
        default=None,
        choices=VAE_MODES,
        help=(
            "VAE backend: default (Wan2.1_VAE), light_tae, light_vae, or "
            "flash_vae. Overrides LIVEACT_VAE_MODE when set."
        ),
    )
    parser.add_argument(
        "--use_light_tae",
        action="store_true",
        default=False,
        help="Use lighttaew2_1 (same as --vae_mode light_tae).",
    )
    parser.add_argument(
        "--use_light_vae",
        action="store_true",
        default=False,
        help="Use lightvaew2_1 (same as --vae_mode light_vae).",
    )
    parser.add_argument(
        "--use_flash_vae",
        action="store_true",
        default=False,
        help="Use Flash-VAED-Wan 2.1 (same as --vae_mode flash_vae).",
    )
    parser.add_argument('--optimization-profile', choices=('manual', 'sm120-stream-step0'),
                        default='manual', help='Explicit optimization defaults; manual preserves environment switches.')
    parser.add_argument('--stream-step0-device', default=None,
                        help='Enable streaming step0 on this explicit auxiliary CUDA device.')
    parser.add_argument('--dit-warm-all-phases', action=argparse.BooleanOptionalAction, default=None,
                        help='Compile the validated dual-DiT 1,2,4 cache phase matrix.')
    parser.add_argument('--extra-reference-latents', type=int, choices=(0, 2), default=None,
                        help='Keep two step-matched identity reference latents, or disable explicitly.')
    args = parser.parse_args()
    if args.pipeline_step0_device and args.compile_mode != 'default':
        parser.error('--pipeline_step0_device requires --compile_mode default for matching kernels on both GPUs')
    args.vae_mode = resolve_vae_mode(args)
    args.chunk_schedule = normalize_chunk_schedule(args.chunk_schedule)

    try:
        engine = DistributedVideoEngine(args)
        if engine.rank == 0:
            experiment_api = ExperimentApi(
                root=args.artifact_root,
                gallery_root=args.gallery_root,
                mask_model_dir=args.mask_model_dir,
                engine_resolution=(engine.width, engine.height),
                engine_world_size=engine.world_size,
                submit_run=enqueue_experiment,
                submit_preparation=enqueue_preparation,
                mask_device=args.mask_device,
                engine_no_compile=args.no_compile,
                default_chunk_schedule=args.chunk_schedule,
            )
            app.register_blueprint(experiment_api.blueprint())
            threading.Thread(target=control_loop_rank0, daemon=True).start()

            print(f"\n🚀 LiveAct 服务启动!")
            print(f"访问地址: http://{args.host}:{args.port}\n")
            app.run(host=args.host, port=args.port, threaded=True, debug=False)
        else:
            print(f"节点 Rank {engine.rank} 等待指令...")
            control_loop_rank_other()
    finally:
        if 'engine' in locals():
            engine.close_pipeline_vae()
        if dist.is_initialized():
            dist.destroy_process_group()
