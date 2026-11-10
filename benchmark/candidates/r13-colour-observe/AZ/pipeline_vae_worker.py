#!/usr/bin/env python3
"""Isolated CUDA process for overlapped LiveAct VAE decoding."""

import argparse
import os
import pickle
import socket
import struct
import threading
import time
import sys
import boundary_trace as _fyp_boundary
import colour_trace as _fyp_colour

from liveact_experiments.model_storage import configure_model_storage

configure_model_storage()

import numpy as np
import torch
import torch.nn.functional as F
from liveact_vae import VAE_MODES, build_liveact_vae


def recv_object(conn):
    header = conn.recv(8)
    if not header:
        return None
    while len(header) < 8:
        part = conn.recv(8 - len(header))
        if not part:
            raise ConnectionError("pipeline VAE request header ended early")
        header += part
    remaining = struct.unpack('!Q', header)[0]
    chunks = []
    while remaining:
        chunk = conn.recv(min(remaining, 4 * 1024 * 1024))
        if not chunk:
            raise ConnectionError('pipeline VAE request ended early')
        chunks.append(chunk)
        remaining -= len(chunk)
    return pickle.loads(b''.join(chunks))


def send_object(conn, value, _fyp_trace=None, _fyp_part="final"):
    _fyp_boundary.mark(_fyp_trace, _fyp_part+"_pickle_start")
    payload = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    _fyp_boundary.mark(_fyp_trace, _fyp_part+"_pickle_done")
    conn.sendall(struct.pack('!Q', len(payload)))
    conn.sendall(payload)
    _fyp_boundary.mark(_fyp_trace, _fyp_part+"_send_done")


def _iter_latent_frames(vae, latent, clear):
    """Yield one latent's frames at a time. ``latent`` is (C, T, H, W).

    ``clear=False`` keeps the causal cache from the previous call, so a stage
    can decode only its new latents. The cache stays warm afterwards.
    """
    model = vae.model
    scale = vae.scale
    z = latent.unsqueeze(0)
    if clear:
        model.clear_decode_cache()
    if isinstance(scale[0], torch.Tensor):
        z = z / scale[1].view(1, model.z_dim, 1, 1, 1) + scale[0].view(
            1, model.z_dim, 1, 1, 1
        )
    else:
        z = z / scale[1] + scale[0]
    x = model.conv2(z)
    for i in range(x.shape[2]):
        model._conv_idx = [0]
        out = model.decoder(
            x[:, :, i:i + 1, :, :],
            feat_cache=model._feat_map,
            feat_idx=model._conv_idx,
        )
        yield out.clamp_(-1, 1)


def _finish_videos(videos, upscaler, bg_lock, sr_blend, _fyp_trace=None, _fyp_part="final"):
    """Colour-lock, super-resolve and pack uint8 RGB. ``videos`` is (1, 3, T, H, W)."""
    _fyp_boundary.mark(_fyp_trace, _fyp_part+"_finish_start")
    sr_ms = 0.0
    if upscaler is not None or bg_lock is not None:
        sr_started = time.perf_counter()
        frames = ((videos.squeeze(0).permute(1, 0, 2, 3) + 1.0) * 0.5).clamp_(0, 1)
        if bg_lock is not None:
            _fyp_boundary.mark(_fyp_trace, _fyp_part+"_colour_start")
            with _fyp_colour.observe(_fyp_trace, _fyp_part):
                frames = bg_lock(frames)
            _fyp_boundary.mark(_fyp_trace, _fyp_part+"_colour_end")
        if upscaler is not None:
            _fyp_boundary.mark(_fyp_trace, _fyp_part+"_sr_start")
            sharp = upscaler(frames, signed=False)
            if sr_blend < 1.0:
                bilinear = F.interpolate(
                    frames.float().contiguous(),
                    size=sharp.shape[-2:],
                    mode='bilinear',
                    align_corners=False,
                )
                frames = (
                    sr_blend * sharp.float().contiguous()
                    + (1.0 - sr_blend) * bilinear
                ).clamp_(0, 1)
            else:
                frames = sharp
        if upscaler is not None:
            _fyp_boundary.mark(_fyp_trace, _fyp_part+"_sr_end")
        videos = (frames * 2.0 - 1.0).permute(1, 0, 2, 3).unsqueeze(0)
        _fyp_boundary.mark(_fyp_trace, _fyp_part+"_colour_sr_original_sync_start")
        torch.cuda.synchronize(videos.device)
        _fyp_boundary.mark(_fyp_trace, _fyp_part+"_colour_sr_original_sync_end")
        sr_ms = (time.perf_counter() - sr_started) * 1000
    _fyp_boundary.mark(_fyp_trace, _fyp_part+"_pixel_pack_host_copy_start")
    rgb = (
        ((videos.squeeze(0).permute(1, 2, 3, 0).float() + 1.0) * 127.5)
        .clamp(0, 255).to(torch.uint8).contiguous().cpu().numpy()
    )
    _fyp_boundary.mark(_fyp_trace, _fyp_part+"_pixel_pack_host_copy_end")
    return rgb, sr_ms


def select_background_reference(bg_lock, active_id, requested_id):
    """Bind the reference to a run before processing any of its frames."""
    if bg_lock is None:
        return None, None
    if not isinstance(requested_id, str) or not requested_id.strip():
        raise ValueError('background_reference_id is required when background lock is enabled')
    if requested_id != active_id:
        from fast_sr import BackgroundColorLock
        bg_lock = BackgroundColorLock()
        print(f'[BackgroundColorLock] new run reference: {requested_id}', flush=True)
    return bg_lock, requested_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--socket', required=True)
    parser.add_argument('--vae-path', required=True)
    parser.add_argument(
        '--vae-mode',
        default='default',
        choices=VAE_MODES,
        help='VAE backend shared with demo.py (default, light_tae, light_vae, flash_vae).',
    )
    parser.add_argument('--ckpt-dir', default='', help='Checkpoint directory used to resolve VAE weights.')
    parser.add_argument('--teacher-path', default='', help='Teacher Wan VAE path for flash_vae.')
    parser.add_argument('--device', required=True)
    parser.add_argument('--height', required=True, type=int)
    parser.add_argument('--width', required=True, type=int)
    parser.add_argument('--no-compile', action='store_true')
    # Optional fast super-resolution after decode (push transport only): the
    # DiT/VAE run at a small size and frames leave here at ``sr_scale`` x.
    parser.add_argument('--sr-scale', type=int, default=0)
    parser.add_argument('--sr-weights', default='')
    parser.add_argument('--sr-kind', default='compact')
    parser.add_argument('--bg-lock', action='store_true',
                        help='pull a drifting plain backdrop back to its reference colour')
    args = parser.parse_args()

    # The worker is only useful to the demo.py that spawned it.  If that
    # process dies (SIGKILL, crash) without sending ``stop`` we would otherwise
    # keep several GB of GPU memory forever, so exit as soon as we are
    # re-parented.
    parent_pid = os.getppid()

    def _watch_parent():
        while True:
            time.sleep(2.0)
            if os.getppid() != parent_pid:
                print('[PipelineVAEWorker] parent exited; shutting down', flush=True)
                try:
                    os.remove(args.socket)
                except OSError:
                    pass
                os._exit(0)

    threading.Thread(target=_watch_parent, name='parent-watch', daemon=True).start()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    upscaler = None
    bg_lock = None
    background_reference_id = None
    if args.bg_lock:
        from fast_sr import BackgroundColorLock
        bg_lock = BackgroundColorLock()
        print('[PipelineVAEWorker] background colour lock enabled', flush=True)
    if args.sr_scale and args.sr_scale > 1:
        from fast_sr import FastSR
        upscaler = FastSR(
            args.sr_weights, kind=args.sr_kind, scale=args.sr_scale,
            device=device, dtype=torch.float16,
        )
        # Include the isolated one-frame opening as well as steady batches.
        # Keep synthetic probes out of BackgroundColorLock's reference state.
        torch.backends.cudnn.benchmark = True
        for n in (1, 4, 8, 16):
            upscaler(
                torch.zeros(n, 3, args.height, args.width, device=device),
                signed=False,
            )
        torch.cuda.synchronize(device)
        print(f'[PipelineVAEWorker] SR x{args.sr_scale} ({args.sr_kind}) ready', flush=True)
    sr_blend = float(os.environ.get('LIVEACT_SR_BLEND', '1') or 1)
    if not 0.0 < sr_blend <= 1.0:
        raise ValueError(f'LIVEACT_SR_BLEND must be in (0, 1], got {sr_blend}')
    if sr_blend < 1.0:
        print(f'[PipelineVAEWorker] SR bilinear blend {sr_blend:.2f}', flush=True)
    ckpt_dir = args.ckpt_dir or os.path.dirname(os.path.abspath(args.vae_path))
    print(
        f'[PipelineVAEWorker] loading vae_mode={args.vae_mode} from {ckpt_dir}',
        flush=True,
    )
    vae, _vae_paths = build_liveact_vae(
        ckpt_dir,
        device=device.index,
        world_size=1,
        mode=args.vae_mode,
    )
    if not args.no_compile:
        # Each temporal shape below produces its own graph for the inner VAE
        # blocks.  The default limit of 8 was already exhausted (the previous
        # run logged ``hit config.recompile_limit`` and silently fell back to
        # eager for later shapes), so raise it before warmup.
        for limit_name in ('recompile_limit', 'cache_size_limit'):
            if hasattr(torch._dynamo.config, limit_name):
                setattr(torch._dynamo.config, limit_name, 64)
        vae.decode = torch.compile(vae.decode)

    warmup_ms = {}
    # Cover every temporal shape used by 1+1..., 1+2+3, 1+3+2,
    # the production 1+5 plan, the K=2 / K=4 low-latency steady plans
    # (3-latent context + K) and the steady 8-latent plan.  Compilation is
    # paid once at service warmup rather than on the first user request.
    for temporal in (1, 2, 3, 4, 5, 6, 7, 11):
        started = time.perf_counter()
        probe = torch.randn(
            16, temporal, args.height // 8, args.width // 8,
            dtype=torch.bfloat16, device=device,
        )
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            _ = vae.decode(probe)
        torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - started) * 1000
        warmup_ms[f'pipeline_vae_T{temporal}'] = elapsed_ms
        # The parent only sees ``ready`` at the end of this sweep, so log each
        # shape: a cold compile otherwise looks like a hung worker.
        print(
            f'[PipelineVAEWorker] warmup T={temporal} {elapsed_ms:.0f}ms',
            flush=True,
        )

    # Per-latent decode matches the one-shot decode (same causal cache). The
    # first kept frames can leave before the rest of the stage finishes.
    early_ok = hasattr(vae, 'decode_stream') and hasattr(vae, 'model')
    if early_ok:
        try:
            probe = torch.randn(
                16, 7, args.height // 8, args.width // 8,
                dtype=torch.bfloat16, device=device,
            )
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                eager = vae.model.decode(probe.unsqueeze(0), vae.scale).clamp_(-1, 1)
                streamed = torch.cat(list(vae.decode_stream(probe)), dim=2)
            delta = float((eager - streamed).abs().max().item())
            early_ok = delta <= 0.05
            print(
                f'[PipelineVAEWorker] early frames {"on" if early_ok else "off"} '
                f'max_abs={delta:.4f}',
                flush=True,
            )
        except Exception as exc:
            early_ok = False
            print(f'[PipelineVAEWorker] early frames off ({exc})', flush=True)

    # Continuing the cache across stages matches one decode of the joined
    # latents. The first new latent is then 4 frames, not another pass over
    # the 3-latent context.
    cont_ok = False
    if early_ok:
        try:
            seq = torch.randn(
                16, 11, args.height // 8, args.width // 8,
                dtype=torch.bfloat16, device=device,
            )
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                full = torch.cat(list(_iter_latent_frames(vae, seq, True)), dim=2)
                head = list(_iter_latent_frames(vae, seq[:, :7], True))
                tail = list(_iter_latent_frames(vae, seq[:, 7:], False))
                joined = torch.cat(head + tail, dim=2)
            delta = float((full - joined).abs().max().item())
            tail_frames = int(torch.cat(tail, dim=2).shape[2]) if tail else 0
            first_frames = int(tail[0].shape[2]) if tail else 0
            cont_ok = delta <= 0.05 and first_frames == 4 and tail_frames == 16
            print(
                f'[PipelineVAEWorker] cache continuation '
                f'{"on" if cont_ok else "off"} max_abs={delta:.4f} '
                f'first_frames={first_frames}',
                flush=True,
            )
        except Exception as exc:
            cont_ok = False
            print(f'[PipelineVAEWorker] cache continuation off ({exc})', flush=True)
        vae.model.clear_decode_cache()

    if args.socket.startswith('tcp://'):
        host, _, port = args.socket[len('tcp://'):].rpartition(':')
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((host or '0.0.0.0', int(port)))
    else:
        if os.path.exists(args.socket):
            os.remove(args.socket)
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(args.socket)
    listener.listen(4)
    print(f'[PipelineVAEWorker] ready {args.socket}', flush=True)
    cache_tail = None
    cache_run = None
    try:
        while True:
            conn, _ = listener.accept()
            _fyp_accepted = _fyp_boundary.now()
            _fyp_trace = None
            _fyp_error = None
            try:
                with conn:
                    request = recv_object(conn)
                    _fyp_received = _fyp_boundary.now()
                    if request is None:
                        continue
                    if request.get('op') == 'ping':
                        send_object(conn, {
                            'status': 'ready',
                            'warmup_ms': warmup_ms,
                            'compiled': not args.no_compile,
                        })
                        continue
                    if request.get('op') == 'stop':
                        send_object(conn, {'status': 'stopping'})
                        break
                    if request.get('op') != 'decode':
                        send_object(conn, {'error': 'unknown operation'})
                        continue
                    _fyp_trace = _fyp_boundary.begin(request.get('_fyp_boundary'), 'backend')
                    _fyp_boundary.mark(_fyp_trace, 'accepted', _fyp_accepted)
                    _fyp_boundary.mark(_fyp_trace, 'request_received', _fyp_received)
                    try:
                        bg_lock, background_reference_id = select_background_reference(
                            bg_lock, background_reference_id,
                            request.get('background_reference_id'),
                        )
                    except ValueError as exc:
                        _fyp_error = type(exc).__name__
                        send_object(conn, {'error': str(exc)})
                        continue
                    started = time.perf_counter()
                    _fyp_boundary.mark(_fyp_trace, 'latent_transfer_start')
                    bits = request['latent_bits']
                    latent = torch.from_numpy(bits).view(torch.bfloat16).to(device)
                    transfer_ms = (time.perf_counter() - started) * 1000
                    _fyp_boundary.mark(_fyp_trace, "latent_transfer_host_return")
                    decode_started = time.perf_counter()
                    _fyp_boundary.mark(_fyp_trace, "decode_body_start")
                    drop_frames = int(request.get('drop_frames', 0))
                    want_early = bool(request.get('early_emit')) and early_ok
                    fresh = int(request.get('fresh_latents') or 0)
                    run_key = request.get('background_reference_id')
                    if cache_run != run_key:
                        cache_tail = None
                        cache_run = run_key
                    prefix_rgb = None
                    prefix_sr_ms = 0.0
                    prefix_decode_ms = 0.0
                    continued = False
                    decode_latent = latent
                    emit_drop = drop_frames
                    if (
                        want_early and cont_ok and fresh > 0
                        and latent.ndim == 4 and fresh < int(latent.shape[1])
                        and cache_tail is not None
                    ):
                        ctx = latent[:, :int(latent.shape[1]) - fresh]
                        if (
                            cache_tail.shape == ctx.shape
                            and torch.equal(cache_tail, ctx)
                        ):
                            continued = True
                            decode_latent = latent[:, int(latent.shape[1]) - fresh:]
                            emit_drop = 0
                    with torch.no_grad(), torch.autocast(
                        'cuda', dtype=torch.bfloat16
                    ):
                        if want_early:
                            # 4 frames is 0.2 s at 20 fps: enough to cross the
                            # speech offset, and the rest of the stage is still
                            # decoding while those frames are on the wire.
                            # A cache hit skips the 3 context latents already
                            # decoded by the previous stage.
                            need = emit_drop + 4
                            held = []
                            seen = 0
                            for piece in _iter_latent_frames(
                                vae, decode_latent, clear=not continued,
                            ):
                                held.append(piece)
                                seen += int(piece.shape[2])
                                if prefix_rgb is None and seen >= need:
                                    _fyp_boundary.mark(_fyp_trace, "prefix_original_sync_start")
                                    torch.cuda.synchronize(device)
                                    _fyp_boundary.mark(_fyp_trace, "prefix_original_sync_end")
                                    prefix_decode_ms = (
                                        time.perf_counter() - decode_started
                                    ) * 1000
                                    cat = torch.cat(held, dim=2)
                                    prefix_rgb, prefix_sr_ms = _finish_videos(
                                        cat[:, :, emit_drop:emit_drop + 4],
                                        upscaler, bg_lock, sr_blend, _fyp_trace, "prefix",
                                    )
                                    # Send before the remaining latents so the
                                    # browser can open the mouth while they decode.
                                    send_object(conn, {
                                        'partial': True,
                                        'rgb': prefix_rgb,
                                        'continued': continued,
                                        'background_reference_id': background_reference_id,
                                        'background_reference_frames': bg_lock.seen_frames if bg_lock is not None else 0,
                                        'background_corrected_stages': bg_lock.corrected_stages if bg_lock is not None else 0,
                                        'transfer_ms': transfer_ms,
                                        'decode_ms': prefix_decode_ms,
                                        'sr_ms': prefix_sr_ms,
                                    }, _fyp_trace, 'prefix')
                                    if continued:
                                        print(
                                            f'[PipelineVAEWorker] continued prefix '
                                            f'{prefix_decode_ms:.0f} ms',
                                            flush=True,
                                        )
                                    rest = cat[:, :, emit_drop + 4:]
                                    held = [rest] if int(rest.shape[2]) else []
                            if prefix_rgb is None:
                                videos = torch.cat(held, dim=2)
                                if emit_drop:
                                    videos = videos[:, :, emit_drop:]
                            else:
                                videos = torch.cat(held, dim=2) if held else None
                            if fresh > 0 and int(latent.shape[1]) > fresh:
                                ctx_len = int(latent.shape[1]) - fresh
                                cache_tail = latent[:, -ctx_len:].detach().clone()
                                cache_run = run_key
                            else:
                                cache_tail = None
                        else:
                            videos = vae.decode(latent)
                            if drop_frames:
                                videos = videos[:, :, drop_frames:]
                            # Compiled decode clears the causal cache on the way out.
                            cache_tail = None
                    _fyp_boundary.mark(_fyp_trace, "decode_original_sync_start")
                    torch.cuda.synchronize(device)
                    _fyp_boundary.mark(_fyp_trace, "decode_original_sync_end")
                    decode_ms = (time.perf_counter() - decode_started) * 1000
                    if videos is None:
                        rgb = prefix_rgb[:0]
                        sr_ms = 0.0
                    else:
                        rgb, sr_ms = _finish_videos(
                            videos, upscaler, bg_lock, sr_blend, _fyp_trace, "final",
                        )
                    send_object(conn, {
                        'partial': False,
                        'rgb': rgb,
                        'background_reference_id': background_reference_id,
                        'background_reference_frames': bg_lock.seen_frames if bg_lock is not None else 0,
                        'background_corrected_stages': bg_lock.corrected_stages if bg_lock is not None else 0,
                        'transfer_ms': transfer_ms,
                        'decode_ms': decode_ms,
                        'sr_ms': sr_ms,
                    }, _fyp_trace, 'final')
            except (ConnectionError, OSError) as exc:
                _fyp_error = type(exc).__name__
                cache_tail = None
                print(f'[PipelineVAEWorker] client disconnected: {exc}', flush=True)
                continue
            finally:
                _fyp_boundary.mark(_fyp_trace, "connection_scope_end")
                _fyp_boundary.finish(_fyp_trace, _fyp_error or (sys.exc_info()[0].__name__ if sys.exc_info()[0] else None))
    finally:
        listener.close()
        try:
            os.remove(args.socket)
        except OSError:
            pass


if __name__ == '__main__':
    main()
