"""Construct new diagnostic files; original snapshots and frozen packages stay intact."""
import ast,hashlib,json,shutil,time
from pathlib import Path
S=Path(__file__).resolve().parent;src=S/'source';dst=S/'probe-r2'
def sha(b):return hashlib.sha256(b).hexdigest()
assert not dst.exists();dst.mkdir();changes=[]
def edit(name,operations):
    original=(src/name).read_bytes();raw_text=original.decode('utf8');patches=[]
    newline='\r\n' if '\r\n' in raw_text else '\n'
    text=raw_text.replace('\r\n','\n')
    assert '\r' not in text and text.replace('\n',newline).encode('utf8')==original, (name,'mixed newline')
    for old,new in operations:
        assert text.count(old)==1,(name,old[:90],text.count(old))
        text=text.replace(old,new);patches.append((old,new))
    restored=text
    for old,new in reversed(patches):
        assert restored.count(new)==1,(name,'reverse',new[:60]);restored=restored.replace(new,old)
    assert restored.replace('\n',newline).encode('utf8')==original
    assert ast.dump(ast.parse(restored))==ast.dump(ast.parse(original))
    ast.parse(text);output=text.replace('\n',newline).encode('utf8');(dst/name).write_bytes(output)
    changes.append(dict(file=name,base_sha256=sha(original),probe_sha256=sha(output),edits=len(patches),exact_source_restored_after_removing_instrumentation=True,original_entire_AST_restored=True))
    return patches

name='worker-demo-V.py';t=(src/name).read_text('utf8');start=t.index('    def _pipeline_vae_exchange(');end=t.index('    def close_pipeline_vae(',start);old=t[start:end]
new='''    def _pipeline_vae_exchange(self, request_value, on_prefix):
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

'''
patches=edit(name,[('import socket\n','import socket\nimport boundary_trace as _fyp_boundary\n'),(old,new),("                    response = self._pipeline_vae_exchange({\n                        'op': 'decode',","                    response = self._pipeline_vae_exchange({\n                        **_fyp_boundary.request_fields(_fyp_trace),\n                        'op': 'decode',")])

name='pipeline_vae_worker.py'
ops=[('import time\n','import time\nimport sys\nimport boundary_trace as _fyp_boundary\n'),
 ('def send_object(conn, value):\n    payload = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)\n    conn.sendall(struct.pack(\'!Q\', len(payload)))\n    conn.sendall(payload)',
  'def send_object(conn, value, _fyp_trace=None, _fyp_part="final"):\n    _fyp_boundary.mark(_fyp_trace, _fyp_part+"_pickle_start")\n    payload = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)\n    _fyp_boundary.mark(_fyp_trace, _fyp_part+"_pickle_done")\n    conn.sendall(struct.pack(\'!Q\', len(payload)))\n    conn.sendall(payload)\n    _fyp_boundary.mark(_fyp_trace, _fyp_part+"_send_done")'),
 ('def _finish_videos(videos, upscaler, bg_lock, sr_blend):','def _finish_videos(videos, upscaler, bg_lock, sr_blend, _fyp_trace=None, _fyp_part="final"):'),
 ('\n    sr_ms = 0.0\n','\n    _fyp_boundary.mark(_fyp_trace, _fyp_part+"_finish_start")\n    sr_ms = 0.0\n'),
 ('        if bg_lock is not None:\n            frames = bg_lock(frames)','        if bg_lock is not None:\n            _fyp_boundary.mark(_fyp_trace, _fyp_part+"_colour_start")\n            frames = bg_lock(frames)\n            _fyp_boundary.mark(_fyp_trace, _fyp_part+"_colour_end")'),
 ('        if upscaler is not None:\n            sharp = upscaler(frames, signed=False)','        if upscaler is not None:\n            _fyp_boundary.mark(_fyp_trace, _fyp_part+"_sr_start")\n            sharp = upscaler(frames, signed=False)'),
 ('        videos = (frames * 2.0 - 1.0).permute(1, 0, 2, 3).unsqueeze(0)','        if upscaler is not None:\n            _fyp_boundary.mark(_fyp_trace, _fyp_part+"_sr_end")\n        videos = (frames * 2.0 - 1.0).permute(1, 0, 2, 3).unsqueeze(0)'),
 ('        torch.cuda.synchronize(videos.device)','        _fyp_boundary.mark(_fyp_trace, _fyp_part+"_colour_sr_original_sync_start")\n        torch.cuda.synchronize(videos.device)\n        _fyp_boundary.mark(_fyp_trace, _fyp_part+"_colour_sr_original_sync_end")'),
 ('    rgb = (\n','    _fyp_boundary.mark(_fyp_trace, _fyp_part+"_pixel_pack_host_copy_start")\n    rgb = (\n'),
 ('    return rgb, sr_ms','    _fyp_boundary.mark(_fyp_trace, _fyp_part+"_pixel_pack_host_copy_end")\n    return rgb, sr_ms'),
 ('            conn, _ = listener.accept()\n            try:','            conn, _ = listener.accept()\n            _fyp_accepted = _fyp_boundary.now()\n            _fyp_trace = None\n            _fyp_error = None\n            try:'),
 ('                    request = recv_object(conn)\n                    if request is None:', '                    request = recv_object(conn)\n                    _fyp_received = _fyp_boundary.now()\n                    if request is None:'),
 ("                    try:\n                        bg_lock, background_reference_id", "                    _fyp_trace = _fyp_boundary.begin(request.get('_fyp_boundary'), 'backend')\n                    _fyp_boundary.mark(_fyp_trace, 'accepted', _fyp_accepted)\n                    _fyp_boundary.mark(_fyp_trace, 'request_received', _fyp_received)\n                    try:\n                        bg_lock, background_reference_id"),
 ("                    except ValueError as exc:\n                        send_object", "                    except ValueError as exc:\n                        _fyp_error = type(exc).__name__\n                        send_object"),
 ("                    bits = request['latent_bits']", "                    _fyp_boundary.mark(_fyp_trace, 'latent_transfer_start')\n                    bits = request['latent_bits']"),
 ('                    transfer_ms = (time.perf_counter() - started) * 1000','                    transfer_ms = (time.perf_counter() - started) * 1000\n                    _fyp_boundary.mark(_fyp_trace, "latent_transfer_host_return")'),
 ('                    decode_started = time.perf_counter()','                    decode_started = time.perf_counter()\n                    _fyp_boundary.mark(_fyp_trace, "decode_body_start")'),
 ('                                    torch.cuda.synchronize(device)','                                    _fyp_boundary.mark(_fyp_trace, "prefix_original_sync_start")\n                                    torch.cuda.synchronize(device)\n                                    _fyp_boundary.mark(_fyp_trace, "prefix_original_sync_end")'),
 ('                                        upscaler, bg_lock, sr_blend,','                                        upscaler, bg_lock, sr_blend, _fyp_trace, "prefix",'),
 ("                                        'sr_ms': prefix_sr_ms,\n                                    })", "                                        'sr_ms': prefix_sr_ms,\n                                    }, _fyp_trace, 'prefix')"),
 ('                    torch.cuda.synchronize(device)\n                    decode_ms','                    _fyp_boundary.mark(_fyp_trace, "decode_original_sync_start")\n                    torch.cuda.synchronize(device)\n                    _fyp_boundary.mark(_fyp_trace, "decode_original_sync_end")\n                    decode_ms'),
 ('                            videos, upscaler, bg_lock, sr_blend,','                            videos, upscaler, bg_lock, sr_blend, _fyp_trace, "final",'),
 ("                        'sr_ms': sr_ms,\n                    })", "                        'sr_ms': sr_ms,\n                    }, _fyp_trace, 'final')"),
 ('            except (ConnectionError, OSError) as exc:\n                cache_tail', '            except (ConnectionError, OSError) as exc:\n                _fyp_error = type(exc).__name__\n                cache_tail'),
 ('                continue\n    finally:\n        listener.close()', '                continue\n            finally:\n                _fyp_boundary.mark(_fyp_trace, "connection_scope_end")\n                _fyp_boundary.finish(_fyp_trace, _fyp_error or (sys.exc_info()[0].__name__ if sys.exc_info()[0] else None))\n    finally:\n        listener.close()')]
backend=edit(name,ops)

name='spec_open.py'
gateway=edit(name,[('                deficit = max(0.0, pacer.opening_budget_sec() - video.idle_budget_sec())','                _fyp_required = pacer.opening_budget_sec()\n                _fyp_actual = video.idle_budget_sec()\n                deficit = max(0.0, _fyp_required - _fyp_actual)'),('                                   same_pacer=getattr(self.live, "_dh_idle_pacer", None) is pacer)','                                   same_pacer=getattr(self.live, "_dh_idle_pacer", None) is pacer,\n                                   **(dict(required_budget_ms=_fyp_required*1000, actual_deficit_ms=deficit*1000,\n                                           elapsed_ms=elapsed*1000, no_progress_ms=(now-progress_at)*1000,\n                                           best_deficit_ms=best_deficit*1000)\n                                      if _flag("DH_RESERVE_PHASE_TRACE") else {}))')])
shutil.copy2(S/'boundary_trace.py',dst/'boundary_trace.py')
proof=dict(base_job='814404',baseline='AW',candidate='AX-observer-draft',changes=changes,helper_sha256=sha((dst/'boundary_trace.py').read_bytes()),default_enabled=False,no_new_CUDA_calls=True,no_new_threads=True,gate_set_clear_callbacks_unchanged=True,original_pixel_expression_unchanged=True,original_sync_calls_unchanged=True,measurement_only=True,GPU_qualified=False,GPU_submitted=False,new_reservations=0,epoch=time.time())
(S/'probe-build-r2.json').write_text(json.dumps(proof,indent=2)+'\n','utf8')
(S/'patches-r2.json').write_text(json.dumps(dict(worker=patches,backend=backend,gateway=gateway),indent=2)+'\n','utf8')
print(json.dumps(dict(changed=[x['file'] for x in changes],exact_reverse_patch_all=True,default_off=True)))
