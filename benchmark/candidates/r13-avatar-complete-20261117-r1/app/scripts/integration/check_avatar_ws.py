import argparse
import asyncio
import json
import time

import websockets


async def run(url: str):
    started = time.monotonic()

    def stamp():
        return round((time.monotonic() - started) * 1000)

    async with websockets.connect(url, max_size=8 * 1024 * 1024) as ws:
        hello = json.loads(await ws.recv())
        if hello.get("type") != "hello" or hello.get("components", {}).get("avatar") is None:
            raise RuntimeError("测试服务必须启用 LiveAct 并返回 hello 握手")
        print(stamp(), "hello", hello.get("components", {}).get("avatar"), flush=True)
        await ws.send(json.dumps({
            "type": "avatar_test",
            "text": "你好，这是第一次LiveAct打断测试。我会说得稍微长一点，以便在连续视频播放时中途打断。",
        }, ensure_ascii=False))
        stop_scheduled = False
        phase = 1
        pcm = 0
        while True:
            raw = await ws.recv()
            if isinstance(raw, bytes):
                continue
            message = json.loads(raw)
            kind = message.get("type")
            if kind == "pcm":
                pcm += 1
                continue
            print(stamp(), "phase", phase, kind, {
                key: message.get(key)
                for key in ("state", "run_id", "index", "frames", "elapsed_ms", "ttff_ms", "message")
                if message.get(key) is not None
            }, flush=True)
            if kind == "avatar_stream_ready":
                await ws.send(json.dumps({"type": "avatar_play_ready", "run_id": message["run_id"]}))
            elif kind == "avatar_audio_start" and phase == 1 and not stop_scheduled:
                stop_scheduled = True

                async def stop_later():
                    await asyncio.sleep(0.5)
                    await ws.send(json.dumps({"type": "avatar_stop"}))

                asyncio.create_task(stop_later())
            elif kind == "avatar_stopped" and phase == 1:
                print(stamp(), "phase1_pcm_chunks", pcm, flush=True)
                phase, pcm = 2, 0
                await ws.send(json.dumps({
                    "type": "avatar_test",
                    "text": "打断已经恢复。这是第二次LiveAct连续视频生成测试。",
                }, ensure_ascii=False))
            elif kind == "avatar_done" and phase == 2:
                print(stamp(), "phase2_pcm_chunks", pcm, flush=True)
                break
            elif kind == "avatar_error":
                raise RuntimeError(message.get("message"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="显式连接指定测试服务并运行真实生成；不属于默认离线测试。")
    parser.add_argument("--url", required=True, help="已准备好的测试服务 WebSocket URL，例如 ws://127.0.0.1:18000/ws")
    parser.add_argument("--timeout", type=float, default=90.0, help="整个检查的最长秒数")
    args = parser.parse_args()
    if not args.url.startswith(("ws://", "wss://")):
        parser.error("--url 必须是 ws:// 或 wss:// URL")
    if args.timeout <= 0:
        parser.error("--timeout 必须大于 0")
    asyncio.run(asyncio.wait_for(run(args.url), timeout=args.timeout))
