import argparse
import asyncio
import json
import time

import websockets


async def main(url: str):
    started = time.perf_counter()
    terminal = False
    reply_done = False
    async with websockets.connect(url, max_size=32 << 20) as ws:
        hello = json.loads(await ws.recv())
        if hello.get("type") != "hello" or hello.get("components", {}).get("avatar") is None:
            raise RuntimeError("测试服务必须启用 LiveAct 并返回 hello 握手")
        print("hello", hello.get("components"))
        await ws.send(json.dumps({
            "type": "text",
            "text": "请用一句简短的话介绍你自己。",
        }, ensure_ascii=False))
        while time.perf_counter() - started < 45:
            raw = await asyncio.wait_for(ws.recv(), timeout=45)
            if isinstance(raw, bytes):
                continue
            msg = json.loads(raw)
            kind = msg.get("type")
            elapsed = (time.perf_counter() - started) * 1000
            if kind in {
                "llm_delta", "avatar_status", "avatar_first_frame",
                "avatar_chunk", "avatar_stream_ready", "avatar_audio_start",
                "avatar_done", "bot_speaking", "bot_done", "avatar_error", "log",
            }:
                compact = {k: v for k, v in msg.items() if k not in {"image_base64", "data"}}
                print(f"{elapsed:8.1f}ms", compact)
            if kind == "avatar_stream_ready":
                await ws.send(json.dumps({
                    "type": "avatar_play_ready", "run_id": msg["run_id"],
                }))
            elif kind == "avatar_done":
                terminal = True
            elif kind == "avatar_error":
                raise RuntimeError(msg.get("message") or "LiveAct generation failed")
            elif kind == "bot_done":
                await ws.send(json.dumps({"type": "playback_done"}))
                reply_done = True
            if terminal and reply_done:
                break
        if not (terminal and reply_done):
            raise TimeoutError("未同时收到 avatar_done 和 bot_done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="显式连接指定测试服务并运行真实生成；不属于默认离线测试。")
    parser.add_argument("--url", required=True, help="已准备好的测试服务 WebSocket URL，例如 ws://127.0.0.1:18000/ws")
    parser.add_argument("--timeout", type=float, default=90.0, help="整个检查的最长秒数")
    args = parser.parse_args()
    if not args.url.startswith(("ws://", "wss://")):
        parser.error("--url 必须是 ws:// 或 wss:// URL")
    if args.timeout <= 0:
        parser.error("--timeout 必须大于 0")
    asyncio.run(asyncio.wait_for(main(args.url), timeout=args.timeout))
