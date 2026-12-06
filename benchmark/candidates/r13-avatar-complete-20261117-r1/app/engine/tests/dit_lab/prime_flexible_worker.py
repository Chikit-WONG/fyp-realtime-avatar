"""Prime isolated flexible DiT shapes before starting the gateway."""
import argparse
import asyncio
from dataclasses import replace
import logging
from pathlib import Path
import time

import engine  # Registers the upstream package paths.
from engine.tests.action_lab.arms import control_arm
from engine.tests.action_lab.run import run_arm
from engine.tests.motion_eval.replay import upload_avatar
from server.avatar.live import AvatarLive, AvatarUnavailable


async def prime(args):
    original_wait = AvatarLive.wait_until_warm

    async def wait_for_compilation(self):
        # This standalone maintenance process is the only caller with a longer
        # deadline. The gateway retains its normal 45-second readiness limit.
        deadline = time.monotonic() + args.timeout
        while True:
            try:
                return await original_wait(self)
            except AvatarUnavailable as error:
                if str(error) != "LiveAct run did not produce warmup video within 45s":
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError("isolated worker compilation timed out") from error
                logging.info("Compilation continues before gateway startup")

    AvatarLive.wait_until_warm = wait_for_compilation
    try:
        avatar = await upload_avatar(args.url, args.avatar)
        await run_arm(
            arm=replace(control_arm(), prelude_sec=8, tail_sec=10),
            url=args.url, avatar_id=avatar, out_dir=args.output,
            warm_timeout=args.timeout + 45, resolution=args.resolution,
            speak=True, voice=str(args.voice), label="control",
            chunk_schedule=args.chunk_schedule,
        )
    finally:
        AvatarLive.wait_until_warm = original_wait


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--avatar", type=Path, required=True)
    parser.add_argument("--voice", type=Path, default=Path("engine/assets/voice.wav"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--resolution", default="416x720")
    parser.add_argument("--chunk-schedule", choices=("1,2", "1,2,4"), default="1,2,4")
    args = parser.parse_args()
    if args.timeout < 45:
        parser.error("--timeout must allow the normal warmup deadline")
    args.output.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO)
    asyncio.run(prime(args))


if __name__ == "__main__":
    main()
