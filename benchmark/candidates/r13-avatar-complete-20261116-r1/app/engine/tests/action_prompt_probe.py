"""Probe persona/action agreement against a running OpenAI-compatible LLM."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import urllib.request

FIXTURE = Path(__file__).parent / "fixtures/avatar_actions/semantic_cases.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--model", default="gemma-4-26B-A4B-it")
    parser.add_argument("--lang", choices=("all", "zh", "hi"), default="all")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    # Install exactly the parser/policy used by the gateway; no lifespan or
    # model runtime is started. Synthetic inputs contain no real user data.
    from engine import app, host_prompt, tts_delivery  # noqa: F401
    from server.llm.control import ReplyControl
    from server.config import compose_system_prompt

    fixture = json.loads(FIXTURE.read_text())
    results = []
    for case in fixture["cases"]:
        lang = case.get("lang", "zh")
        if args.lang != "all" and args.lang != lang:
            continue
        system = (host_prompt.compose_host_prompt(case["persona"]) + "\n\n" + tts_delivery.RULES
                  if lang == "zh" else compose_system_prompt(case["persona"], lang, "host"))
        messages = [{"role": "system", "content": system},
                    *case["history"], {"role": "user", "content": case["user"]}]
        payload = {"model": args.model, "messages": messages, "max_tokens": 256,
                   "temperature": fixture["temperature"], "stream": False}
        request = urllib.request.Request(
            args.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.load(response)
        text = result["choices"][0]["message"]["content"]
        ctrl = ReplyControl(user_text=case["user"])
        spoken = ctrl.feed(text) + ctrl.flush()
        item = {"id": case["id"], "lang": lang, "action": ctrl.act, "raw_action": ctrl.raw_act,
                "spoken": spoken.strip(), "expected_action": case["expected_action"],
                "allowed_actions": case.get("allowed_actions", [case["expected_action"]]),
                "action_matches": ctrl.act in case.get("allowed_actions", [case["expected_action"]]), "reply": text}
        results.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"model": args.model, "results": results}, ensure_ascii=False, indent=2) + "\n")
    # Matching IDs does not establish semantic agreement of a custom motion
    # and its spoken line. Review the returned description/text together.
    return 0 if all(item["action_matches"] for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
