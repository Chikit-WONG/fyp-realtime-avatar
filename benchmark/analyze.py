"""Analyze annotated JSONL traces. Never generate or claim model measurements."""
import argparse
import json
from pathlib import Path
from metrics import measure, summarize, paired_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline")
    parser.add_argument("--candidate")
    parser.add_argument("--metric", default="interrupt_video_stop_ms")
    args = parser.parse_args()
    if bool(args.baseline) != bool(args.candidate):
        parser.error("--baseline and --candidate must be provided together")
    traces = [json.loads(s) for s in args.traces.read_text(encoding="utf-8").splitlines() if s.strip()]
    rows = [measure(t) for t in traces]
    result = {"schema_version":1,"input_attempt_n":len(rows),"formal_summary":summarize(rows),
              "excluded_nonformal_attempt_n":sum(r["phase"] != "formal" for r in rows)}
    if args.baseline:
        result["paired_comparison"] = paired_comparison(rows,args.baseline,args.candidate,args.metric)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write("\n")
    print(f"Saved {args.output}. Formal attempts: {len(rows)-result['excluded_nonformal_attempt_n']}; no measurements were collected by this command.")


if __name__ == "__main__":
    main()
