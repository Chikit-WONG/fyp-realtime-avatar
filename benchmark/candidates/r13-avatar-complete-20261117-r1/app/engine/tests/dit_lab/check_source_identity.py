"""Offline diagnostic against one avatar; not an identity or lip-sync ground truth."""
import argparse
import json
from pathlib import Path
import statistics

import torch
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--avatar", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True, help="name=package directory")
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    det = MTCNN(image_size=160, margin=8, post_process=True, device=args.device)
    net = InceptionResnetV1(pretrained=None, classify=True, num_classes=8631).to(args.device).eval()
    net.load_state_dict(torch.load(args.weights, map_location=args.device, weights_only=True))
    net.classify = False
    with torch.inference_mode():
        face = det(Image.open(args.avatar).convert("RGB"))
        if face is None:
            raise ValueError("reference avatar face not found")
        reference = torch.nn.functional.normalize(net(face[None].to(args.device)), dim=1)
        results = {}
        for name, path in (s.split("=", 1) for s in args.run):
            root = Path(path)
            rows = [json.loads(line) for line in (root / "frames.jsonl").read_text().splitlines()]
            scores, missing = [], 0
            for row in rows[::8]:
                face = det(Image.open(root / row["file"]).convert("RGB"))
                if face is None:
                    missing += 1
                    continue
                embedding = torch.nn.functional.normalize(net(face[None].to(args.device)), dim=1)
                scores.append({"index": row["index"], "pts_ms": row["pts_ms"],
                               "cosine": float((embedding * reference).sum())})
            values = [s["cosine"] for s in scores]
            results[name] = {"samples": len(values), "missing": missing,
                             "mean": statistics.mean(values), "min": min(values), "scores": scores}
            print(json.dumps({"run": name, **{k: v for k, v in results[name].items() if k != "scores"}}), flush=True)
    args.output.write_text(json.dumps({"method": "FaceNet VGGFace2, every eighth unique source frame; diagnostic only",
                                      "results": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
