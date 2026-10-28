"""Read-only CPU checks. Specification validity is never runtime acceptance."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys

ROOT = Path(__file__).resolve().parents[1]


def safe_relative(value):
    if not isinstance(value,str) or not value or "\\" in value or ":" in value:
        raise ValueError("Expected a nonempty portable relative path")
    path=PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or str(path)==".":
        raise ValueError("Path escapes project")
    return path


def check(root, scope="specification"):
    errors=[]; blockers=[]
    try:
        sources=json.loads((root/"provenance/sources.lock.json").read_text(encoding="utf-8"))
        models=json.loads((root/"provenance/models.lock.json").read_text(encoding="utf-8"))
        protocol=json.loads((root/"benchmark/protocol.json").read_text(encoding="utf-8"))
        for source in sources["sources"]:
            if not re.fullmatch(r"[0-9a-f]{40}",source["revision"]): raise ValueError("Source revision is not immutable")
            notice=root/safe_relative(source["license_file"])
            if hashlib.sha256(notice.read_bytes()).hexdigest()!=source["license_sha256"]:
                raise ValueError("Source license hash mismatch: "+source["name"])
        paths=set()
        for model in models["models"]:
            if not re.fullmatch(r"[0-9a-f]{40}",model["revision"]): raise ValueError("Model revision is not immutable")
            if model["private"] or model["gated"]: raise ValueError("Unexpected private/gated model")
            subdir=safe_relative(model["model_subdir"])
            for item in model["files"]:
                rel=subdir/safe_relative(item["path"])
                if str(rel) in paths: raise ValueError("Duplicate model target")
                paths.add(str(rel))
                algorithm,digest=("sha256",item["sha256"]) if "sha256" in item else ("git_blob_sha1",item["git_blob_sha1"])
                if not re.fullmatch(r"[0-9a-f]{64}" if algorithm=="sha256" else r"[0-9a-f]{40}",digest): raise ValueError("Missing model content checksum")
            if sum(f["size"] for f in model["files"])!=model["selected_bytes"]: raise ValueError("Model size total mismatch")
            if model["license_review_status"].startswith("pending"):
                blockers.append({"kind":"license","component":model["repo"],"detail":model["license_review_status"]})
        if protocol["gpu_execution_authorized_by_this_file"] is not False or protocol["company_data_included"] is not False:
            raise ValueError("Protocol changes approved scope")
        # Actual recordings and startup are separate from public-source readiness.
        for relative in ("runtime/acceptance/environment-resolution.json",
                         "runtime/acceptance/integration-cpu.json",
                         "runtime/acceptance/asset-consent.json",
                         "runtime/acceptance/gpu-budget-authorization.json",
                         "runtime/acceptance/model-content-verification.json"):
            receipt=root/relative
            if not receipt.exists():
                blockers.append({"kind":"missing_runtime_evidence","file":relative})
            elif json.loads(receipt.read_text(encoding="utf-8")).get("passed") is not True:
                blockers.append({"kind":"runtime_evidence_not_passed","file":relative})
        missing=sum(not (root/"runtime/models"/path).is_file() for path in paths)
        if missing: blockers.append({"kind":"model_files_missing","count":missing})
        # Receipt existence is a readiness report, not a scheduler guard or legal approval.
        # Hash validation of large files belongs to the actual download verification step.
    except (ValueError,KeyError,TypeError,OSError) as exc:
        errors.append(str(exc))
    return {"scope":scope,"specification_valid":not errors,"runtime_ready":not errors and not blockers,
            "passed":not errors and (scope=="specification" or not blockers),
            "errors":errors,"runtime_blockers":blockers,
            "gpu_requested":False,"service_started":False,"demo_accepted":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope",choices=("specification","runtime"),default="runtime")
    args=p.parse_args(); result=check(ROOT,args.scope)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result["passed"] else 2


if __name__=="__main__":sys.exit(main())
