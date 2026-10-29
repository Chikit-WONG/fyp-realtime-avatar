#!/usr/bin/env python3
"""Build an allowlisted LTX inference archive; no network, installs, torch or GPU use."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tomllib

from preflight import load_manifest, run_checks

HERE = Path(__file__).resolve().parent


def runtime_packages(lock):
    """Follow the lock's default dependency edges for CPython 3.12 Linux x86_64."""
    from packaging.markers import Marker, default_environment

    env = default_environment()
    env.update(python_version="3.12", python_full_version="3.12.10", sys_platform="linux",
               platform_system="Linux", platform_machine="x86_64", os_name="posix",
               implementation_name="cpython", implementation_version="3.12.10",
               platform_python_implementation="CPython", extra="")
    packages = lock["package"]
    pending = [{"name": "ltx-pipelines"}, {"name": "sentencepiece"}, {"name": "protobuf"},
               {"name": "torchvision", "version": "0.22.1+cu128"}]
    chosen = {}
    while pending:
        edge = pending.pop()
        if edge.get("marker") and not Marker(edge["marker"]).evaluate(env):
            continue
        candidates = [p for p in packages if p["name"] == edge["name"]
                      and (not edge.get("version") or p["version"] == edge["version"])
                      and (not edge.get("source") or p["source"] == edge["source"])]
        if len(candidates) != 1:
            candidates = [p for p in candidates if not p.get("resolution-markers") or
                          any(Marker(m).evaluate(env) for m in p["resolution-markers"])]
        if len(candidates) != 1:
            raise ValueError(f"Ambiguous locked dependency: {edge['name']}")
        package = candidates[0]
        old = chosen.get(package["name"])
        if old:
            if old["version"] != package["version"]:
                raise ValueError(f"Conflicting locked dependency: {package['name']}")
            continue
        chosen[package["name"]] = package
        pending.extend(package.get("dependencies", []))
    forbidden = {"ltx-distillation", "ltx-trainer", "ltx-causal", "truss", "tensorrt-llm", "xformers"}
    if forbidden.intersection(chosen):
        raise ValueError("Inference dependency graph unexpectedly contains training/optional components")
    return [chosen[k] for k in sorted(chosen) if k not in {"ltx-core", "ltx-pipelines"}]


def requirements_and_wheels(packages):
    """Choose exact wheel URLs/hashes for Linux glibc >=2.28, without downloading."""
    from packaging.tags import compatible_tags, cpython_tags
    from packaging.utils import parse_wheel_filename
    from urllib.parse import unquote, urlsplit

    platforms = [f"manylinux_2_{n}_x86_64" for n in range(28, 4, -1)]
    platforms += ["manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64", "linux_x86_64"]
    tags = list(cpython_tags((3, 12), abis=["cp312"], platforms=platforms))
    tags += list(compatible_tags((3, 12), interpreter="cp312", platforms=platforms))
    rank = {tag: index for index, tag in reversed(list(enumerate(tags)))}
    lines, wheels = [], []
    for package in packages:
        choices = []
        for item in package.get("wheels", []):
            filename = unquote(urlsplit(item["url"]).path.rsplit("/", 1)[-1])
            _, _, _, wheel_tags = parse_wheel_filename(filename)
            scores = [rank[tag] for tag in wheel_tags if tag in rank]
            if scores:
                choices.append((min(scores), filename, item))
        if not choices:
            raise ValueError(f"No cp312 Linux x86_64 binary wheel in lock for {package['name']}")
        _, filename, item = min(choices, key=lambda x: x[0])
        lines.append(f"{package['name']}=={package['version']} --hash={item['hash']}")
        wheels.append({"name": package["name"], "version": package["version"],
                       "filename": filename, **item})
    return "\n".join(lines) + "\n", wheels


def add_bytes(archive, name, contents):
    info = tarfile.TarInfo(name)
    info.size, info.mode, info.mtime = len(contents), 0o644, 0
    archive.addfile(info, io.BytesIO(contents))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE.parents[1] / "tavus-ltx-falconv2-study")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a new archive name to preserve the previous artifact.")
    checks = run_checks("prepare", source=args.source)
    if checks["blockers"]:
        raise SystemExit(json.dumps(checks["blockers"]))
    manifest = load_manifest()
    source = args.source.resolve()
    requirements, wheels = requirements_and_wheels(runtime_packages(tomllib.loads((source / "uv.lock").read_text())))
    entries = {}
    relative_paths = [Path(name) for name in ("LICENSE", "pyproject.toml", "uv.lock")]
    for package in ("ltx-core", "ltx-pipelines"):
        base = source / "packages" / package
        relative_paths.append((base / "README.md").relative_to(source))
        relative_paths.extend(p.relative_to(source) for p in base.rglob("*") if p.is_file()
                              and p.suffix in {".py", ".toml", ".json", ".yaml", ".yml", ".txt"}
                              and not any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(base).parts))
    for rel in sorted(set(relative_paths)):
        path = source / rel
        if path.is_symlink() or not path.resolve().is_relative_to(source):
            raise ValueError(f"Refusing non-local/symlink source: {rel}")
        entries[f"{manifest['source']['remote_directory']}/{rel.as_posix()}"] = path.read_bytes()
    for item in manifest["evaluation"]["smoke_inputs"]:
        entries[item["destination"]] = (source / item["source_relative_path"]).read_bytes()
    for name in ("ltx_benchmark.py", "ltx_install_offline.sh", "ltx_download_wheels.py", "ltx_cpu_stage.sh", "ltx_DEPLOYMENT.md", "ltx_gemma_checksums.json", "ltx_gemma.sha256"):
        entries[f"tools/{name}"] = (HERE / name).read_bytes()
    entries["tools/ltx_runtime_requirements.txt"] = requirements.encode()
    entries["tools/ltx_wheels.json"] = json.dumps({"target": "CPython 3.12 Linux x86_64 glibc>=2.28",
        "source_uv_lock_sha256": hashlib.sha256((source / "uv.lock").read_bytes()).hexdigest(),
        "download_total_bytes": sum(w.get("size", 0) for w in wheels), "wheels": wheels}, indent=2).encode()
    entries["tools/ltx_assets_manifest.json"] = json.dumps(manifest, indent=2).encode()
    inventory = {name: {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
                 for name, data in sorted(entries.items())}
    entries["tools/ltx_archive_inventory.json"] = json.dumps(inventory, indent=2).encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.output, "w:gz", format=tarfile.PAX_FORMAT) as archive:
        for name, data in sorted(entries.items()):
            add_bytes(archive, name, data)
    print(json.dumps({"archive": str(args.output.resolve()), "archive_bytes": args.output.stat().st_size,
                      "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(), "file_count": len(entries),
                      "wheel_count": len(wheels), "wheel_bytes": sum(w.get("size", 0) for w in wheels)}, indent=2))


if __name__ == "__main__":
    main()
