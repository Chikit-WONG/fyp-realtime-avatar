"""Verify the shared snapshot, or reconstruct it into a new directory without running it."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
from tempfile import TemporaryDirectory


def relative_path(value):
    path = PurePosixPath(value)
    # A source name must have the same relative meaning on Windows and POSIX.
    invalid_chars = '<>:"\\|?*'
    if (not path.parts or path.is_absolute() or path.as_posix() != value
            or any(ch in invalid_chars or ord(ch) < 32 for ch in value)
            or any(part.endswith((" ", ".")) or PureWindowsPath(part).is_reserved() for part in path.parts)):
        raise ValueError(f"Invalid snapshot path: {value}")
    return path


def verify_or_copy(index, candidate_dir, destination=None):
    repo = candidate_dir.parents[2]
    base = repo / relative_path(index["base_directory"])
    sources = {"base": base, "override": candidate_dir / "overrides"}
    for name, record in index["files"].items():
        rel = relative_path(name)
        source = sources[record["from"]] / rel
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise ValueError(f"Snapshot hash mismatch: {name}")
        if destination is not None:
            target = destination / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as output:
                output.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, help="A new directory to create after verification")
    args = parser.parse_args()
    candidate = Path(__file__).resolve().parent
    index = json.loads((candidate / "source-index.json").read_text(encoding="utf-8"))
    if args.output is None:
        verify_or_copy(index, candidate)
    else:
        output = args.output.resolve()
        if output.exists():
            parser.error("Choose a new directory; the output path already exists.")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=".r13-snapshot-") as tmp:
            tree = Path(tmp) / "source"
            tree.mkdir()
            verify_or_copy(index, candidate, tree)
            if output.exists():
                raise FileExistsError(output)
            tree.rename(output)
    print(f"Verified {len(index['files'])} source files for job {index['job']}.")


if __name__ == "__main__":
    main()
