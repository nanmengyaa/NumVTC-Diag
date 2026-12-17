"""Prepare a private, hash-checked view of a separately acquired provider snapshot."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile

RESOURCES = Path(__file__).resolve().parents[1] / "resources"
MODELS = {"ds": "deepseek-ai/DeepSeek-OCR", "ds2": "deepseek-ai/DeepSeek-OCR-2",
          "qwen": "Qwen/Qwen2.5-VL-7B-Instruct"}


def load(name, model):
    with (RESOURCES / name).open() as f:
        return {r["file"]: r for r in csv.DictReader(f) if r["resource"] == model}


def prepare(tag, source, dest):
    model = MODELS[tag]
    data = load("provider_matches.csv", model)
    if len(data) != (14 if tag == "qwen" else 15):
        raise ValueError("Incomplete inventory")
    if tag != "ds2":
        original = load("snapshot_files.csv", model)
        if {k: r["sha256"] for k, r in data.items()} != {k: r["sha256"] for k, r in original.items()}:
            raise ValueError("Original inventory mismatch")
    if dest.exists() or dest.is_symlink() or dest.is_relative_to(source) or dest.is_relative_to(RESOURCES.parent):
        raise ValueError("Use a new sibling directory outside the source and repository")
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        output = Path(temp) / "checked"
        output.mkdir()
        for name, row in data.items():
            if Path(name).name != name or name in (".", ".."):
                raise ValueError("Bad name")
            target = output / name
            if row["match"] == "1":
                target.symlink_to((source / name).resolve(strict=True))
            elif tag in ("ds", "ds2") and name == "configuration.json":
                # Recreate only the historical provider metadata. Never import model code.
                settings = dict(framework="pytorch", task="image-text-to-text", allow_remote=True)
                target.write_bytes(json.dumps(settings).encode())
            elif tag == "ds" and name == "LICENSE":
                target.write_bytes((source / name).read_bytes().replace(b"\r\n", b"\n"))
            else:
                raise ValueError("No approved reconstruction for " + name)
            with target.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != row["sha256"]:
                    raise ValueError("Historical SHA-256 mismatch for " + name)
        output.rename(dest)
    print("PASS", model, len(data), "files. Keep the source in place and review all code before use.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=MODELS)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    a = parser.parse_args()
    if a.destination.is_symlink():
        parser.error("Refusing a linked destination")
    prepare(a.tag, a.source.resolve(strict=True), a.destination.resolve())
