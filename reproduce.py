"""Public CPU checks and explicit, opt-in stages for a new independent study."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import sys
import tempfile

BASE = Path(__file__).resolve().parent
sys.path[:0] = [str(BASE / "reader"), str(BASE)]
import preparation as prep
import runs
import receipts


def doctor(deepseek=None, wiki=None, qwen=None):
    from matplotlib import get_data_path
    import verify
    verify.sources()
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        prep.transfer_protocol(scratch)
        for code in prep.STAGE2:
            prep.require((BASE / "experiment" / prep.EXP / "stage2" / (code + ".py")).is_file(),
                         "Missing page generator")
        for seed in prep.SEEDS:
            for model in prep.MODELS:
                for command in runs.commands(seed, model):
                    root = BASE / ("reader" if command[0] == "runs.py" else "experiment")
                    prep.require((root / command[0]).is_file(), "Missing driver")
    for provider, location in (("Matplotlib fonts", Path(get_data_path()) / "fonts/ttf"),
                               ("Salesforce/wikitext", wiki)):
        if location is None:
            continue
        for r in prep.rows(BASE / "input_fingerprints.csv"):
            if r["resource"] == provider:
                f = location / r["upstream_file"]
                prep.require(f.stat().st_size == int(r["bytes"]) and prep.sha(f) == r["sha256"],
                             "File mismatch in " + provider)
        print("Verified", provider)
    for provider, directory in ((prep.MODEL, deepseek), ("Qwen/Qwen2.5-VL-7B-Instruct", qwen)):
        if directory is not None:
            print("Verified", provider, len(prep.snapshot(provider, directory)), "files")
    print("PASS protocol, fonts and nine command routes. Unspecified external inputs are unchecked.")
    for package in ("torch", "torchvision", "transformers", "pyarrow", "scikit-learn"):
        try:
            print(package, importlib.metadata.version(package))
        except importlib.metadata.PackageNotFoundError:
            print(package, "absent (optional for public CPU checks)")


def plan():
    for seed in prep.SEEDS:
        for model in prep.MODELS:
            print("python3 -IB reproduce.py fit WORK", seed, model)
            print("python3 -IB reproduce.py decode WORK", seed, model)
    print("python3 -IB reproduce.py score WORK")


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    commands.add_parser("fixtures")
    for name in ("doctor", "build"):
        item = commands.add_parser(name)
        if name == "build":
            item.add_argument("work", type=Path)
        else:
            item.add_argument("--qwen", type=Path)
        item.add_argument("--wiki", type=Path, required=name == "build")
        item.add_argument("--deepseek", type=Path, required=name == "build")
    for name in ("fit", "decode", "score"):
        item = commands.add_parser(name)
        item.add_argument("work", type=Path)
        if name != "score":
            item.add_argument("seed", type=int, choices=prep.SEEDS)
            item.add_argument("model", choices=prep.MODELS)
    item = commands.add_parser("sroie")
    item.add_argument("archive", type=Path)
    item.add_argument("--readings", type=Path)
    a = parser.parse_args()
    if a.command == "plan":
        plan()
    elif a.command == "doctor":
        doctor(a.deepseek, a.wiki, a.qwen)
    elif a.command == "fixtures":
        import fixtures
        fixtures.run()
    elif a.command == "sroie":
        receipts.run(BASE, a.archive.resolve(), a.readings)
    elif a.command == "build":
        doctor(a.deepseek, a.wiki)
        prep.build(a.work.resolve(), a.wiki.resolve(), a.deepseek.resolve())
    elif a.command == "score":
        root = runs.validate_work(a.work.resolve())
        prep.launch(root, "runs.py", "score", tools=True)
    else:
        runs.fit_or_decode(a.work.resolve(), a.command, a.seed, a.model)


if __name__ == "__main__":
    main()
