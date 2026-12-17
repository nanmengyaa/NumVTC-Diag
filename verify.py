"""Validate the distribution and run CPU checks only, including isolated CORD fixtures."""
import ast
import csv
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(*args):
    subprocess.run([sys.executable, "-IB", *args], cwd=ROOT, check=True)


def sources():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT) or digest(path) != expected:
            raise ValueError(name)
    tree = ROOT / "experiment"
    checked = set()
    for name, length in (("provenance.csv", 55), ("extensions.csv", 31)):
        with (ROOT / name).open() as f:
            modules = list(csv.DictReader(f))
        assert len(modules) == length
        for row in modules:
            path = tree / row["module"]
            assert path not in checked and digest(path) == row["relocatable_sha256"]
            checked.add(path)
    assert checked == set(tree.rglob("*.py"))
    # Resolve declared local names and literal dynamic imports without executing GPU entrypoints.
    names = {p.stem for p in checked}
    external = {"torch", "torchvision", "PIL", "transformers", "sklearn", "rapidfuzz",
                "numpy", "pyarrow", "matplotlib", "tokenizers", "safetensors"}
    for path in ROOT.rglob("*.py"):
        source = path.read_bytes()
        compile(source, path.name, "exec")
        if path not in checked:
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom):
                assert node.module.split(".")[0] in names | sys.stdlib_module_names | external, path
            if isinstance(node, ast.Import):
                for item in node.names:
                    assert item.name.split(".")[0] in names | sys.stdlib_module_names | external, path
            if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
                func = getattr(node.func, "attr", getattr(node.func, "id", ""))
                if func in ("import_module", "legacy"):
                    assert node.args[0].value in names, path
    print("PASS distribution, 55 archived and 31 additional modules, static dependency names", flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    sources()
    import matplotlib
    fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
    run("analysis/verify_assets.py", "Matplotlib fonts", fonts)
    for script in ("demo", "stats/recompute", "analysis/audit_check", "analysis/replay",
                   "analysis/joint", "analysis/dense_replay", "analysis/check_counts",
                   "analysis/check_endpoints", "analysis/verify_support", "cord/v16/verify_summary"):
        run(script + ".py")
    for folder in ("cord/v16", "cord"):
        run("-m", "unittest", "discover", "-s", folder)
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch) / "workspace"
        run("stage.py", work)
        for f in (ROOT / "experiment").rglob("*.py"):
            assert digest(f) == digest(work / f.relative_to(ROOT))
        run("analysis/render.py", Path(scratch) / "figures")
    print("PASS offline verification. No model, raw pages or private transcripts required.")


if __name__ == "__main__":
    main()
