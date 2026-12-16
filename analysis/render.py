"""Regenerate the selected tables and figures without writing to the release."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

SOURCE = Path(__file__).resolve().parent
INPUTS = (
    "seed_rates.csv seed_contrasts.csv historical_aggregates.json receipt_sensitivity.csv "
    "joint_cells.csv transition_cells.csv joint_summary.csv position_exports.csv training_counts.csv"
).split()
SCRIPTS = ("seedplot", "render_audit_tables", "version_check", "summary144", "figures")


def render(destination):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    destination = destination.resolve()
    if destination.is_relative_to(SOURCE.parent):
        raise ValueError("Choose a new directory outside the release")
    destination.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        for directory in ("analysis", "supplement/tables", "supplement/figures",
                          "manuscript/tables", "manuscript/figures"):
            (root / directory).mkdir(parents=True)
        work = root / "analysis"
        for name in INPUTS:
            shutil.copyfile(SOURCE / name, work / name)
        shutil.copytree(SOURCE / "cord", work / "cord")
        for name in SCRIPTS:
            script = work / (name + ".py")
            shutil.copyfile(SOURCE / script.name, script)
            subprocess.run([sys.executable, "-IB", script], cwd=work, check=True)
            if name == "render_audit_tables":
                tables = list((root / "supplement/tables").glob("*.tex"))
                assert len(tables) == 4
                assert all(r"\toprule" in f.read_text() and "\toprule" not in f.read_text() for f in tables)
        assert (work / "version_checks.csv").read_bytes() == (SOURCE / "version_checks.csv").read_bytes()
        with (SOURCE / "asset_hashes.csv").open() as records:
            checks = list(csv.DictReader(records))
        assert len(checks) == 11
        for row in checks:
            path = root / row["path"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"], path.name
        for name in ("fig1_intervals", "fig2_schematic"):
            assert (root / "manuscript/figures" / (name + ".pdf")).read_bytes().startswith(b"%PDF")
        for name in ("manuscript", "supplement"):
            shutil.copytree(root / name, destination / name)
    print("PASS 8 table files, Fig. 3, Fig. 4, Fig. S9 and version counts match archived bytes")
    print("Created partial Fig. 1 and schematic Fig. 2 without source examples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    render(parser.parse_args().destination)
