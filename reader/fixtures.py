"""Exercise external interfaces using only invented files in a temporary area."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import zipfile

import preparation as prep
import receipts
import runs
import stage


def rejected(function, *args):
    try:
        function(*args)
    except (ValueError, FileNotFoundError, AssertionError):
        return
    raise AssertionError("A negative control was accepted")


def make_zip(path):
    # Unique text bytes suffice to exercise encoded-image deduplication.
    # No image decoder or real data is involved.
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as out:
        for split, size in (("train", 626), ("test", 347)):
            for i in range(size):
                key = f"fiction{split}{i:04d}"
                index = i - 344 if split == "test" and i >= 344 else i
                blob = f"sample{index}" if split == "test" or i < 7 else f"train{index}"
                group = f"SROIE2019/{split}"
                out.writestr(f"{group}/img/{key}.jpg", blob)
                out.writestr(f"{group}/box/{key}.txt",
                             "0,0,90,0,90,9,0,9,SUBTOTAL 7.31\n0,25,90,25,90,34,0,34,TOTAL 7.31")
                out.writestr(f"{group}/entities/{key}.txt", '{"total":"7.31","date":""}')


def run():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        target = base / "new"
        rejected(stage.prepare, target, base / "absent")
        assert not target.exists()
        stage.prepare(target)
        rejected(stage.prepare, target)
        exp = target / "experiment"
        prep.transfer_protocol(exp)
        rejected(prep.snapshot, prep.MODEL, base)
        rejected(runs.validate_work, target)
        for name in prep.read(prep.DATA / "exclusions.json")["manifests"]:
            p = exp / name
            p.parent.mkdir(parents=True, exist_ok=True)
            assert not p.exists()
        inputs = exp / "invented"
        inputs.write_text("fictional")
        line = json.dumps({"image": str(inputs), "truth": str(inputs)}) + "\n"
        for name, count in prep.read(prep.DATA / "exclusions.json")["manifests"].items():
            p = exp / name
            p.write_text(line * count)
        prep.validate_manifests(exp)
        p.write_text(line)
        rejected(prep.validate_manifests, exp)
        p.unlink()
        rejected(prep.validate_manifests, exp)
        # Exercise a true negative for each alignment and data dependency.
        rejected(prep.validate_recipe, {"cf": [], "m0": []}, [])
        rejected(prep.build, target, base, base)
        print("PASS clean staging, missing inputs, manifest count drift and absent manifest")
        z = base / "fiction.zip"
        make_zip(z)
        for method, errors in zip(prep.MODELS, (0, 3, 1), strict=True):
            with (base / (method + ".jsonl")).open("w") as f:
                for i in range(347):
                    value = "7.13" if i < errors else "7.31"
                    print(json.dumps(dict(page_id=f"fictiontest{i:04d}",
                                          text="SUBTOTAL 7.31\nTOTAL " + value)), file=f)
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture):
            receipts.run(prep.BASE, z, base)
        result = capture.getvalue()
        assert "planned M1-Para vs M0 344 347 discordant 3" in result
        assert "exploratory M1 vs M0 346 347 discordant 1" in result
        rejected(receipts.predictions, base / "M0.jsonl", [{"id": "wrong"}])
        print("PASS invented receipt archive, duplicates, row-specific scores and order rejection")
