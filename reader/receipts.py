"""Local-only SROIE v4 inspection and total scoring for independently supplied readings."""
import importlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import zipfile
from collections import Counter


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def isolate_scorer(base, temporary):
    # Legacy imports resolve their paths from the script and may create output folders.
    root = temporary / "experiment"
    shutil.copytree(base / "experiment", root)
    sys.path.insert(0, str(root / "exp_revision/scripts/stage9_posthoc"))
    return importlib.import_module("05_score_sroie")


def inventory(scorer, archive):
    # Only the expected image members are streamed to private temporary storage.
    # Never extract user-supplied paths or execute anything from the archive.
    scorer.ARCHIVE = archive
    with zipfile.ZipFile(archive) as bundle:
        names = [p.filename for p in bundle.infolist()]
        checked(len(names) == len(set(names)), "Duplicate ZIP member")
        for split, count in (("train", 626), ("test", 347)):
            prefix = f"SROIE2019/{split}/img/"
            group = [n for n in names if n.startswith(prefix) and n.endswith(".jpg")]
            checked(len(group) == count, "Unexpected split size")
            out = scorer.ROOT / split / "img"
            out.mkdir(parents=True)
            for name in group:
                filename = name[len(prefix):]
                checked(re.fullmatch(r"[a-zA-Z0-9_-]+\.jpg", filename), "Unexpected image name")
                member = bundle.getinfo(name)
                checked(0 < member.file_size < 64 * 1024**2, "Invalid image size")
                with bundle.open(member) as src, (out / filename).open("xb") as dst:
                    shutil.copyfileobj(src, dst)
    data = scorer.manifest()
    checked(len(data["train"]) == 619 and len(data["excluded_development_duplicates"]) == 7,
            "Development exclusions changed")
    hist = Counter(Counter(row["image_sha256"] for row in data["test"]).values())
    checked(hist == {1: 341, 2: 3}, "Image clusters changed")
    return data


def total(scorer, reference, mapping, text):
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    return bool(scorer.score_field(reference, lines, scorer.align_rows(reference, lines),
                                   "total", mapping["total"])["correct"])


def predictions(path, records):
    lines = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    checked([r["page_id"] for r in lines] == [p["id"] for p in records],
            "Require all 347 records in manifest order")
    checked(all(isinstance(r["text"], str) for r in lines), "A reading needs text")
    return [r["text"] for r in lines]


def run(base, archive, outputs=None):
    with tempfile.TemporaryDirectory() as td:
        scorer = isolate_scorer(base, Path(td))
        data = inventory(scorer, archive)
        print("SROIE structure only: 626 train, 7 excluded, 619 retained, 347 test, 344 images")
        if outputs is None:
            return
        records = data["test"]
        names = ("M0", "M1-Para", "M1")
        texts = {m: predictions(outputs / (m + ".jsonl"), records) for m in names}
        cells = Counter()
        with zipfile.ZipFile(archive) as z:
            for index, row in enumerate(records):
                def annotation(part):
                    member = z.getinfo(f"SROIE2019/test/{part}/{row['id']}.txt")
                    checked(0 < member.file_size < 8 * 1024**2, "Invalid annotation size")
                    return z.read(member)
                ref, mapping = scorer.load_page(annotation("box"), annotation("entities"))
                cells[tuple(total(scorer, ref, mapping, texts[m][index]) for m in names)] += 1
        for i, label in enumerate(("planned", "exploratory"), 1):
            a = sum(n for k, n in cells.items() if k[0])
            b = sum(n for k, n in cells.items() if k[i])
            d = sum(n for k, n in cells.items() if k[i] != k[0])
            print(label, names[i], "vs M0", b, a, "discordant", d, "delta pp", (b-a)*100/347)
