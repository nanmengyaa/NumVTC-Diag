"""Create a private working copy for authorized reconstruction. Never run a model."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil

BASE = Path(__file__).resolve().parent
CORPUS = {
    "test-00000-of-00001.parquet": "ocr/p4_literature/p4_wiki_test.parquet",
    "validation-00000-of-00001.parquet": "ocr2/p4_data/p4_wiki_validation.parquet",
    "train-00000-of-00002.parquet": "ocr4/p4_data/p4_wiki_train.parquet",
}


def prepare(target, wiki=None):
    target = target.resolve()
    if target.is_relative_to(BASE) or target.exists():
        raise ValueError("Use a new private directory outside the repository")
    copies = []
    if wiki:
        with (BASE / "input_fingerprints.csv").open() as source:
            for row in csv.DictReader(source):
                if row["resource"] != "Salesforce/wikitext":
                    continue
                item = wiki / row["upstream_file"]
                with item.open("rb") as data:
                    if hashlib.file_digest(data, "sha256").hexdigest() != row["sha256"]:
                        raise ValueError("Corpus fingerprint mismatch")
                copies.append((item, CORPUS[item.name]))
        if len(copies) != len(CORPUS):
            raise ValueError("Incomplete corpus inventory")
    target.mkdir(mode=0o700, parents=True)
    work = target / "experiment"
    for manifest in ("provenance.csv", "extensions.csv"):
        with (BASE / manifest).open() as source:
            for row in csv.DictReader(source):
                code = BASE / "experiment" / row["module"]
                if hashlib.sha256(code.read_bytes()).hexdigest() != row["relocatable_sha256"]:
                    raise ValueError("Modified source")
                path = work / row["module"]
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(code, path)
    for name in ("ocr", "ocr2", "ocr3", "ocr4", "ocr5"):
        for directory in ("p4_data", "p4_models", "p4_pages", "p4_results", "p4_logs"):
            (work / name / directory).mkdir()
    for directory in ("ocr/p4_literature", "exp_revision/outputs", "exp_method_probe/outputs"):
        (work / directory).mkdir(parents=True)
    (target / "models").mkdir()
    for source, name in copies:
        shutil.copyfile(source, work / name)
    print("Created isolated source tree. WikiText files copied", len(copies))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--wiki", type=Path, help="Local Salesforce/wikitext snapshot root")
    args = parser.parse_args()
    prepare(args.destination, args.wiki)
