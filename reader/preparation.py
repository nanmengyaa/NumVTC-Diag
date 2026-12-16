"""Build independent inputs with checked local snapshots. No implicit downloads."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "resources"
EXP = Path("exp_revision/scripts")
PROBE = Path("exp_method_probe/scripts/probe_b")
FULL = PROBE.with_name("probe_b_full")
V = EXP / "stage16_paa_v14"
MODEL = "deepseek-ai/DeepSeek-OCR"
DS = Path("ocr/p4_models/p4_deepseek_ocr")
OUT = Path("exp_revision/outputs/stage16_paa_v14")
BOUT = Path("exp_method_probe/outputs/probe_b")
FOUT = BOUT.with_name("probe_b_full")
SEEDS = (20261206, 20261207, 20261208)
MODELS = ("M0", "M1-Para", "M1")
STAGE2 = ("10_gen_2x2_causal", "11_gen_downsampled_base", "12_gen_scan_degraded",
          "13_prepare_half_and_prompt")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False)


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    with path.open(encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def snapshot(resource, folder):
    entries = {r["file"]: r["sha256"] for r in rows(DATA / "snapshot_files.csv")
               if r["resource"] == resource}
    require(entries, "No full inventory for this resource")
    for name, expected in entries.items():
        path = folder / name
        require(path.is_file() and sha(path) == expected, "Missing or different snapshot file " + name)
    return entries


def transfer_protocol(root):
    stage = root / "exp_revision/outputs/stage2"
    stage.mkdir(parents=True)
    for ext in ("md", "sha256"):
        name = "PREREGISTERED_RULES." + ext
        shutil.copyfile(DATA / name, stage / name)
    expected, name = (stage / "PREREGISTERED_RULES.sha256").read_text().split()
    require(sha(root / name) == expected, "Protocol mismatch")


def launch(root, script, *args, tools=False):
    path = BASE / "reader" / script if tools else root / script
    # Each historical subprocess imports its own common.py. Keep those imports separate.
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_MODULES_CACHE=str(root.parent / "modules"),
               MPLCONFIGDIR=str(root.parent / "mpl"))
    for name in ("PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE", "PAA_V14_OUT",
                 "P4_REVISION_OUTPUT_DIR", "PYTHONSAFEPATH"):
        env.pop(name, None)
    subprocess.run([sys.executable, "-B", path, *map(str, args)], check=True, cwd=root, env=env)


def validate_manifests(root):
    limits = read(DATA / "exclusions.json")["manifests"]
    found = set()
    for pat in ("ocr/p4_results/p4_pages.jsonl", "ocr2/p4_results/p4_pages.jsonl",
                "ocr4/p4_results/p4_pages_pairs.jsonl", "ocr3/p4_results/p4_pages*.jsonl",
                "ocr5/p4_results/p4_pages*.jsonl", "exp_revision/outputs/stage2/*_pages.jsonl"):
        found.update(p.relative_to(root).as_posix() for p in root.glob(pat))
    require(found == set(limits), "Historical exclusion manifest names changed")
    for name, count in limits.items():
        with (root / name).open() as source:
            pages = [json.loads(s) for s in source if s.strip()]
        require(len(pages) == count, "Manifest size changed for " + name)
        for page in pages:
            for key in ("image", "truth"):
                p = Path(page[key]).resolve()
                require(p.is_relative_to(root) and p.is_file(), "Unresolved page input")
    print("PASS 13 exclusion manifests and local file references")


def validate_recipe(data, para):
    require(len(data["cf"]) == len(data["m0"]) == len(para) == 1600, "Recipe length")
    require(len(data["holdout"]) == 40, "Monitor length")
    train_docs = {d for items in (data["m0"], data["cf"], para) for item in items for d in item["source_docs"]}
    require(not any(train_docs.intersection(row["source_docs"]) for row in data["holdout"]),
            "Loss monitor overlaps training documents")
    for a, b in zip(data["m0"], para, strict=True):
        require(b["natural_id"] == a["id"] and a["source_rows"] == b["source_rows"]
                and a["source_docs"] == b["source_docs"], "Paragraph pairing")
    plans = {"M0": data["m0"], "M1-Para": para, "M1": data["cf"], "monitor": data["holdout"]}
    for row in rows(BASE / "analysis/training_counts.csv"):
        if row["model"] not in MODELS:
            continue
        pages = plans[row["model"]]
        for key, field in (("targets_including_eos", "target_ids"), ("span_tokens", "digit_token_indices")):
            require(sum(len(p[field]) for p in pages) == int(row[key]), "Token count changed")
    return plans


def build(work, wiki, deepseek):
    import stage
    require(not work.is_relative_to(BASE) and not work.exists(), "Choose a new external workspace")
    require(sys.version_info[:2] == (3, 12), "Use the DeepSeek Python 3.12 environment")
    files = snapshot(MODEL, deepseek)
    stage.prepare(work, wiki)
    root = work / "experiment"
    for path in (DS, OUT, BOUT, FOUT):
        (root / path).mkdir(parents=True)
    # No unlisted files enter a model directory loaded with trust_remote_code.
    for name in files:
        shutil.copyfile(deepseek / name, root / DS / name)
    snapshot(MODEL, root / DS)
    transfer_protocol(root)
    for folder in ("ocr", "ocr2", "ocr4"):
        launch(root, folder + "/p4_prepare.py")
    launch(root, "ocr5/p4_prepare07.py")
    # This new layout-only run needs the validation rows, not a Qwen inference receipt.
    source = root / "ocr2/p4_results/p4_pages.jsonl"
    selected = [r for r in map(json.loads, source.read_text().splitlines())
                if r["kind"] in ("original", "replaced")]
    require(len(selected) == 400 and {r["split"] for r in selected} == {"validation"},
            "Expected only validation pairs")
    with (root / "ocr3/p4_results/p4_pages_reused.jsonl").open("x") as output:
        for r in selected:
            print(json.dumps(r, ensure_ascii=False), file=output)
    launch(root, "ocr3/p4_prepare.py")
    for script in STAGE2:
        launch(root, EXP / "stage2" / (script + ".py"))
    validate_manifests(root)
    # The loss monitor replaces the preliminary holdout. Audit only the final dataset.
    for name in ("10_build_cf_train_set.py", "12_holdout.py", "11_audit_dataset.py"):
        launch(root, PROBE / name)
    limits = read(DATA / "exclusions.json")
    for key in ("data_audit", "independent_audit"):
        actual = read(root / BOUT / (key + ".json"))
        for field, expected in limits[key].items():
            require(actual[field] == expected, "Split drift in " + field)
    launch(root, "build_para.py", str(root), tools=True)
    data = read(root / BOUT / "dataset.json")
    para = read(root / FOUT / "para_dataset.json")
    plans = validate_recipe(data, para)
    require(read(root / BOUT / "heldout.json") == plans["monitor"], "Monitor changed")
    dump(root / OUT / "datasets.json", plans)
    bind = [BOUT / "dataset.json", BOUT / "heldout.json", FOUT / "para_dataset.json",
            OUT / "datasets.json", BOUT / "independent_audit.json", BOUT / "data_audit.json"]
    bind += [Path(p) for p in limits["manifests"]]
    dump(work / "independent.json", {str(p): sha(root / p) for p in bind})
    print("Independent data prepared. No adapter has been trained.")
