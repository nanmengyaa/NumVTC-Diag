"""Independent three-recipe workflow. GPU commands are never part of offline verification."""
from pathlib import Path
import argparse
import os
import shutil
import sys

from preparation import (BASE, BOUT, FOUT, PROBE, FULL, OUT, V, DS, MODEL,
                         MODELS, SEEDS, launch, require, read, rows, sha, snapshot)


def commands(seed, method):
    if seed == SEEDS[0]:
        driver = FULL if method == "M1-Para" else PROBE
        return (driver / "20_train.py", method), ("runs.py", "decode", seed, method)
    return ((V / "run_seed.py", "train", method, seed),
            (V / "run_seed.py", "evaluate", method, seed))


def validate_work(work):
    root = work / "experiment"
    proof = read(work / "independent.json")
    expected = {str(p) for p in (BOUT / "dataset.json", BOUT / "heldout.json",
                                 FOUT / "para_dataset.json", OUT / "datasets.json",
                                 BOUT / "independent_audit.json", BOUT / "data_audit.json")}
    expected.update(read(BASE / "resources/exclusions.json")["manifests"])
    require(set(proof) == expected, "Independent build required")
    for rel, expected in proof.items():
        f = root / rel
        require(f.resolve().is_relative_to(root) and sha(f) == expected, "Changed prepared input")
    for manifest in ("provenance.csv", "extensions.csv"):
        for row in rows(BASE / manifest):
            require(sha(root / row["module"]) == row["relocatable_sha256"], "Changed stage code")
    for name in ("PREREGISTERED_RULES.md", "PREREGISTERED_RULES.sha256"):
        require(sha(root / "exp_revision/outputs/stage2" / name) == sha(BASE / "resources" / name),
                "Changed stage-2 protocol")
    return root


def folder(root, seed, method):
    return root / OUT / "runs" / str(seed) / method


def fit_or_decode(work, phase, seed, method):
    require(os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit(), "Select one idle physical GPU")
    root = validate_work(work)
    snapshot(MODEL, root / DS)
    run = folder(root, seed, method)
    train, evaluate = commands(seed, method)
    if phase == "fit":
        require(not run.exists(), "Use a fresh workspace for a new fit")
        if seed == SEEDS[0]:
            source = root / (FOUT if method == "M1-Para" else BOUT) / method
            require(not source.exists(), "Previous seed-one output present")
        launch(root, *train)
        if seed == SEEDS[0]:
            require(sha(source / "adapter.pt") == read(source / "complete.json")["adapter_sha256"],
                    "Seed-one adapter does not match its own receipt")
            run.mkdir(parents=True)
            for name in ("adapter.pt", "complete.json", "plan.json"):
                shutil.copyfile(source / name, run / name)
        require(sha(run / "adapter.pt") == read(run / "complete.json")["adapter_sha256"],
                "Adapter digest mismatch")
    else:
        require(not (run / "fresh").exists(), "Existing evaluation outputs")
        require(sha(run / "adapter.pt") == read(run / "complete.json")["adapter_sha256"],
                "Missing or changed fit")
        launch(root, *evaluate, tools=(seed == SEEDS[0]))


def decode_first(root, seed, method):
    # Run the original fresh evaluator on the new first-seed fit, with no historical reuse.
    sys.path.insert(0, str(root / V))
    import run_seed
    run = folder(root, seed, method)
    require(seed == SEEDS[0] and not (run / "fresh").exists(), "Expected a new first-seed run")
    common = run_seed.common
    common.OUT = common.sc.OUT = common.ocr.OUT = run
    cache = str(run / "hf_modules")
    os.environ["HF_MODULES_CACHE"] = cache
    from transformers.utils import hub
    import transformers.dynamic_module_utils as dynamic
    hub.HF_MODULES_CACHE = dynamic.HF_MODULES_CACHE = cache
    run_seed.evaluate(method, run)


def score_all(root):
    """Recompute metrics on new readings only. Retain all failures and check every input pair."""
    sys.path.insert(0, str(root / V))
    import score_runs as scoring
    cohorts = scoring.common.cohort()
    scores = {}
    for seed in SEEDS:
        for method in MODELS:
            run = folder(root, seed, method)
            digest = sha(run / "adapter.pt")
            require(read(run / "complete.json")["adapter_sha256"] == digest, "Fit changed")
            for group, pages in cohorts.items():
                source = run / "fresh" / group
                complete = read(source / "complete.json")
                preflight = read(source / "preflight.json")
                assert complete["adapter_sha256"] == preflight["adapter_sha256"] == digest
                assert complete["gpu"]["uuid"] == preflight["gpu"]["uuid"]
                assert preflight["official_pages"] == preflight["batch_pages"] == 5
                assert complete["visual_positions"] == 73 and complete["reuse_rows"] == 0
                assert complete["pages"] == complete["new_pages"] == len(pages)
                records = []
                seen = set()
                outputs = scoring.common.jsonl(source / "eval.jsonl")
                for i, (page, raw) in enumerate(zip(pages, outputs, strict=True)):
                    assert raw["page_id"] == page["id"] and page["id"] not in seen
                    seen.add(page["id"])
                    assert raw["group"] == group and raw["index"] == page["index"] and raw["kind"] == page["kind"]
                    assert raw["prompt_kind"] == "free" and raw["repetition_penalty"] == 1.0
                    assert raw["runaway"] == (raw["repeat_31gram"] or raw["length_over2x"])
                    assert str(raw["gpu"]) == str(complete["gpu"]["index"])
                    assert raw["batch_size"] == min(8, len(pages) - i // 8 * 8)
                    if i % 8 == 0:
                        batch_seconds = raw["batch_seconds"]
                    assert raw["batch_seconds"] == batch_seconds
                    scoring.evaluator.ocr.assert_saved(raw, "Tiny")
                    records.append(scoring.score_page(page, raw, Path(page["truth"]).read_text(), group))
                scores[seed, method, group] = records
    dest = root.parent / "independent_results"
    dest.mkdir()
    scoring.OUT = scoring.common.sc.OUT = dest
    scoring.export(scores, cohorts)
    print("Scored 45 model/seed/cohort combinations. New fits only, no historical verification.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("decode", "score"))
    parser.add_argument("seed", nargs="?", type=int, choices=SEEDS)
    parser.add_argument("model", nargs="?", choices=MODELS)
    args = parser.parse_args()
    workspace = Path.cwd().parent
    experiment = validate_work(workspace)
    if args.action == "decode":
        decode_first(experiment, args.seed, args.model)
    else:
        score_all(experiment)
