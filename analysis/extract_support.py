"""Summarize authorized historical synthetic alignments. Never loads a model."""
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def lines(path):
    with path.open() as f:
        yield from map(json.loads, f)


def read(path):
    return json.loads(path.read_bytes())


def selected(path, **conditions):
    return (r for r in lines(path) if all(r[k] == v for k, v in conditions.items()))


def count(row, perm):
    ns = [n for n in row["numbers"] if not perm or n["permutable"]]
    return [sum(n["status"] in ("format_substitution", "other_substitution") for n in ns), len(ns)]


def pairs(rows, changed, size):
    data = {}
    for i, kind, r in rows:
        if kind not in ("original", changed):
            continue
        entry = data.setdefault(i, {})
        assert kind not in entry
        failed = bool(r["repeat_31gram"] or r["length_over2x"] or r["truncated"])
        assert failed == bool(r["runaway"] or r["truncated"])
        entry[kind] = count(r, changed == "permuted"), failed
    assert len(data) == size
    good = {}
    for i, d in data.items():
        a, fa = d["original"]
        b, fb = d[changed]
        if not (fa or fb):
            good[i] = a + b
    return good, np.sum([d[changed][0] for d in data.values()], axis=0).tolist()


def counts(root):
    st = root / "exp_revision/outputs/stage2/aligned"
    o3 = root / "ocr3/p4_results"
    post = root / "exp_revision/outputs/stage9_posthoc"

    def old(tag):
        rows = read(root / f"ocr5/p4_results/p4_aligned07_{tag}.json")
        return pairs(((r["page_index"], k, r) for k in ("original", "permuted")
                      for r in rows[k]), "permuted", 200)

    def paired(path, changed="permuted", size=200, **kw):
        return pairs(((r["index"], r["kind"], r) for r in selected(path, **kw)), changed, size)

    def random(mode):
        return paired(root / "ocr2/p4_results/p4_aligned_deepseek.jsonl", "replaced",
                      mode=mode, prompt_kind="free")

    pt, ps = old("deepseek"), paired(st / "permuted_ds/Small.jsonl")
    rt, rs = random("Tiny"), random("Small")
    cohorts = [
        [pt, ps, paired(st / "permuted_ds/Base.jsonl")],
        [rt, paired(st / "downsampled/Base.jsonl", "replaced")],
        [old("qwen")], [paired(st / "permuted_qwen/Q1024.jsonl")],
        [old("deepseek2")], [paired(st / "half/D768.jsonl")],
        [paired(st / "penalty/D768.jsonl")],
        [paired(root / "ocr4/p4_results/p4_aligned_deepseek2.jsonl", "replaced", mode="D1024")],
    ]
    diagnostics = []
    distributions = {}
    for j, block in enumerate(cohorts):
        keys = sorted(set.intersection(*(set(good) for good, _ in block)))
        n = len(keys)
        seed = {2: 20261102 + n, 7: 20261101 + n}.get(j, 20261203)
        draws = np.random.default_rng(seed).integers(n, size=(5000, n))
        weights = np.array([np.bincount(d, minlength=n) for d in draws])
        gaps = []
        for good, _ in block:
            a = np.array([good[i] for i in keys])
            diagnostics.append(dict(pairs=n, counts=a.sum(axis=0).tolist(), seed=seed))
            x, y, u, v = (weights @ a).T
            gaps.append(u / v - x / y)
            distributions[str(len(diagnostics))] = gaps[-1]
        if j == 1:
            distributions["fixed"] = gaps[0] - gaps[1]
    # Preserve marginal distributions only. Remove source and draw order.
    dist = {k: np.sort(100 * a).round(9).tolist() for k, a in distributions.items()}
    frozen = {}
    for model, r, p in [("Tiny", rt, pt), ("Small", rs, ps)]:
        d = dict(random_sub=r[1], permuted_sub=p[1])
        for key, file, kind in [("serif_sub", "serif", "serif_replaced"),
                                ("tables_sub", "tables", "table")]:
            rows = selected(o3 / f"p4_aligned_{file}.jsonl", mode=model, kind=kind, prompt_kind="free")
            d[key] = np.sum([count(row, False) for row in rows], axis=0).tolist()
        if model == "Tiny":
            d["scan_sub"] = paired(st / "scan/Tiny.jsonl", size=50)[1]
        with (post / "counterfactual_following.csv").open() as f:
            for row in csv.DictReader(f):
                if row["model"] == model and row["metric"] == "both_correct":
                    label = {"Random": "random", "Permuted": "permuted"}[row["cohort"]]
                    d[label + "_both"] = [int(row[k]) for k in ("numerator", "denominator")]
        with (post / "fullpage_numeric_edit.csv").open() as f:
            for row in csv.DictReader(f):
                label = {("validation", "replaced"): "random", ("permuted", "permuted"): "permuted"}.get(
                    (row["cohort"], row["kind"]))
                if row["model"] == model and label:
                    c = [int(row[k]) for k in ("substitutions", "deletions", "insertions", "truth_numbers")]
                    assert sum(c[:3]) == int(row["edit_errors"]) and int(row["pages"]) == 200
                    d[label + "_edit"] = c
        frozen[model] = d
    return dict(diagnostics=diagnostics, sorted_gap_pp=dist, first_run=frozen)


def mechanisms(root):
    full = root / "exp_method_probe/outputs/probe_b_full"
    m = read(full / "mechanisms.json")
    o3 = root / "ocr3/p4_results"
    cache = {r["id"]: r["mean_log_probability"] for r in lines(o3 / "p4_prior_scores.jsonl")}
    items = sorted((cache[r["job"]], r["page"], r["number_index"])
                   for r in read(o3 / "p4_prior_links.json")
                   if r["label"] == "truth" and r["kind"] == "original")
    bins = {(items[i][1], items[i][2]): t for t, ix in enumerate(np.array_split(np.arange(len(items)), 3))
            for i in ix}
    assert len(bins) == len(items) == 5609
    result = {}
    for model in ("Tiny", "M0", "M1-Para", "M1", "M2", "M1-2ep"):
        d = {}
        if model != "M1-2ep":
            for k in ("permuted", "replaced"):
                r, = [r for r in m["prior"] if (r["method"], r["kind"], r["scope"], r["prefix"], r["reducer"])
                      == (model, k, "all", "full_only", "sequence_sum")]
                d[k] = [r["wins"], r["scored"]]
            cases = list(selected(full / "restoration_cases.jsonl", method=model))
            observed = sum(int(r["observed"]) for r in cases)
            expected = math.fsum(1 / r["legal"] for r in cases if r["legal"])
            q, = [r for r in m["restoration"] if (r["method"], r["scope"], r["baseline"])
                  == (model, "all_200", "uniform")]
            assert observed == q["observed"]["value"] and math.isclose(expected, q["expected"]["value"])
            d["restoration"] = [observed, expected]
        if model not in ("M2", "M1-2ep"):
            cells = [[0, 0] for _ in range(3)]
            for r in read(full / f"aligned/{model}_validation.json"):
                if r["kind"] == "replaced":
                    for n in r["numbers"]:
                        c = cells[bins[r["index"], n["index"]]]
                        c[0] += int(n["status"] != "correct")
                        c[1] += 1
            assert [c[1] for c in cells] == [1870, 1870, 1869]
            d["tertiles"] = cells
        freq = [Counter(), Counter()]
        for r in read(full / f"aligned/{model}_tables.json"):
            for n in r["numbers"]:
                if n["output"] is not None:
                    freq[int(n["status"] != "correct")][1 - n["min_probability"]] += 1
        neg, pos = freq
        lower = ties = wins = 0
        for score in sorted(set(neg) | set(pos)):
            wins += pos[score] * lower
            ties += pos[score] * neg[score]
            lower += neg[score]
        d["auc"] = [pos.total(), neg.total(), wins, ties]
        result[model] = d
    return result


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3:
        sys.exit("Run with assertions enabled and two arguments: archive root and new output file")
    root, out = map(lambda p: Path(p).resolve(), sys.argv[1:])
    assert not out.is_relative_to(root) and not out.is_relative_to(Path(__file__).resolve().parents[1])
    data = counts(root)
    data["mechanism"] = mechanisms(root)
    with out.open("x") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
