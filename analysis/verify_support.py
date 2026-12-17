"""Recompute main-table displays from aggregates without access to private inputs."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean, stdev

import numpy as np

HERE = Path(__file__).resolve().parent


def rows(filename):
    with (HERE / filename).open(newline="") as f:
        return list(csv.DictReader(f))


def pct(counts):
    return 100 * sum(counts[:-1]) / counts[-1]


def compare(filename, updates, out):
    old = rows(filename)
    rebuilt = []
    for i, (row, patch) in enumerate(zip(old, updates, strict=True), 1):
        for k, v in patch.items():
            if row[k] != v:
                raise ValueError((filename, i, k, row[k], v))
        rebuilt.append({**row, **patch})
    if out:
        with (out / filename).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(old[0]))
            writer.writeheader()
            writer.writerows(rebuilt)
        assert (out / filename).read_bytes() == (HERE / filename).read_bytes()
    print("PASS", filename, len(rebuilt), "rows")


def diagnostics(data):
    def interval(key):
        a = data["sorted_gap_pp"][str(key)]
        assert len(a) == 5000 and a == sorted(a)
        return np.percentile(a, [2.5, 97.5])

    gaps = []
    for i, r in enumerate(data["diagnostics"], 1):
        a, b, x, y = r["counts"]
        assert b == y and r["seed"] == {6: 20261102 + r["pairs"], 11: 20261101 + r["pairs"]}.get(i, 20261203)
        gap = 100 * (x / y - a / b)
        gaps.append(gap)
        low, high = interval(i)
        yield dict(pairs=str(r["pairs"]), original_pct=f"{100*a/b:.2f}", altered_pct=f"{100*x/y:.2f}",
                   gap_pp=f"{gap:.2f}", low_pp=f"{low:.2f}", high_pp=f"{high:.2f}")
    contrast = [gaps[3] - gaps[4], *interval("fixed")]
    assert [f"{x:.2f}" for x in contrast] == ["12.35", "10.99", "13.78"]
    print("PASS paired fixed-raster contrast and limits", *contrast)


def first_run(data):
    rates = {(r["model"], r["cohort"], r["condition"], r["metric"]):
             [int(r["numerator"]), int(r["denominator"])]
             for r in rows("seed_rates.csv") if r["seed"] == "20261206" and r["numerator"] and r["denominator"]}
    keys = []
    for g, c in (("validation", "replaced"), ("permuted", "permuted")):
        keys.extend([(g, "both_versions", "both_correct"), (g, c, "substitution"), (g, c, "numeric_edit")])
    keys.extend([(g, c, "substitution") for g, c in
                 (("serif", "serif_replaced"), ("tables", "table"), ("scan", "permuted"))])
    for r in rows("first_run.csv"):
        m = r["model"]
        d = {}
        for field, k in zip(list(r)[2:], keys, strict=True):
            if m == "Small" and field == "scan_sub":
                d[field] = "--"
                continue
            v = data["first_run"][m][field] if m in ("Tiny", "Small") else rates[(m, *k)]
            d[field] = f"{pct(v):.2f}"
        yield d


def mechanisms(data):
    for row in rows("mechanism.csv"):
        x = data["mechanism"][row["model"]]
        d = {k: "--" for k in list(row)[1:]}
        if row["model"] != "M1-2ep":
            observed, expected = x["restoration"]
            d.update(permuted_prior_pct=f"{pct(x['permuted']):.1f}", random_prior_pct=f"{pct(x['replaced']):.1f}",
                     restored=str(observed), observed_over_expected=f"{observed/expected:.2f}")
        if row["model"] not in ("M2", "M1-2ep"):
            lo, _, hi = x["tertiles"]
            d["gap_pp"] = f"{pct(hi)-pct(lo):+.2f}"
        p, n, wins, ties = x["auc"]
        assert 0 <= wins + ties <= p * n
        d["auroc"] = f"{(wins + ties/2)/(p*n):.3f}"
        yield d


def checks():
    items = rows("../stats/S29_counts.csv")
    for group, expected in [("validation", ["5.69", "0.39", "-6.63"]), ("permuted", ["11.56", "0.07", "-6.32"])]:
        a = [r for r in items if r["cohort"] == group and r["scope"] == "all_pages"]
        assert [r["seed"] for r in a] == ["20261206", "20261207", "20261208"]
        def diff(r, key):
            return int(r["b_" + key]) - int(r["a_" + key])
        def rate(r, key, den):
            assert diff(r, den) == 0
            return 100 * diff(r, key) / int(r["a_" + den])
        gains = [rate(r, "both_correct", "changed_positions") for r in a]
        edits = [rate(r, "sequence_edits", "reference_numbers") for r in a]
        assert [f"{v:.2f}" for v in (mean(gains), stdev(gains), mean(edits))] == expected
        ci = [r for r in rows("../stats/S29_reconstruction.csv") if r["cohort"] == group
              and r["scope"] == "all_pages" and r["metric"] == "numeric_edit"]
        assert [r["seed"] for r in ci if float(r["low_pp"]) <= 0 <= float(r["high_pp"])] == (
            [] if group == "validation" else ["20261206", "20261208"])
        assert sum(v < 0 for v in edits) == (3 if group == "validation" else 2)
        print("PASS mean gain, sample SD and mean edit change (pp)", group, *expected)
    r = a[-1]
    kept, = [s for s in items if s["seed"] == r["seed"] and s["scope"] == "common_success"
             and s["cohort"] == "permuted"]
    parts = [diff(r, "sequence_" + k) for k in ("substitution", "deletion", "insertion")]
    assert parts == [-504, -29, 623] and diff(r, "both_correct") == 466
    assert diff(kept, "sequence_edits") == -566 and diff(r, "sequence_edits") == sum(parts) == 656 - 566
    print("PASS third permutation run, +466 paired, +90 edits across all pages")


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) > 2:
        sys.exit("Use assertions and at most one new output directory")
    out = Path(sys.argv[1]).resolve() if len(sys.argv) == 2 else None
    if out:
        assert not out.is_relative_to(HERE.parent)
        out.mkdir()
    data = json.loads((HERE / "table_support.json").read_bytes())
    for path, fn in (("diagnostics.csv", diagnostics), ("first_run.csv", first_run), ("mechanism.csv", mechanisms)):
        compare(path, fn(data), out)
    checks()
