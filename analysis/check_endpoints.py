"""Reconcile public counts and displayed estimates without record-level inputs."""
import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent


def rows(name):
    with (BASE / name).open(encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def receipts():
    data = json.loads((ROOT / "stats/receipt_counts.json").read_text())
    cells = data["three_way_correct"]
    assert data["models"] == ["M0", "M1-Para", "M1"]
    assert sum(cells.values()) == data["records"] == 347
    sizes = data["cluster_size_hist"]
    assert sum(sizes.values()) == data["unique_images"] == 344
    assert sum(int(k) * v for k, v in sizes.items()) == 347
    totals = [sum(v for k, v in cells.items() if k[i] == "1") for i in range(3)]
    assert totals == [215, 206, 229]
    planned, exploratory = [{k for k in cells if k[0] != k[i]} for i in (1, 2)]
    assert [sum(cells[k] for k in group) for group in
            (planned, exploratory, planned & exploratory, planned | exploratory)] == [29, 40, 12, 57]
    print("PASS SROIE aggregate cells, 347 records, 344 clusters, 215/206/229, overlap 12")
    assert (ROOT / "cord/expected_pairs.json").read_bytes() == (BASE / "cord/DEV17_PAIRS.json").read_bytes()
    p = json.loads((BASE / "cord/DEV18_FIELDS.json").read_text())["paired"]
    assert p["all"]["receipts"] == 99
    assert [p[key]["fields"] for key in ("all", "price", "quantity")] == [639, 465, 174]
    for key, expected in (("price", 2), ("quantity", 0)):
        counts = p[key]["unordered_pairs"]
        assert sum(counts.values()) == p[key]["fields"]
        assert sum(n for pair, n in counts.items()
                   if sorted(pair.split(" + ")) == ["digit_mismatch", "literal"]) == expected
    print("PASS CORD validation aggregates, 99 receipts, 639 fields, 2 price and 0 quantity digit discordances")


def synthetic():
    diagnostics = rows("diagnostics.csv")
    assert len(diagnostics) == 11 and len(rows("mechanism.csv")) == 6
    for r in diagnostics:
        assert float(r["low_pp"]) <= float(r["gap_pp"]) <= float(r["high_pp"])
    rates = {(r["model"], r["cohort"], r["condition"], r["metric"]): r
             for r in rows("seed_rates.csv") if r["seed"] == "20261206"}
    for r in rows("first_run.csv"):
        if r["model"] in ("Tiny", "Small"):
            continue
        tests = []
        for g, c in (("validation", "replaced"), ("permuted", "permuted")):
            tests.extend([(g, "both_versions", "both_correct"), (g, c, "substitution"),
                          (g, c, "numeric_edit")])
        tests.extend([(g, c, "substitution") for g, c in
                      (("serif", "serif_replaced"), ("tables", "table"), ("scan", "permuted"))])
        for column, key in zip(list(r)[2:], tests, strict=True):
            item = rates[(r["model"], *key)]
            value = int(item["numerator"]) / int(item["denominator"]) * 100
            assert f"{value:.2f}" == r[column], (key, column)
    for r in rows("source_counts.csv"):
        q = next(x for x in rows("version_checks.csv")
                 if (r["cohort"], r["seed"]) == (x["cohort"], x["seed"]))
        for a, b in (("both_net", "both_versions_net"), ("original_delta", "original_error_delta"),
                     ("changed_delta", "changed_error_delta"), ("other_original_delta", "original_delta_other")):
            assert int(r[a]) == int(q[b])
    print("PASS Table 2 interval ordering, 27 first-run rates in Table 3 and six source summaries")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    receipts()
    synthetic()
