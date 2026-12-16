"""Check aggregate counts against the archived CSVs using Python 3.
No original images, per-page outputs, human judgements or bootstrap draws are read.
All paths are relative to this script. Run without -O to retain assertions.
"""
from pathlib import Path
import json, csv

if not __debug__:
    raise RuntimeError("Run Python without -O")
base = Path(__file__).resolve().parent
data = json.loads((base / "aggregate_counts.json").read_text(encoding="utf-8"))

def rows(name):
    with (base / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

R = {(int(r["seed"]), r["model"], r["cohort"], r["condition"], r["metric"]): r
     for r in rows("seed_rates.csv")}
C = {(int(r["seed"]), r["cohort"], r["condition"], r["metric"], r["scope"]): r
     for r in rows("seed_contrasts.csv")
     if (r["baseline"], r["candidate"]) == ("M0", "M1-Para")}
assert len(R) == 1608 and len(C) == 804
groups = {"Random": ("validation", "replaced"), "Permuted": ("permuted", "permuted")}
seeds = [20261206, 20261207, 20261208]
models = ["M0", "M1-Para"]
edits = data["edits"]
assert len(edits) == 6
assert {(r["cohort"], r["seed"]) for r in edits} == {(g, s) for g in groups for s in seeds}
for row in edits:
    g, t = groups[row["cohort"]]
    s = row["seed"]
    for scope in ["all_pages", "common_success"]:
        n, a, b, den, diff, lo, hi = row[scope]
        rec = C[s, g, t, "numeric_edit", scope]
        assert int(rec["source_pages"]) == n and int(rec["finite_bootstrap"]) == 5000
        assert abs(float(rec["value"]) - (b - a) / den) < 1e-10
        assert [round(100 * float(rec[k]), 2) for k in ("value", "low", "high")] == [diff, lo, hi]
        if scope == "all_pages":
            assert n == 200
            for model, count in zip(models, [a, b]):
                ref = R[s, model, g, t, "numeric_edit"]
                assert (int(ref["numerator"]), int(ref["denominator"])) == (count, den)
    if g == "permuted":
        delta = [int(R[s, models[1], g, t, k]["numerator"]) - int(R[s, models[0], g, t, k]["numerator"])
                 for k in ["sequence_substitution", "sequence_deletion", "sequence_insertion"]]
        n_all, a_all, b_all = row["all_pages"][:3]
        assert sum(delta) == b_all - a_all
        assert delta == [[-501, 35, 230], [-567, 12, -372], [-504, -29, 623]][seeds.index(s)]
        if s == seeds[-1]:
            assert (n, a, b, n_all-n, a_all-a, b_all-b) == (195, 1630, 1064, 5, 68, 724)
            assert (b-a, (b_all-b)-(a_all-a), b_all-a_all) == (-566, 656, 90)
        print(s, "Permuted S/D/I deltas", delta, "net", sum(delta))
print("12 edit contrasts checked against exported estimates and interval endpoints.")
n_reviews = 0
for model, expected in [("M1-Para", [-3, -4, -2]), ("M1", [6, 5, 3])]:
    row = data["receipt_totals"][model]
    both, a, b, neither = row["both_correct_M0_only_candidate_only_both_wrong"]
    assert both+a+b+neither == 347
    assert [both+a, both+b] == row["reported_hits_M0_candidate"]
    assert round(100 * (b-a) / 347, 2) == row["record_delta_and_ci"][0]
    # A miss by M0 on a discordant record is a win for the candidate.
    x, y = row["miss_by_M0"], row["miss_by_"+model]
    assert sum(x) == b and sum(y) == a
    assert [i-j for i, j in zip(x, y)] == expected
    assert sum(expected) == b-a
    n_reviews += a+b
    print(model, "row, slot, value net differences", expected, "total", b-a)
assert n_reviews == 69 and n_reviews-data["shared_disagreements"] == 57
for row in data["batch_checks"]:
    a, b, n, flips = row["single_batched_total_flips"]
    assert (flips+abs(b-a)) % 2 == 0 and abs(b-a) <= flips <= n
    gains = (flips+b-a)//2
    losses = flips-gains
    assert 0 <= gains <= n-a and 0 <= losses <= a
    assert (gains, losses) == {"synthetic":(16,12), "receipt":(34,14)}[row["group"]]
    print(row["group"], "target gains/losses (repeated pages)", gains, losses)
print("PASS for aggregate arithmetic. Intervals were not re-estimated.")
