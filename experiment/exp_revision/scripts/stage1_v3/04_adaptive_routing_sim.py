"""Offline routing of frozen DeepSeek-OCR validation pages and dense tables."""
import argparse

import numpy as np

from common import (TASK04, TASK05, TASK06, TASK07, cluster_draws, failed, index,
                    interval, jsonl, load, ratio, substitution, write_csv, write_json)


def sources():
    for label, directory, aligned, raw, kind in (
        ("random_validation", TASK04, "p4_aligned_deepseek.jsonl", "p4_outputs_deepseek.jsonl", "replaced"),
        ("dense_random_tables", TASK05, "p4_aligned_tables.jsonl", "p4_outputs_tables.jsonl", "table"),
    ):
        group = index((r for r in jsonl(directory / aligned)
                       if r["kind"] == kind and r["mode"] in ("Tiny", "Base")
                       and r["prompt_kind"] == "free"), lambda r: (r["page_id"], r["mode"]))
        budget = {}
        for raw_row in jsonl(directory / raw):
            if raw_row["key"] not in {group[k]["key"] for k in group
                                      if k[0] == raw_row["page_id"]}:
                continue
            key = (raw_row["page_id"], raw_row["mode"])
            assert key not in budget
            budget[key] = (raw_row["visual_tokens_including_separators"], raw_row["nominal_budget"])
            assert failed(raw_row) == failed(group[key])
        assert budget.keys() == group.keys()
        pages = sorted({page for page, _ in group})
        rows = []
        for page in pages:
            tiny, base = [group[page, mode] for mode in ("Tiny", "Base")]
            # Unaligned insertions are available to the router too. No truth
            # counts, alignment status or failure flags enter the policy.
            observed = [d["min_probability"] for d in tiny["numbers"] if d["output"] is not None]
            observed += [d["min_probability"] for d in tiny["inserted_numbers"]]
            assert len(observed) == tiny["n_output_numbers"]
            assert [n["truth"] for n in tiny["numbers"]] == [n["truth"] for n in base["numbers"]]
            rows.append(dict(page_id=page, confidence=min(observed, default=None), tiny=tiny,
                             base=base, budget=[budget[page, mode] for mode in ("Tiny", "Base")]))
        yield label, rows


def simulate(label, rows, scope):
    confidence = np.array([r["confidence"] if r["confidence"] is not None else np.inf for r in rows])
    thresholds = np.unique(np.r_[0., np.nextafter(confidence[np.isfinite(confidence)], np.inf), 1.])
    w = cluster_draws(len(rows))
    counts = np.array([
        [(len(r[mode]["numbers"]), sum(substitution(d) for d in r[mode]["numbers"]),
          sum(d["status"] == "deletion" for d in r[mode]["numbers"]), failed(r[mode]))
         for mode in ("tiny", "base")] for r in rows
    ])
    budget = np.array([r["budget"] for r in rows])
    results = []
    for tau in [*thresholds, None]:
        direct_base = tau is None
        upgrade = np.ones(len(rows), dtype=bool) if direct_base else confidence < tau
        selected = counts[np.arange(len(rows)), upgrade.astype(int)]
        total_cost = budget[:, 1] if direct_base else budget[:, 0] + budget[:, 1] * upgrade[:, None]
        selected_cost = budget[np.arange(len(rows)), upgrade.astype(int)]
        truth, subs, deleted, failures = (w @ selected).T
        rates = {"substitution": ratio(subs, truth), "deletion": ratio(deleted, truth),
                 "failure": failures / len(rows), "tokens_total_actual": (w @ total_cost[:, 0]) / len(rows),
                 "tokens_total_nominal": (w @ total_cost[:, 1]) / len(rows),
                 "tokens_selected_actual": (w @ selected_cost[:, 0]) / len(rows)}
        record = dict(dataset=label, scope=scope, tau=float(tau) if tau is not None else None,
                      policy="direct_base" if direct_base else "tiny_then_base", pages=len(rows),
                      pages_without_emitted_numbers=int(np.isinf(confidence).sum()),
                      upgraded=int(upgrade.sum()), truth_numbers=int(truth[0]),
                      substitutions=int(subs[0]), deletions=int(deleted[0]), failures=int(failures[0]))
        for name, estimates in rates.items():
            ci = interval(estimates)
            record.update({name + "_" + key: ci[key] for key in ("value", "low", "high")})
        results.append(record)
    best = float("inf")
    for row in sorted(results, key=lambda d: (d["tokens_total_actual_value"], d["substitution_value"])):
        row["pareto_including_direct_base"] = row["substitution_value"] < best
        best = min(best, row["substitution_value"])
    best = float("inf")
    for row in results:
        row["pareto"] = row["policy"] == "tiny_then_base" and row["substitution_value"] < best
        if row["policy"] == "tiny_then_base":
            best = min(best, row["substitution_value"])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    result = []
    for label, rows in sources():
        result += simulate(label, rows, "all_pages")
        valid = [r for r in rows if not (failed(r["tiny"]) or failed(r["base"]))]
        result += simulate(label, valid, "tiny_base_valid")
    write_csv("04_routing_thresholds.csv", result)
    frontier = [r for r in result if r["pareto"]]
    write_csv("04_routing_pareto.csv", frontier)
    write_csv("04_routing_pareto_with_direct_base.csv", [r for r in result if r["pareto_including_direct_base"]])
    permuted = sorted({r["mode"] for r in jsonl(TASK07 / "p4_outputs_deepseek_permuted.jsonl")})
    random_training = sorted({r["mode"] for r in jsonl(TASK06 / "p4_aligned_deepseek.jsonl")
                              if r["kind"] == "replaced"})
    recorded_source = load(TASK07 / "p4_permuted_run_deepseek.json")["source"]
    write_json("04_routing_coverage.json", dict(
        permuted_modes=permuted, permuted_recorded_source=recorded_source,
        random_training_modes=random_training, statistic="strict min probability < tau",
        detector="all emitted numeric spans including insertions",
        cost="Tiny + Base for upgraded pages", bootstrap=5000,
        groups=sorted({(r["dataset"], r["scope"], r["pages"]) for r in result})))
    print("Permuted modes:", permuted, "training Random modes:", random_training)


if __name__ == "__main__":
    main()
