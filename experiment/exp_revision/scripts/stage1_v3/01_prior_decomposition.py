"""Separate full-context preference from the two neutral-prefix preferences."""
from collections import defaultdict
from math import fsum

import numpy as np

from common import MODELS, OUT, cluster_draws, cohort_pages, interval, jsonl, ratio, write_csv, write_json
from prepare_lm_jobs import NEUTRAL, scores


def lp(row, reducer):
    values = row["token_log_probabilities"]
    return fsum(values) / (len(values) if reducer == "mean_token" else 1)


def contrast(r, cache, reducer, prefix):
    ids = [r["full_pred"], r["full_truth"]]
    if prefix != "full_only":
        ids += [r["neutral_pred"][prefix], r["neutral_truth"][prefix]]
    if not all(key in cache for key in ids):
        return None
    values = [lp(cache[k], reducer) for k in ids]
    full_pred, full_true = values[:2]
    neutral_pred, neutral_true = values[2:] if len(values) == 4 else (0., 0.)
    a = full_pred - neutral_pred
    b = full_true - neutral_true
    return dict(full_pred=full_pred, full_truth=full_true,
                neutral_pred=neutral_pred if len(values) == 4 else None,
                neutral_truth=neutral_true if len(values) == 4 else None,
                delta_pred=a, delta_truth=b, win=a > b, tie=a == b)


def main():
    summary, details = [], []
    for model in MODELS:
        cache = scores(model)
        groups = defaultdict(list)
        for r in jsonl(OUT / f"01_03_observations_{model}.jsonl"):
            if r["prior_eligible"]:
                groups[r["dataset"], r["kind"], r["mode"]].append(r)
        for (dataset, kind, mode), rows in groups.items():
            base = dict(model=model, dataset=dataset, kind=kind, mode=mode)
            for reducer in ("sequence_sum", "mean_token"):
                for prefix in ("full_only", *NEUTRAL):
                    outcomes = [contrast(r, cache, reducer, prefix) for r in rows]
                    shared = dict(**base, reducer=reducer, prefix=prefix)
                    for r, values in zip(rows, outcomes):
                        if values is not None:
                            details.append(dict(**shared, page=r["page"], index=r["number_index"],
                                                truth=r["truth"], prediction=r["prediction"],
                                                page_valid=r["valid"], triple_valid=r["triple_valid"], **values))
                    scopes = {"all": lambda r: True, "condition_valid": lambda r: r["valid"]}
                    if dataset == "paragraph_task07":
                        scopes["triple_valid"] = lambda r: r["triple_valid"]
                    for scope, include in scopes.items():
                        matched = [(r, x) for r, x in zip(rows, outcomes) if include(r)]
                        pages = defaultdict(lambda: [0, 0, 0])
                        for page_id in cohort_pages(model, dataset, kind, mode, scope):
                            pages[page_id] = [0, 0, 0]
                        for r, result in matched:
                            if result is None:
                                continue
                            a = pages[r["page"]]
                            a[0] += int(result["win"])
                            a[1] += 1
                            a[2] += int(result["tie"])
                        counts = np.array([pages[p] for p in sorted(pages)]).reshape((-1, 3))
                        w = cluster_draws(len(pages))
                        wins, total, ties = (w @ counts).T
                        summary.append(dict(**shared, scope=scope, errors=len(matched),
                                            scored=int(total[0]), wins=int(wins[0]), ties=int(ties[0]),
                                            bootstrap_pages=len(pages),
                                            pages_with_scored_errors=int((counts[:, 1] > 0).sum()),
                                            complete=bool(total[0] == len(matched)),
                                            rate=interval(ratio(wins, total))))
    write_csv("01_prior_case_details.csv", details)
    write_json("01_prior_decomposition.json", summary)
    print("Incomplete rows:", sum(not r["complete"] for r in summary), "/", len(summary))


if __name__ == "__main__":
    main()
