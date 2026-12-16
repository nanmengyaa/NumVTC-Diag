"""Page-bootstrap AUROC and paired differences against frozen min-token confidence."""
from collections import defaultdict
from math import fsum

import numpy as np

from common import MODELS, OUT, cluster_draws, cohort_pages, interval, jsonl, ratio, write_json
from prepare_lm_jobs import scores

ALPHAS = (0., .2, .5, .8, 1.)


def auc_errors(score, label, page, w):
    order = np.argsort(score, kind="stable")
    score, label, page = score[order], label[order], page[order]
    breaks = np.r_[0, np.flatnonzero(np.diff(score)) + 1]
    result = []
    for start in range(0, len(w), 64):
        per_item = w[start:start + 64, page]
        p = np.add.reduceat(per_item * label, breaks, axis=1)
        n = np.add.reduceat(per_item * ~label, breaks, axis=1)
        result.extend(ratio((p * (np.cumsum(n, axis=1) - .5 * n)).sum(1),
                            p.sum(1) * n.sum(1)))
    return np.array(result)


def report(model, key, rows, scope, cache):
    dataset, kind, mode = key
    labels = np.array([r["error"] for r in rows], dtype=bool)
    pages = cohort_pages(model, dataset, kind, mode, scope)
    page_idx = {p: i for i, p in enumerate(pages)}
    p = np.array([page_idx[r["page"]] for r in rows], dtype=int)
    base = dict(model=model, dataset=dataset, kind=kind, mode=mode, scope=scope,
                n_pages=len(pages), emitted=len(rows), errors=int(labels.sum()),
                below_paper_30_error_display_rule=int(labels.sum()) < 30)
    seed = 20261031 if dataset == "dense_tables_task05" else (20261030 if dataset == "paragraph_task04" else 20261102 + len(pages))
    w = cluster_draws(len(pages), seed)
    minimum = auc_errors(1. - np.array([r["min_probability"] for r in rows]), labels, p, w)
    result = [dict(**base, method="min_token_probability", alpha=None, missing_prior=0,
                   auroc=interval(minimum), delta_vs_min=None)]
    records = [cache.get(r["lift_pred"]) for r in rows]
    missing = sum(rec is None for rec in records)
    if missing == len(rows) or not len(rows):
        priors = None
    else:
        priors = np.array([np.nan if rec is None else fsum(rec["token_log_probabilities"])
                           for rec in records])
    for reducer in ("sequence_sum", "mean_token"):
        visual = np.array([r["visual_logp_mean"] * (r["visual_tokens"] if reducer == "sequence_sum" else 1)
                           for r in rows])
        lm = None if priors is None else priors.copy()
        if lm is not None and reducer == "mean_token":
            lm /= np.array([1 if rec is None else len(rec["token_log_probabilities"]) for rec in records])
        for alpha in ALPHAS:
            auc = None
            if alpha == 0 or (lm is not None and not missing):
                risk = -visual if alpha == 0 else -(visual - alpha * lm)
                auc = auc_errors(risk, labels, p, w)
            result.append(dict(**base, method=reducer, alpha=alpha, missing_prior=missing,
                               auroc=interval(auc) if auc is not None else None,
                               delta_vs_min=interval(auc - minimum) if auc is not None else None))
    return result


def main():
    result = []
    for model in MODELS:
        cache = scores(model)
        groups = defaultdict(list)
        for r in jsonl(OUT / f"01_03_observations_{model}.jsonl"):
            if r["lift_eligible"]:
                groups[r["dataset"], r["kind"], r["mode"]].append(r)
        for key, rows in groups.items():
            result += report(model, key, rows, "all_emitted", cache)
            if key[0] == "paragraph_task07":
                result += report(model, key, [r for r in rows if r["triple_valid"]], "valid_triple", cache)
    table_min = {r["mode"]: r["auroc"]["value"] for r in result if
                 r["dataset"] == "dense_tables_task05" and r["method"] == "min_token_probability"}
    assert {k: round(v, 3) for k, v in table_min.items()} == dict(Tiny=.694, Small=.610, Base=.837)
    print("Frozen table minimum-probability AUROC reproduced:", table_min, flush=True)
    write_json("03_lift_auroc.json", result)
    print("Missing score rows:", sum(r["auroc"] is None for r in result), "/", len(result))


if __name__ == "__main__":
    main()
