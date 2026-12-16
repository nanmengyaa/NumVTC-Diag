"""Replay Table 4 and weight eligible exact digit rearrangements by their LM prior."""
from collections import defaultdict
from math import fsum

import numpy as np

from common import MODELS, OUT, SEED, cluster_draws, interval, job_id, jsonl, ratio, write_csv, write_json
from prepare_lm_jobs import NEUTRAL, scores


def weight(row, bag, cache, prefix):
    candidates = [value for value in bag if value != row["truth"]]
    assert len(candidates) == row["legal"]
    ids = [job_id(prefix, value) for value in candidates]
    if any(key not in cache for key in ids):
        return None
    logp = np.array([fsum(cache[k]["token_log_probabilities"]) for k in ids])
    probability = np.exp(logp - logp.max())
    probability /= probability.sum()
    return float(probability[candidates.index(row["original"])])


def main():
    output, details = [], []
    expected_replay = {
        "deepseek": (152, 1.59, 1.40, 1.81),
        "qwen": (6, 1.99, .72, 3.75),
        "deepseek2": (53, 2.60, 1.92, 3.50),
    }
    for i, model in enumerate(MODELS):
        cache = scores(model)
        bags = {tuple(r["bag"]): r["values"] for r in jsonl(OUT / f"02_bags_{model}.jsonl")}
        rows = list(jsonl(OUT / f"02_recoveries_{model}.jsonl"))
        for kind in ("permuted", "random"):
            for label, prefix in [("uniform", None), *NEUTRAL.items()]:
                pages = defaultdict(lambda: [0., 0., 0., 0., 0.])
                for r in rows:
                    if r["kind"] != kind:
                        continue
                    if not r["legal"]:
                        value = 0.
                    elif prefix is None:
                        value = 1. / r["legal"]
                    else:
                        value = weight(r, bags[tuple(r["bag"])], cache, prefix)
                    details.append(dict(model=model, kind=kind, baseline=label, page=r["page"], index=r["index"],
                                        truth=r["truth"], original=r["original"], output=r["output"],
                                        observed=r["observed"], legal_rearrangements=r["legal"],
                                        p_original=value))
                    a = pages[r["page"]]
                    a[0] += r["observed"]
                    a[1] += value if value is not None else 0.
                    a[2] += value is None
                    a[3] += 1
                    a[4] += r["legal"] > 0
                w = cluster_draws(len(pages), SEED + i * 1000 + (kind == "random"))
                obs, chance, missing, denom, eligible = (w @ np.array([pages[k] for k in sorted(pages)])).T
                complete = missing[0] == 0
                result = dict(model=model, kind=kind, baseline=label, errors=int(denom[0]),
                              same_digit_legal_errors=int(eligible[0]), missing_weights=int(missing[0]),
                              complete=bool(complete), observed=interval(obs),
                              expected=interval(chance) if complete else None,
                              expected_rate=interval(ratio(chance, denom)) if complete else None,
                              observed_rate=interval(ratio(obs, denom)),
                              ratio=interval(ratio(obs, chance)) if complete else None)
                if label == "uniform" and kind == "permuted":
                    old = expected_replay[model]
                    actual = (round(obs[0]), *(round(result["ratio"][k], 2) for k in ("value", "low", "high")))
                    assert actual == old, (model, actual, old)
                    print("Frozen uniform ratio and CI reproduced:", model, actual, flush=True)
                output.append(result)
    write_csv("02_weighted_recovery_details.csv", details)
    write_json("02_table4_weighted.json", output)


if __name__ == "__main__":
    main()
