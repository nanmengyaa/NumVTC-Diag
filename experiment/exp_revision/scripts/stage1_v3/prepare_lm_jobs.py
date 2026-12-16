"""Inventory frozen observations and materialize exact text-only scoring requests."""
import argparse
import json
from collections import Counter
from math import factorial
from pathlib import Path

from common import (MODE, MODELS, NUMBER, OUT, ROOT, TASK04, TASK05, TASK06,
                    TASK07, failed, job_id, jsonl, load, norm, paragraph_truth,
                    substitution, triple, write_json)

NEUTRAL = {"number": "The number is ", "in": "in "}


def save_lines(name, rows):
    path = OUT / name
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def digits(text):
    return "".join(c for c in text if c.isdigit())


def legal_count(text):
    bag = Counter(text)
    count = factorial(len(text))
    for k in bag.values():
        count //= factorial(k)
    if text[0] != "0" and bag["0"]:
        count -= count * bag["0"] // len(text)
    return count


def rearrangements(text):
    current = digits(text)
    bag = Counter(current)
    positions = [i for i, char in enumerate(text) if char.isdigit()]
    buffer = list(text)

    def emit(depth):
        if depth == len(current):
            value = "".join(buffer)
            if value != text:
                yield value
            return
        for char in bag:
            if bag[char] == 0 or (depth == 0 and char == "0" and current[0] != "0"):
                continue
            bag[char] -= 1
            buffer[positions[depth]] = char
            yield from emit(depth + 1)
            bag[char] += 1

    return emit(0)


def prior_paths(model):
    paths = [TASK07 / f"p4_prior_scores07_{model}.jsonl"]
    if model == "deepseek":
        paths.append(TASK05 / "p4_prior_scores.jsonl")
    else:
        paths.append(TASK06 / f"p4_prior06_scores_{model}.jsonl")
    return paths


def scores(model):
    result = {}
    paths = [OUT / f"lm_scores_{model}.jsonl",
             *sorted(OUT.glob(f"lm_scores_{model}_*.jsonl"))]
    for path in paths:
        if path.exists():
            for row in jsonl(path):
                lp = row["token_log_probabilities"]
                assert len(lp) == len(row["token_ids"]) and lp
                result.setdefault(row["id"], row)
    return result


_TEXTS = {}
def output_text(model, dataset, kind, row):
    if dataset == "paragraph_task07":
        if kind == "original":
            path = Path(load(TASK07 / f"p4_original_selection07_{model}.json")["source"])
        elif kind == "random":
            path = TASK06 / f"p4_outputs_{model}.jsonl"
        else:
            path = Path(load(TASK07 / f"p4_permuted_run_{model}.json")["source"])
    elif dataset == "paragraph_task04":
        path = TASK04 / "p4_outputs_deepseek.jsonl"
    else:
        path = TASK05 / "p4_outputs_tables.jsonl"
    if path not in _TEXTS:
        _TEXTS[path] = {x["key"]: x["text"] for x in jsonl(path)}
    return _TEXTS[path][row["key"]]


def prepare(model, paragraph_text):
    frozen = scores(model)
    requests, observations, recoveries = {}, [], []
    counts = Counter()

    def job(prefix, candidate, group):
        key = job_id(prefix, candidate)
        if key in frozen:
            counts["requests_cached"] += 1
        else:
            requests.setdefault(key, dict(id=key, prefix=prefix, candidate=candidate, group=group))
        return key

    def add(row, text, dataset, kind, triple_valid, filter_permutable, for_prior, for_lift):
        matches = list(NUMBER.finditer(text))
        valid = not failed(row)
        identifier = f'{dataset}:{kind}:{row["page_id"]}'
        assert len(matches) == len(row["numbers"])
        for n, match in zip(row["numbers"], matches):
            assert n["truth"] == match.group()
            if filter_permutable and not n["permutable"]:
                continue
            if n["output"] is None:
                continue
            error = substitution(n)
            assert error or n["status"] == "correct"
            prior_eligible = for_prior and error
            if not (prior_eligible or for_lift):
                continue
            value = n["output"]
            prefix = text[:match.start()]
            record = dict(dataset=dataset, kind=kind, page=row["page_id"], mode=row["mode"],
                          number_index=n["index"], truth=n["truth"], prediction=value, error=error,
                          valid=valid, triple_valid=triple_valid, prior_eligible=prior_eligible,
                          lift_eligible=for_lift, min_probability=n["min_probability"],
                          visual_logp_mean=n["mean_log_probability"],
                          visual_tokens=n["n_tokens"], full_pred=job(prefix, value, identifier))
            if for_lift:
                emitted = output_text(model, dataset, kind, row)
                start, stop = n["output_span"]
                assert emitted[start:stop] == value
                record["lift_pred"] = job(emitted[:start], value, "decoded:" + identifier)
            if prior_eligible:
                record["full_truth"] = job(prefix, n["truth"], identifier)
                record["neutral_truth"] = {key: job(p, n["truth"], key) for key, p in NEUTRAL.items()}
                record["neutral_pred"] = {key: job(p, value, key) for key, p in NEUTRAL.items()}
            observations.append(record)

    groups, pages, valid = triple(model)
    for kind, by_page in groups.items():
        for page in pages:
            add(by_page[page], paragraph_text[kind, page], "paragraph_task07", kind, page in valid, True, True, True)
    if model == "deepseek":
        tables = {p["id"]: Path(p["truth"]).read_text(encoding="utf-8")
                  for p in jsonl(TASK05 / "p4_pages_table.jsonl")}
        for row in jsonl(TASK05 / "p4_aligned_tables.jsonl"):
            add(row, tables[row["page_id"]], "dense_tables_task05", "table", None, False, False, True)
        confirm = {p["id"]: Path(p["truth"]).read_text(encoding="utf-8")
                   for p in jsonl(TASK04 / "p4_pages.jsonl")}
        for row in jsonl(TASK04 / "p4_aligned_deepseek.jsonl"):
            if row["kind"] in ("original", "replaced") and row["mode"] in ("Tiny", "Small", "Base"):
                kind = "random" if row["kind"] == "replaced" else "original"
                add(row, confirm[row["page_id"]], "paragraph_task04", kind, None, False, True, True)

    bags = {}
    for kind in ("permuted", "random"):
        for page in sorted(valid):
            for n in groups[kind][page]["numbers"]:
                if not n["permutable"] or not substitution(n):
                    continue
                truth, orig, out = n["truth"], n["original"], n["output"]
                dt, do, dp = map(digits, [truth, orig, out])
                same_bag = Counter(dt) == Counter(dp) and dt != dp
                compatible = Counter(dt) == Counter(do) and do != dt and (dt[0] == "0" or do[0] != "0")
                shape = lambda s: "".join("#" if c.isdigit() else c for c in s)
                assert not compatible or shape(truth) == shape(orig), (truth, orig)
                eligible = same_bag and compatible
                count = legal_count(dt) - 1 if eligible else 0
                assert count > 0 or not eligible
                recovery = dict(kind=kind, page=page, index=n["index"], truth=truth, original=orig,
                                output=out, observed=norm(out) == norm(orig), legal=count)
                if eligible:
                    canonical = "".join(sorted(dt))
                    group_key = (shape(truth), canonical, dt[0] != "0")
                    if group_key not in bags:
                        arrangements = list(rearrangements(truth)) + [truth]
                        assert len(arrangements) == count + 1 and len(set(arrangements)) == count + 1
                        bags[group_key] = arrangements
                        for value in arrangements:
                            for label, p in NEUTRAL.items():
                                job(p, value, label)
                    recovery["bag"] = list(group_key)
                recoveries.append(recovery)
    # Store the candidate sets once per format, digit multiset and zero policy.
    save_lines(f"02_bags_{model}.jsonl", (dict(bag=list(k), values=v) for k, v in bags.items()))
    save_lines(f"02_recoveries_{model}.jsonl", recoveries)
    save_lines(f"01_03_observations_{model}.jsonl", observations)
    save_lines(f"lm_jobs_{model}.jsonl", requests.values())
    data = dict(model=model, observations=len(observations),
                valid_triples=len(valid), all_triples=len(pages), recovery_errors=len(recoveries),
                recovery_eligible=sum(r["legal"] > 0 for r in recoveries),
                max_rearrangements=max((r["legal"] for r in recoveries), default=0),
                full_jobs=sum(r["group"] not in NEUTRAL for r in requests.values()),
                neutral_jobs=sum(r["group"] in NEUTRAL for r in requests.values()),
                frozen_score_rows=len(frozen), cached_requests=counts["requests_cached"],
                lm_input_files=[str(p.relative_to(ROOT)) for p in prior_paths(model)])
    print(data, flush=True)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = p.parse_args()
    paragraph = paragraph_truth()
    write_json("lm_workload.json", [prepare(model, paragraph) for model in args.models])


if __name__ == "__main__":
    main()
