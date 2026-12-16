"""Score only candidate token likelihoods with the original text-only decoders."""
import argparse
import json
import math
import os
import time
from collections import defaultdict
from functools import lru_cache
from itertools import islice

from common import MODELS, OUT, ROOT, jsonl
from prepare_lm_jobs import NEUTRAL, prior_paths, scores

WEIGHTS = {
    "deepseek": ROOT / "ocr/p4_models/p4_deepseek_ocr",
    "deepseek2": ROOT / "ocr5/p4_models/p4_deepseek_ocr2",
    "qwen": ROOT.parent / "models/p1_task14_qwen2_5_vl_7b",
}


class TextDecoder:
    def __init__(self, name, device, dtype, threads):
        os.environ.setdefault("HF_MODULES_CACHE", str(OUT / "hf_modules"))
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        import torch
        from transformers import AutoTokenizer
        from transformers.cache_utils import DynamicCache

        self.torch = torch
        self.cache_type = DynamicCache
        self.name = name
        self.device = device
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        path = WEIGHTS[name]
        self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
        self.bos = self.tokenizer.bos_token_id
        if self.bos is None:
            self.bos = self.tokenizer.eos_token_id
        kwargs = dict(local_files_only=True, torch_dtype=getattr(torch, dtype),
                      use_safetensors=True, low_cpu_mem_usage=True, attn_implementation="eager")
        if name == "qwen":
            from transformers import Qwen2_5_VLForConditionalGeneration

            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(path, **kwargs).eval().to(device)
            self.forward = self.model.model.language_model
        else:
            from transformers import AutoModel

            self.model = AutoModel.from_pretrained(path, trust_remote_code=True, **kwargs).eval().to(device)
            vision_core = self.model.model
            self.forward = super(type(vision_core), vision_core).forward
        self.head = self.model.lm_head

    @lru_cache(maxsize=8192)
    def encode(self, text):
        return tuple(self.tokenizer.encode(text, add_special_tokens=False))

    def encode_job(self, row):
        return (self.bos, *self.encode(row["prefix"])), self.encode(row["candidate"])

    def read_logits(self, hidden, requests):
        torch = self.torch
        results = {}
        for start in range(0, len(requests), 64):
            block = requests[start:start + 64]
            x = torch.stack([hidden[b, p] for _, b, p, _ in block])
            logs = self.head(x).float().log_softmax(-1)
            for i, (key, _, _, ids) in enumerate(block):
                results[key] = dict(zip(ids, logs[i, list(ids)].tolist()))
        return results

    def direct(self, requests, batch):
        torch = self.torch
        ordered = sorted(requests, key=len)
        result = {}
        for start in range(0, len(ordered), batch):
            paths = ordered[start:start + batch]
            ids = torch.full((len(paths), len(paths[-1])), self.bos, device=self.device)
            mask = torch.zeros_like(ids)
            for i, path in enumerate(paths):
                ids[i, :len(path)] = torch.tensor(path, device=self.device)
                mask[i, :len(path)] = 1
            values = self.forward(input_ids=ids, attention_mask=mask,
                                  use_cache=False, return_dict=True).last_hidden_state
            result.update(self.read_logits(values, [(p, i, len(p) - 1, requests[p])
                                                    for i, p in enumerate(paths)]))
        return result

    def cached_group(self, requests, batch):
        # One prefill per page, then evaluate the exact divergent suffix for
        # each tokenized history. Sharing never changes tokenizer boundaries.
        if len(requests) == 1:
            return self.direct(requests, batch)
        torch = self.torch
        spine = max(requests, key=len)
        tensor = torch.tensor([spine], device=self.device)
        run = self.forward(input_ids=tensor, attention_mask=torch.ones_like(tensor),
                           use_cache=True, return_dict=True)
        cache = run.past_key_values
        if hasattr(cache, "to_legacy_cache"):
            cache = cache.to_legacy_cache()
        spine_requests, branches = [], []
        for path, targets in requests.items():
            shared = next((i for i, (a, b) in enumerate(zip(path, spine)) if a != b), min(len(path), len(spine)))
            if shared == len(path):
                spine_requests.append((path, 0, shared - 1, targets))
            else:
                branches.append((shared, path, targets))
        result = self.read_logits(run.last_hidden_state, spine_requests)
        branches.sort(key=lambda r: (r[0] // 64, len(r[1]) - r[0], r[0]))
        for start in range(0, len(branches), batch):
            block = branches[start:start + batch]
            past = max(n for n, _, _ in block)
            suffix = max(len(p) - n for n, p, _ in block)
            ids = torch.full((len(block), suffix), self.bos, device=self.device)
            mask = torch.zeros((len(block), past + suffix), dtype=torch.long, device=self.device)
            pos = torch.zeros_like(ids)
            wanted = []
            for i, (n, path, targets) in enumerate(block):
                m = len(path) - n
                ids[i, :m] = torch.tensor(path[n:], device=self.device)
                mask[i, past - n:past + m] = 1
                pos[i, :m] = torch.arange(n, n + m, device=self.device)
                wanted.append((path, i, m - 1, targets))

            def left_pad(value):
                out = value.new_zeros((len(block), *value.shape[1:-2], past, value.shape[-1]))
                for i, (n, _, _) in enumerate(block):
                    out[i, ..., past - n:, :] = value[0, ..., :n, :]
                return out

            legacy = tuple((left_pad(k), left_pad(v)) for k, v in cache)
            past_cache = self.cache_type.from_legacy_cache(legacy)
            values = self.forward(input_ids=ids, attention_mask=mask, position_ids=pos,
                                  past_key_values=past_cache, use_cache=True,
                                  return_dict=True).last_hidden_state
            result.update(self.read_logits(values, wanted))
        return result


def score_group(decoder, jobs, batch, direct=False):
    encoded = []
    targets = defaultdict(set)
    for row in jobs:
        prefix, candidate = decoder.encode_job(row)
        assert candidate and prefix
        paths = [prefix + candidate[:i] for i in range(len(candidate))]
        encoded.append((row, prefix, candidate, paths))
        for history, token in zip(paths, candidate):
            targets[history].add(token)
    plain = direct or jobs[0]["group"] in NEUTRAL
    result = decoder.direct(targets, max(batch, 64)) if jobs[0]["group"] in NEUTRAL else (
        decoder.direct(targets, batch) if plain else decoder.cached_group(targets, batch))
    rows = []
    for row, prefix, candidate, paths in encoded:
        values = [result[path][token] for path, token in zip(paths, candidate)]
        assert all(math.isfinite(x) for x in values)
        rows.append(dict(id=row["id"], candidate=row["candidate"], token_ids=list(candidate),
                         token_log_probabilities=values, mean_log_probability=sum(values) / len(values),
                         prefix_tokens=len(prefix), candidate_tokens=len(candidate)))
    return rows


def validate(decoder):
    torch = decoder.torch
    jobs = [
        dict(id="a", prefix="The year was ", candidate="1997", group="fixture"),
        dict(id="b", prefix="The ", candidate="42", group="fixture"),
        dict(id="c", prefix="The year was 1997. An amount of ", candidate="-1,234.50", group="fixture"),
        dict(id="d", prefix="The year was 1997. An amount of ", candidate="52", group="fixture"),
        dict(id="e", prefix="", candidate="7", group="fixture"),
    ]
    first = score_group(decoder, jobs, batch=8, direct=True)
    cached = score_group(decoder, jobs, batch=8)
    delta = max(abs(a - b) for x, y in zip(first, cached)
                for a, b in zip(x["token_log_probabilities"], y["token_log_probabilities"]))
    print("prefix-cache max fixture logp difference:", delta, flush=True)
    tolerance = .15 if next(decoder.model.parameters()).dtype == torch.bfloat16 else .001
    assert delta < tolerance, delta
    replay = 0
    for row in islice(jsonl(prior_paths(decoder.name)[0]), 150):
        if row["prefix_tokens"] != 1:
            continue
        vals = score_group(decoder, [dict(id="f", prefix="", candidate=row["candidate"], group="in")], 1)[0]
        assert vals["token_ids"] == row["token_ids"]
        replay = max(replay, max(abs(a - b) for a, b in
                     zip(vals["token_log_probabilities"], row["token_log_probabilities"])))
        break
    else:
        raise ValueError("No frozen one-token-context reference found")
    print("frozen BOS check max absolute difference:", replay, flush=True)
    assert replay < .30


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--partition", choices=("all", "neutral", "full"), default="all")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--limit-groups", type=int)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    args = p.parse_args()
    if not 0 <= args.shard < args.shards:
        p.error("shard must be zero-based and less than shards")
    pending = defaultdict(list)
    suffix = "" if args.partition == "all" else "_" + args.partition
    if args.shards > 1:
        suffix += f"_shard{args.shard}of{args.shards}"
    dest = OUT / f"lm_scores_{args.model}{suffix}.jsonl"
    existing = set(scores(args.model))
    group_names = set()
    for row in jsonl(OUT / f"lm_jobs_{args.model}_regrouped.jsonl"):
        neutral = row["group"] in NEUTRAL
        if args.partition != "all" and neutral != (args.partition == "neutral"):
            continue
        group_names.add(row["group"])
        if row["id"] not in existing:
            pending[row["group"]].append(row)
    ordered = sorted(group_names, key=lambda x: (x not in NEUTRAL, x))
    ordered = [key for key in ordered[args.shard::args.shards] if pending[key]]
    pending = {key: pending[key] for key in ordered}
    print(args, WEIGHTS[args.model], "pending", sum(map(len, pending.values())), "groups", len(ordered), flush=True)
    if not ordered:
        return
    decoder = TextDecoder(args.model, args.device, args.dtype, args.threads)
    with decoder.torch.inference_mode():
        validate(decoder)
        if args.smoke:
            for key in list(dict.fromkeys([*ordered[:1], *ordered[-1:]])):
                group = pending[key][:32]
                t = time.monotonic()
                results = score_group(decoder, group, args.batch)
                print("Smoke", key, len(results), "wall_seconds", time.monotonic() - t, flush=True)
            return
        with dest.open("a", buffering=1, encoding="utf-8") as handle:
            count = 0
            for i, group in enumerate(ordered[:args.limit_groups]):
                t = time.monotonic()
                rows = score_group(decoder, pending[group], args.batch)
                for row in rows:
                    row.update(device=args.device, dtype=args.dtype)
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                count += len(rows)
                if i < 4 or (i + 1) % 10 == 0 or i == len(ordered) - 1:
                    print("Scored", group, "group", i + 1, "/", len(ordered), "new_rows", count,
                          "group_seconds", round(time.monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    main()
