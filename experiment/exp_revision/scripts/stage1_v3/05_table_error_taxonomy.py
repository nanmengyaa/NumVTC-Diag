"""Classify every frozen table substitution using the rendered truth grid."""
from collections import Counter

import numpy as np
from rapidfuzz.distance import Levenshtein

from common import (NUMBER, TASK05, cluster_draws, failed, interval, jsonl, norm,
                    ratio, substitution, write_csv, write_json)

CLASSES = ("neighbor_exact", "same_cell_edit_le_2", "other")


def grids():
    result = {}
    for page in jsonl(TASK05 / "p4_pages_table.jsonl"):
        from pathlib import Path
        lines = Path(page["truth"]).read_text(encoding="utf-8").splitlines()
        matches = [[m.group() for m in NUMBER.finditer(line)] for line in lines]
        assert not matches[0] and len(lines) == page["nrows"] + 1
        assert all(len(items) == page["ncols"] for items in matches[1:])
        cells = [(row, col, value) for row, items in enumerate(matches)
                 for col, value in enumerate(items, 1)]
        assert [(r, v) for r, _, v in cells] == [(d["row"], d["text"]) for d in page["numbers"]]
        result[page["id"]] = cells
    assert len(result) == 120
    return result


def main():
    truth = grids()
    details, summary = [], []
    rows_by_mode = {}
    for row in jsonl(TASK05 / "p4_aligned_tables.jsonl"):
        rows_by_mode.setdefault(row["mode"], []).append(row)
        digits = truth[row["page_id"]]
        grid = {(r, c): v for r, c, v in digits}
        assert len(digits) == len(row["numbers"])
        for number, (r, c, value) in zip(row["numbers"], digits):
            assert number["row"] == r and number["truth"] == value
            if not substitution(number):
                continue
            pred = number["output"]
            near = [(nr, nc) for nr, nc in grid if
                    ((nr == r and 0 < abs(nc - c) <= 2) or
                     (nc == c and 0 < abs(nr - r) <= 2)) and grid[nr, nc] == pred]
            edit = Levenshtein.distance(value, pred)
            normalized_near = [(nr, nc) for nr, nc in grid if
                    ((nr == r and 0 < abs(nc - c) <= 2) or
                     (nc == c and 0 < abs(nr - r) <= 2)) and norm(grid[nr, nc]) == norm(pred)]
            label = CLASSES[0] if near else CLASSES[1] if edit <= 2 else CLASSES[2]
            details.append(dict(mode=row["mode"], page_id=row["page_id"], row=r, column=c,
                                truth=value, output=number["output"], status=number["status"],
                                category=label, neighbor_cells=" ".join(f"{nr}:{nc}" for nr, nc in near),
                                neighbor_count=len(near), edit_distance=edit,
                                normalized_neighbor_count=len(normalized_near),
                                normalized_edit_distance=Levenshtein.distance(norm(value), norm(pred)),
                                min_probability=number["min_probability"],
                                high_confidence=number["min_probability"] > .9,
                                decoding_failure=failed(row)))
    for mode, pages in rows_by_mode.items():
        assert len(pages) == 120 and {p["page_id"] for p in pages} == set(truth)
        ds = [d for d in details if d["mode"] == mode]
        w = cluster_draws(len(pages))
        totals = Counter(d["page_id"] for d in ds)
        n = w @ np.array([totals[p["page_id"]] for p in pages])
        for label in ("all", *CLASSES):
            subset = [d for d in ds if label == "all" or d["category"] == label]
            counts = Counter(d["page_id"] for d in subset)
            high = Counter(d["page_id"] for d in subset if d["high_confidence"])
            c = w @ np.array([counts[p["page_id"]] for p in pages])
            h = w @ np.array([high[p["page_id"]] for p in pages])
            summary.append(dict(mode=mode, category=label, pages=len(pages),
                                failed_pages=sum(failed(p) for p in pages), count=int(c[0]),
                                high_confidence=int(h[0]),
                                multiple_neighbors=sum(d["neighbor_count"] > 1 for d in subset),
                                overlap_neighbor_edit=sum(d["neighbor_count"] > 0 and d["edit_distance"] <= 2 for d in subset),
                                share=interval(ratio(c, n)),
                                high_confidence_share=interval(ratio(h, c))))
    for mode, expected in {"Small": 79.0, "Tiny": 36.3}.items():
        observed = next(r["high_confidence_share"]["value"] for r in summary
                        if r["mode"] == mode and r["category"] == "all")
        assert round(100 * observed, 1) == expected, (mode, observed, expected)
        print(f"Original high-confidence rate reproduced: {mode} {observed:.6%}")
    write_csv("05_table_errors.csv", details)
    write_json("05_table_taxonomy.json", summary)


if __name__ == "__main__":
    main()
