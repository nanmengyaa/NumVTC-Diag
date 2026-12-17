# Recalculating main tables on CPU

Run these commands from the repository root after installing requirements.txt. Use a new destination. No access to the source corpora or GPUs is needed.

~~~sh
python -IB analysis/verify_support.py ../numvtc-tables
python -IB analysis/replay.py
python -IB stats/recompute.py
~~~

The first command writes diagnostics.csv, first_run.csv and mechanism.csv outside this repository. It reads the existing headers, design labels, row order and position budgets, recalculates every reported outcome and compares the resulting files byte for byte. The last two commands check older intervals and receipt summaries. The electronic tables and the figures have distinct entry points in [README.md](README.md).

## Aggregate fields in analysis/table_support.json

* **Table 2** uses the row order in diagnostics.csv. Each record stores valid pairs and four counts in order (Original substitutions, Original targets, changed substitutions, changed targets). Both format and other substitutions count. Permuted analyses keep eligible numbers only. Block A requires the same successful pairs across the three budget rows or the two fixed-raster rows. Block B uses each run's successful pairs. Compute each gap before rounding. The fixed-raster effect subtracts the Base gap from the Tiny gap on the same pairs.
* **Intervals** use the 2.5th and 97.5th linear percentiles of 5,000 paired source draws. Each array in sorted_gap_pp contains one marginal distribution in percentage points, stored to nine decimal places. Keys 1 through 11 are one-based row numbers. The fixed key holds the paired contrast computed before sorting. Never subtract sorted distributions to infer paired effects. The historical seeds are 20261203 for stage 2, 20261102 plus the number of valid pairs for Qwen at 576 and 20261101 plus that number for DeepSeek-OCR 2 at 257. No public command needs to resample individual sources.
* **Table 3** uses all pages for the main estimates. The three fits share source pages within each cohort. The script checks the equally weighted mean, sample SD and failed-page decomposition using stats/S29_counts.csv and stats/S29_reconstruction.csv. For Tiny and Small, first_run stores numerator and denominator, or sequence substitutions, deletions, insertions and reference numbers for edit rates. Target and sequence denominators can differ. The scan arm uses 50 pairs. Small scan was unestimated. The three trained rows use seed_rates.csv for 20261206. All 44 available entries are checked.
* **Table 5** stores wins and scored substitutions from the full-context sequence-sum comparison, observed restorations and their uniform expected sum, Random errors and totals by Original-prior tertile, and four AUROC counts. For the last measure use (strict wins + half of ties) divided by the product of positives and negatives. The error score is one minus the minimum token probability on aligned emitted numbers. The 30 available entries are checked. Expectation is a stored sum of inverse legal counts. The scoring jobs, individual alternatives, logits and ranking within tied groups cannot be recovered from this file.

## Optional extraction by authorized archive holders

The following is a provenance check for historical synthetic records. It requires an existing private archive with the relative paths in extract_support.py. There is no public service for these inputs. ARCHIVE points to the parent of ocr2 through ocr5, exp_method_probe and exp_revision. Use a new output file outside both trees.

~~~sh
python -IB analysis/extract_support.py "$ARCHIVE" ../support-check.json
cmp ../support-check.json analysis/table_support.json
~~~

The extractor reads saved numeric alignments for ocr2, ocr3, ocr4, ocr5 and stage2, stage9_posthoc paired and sequence counts, and the probe_b_full summaries, saved scores, cases and alignments. It reconstructs the original sorted-source sampling with NumPy and checks the observed and expected totals against the archived summaries. It does not process receipt data. The output contains pooled numbers and sorted marginal draws only. Retain all original files and ordered evidence privately. Reconstruction from a new training run is a separate procedure in [REBUILD.md](REBUILD.md).
