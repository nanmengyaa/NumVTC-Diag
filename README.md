# NumVTC-Diag

Can an OCR system follow a change to a printed number when its position stays fixed? This repository accompanies *Does Compressed OCR Follow the Printed Number?* It provides a CPU demonstration, reproducible checks of the aggregate results, and separate instructions for rebuilding the training inputs.

Across three matched training seeds, CF-LoRA improved paired accuracy over Standard LoRA on both synthetic paragraph cohorts. In the planned SROIE comparison, CF-LoRA recovered 206 of 347 receipt totals exactly, compared with 215 for Standard LoRA. The improvement on edited numbers did not translate into a clear improvement on receipt totals.

| Study name | Code identifier | Training pages | Number-span tokens |
|---|---|---|---:|
| Standard LoRA | `M0` | 1,600 natural | 70,175 |
| CF-LoRA | `M1-Para` | 600 natural, 500 random, 500 permuted | 70,175 |
| Mixed | `M1` | 500 natural, 500 random, 400 permuted, 200 tables | 176,815 |

Standard LoRA and CF-LoRA share paragraph sources. Mixed changes the layout and the amount of number supervision. Its receipt comparison is exploratory. The [evidence index](INDEX.md) maps study names, figures and tables to the code.

## CPU quick start

Use Linux x86-64 and CPython 3.12.16. Start in the repository root with an unused sibling directory for the environment. No GPU, model, real receipts, corpus, LaTeX installation or API keys are needed. For an offline installation, set `PIP_NO_INDEX=1` and point `PIP_FIND_LINKS` to a directory of compatible wheels.

~~~sh
sha256sum --quiet -c SHA256SUMS
python3.12 -m venv ../numvtc-env
. ../numvtc-env/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -IB demo.py
~~~

The demonstration renders two 1280 × 1280 pages in temporary storage, checks unchanged number boxes and scores invented readings. Expect three PASS lines, one correct position out of two, and two sequence edits including an insertion.

## Verify results and render figures

Keep the environment active and Python assertions enabled. Use new directories for both outputs. The final command regenerates and checks the three CSV displays described in [REPLAY.md](REPLAY.md).

~~~sh
python -IB verify.py
python -IB reproduce.py doctor
python -IB reproduce.py plan
python -IB reproduce.py fixtures
python -IB analysis/render.py ../numvtc-figures
python -IB analysis/verify_support.py ../numvtc-tables
~~~

Verification checks the release digests, compiles the sources, verifies fonts, runs the demo, aggregate checks and 49 CORD fixture tests, then tests staging and rendering. Keep assertions enabled. The render command saves five PDFs and eight LaTeX table files under manuscript/ and supplement/ inside the **new output directory**. It refuses an existing destination. A different font or PDF backend may break byte comparisons. Preserve the reference hashes and investigate the environment if this happens.

The doctor checks the original protocol, fonts and script names, and reports package versions. The plan prints nine training and decoding command pairs without executing them. Fixtures test a fabricated receipt archive and input failures in temporary folders. They need no source data or DEV17 archive.

Figure 4 and Table S32 show the post hoc breakdown of retention and recovery. Each run is scored separately. Retention conditions on paired successes by Standard LoRA, recovery on the remaining positions. All counts use the 200 source pairs per cohort, including flagged pages.

**Figure and table limits.** Figure 1 omits the original example in panel a. Figure 2 substitutes invented surrounding words. Figure 3 illustrates scoring on invented sequences. Table 1 compares training and inference budgets. The three complete figures (3, 4 and S9) are compared with reference file hashes. The CPU workflow checks Table 2 rates and intervals, all reported rates in Table 3B and all reported metrics in Table 5 from aggregates. Table 3A reports three paired runs. For Table 4 the CPU workflow checks the three adapters’ exact total counts and selected contrasts. It does not reconstruct the original row alignments, date scores or all five readers’ results. See [INDEX.md](INDEX.md) for the distinction between checking values and regenerating an asset.

## Select an environment

| Task | Dependencies | Validation scope |
|---|---|---|
| Demo, aggregate verification and figures | [requirements.txt](requirements.txt), Python 3.12.16, PyArrow 26.0.1 | Clean CPU installation and offline checks |
| DeepSeek data preparation | [requirements-gpu.txt](requirements-gpu.txt), Python 3.12.16, PyArrow 26.0.0 | Training inputs rebuilt using a local tokenizer and pinned assets |
| Historical Qwen workflow | [requirements-qwen.txt](requirements-qwen.txt), Python 3.10.22 | Reference versions only |

Use separate environments. The two model inventories list direct dependencies. Neither is a complete GPU lock. Install the appropriate PyTorch build for your hardware and check the model terms before running any model code.

## Starting from external data

For the three pinned upstream model alternatives, see [file comparisons and local preparation](DATA_ACCESS.md#alternative-provider-for-model-files). Read [DATA_ACCESS.md](DATA_ACCESS.md) and [REBUILD.md](REBUILD.md) before running these commands. The following independent route needs a separate DeepSeek environment, three authorized WikiText files and a reviewed local DeepSeek-OCR snapshot. Set WIKI, DS and WORK as described in the guide. The build uses the tokenizer, renders pages and prepares data. It does not fit a model. Use a new, private directory for WORK.

~~~sh
python3 -IB reproduce.py doctor --wiki "$WIKI" --deepseek "$DS"
python3 -IB reproduce.py build "$WORK" --wiki "$WIKI" --deepseek "$DS"
~~~

The [nine adapter routes](resources/adapter_routes.csv) cover M0, M1-Para and M1. Each new fit is a separate attempt at the recorded recipe. Historical weights have no confirmed access route. A prior rebuild from pinned local inputs matched all 4,840 ordered training and monitoring entries against the historical records. See [the reconstruction check](REBUILD.md#reconstruction-check). The check ended before training or decoding. The original historical programs, including restricted DEV17 drivers, are documented separately in [PIPELINE.md](PIPELINE.md).

## Interpreting the results

* Paired accuracy requires both versions at the same changed position to be correct. Whole-page numeric edit rate counts substitutions, deletions and insertions across the complete number sequence. For example, the third Permuted fit gains 466 paired successes yet adds 90 whole-page edits. The primary analysis keeps failures. See [the analysis map](INDEX.md) for denominator changes.
* Across three fits the mean M1-Para minus M0 paired accuracy changes are +5.69 percentage points on Random and +11.56 on Permuted. The runs share pages. Within-run intervals use 5,000 paired source resamples. Differences between fits describe variability across seeds.
* On SROIE, M0, M1-Para and M1 score 215, 206 and 229 exact totals out of 347 records (344 distinct images). The planned comparison loses nine exact totals. The 29 planned and 40 exploratory discordances overlap on 12 records. Automated flags have no independent human adjudication.
* CORD v2 validation is a scoring diagnostic with anonymous pairs. Of 100 receipts, 96 have an eligible total. Separately, 99 receipts contribute 465 other prices and 174 quantities. A literal match on one side and a digit mismatch on the other occurs twice for prices and zero times for quantities. The unordered summaries cannot establish a direction of effect.

## What can be repeated?

| Evidence | Entry point | Scope |
|---|---|---|
| Invented examples | demo.py and cord/test*.py | Rendering, alignment, failure and location controls |
| Aggregate arithmetic | stats/recompute.py, analysis/check_endpoints.py, analysis/check_counts.py | Counts, selected contrasts and cross-table identities |
| Stored resampling distributions | analysis/replay.py, analysis/dense_replay.py | Percentiles from archived draws. No new page sampling in the public run |
| Main tables | analysis/verify_support.py | Recompute diagnostics, first-run and mechanism statistics with stored design labels. See [REPLAY.md](REPLAY.md) |
| Restricted scored records | analysis/rebuild_statistics.py | Rebuilds five files from prior per-page scoring, given external inputs |
| Raw pages and model outputs | [PIPELINE.md](PIPELINE.md) | Historical stage commands, required evidence and blocks to independent execution |

See [DATA_ACCESS.md](DATA_ACCESS.md) before obtaining any data or model, and [INDEX.md](INDEX.md) for every main and supplementary figure and table. The repository contains no original benchmark pages, receipt transcripts, per-page model outputs, model implementations from upstream providers, fonts, weights or adapters. External access to the complete historical inputs is unresolved.

## Environment and provenance

The historical machines included RTX 5880 Ada and RTX A6000 GPUs. The main Tiny reader used a 512 × 512 input, 73 visual positions including separators, greedy BF16 decoding, a 2,048-token cap and batch size 8. Use the stage-specific settings for other readers. The training seeds were 20261206, 20261207 and 20261208. The second M0 and M1-Para runs moved from RTX 5880 Ada to A6000 after page 600 with optimizer and RNG state restored.

The human-readable config.json summarizes the unchanged v14.7 settings. The resources directory includes the original stage-2 research protocol in Chinese as an immutable input with its original checksum. An English guide accompanies it in REBUILD.md. Historical programs retain their own constants. provenance.csv binds 55 modules to the server and portable snapshots. extensions.csv covers 31 additional modules, including the sensitivity functions extracted without the private review generator. SHA256SUMS at the root covers the distributed files except itself. The separate cord/SHA256SUMS records the original DEV17 package identity for sealed predictions. Some entries refer to internal files deliberately omitted here. Use the root manifest for release verification. Do not replace the historical manifest.

## Access and reuse

This repository provides the study code, protocol, invented examples and selected aggregate results for inspection and reproduction. No project-wide license has been granted. Please review [RIGHTS.md](RIGHTS.md) before reuse. Obtain third-party datasets and models directly from their providers under the applicable terms in [DATA_ACCESS.md](DATA_ACCESS.md). The CPU checks use the files in this repository and installed dependencies only.
