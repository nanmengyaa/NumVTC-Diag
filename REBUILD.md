# New runs from independently acquired inputs

## Choose the right entry point

* Start at [README.md](README.md) to check the reported results. That path works from the public files with CPU dependencies.
* The commands below describe new runs on a private machine. They never fetch a dataset or open a CORD shard. A prepared workspace belongs to one attempt. Keep it at the same absolute location because generated manifests bind local file names.
* [PIPELINE.md](PIPELINE.md) describes historical replay and its additional requirements. Never replace the historical hashes with new hashes, mix workspaces or reuse old predictions for a new run.

## Acquire inputs

If a historical model URL is unavailable, see the [checked alternative sources](DATA_ACCESS.md#alternative-provider-for-model-files). Use the verified local view as the snapshot path. The original file checks still apply.

Read [DATA_ACCESS.md](DATA_ACCESS.md) and verify usage rights first. The procedure is local. Place the following three files under WIKI/wikitext-103-raw-v1/ using the provider's pinned [WikiText-103 raw v1 tree](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1).

| File | Role |
|---|---|
| test-00000-of-00001.parquet | Earlier WikiText pilot, 480 pages and exclusions |
| validation-00000-of-00001.parquet | 200 Random source pairs, validation controls and tables |
| train-00000-of-00002.parquet | First training shard only, held-out Permuted originals and disjoint training pool |

DS must point directly to [DeepSeek-OCR](https://modelscope.cn/models/deepseek-ai/DeepSeek-OCR) at revision 85e6bd6bd82f5afbcf9ed8513041b30932bb7fcd. Select that commit at the provider and retrieve its complete snapshot. Inspect the code before use. AutoTokenizer and the model loader allow trusted local code execution. resources/snapshot_files.csv lists 15 required names and hashes. It also lists 14 optional Qwen snapshot files that can be checked with the doctor and --qwen. The three principal recipes use DeepSeek only.

Use a fresh CPython 3.12.16 Linux environment with the NVIDIA build of PyTorch 2.6.0 and compatible torchvision 0.21.0. Verify the CUDA runtime and GPU driver for the intended hardware. Install requirements-gpu.txt in that separate environment. It is a direct dependency inventory. It uses pyarrow 26.0.0 while CPU checks use 26.0.1. Keep assertions enabled. An idle device, nvidia-smi, BF16 support and space for snapshots, images, checkpoints and private output files are needed. The model directory alone is copied once, including approximately 6.7 GB of weights. The environment and GPU workflow have not received a clean end-to-end hardware test.

From the repository root, replace the three path examples with your own paths. Use a new destination owned by you outside the repository. The doctor hashes local files without loading model parameters.

~~~sh
umask 077
WIKI="$HOME/authorized/wiki"
DS="$HOME/authorized/deepseek-ocr"
WORK="$HOME/numvtc-independent"
python3 -IB reproduce.py doctor --wiki "$WIKI" --deepseek "$DS"
python3 -IB reproduce.py build "$WORK" --wiki "$WIKI" --deepseek "$DS"
~~~

The build pre-creates missing directories, stages the experiment sources and copies only listed files. The model snapshot resides under WORK/experiment/ocr/p4_models/p4_deepseek_ocr. It uses the original layout code and the following checks.

1. Recreate the pilot, Random and held-out training-split source pairs, then apply the fixed digit permutation. Seeds are 20261028, 20261030, 20261101 and 20261102. Require 400 Original and Replaced validation pages before reusing them for the Serif layout (seed 20261031). The layout-only route uses those rows directly. It makes no claim about an original Qwen execution.
2. Stage the original stage-2 design input and verify its digest. Regenerate cue, downsampled, scan, half and prompt manifests with seed 20261203. Check all 13 exclusion files, their sizes and the referenced files before building the adapter sets. The archived text and positions themselves are excluded.
3. Run 10_build_cf_train_set.py, then 12_holdout.py, then 11_audit_dataset.py. The builder splits articles at level-one headings, removes articles contributing evaluation rows and blocks normalized text duplicates or shared case-folded eight-word sequences. It fixes 1,145 excluded rows, 4,136 blocked documents and 2,700 unique historical text digests as aggregate checkpoints. The independent audit checks titles, paragraphs, image and text digests, source rows and monitor disjointness. The 40 replacement monitor pages use seed 20261207. Auditing earlier would bind the wrong file.
4. Construct the paragraph-only arm with the transformation from probe_b_full/10_prepare.py. The independent path starts from verified training data without using historical model outputs. It pairs each source and its document list with M0, reuses the 1,400 shared paragraph examples with M1 and applies 100 additional permutations. A separate image directory preserves these examples across all three fits. Compare total supervised and number-span token counts with analysis/training_counts.csv. The builder stops on a mismatch. It does not search for a replacement seed or subset.

The preparation receipt is WORK/independent.json. Data and output files under WORK may contain licensed, ordered or sensitive records. Do not commit them. Matching counts do not guarantee the original row order, raster bytes or model weights.

## Reconstruction check

A reconstruction on 16 December 2026 ran the documented doctor and build commands in a new offline workspace with GPUs hidden. The run used the three pinned WikiText files, the local DeepSeek-OCR tokenizer and the specified fonts. Model weights were copied and hashed without loading them. The WikiText test shard contributed only to pilot-page reconstruction for exclusions and duplicate checks. Training passages came from the first training shard.

The check used Linux x86-64, CPython 3.12.16, PyArrow 26.0.0, Transformers 4.46.3, tokenizers 0.20.3, Pillow 13.0.0 and Matplotlib 3.11.2. The successful build took about 21 minutes and used about 7.93 GiB of working storage on that machine.

| Set | Entries matched in order | Target tokens including EOS | Number-span tokens |
|---|---:|---:|---:|
| M0 | 1,600 / 1,600 | 1,419,502 | 70,175 |
| M1-Para | 1,600 / 1,600 | 1,419,502 | 70,175 |
| M1 | 1,600 / 1,600 | 1,389,209 | 176,815 |
| Loss monitor | 40 / 40 | 35,681 | 1,659 |

Comparison with historical manifests began only after construction. At each index the source or generation metadata, text and image hashes, target sequence and supervision indices matched. Across recipes the 4,840 entries represent 2,840 distinct image–text pairs including the monitor. The original two-recipe audit counted 2,740 pairs including the monitor. M1-Para contributed 100 additional pairs.

The public build checks the preparation constraints. The historical comparison used private records and is separate from the public command. This check did not cover external acquisition, model fitting, inference, M1-Linear, or receipt evaluation.

## Rebuild the three principal adapters

The mapping for each of nine attempts, with an original SHA-256 and a new destination, is in resources/adapter_routes.csv. There is no verified access route for the nine original adapters. A digest identifies an existing file and cannot reconstruct one. For seed 20261206, M0 and M1 use probe_b/20_train.py and M1-Para uses probe_b_full/20_train.py. Both drivers use AdamW with learning rate 0.0001, weight decay 0.01 and gradient clipping at 1.0. They attach rank-16 LoRA adapters with alpha 32 to the same 48 linear attention projections. Each fit processes 1,600 pages in one epoch, one page at a time, accumulating gradients across four pages for 400 optimizer updates. Later seeds use the matched-fit driver and the same dataset orders before seed-specific shuffling. M2 and M1-Linear are outside this independent three-recipe workflow. The archived controls remain available for inspection.

| Recipe | Pages | Supervised number-span tokens | Role |
|---|---|---:|---|
| M0 | 1,600 natural | 70,175 | Matched reference |
| M1-Para | 600 original, 500 random, 500 permuted | 70,175 | Matched paragraph comparison |
| M1 | 500 original, 500 random, 400 permuted, 200 tables | 176,815 | Exploratory mixed supervision |

The plan command prints commands only. The following loop explicitly trains and decodes new readers. Set GPU_INDEX to one idle physical device index. The historical GPU migration and completion receipts are specific to those fits. The original archive is not a destination for new work. Stop if a stage fails.

~~~sh
python3 -IB reproduce.py plan
export CUDA_VISIBLE_DEVICES="${GPU_INDEX:?Select one idle GPU}"
for seed in 20261206 20261207 20261208; do
  for model in M0 M1-Para M1; do
    python3 -IB reproduce.py fit "$WORK" "$seed" "$model" || exit 1
    python3 -IB reproduce.py decode "$WORK" "$seed" "$model" || exit 1
  done
done
python3 -IB reproduce.py score "$WORK"
~~~

Each adapter is written under WORK/experiment/exp_revision/outputs/stage16_paa_v14/runs/SEED/MODEL/adapter.pt. The first seed is copied there after checking its own receipt. New decoding uses the original fresh evaluator, including five single-image and five batch preflight readings per cohort. No historical outputs are reused. The score stage checks run receipts, batch order, target identity and generation flags and calls the existing page alignment, full-sequence edit and paired bootstrap routines. The expected outputs in WORK/independent_results are seed_rates.csv, seed_contrasts.csv and seed_results.json. These are new estimates covering five synthetic cohorts and the planned M1-Para versus M0 contrast. The 1,206 rate rows and 804 contrast rows in a complete three-recipe run have a different scope from the four-recipe archive. Early auxiliary readers and restoration or prior diagnostics require separate inputs.

## SROIE on authorized local files

To check aggregate total counts and saved contrasts for the three adapters, run `python -IB stats/recompute.py` from the repository root. This check requires no receipt images or individual predictions.

The commands below cover input verification and scoring. The second command requires three sets of independently supplied readings. It does not generate them from the receipt images. The historical readings are excluded from this distribution.

Obtain the [version 4 mirror](https://www.kaggle.com/datasets/urbikn/sroie-datasetv2/versions/4) only under an applicable authorization. SROIE_ZIP must be a local archive with SROIE2019/train and SROIE2019/test trees containing img, box and entities members. The first command inspects the directory and image bytes, including test image bytes for duplicate detection. It does not decode test annotations. Use a private temporary directory. Only run the second command if authorized to evaluate pre-existing locked readings against the test annotations.

~~~sh
python3 -IB reproduce.py sroie "$SROIE_ZIP"
python3 -IB reproduce.py sroie "$SROIE_ZIP" --readings "$READINGS"
~~~

There must be 626 training and 347 test records. Exclude the seven training images whose encoded bytes also occur in the evaluation split. Retain all 347 test records and verify 341 singleton and three doubleton clusters. READINGS contains M0.jsonl, M1-Para.jsonl and M1.jsonl. Each line is a JSON object with page_id (the image stem) and text (the full decoded page), sorted by stem exactly as in the archived scorer. Keep empty and failed outputs. Missing, extra and reordered records stop the run. No example IDs or original readings are bundled.

The local scorer maps the annotated total to a reference row, aligns the output rows, scores the designated slot and keeps unresolved cases in the denominator. It prints aggregate exact totals and discordances separately for the planned and exploratory comparisons. It does not produce the paper's historical outputs, date scores, failure analysis, confidence intervals or human judgements. For the paper counts and archived paired distributions run stats/recompute.py. The historical score command still requires the original locked environment.

## Stage-2 protocol input

resources/PREREGISTERED_RULES.md is the original Chinese research input, preserved byte for byte for the original digest check. The six controls cover matched cues, fixed input resolution, the three native visual budgets, half-page and repetition-penalty comparisons, paired scan perturbations and prompt variants. The unit is a source page or group with its versions retained together. The original protocol fixes 5,000 paired draws and specifies all-page and common-success comparisons. Rendering exclusion pages does not establish any of those diagnostic outcomes. Prior manipulation checks and original inference evidence remain separate.

## CORD boundary

The CPU tests and Table S30 use only invented cases or validation aggregates. The independent workflow has no CORD inference entry point. The original DEV17 package verifier remains unchanged. Its historical dependencies cannot be satisfied by this release. Unordered validation counts convey no model direction.
