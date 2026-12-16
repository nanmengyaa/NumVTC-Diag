# Historical execution and restricted verification

For a new workspace use [REBUILD.md](REBUILD.md). These archival notes describe dependencies of the recorded runs. They assume earlier stages, device receipts and a private archive. The public CPU workflow in [README.md](README.md) does not invoke these commands.

## Available now

Start with the README. The CPU checks create no persistent model or data state. With authorized scored records already available, run the following from the repository root. PAA_STAGE16 points to a read-only matched export with seed_rates.csv, seed_contrasts.csv and scored/SEED/MODEL/COHORT.json. COHORT is validation, permuted, serif, tables or scan.

~~~sh
python3 -IB analysis/rebuild_statistics.py "$PAA_STAGE16" ../new_counts
for f in ../new_counts/*.csv; do cmp "$f" "stats/$(basename "$f")" || exit 1; done
python3 -IB analysis/replay.py --counts "$ORDERED_COUNTS"
~~~

The last line is a separate optional replay with the 800-row matrix described in DATA_ACCESS.md. The five reconstructed files are seed_counts, seed_contrasts, bootstrap, S12_filter_diagnostic and S29_reconstruction. This starts after individual outputs have already been scored. Run the legacy scoring programs below only in working copies.

## Historical workflow with external prerequisites

These are stage entry points for authorized reconstruction. They do not form an unattended script. Some programs start work when imported. A clean external run of the full workflow has not been established. Stop at a missing manifest, mismatch, preflight failure or unauthorized input. Preserve the original locks and fitted runs.

### 1. Prepare a private workspace

From the repository root, define WIKI as the authorized upstream snapshot root and WORK as an unused location outside the repository. Use an absolute WORK path. Omitting --wiki stages code only. Stage does no downloading. Install the separately acquired model assets at the paths in DATA_ACCESS.md. Use a distinct, reviewed local GPU environment for each model family.

~~~sh
umask 077
python3 -IB stage.py "$WORK" --wiki "$WIKI"
cd "$WORK/experiment"
R=exp_revision/scripts
B=exp_method_probe/scripts/probe_b
F=exp_method_probe/scripts/probe_b_full
V=$R/stage16_paa_v14
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
~~~

Use Python 3.12.16 with the direct packages in requirements-gpu.txt for the DeepSeek code. The observed Qwen environment used Python 3.10.22 with inherited packages and the inventory in requirements-qwen.txt. Historical GPU builds used PyTorch 2.6.0. Use a compatible NVIDIA stack, BF16 support and nvidia-smi. Assign one idle physical GPU index through CUDA_VISIBLE_DEVICES before GPU steps. The old drivers enforce free-memory and device checks. Local model code can execute through trust_remote_code. Inspect it before use. No third-party implementation is distributed.

### 2. Generate pages

~~~sh
python3 -B ocr/p4_prepare.py
python3 -B ocr2/p4_prepare.py
python3 -B ocr4/p4_prepare.py
python3 -B ocr5/p4_prepare07.py
~~~

The pilot uses the WikiText pilot shard to identify the original pages for exclusion. The second generator should fill 200 validation pairs from validation alone. Stop on NEED_SPLIT or any split drift. The fourth uses held-out training-split originals. The fifth preserves the page geometry while permuting digits. Expected changed positions are 5,609 and 4,006. Full-page reference counts are 5,609 and 5,662.

For Serif and dense pages, restore the verified Qwen provenance record and the ocr3 protocol before initialization. The 400 reused pages feed the Serif layout. The independent dense set has 120 tables. Historical native decoding requires the matching preflight records, manifests and device assignments. Examples follow.

~~~sh
python3 -B ocr3/p4_init.py
python3 -B ocr3/p4_prepare.py
python3 -B ocr2/p4_run.py --smoke
python3 -B ocr2/p4_run.py
python3 -B ocr4/p4_run.py --model deepseek --manifest ocr4/p4_results/p4_pages_pairs.jsonl --modes Tiny --tag deepseek
python3 -B ocr5/p4_run_permuted07.py --model deepseek --mode Tiny
~~~

Historical file names also matter. For example, the validated permutation driver writes a device-tagged file while some downstream consumers require the selected canonical export p4_outputs_deepseek_permuted.jsonl. Recover the verified selection record before proceeding. Do not substitute preliminary runs.

The auxiliary programs need corresponding archived readings and stage-1 outputs. Use prepare_lm_jobs.py, score_text_lm_v4.py and 01 through 05 in stage1_v3 for priors, lift, routing and error categories. The stage-2 generators require PREREGISTERED_RULES.md and its original digest (both staged by the independent build), the previous page files and reader outputs. The original 14_freeze_inputs.py also binds earlier paper files. Its verification mode requires the original frozen inventory. The paper files and historical inventory remain excluded. Running stage.py alone does not populate historical inputs.

~~~sh
python3 -B "$R/stage1_v3/prepare_lm_jobs.py"
python3 -B "$R/stage1_v3/score_text_lm_v4.py" --model deepseek --device cuda --dtype float32
python3 -B "$R/stage2/10_gen_2x2_causal.py"
python3 -B "$R/stage2/11_gen_downsampled_base.py"
python3 -B "$R/stage2/12_gen_scan_degraded.py"
python3 -B "$R/stage2/13_prepare_half_and_prompt.py"
python3 -B "$R/stage2/14_freeze_inputs.py" --verify
python3 -B "$R/stage2/20_check_manipulation.py" --device cuda
python3 -B "$R/stage2/21_run_ocr.py" permuted_ds downsampled causal_ds scan
~~~

Expected stage-2 manifest sizes are 480 cue, 400 downsampled, 100 scan, 400 half and 100 prompt pages. Run other studies in STUDIES separately by model, preserving their own batch settings. Use 30_analyze.py and 31_permuted_routing.py only when all required outputs are present.

### 3. Prepare and fit adapters

First generate the replacement monitor with 12_holdout.py after the dataset builder. Then audit the resulting dataset with 11_audit_dataset.py. The latter checks the monitor seed and binds the final dataset digest. Create the output directories before launching the drivers. The training data builder needs the complete pilot, paragraph, Serif, table and stage-2 exclusions. Confirm disjoint document rows, hashes, seed separation and eight-word exclusion before fitting. The early teacher and M2 jobs support a historical ablation required by the reuse audit. Each stage writes to its own outputs folder. Starts, completions and official decoding checks are part of the historical inputs.

~~~sh
mkdir -p exp_method_probe/outputs/probe_b exp_method_probe/outputs/probe_b_full exp_revision/outputs/stage16_paa_v14
python3 -B "$B/10_build_cf_train_set.py"
python3 -B "$B/12_holdout.py"
python3 -B "$B/11_audit_dataset.py"
python3 -B "$B/20_train.py" teacher
for model in M0 M1 M2; do
  python3 -B "$B/20_train.py" "$model" || exit 1
  python3 -B "$B/30_evaluate.py" "$model" || exit 1
done
python3 -B "$B/30_evaluate.py" Base_serif
python3 -B "$F/10_prepare.py"
python3 -B "$F/20_train.py" M1-Para
python3 -B "$F/30_evaluate.py" M1-Para
python3 -B "$V/layout_control.py" --fixed-rules
~~~

For the later fits use separate processes for train and evaluate. The example applies to each of M0, M1-Para, M1 and M1-Linear at seeds 20261207 and 20261208. Seed 20261206 uses the early jobs above except for M1-Linear, whose driver requires the historical M1 GPU UUID. The original M1-Linear and later jobs need the recorded layout audits, manifests and historical outputs. Keep the per-fit directories distinct.

~~~sh
python3 -B "$V/run_seed.py" train M1-Para 20261207
python3 -B "$V/run_seed.py" evaluate M1-Para 20261207
python3 -B "$V/score_runs.py"
~~~

Main adapters use rank 16, alpha 32 on 48 attention projections, 1,966,080 trainable parameters, one epoch, batch one accumulated over four pages, 400 AdamW updates at 0.0001, weight decay 0.01 and gradient clipping at 1.0. Mask the prompt and include EOS. Merge into frozen BF16 weights for greedy decoding. The text after the image is a newline followed by “Free OCR.” The matched export requires the complete scored runs and earlier evidence. It checks ordered target identities before computing contrasts. The full-page edit routine is stage9_posthoc/02_fullpage_numeric_edit.py. For auxiliary ablations see probe_b_full/40_metrics.py and 41 through 43.

### 4. Restricted historical receipt scoring

For locally supplied SROIE archives use the independent command in REBUILD.md. Nothing below is a public quick-start step.

SROIE uses the original challenge mirror and its frozen mapping. After obtaining permission, inspect the receipt selection in 04_fetch_sroie.py and the split inventory before using the development entry point in stage9_posthoc.

~~~sh
python3 -B "$R/stage9_posthoc/04_fetch_sroie.py" exp_revision/outputs/stage9_posthoc/sroie
python3 -B "$R/stage9_posthoc/05_score_sroie.py" develop
~~~

The acquisition program retrieves protected receipt material, including the SROIE evaluation files. It is outside the CPU workflow. The historical scorer is hash-bound. Only a separately authorized copy with the original source, protocol, manifests, predictions and archives can use the original score command. Relocation may invalidate locks. Never relock the evaluation split to fit a relocated tree. The sensitivity functions in stage16_paa_v14/receipt_sensitivity.py apply only to the exploratory comparison. They produce automated flags.

For CORD, the released CPU workflow needs no shard. The historical validation-only run used seed 20261206. The original run_dev.py validates the entire sealed package, including omitted internal files. It is intentionally unable to reproduce generation from this subset. For authorized holders of the sealed predictions, the following CPU entry points use the existing work directory and exact validation shard. Run them from the repository root with new output locations outside the work directory.

~~~sh
python3 -IB cord/paired_audit.py "$SEALED" "$VALIDATION" "$PAIR_DIR"
python3 -IB cord/fields.py "$SEALED" "$VALIDATION" "$FIELD_DIR"
~~~

No CORD test evaluation is part of this workflow. Do not infer which model won from unordered pair counts.
