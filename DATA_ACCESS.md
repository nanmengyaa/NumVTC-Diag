# Input access and version checks

The public CPU workflow needs only the dependencies in requirements.txt. The following inventory is for independent reconstruction where lawful. Access and redistribution are separate decisions. Follow provider rules, review third-party code before local execution and keep protected inputs outside this tree. There is no established public or on-request route here for private records.

## Availability at a glance

| Input | Acquisition and verification | Limit |
|---|---|---|
| WikiText and fonts | Obtain the three files in [REBUILD.md](REBUILD.md) and install the pinned Matplotlib version. Check [fingerprints](input_fingerprints.csv) with the doctor | The training input rebuild used local copies. Upstream availability can change |
| SROIE | Obtain an authorized v4 archive from the provider below. The local reader checks 626 training and 347 evaluation records, seven cross-split exclusions and 344 evaluation image clusters | Historical acquisition used byte ranges. A full ZIP digest is unavailable. Counts alone cannot establish identity |
| CORD v2 | Use the single validation object and digest in [source.json](cord/v16/source.json) for any authorized validation replay | The CPU workflow uses invented examples and unordered summaries. The original sealed bundle is unavailable |
| Model snapshots | Check [snapshot inventory](resources/snapshot_files.csv) and [input fingerprints](input_fingerprints.csv) at the recorded revisions | No weights or upstream implementations included |
| Historical training inputs and outputs | [Rebuild training inputs](REBUILD.md) and consult the [adapter inventory](resources/adapter_routes.csv) | No confirmed access to historical ordered manifests, per-page readings or fitted adapters. The supplied digests identify files only |

## Source inventory

* **WikiText-103.** The source is [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1), revision b08601e04326c79dfdd32d625aee71d232d685c3, wikitext-103-raw-v1. Obtain the validation file, the first of two training shards and the WikiText test shard used only for the earlier exclusion pilot. The latter is unrelated to receipts. Preserve the upstream subdirectory. The pinned [card](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md) lists CC BY-SA 3.0 and GFDL in its metadata and mentions CC BY-SA 4.0 in prose. Resolve the applicable terms, attribution, edits and share-alike obligations for passages and derivative pages before sharing. No corpus or rendered pages are included.
* **Fonts.** Matplotlib 3.11.2 provides DejaVu Sans, Serif and Sans Mono under fonts/ttf. See the installed notices and [DejaVu license](https://dejavu-fonts.github.io/License.html). Three file hashes are recorded. No font files are included.
* **SROIE.** The original source is the [ICDAR 2019 challenge](https://rrc.cvc.uab.es/?ch=13). The actual archive came from [urbikn/sroie-datasetv2 v4](https://www.kaggle.com/datasets/urbikn/sroie-datasetv2/versions/4) using the range requests in 04_fetch_sroie.py to select receipt files. The mirror states “Other (specified in description)”. Credit to the organizers does not establish redistribution rights. Confirm authorized use and the exact mirror version before acquisition. Rebuilding requires the original entities, scans, box transcription, exclusion rules, 619 development records after exclusions, frozen split mapping and locked scorer. The evaluation retains all 347 records including 29 ambiguous references and one absent from box transcription. Duplicate images reduce the cluster count to 344. Frozen predictions and the mapping are excluded.
* **CORD v2.** See [Park et al., CORD, NeurIPS Document Intelligence Workshop 2019](https://github.com/clovaai/cord/tree/327310ce58c1623255821d062b3a759ff3789e3c) and [naver-clova-ix/cord-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2/tree/7f0115a4b758a71d6473b8d085751692da2fef98) at 7f0115a4b758a71d6473b8d085751692da2fef98. The dataset card states [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The study converted validation annotations to row and numeric-slot references and reports aggregate scoring diagnostics. Preserve attribution, license and modification notices and assess privacy separately. Only the **validation** object listed in cord/v16/source.json is relevant. Obtain that single object directly under the provider's terms. Avoid dataset-wide downloaders. dev_input.py checks 242080800 bytes and SHA-256 before Parquet decoding. No test object is required or supported.

The independent workflow accepts an authorized local v4 SROIE archive under any filename. It performs no downloading. The script checks structural identity, counts and duplicate clusters. This evidence alone cannot authenticate a mirror. Mark SROIE inputs as restricted and review the provider terms before any use. See [REBUILD.md](REBUILD.md) for commands.

## Models

Acquire full snapshots from the corresponding ModelScope model pages at the exact weight revisions below. Keep associated tokenizer assets, processor files, shard indices and the correct local implementation. The checks cover listed files only. The weight revision and implementation revision can differ.

| Model and ModelScope revision | Layout relative to a private staging root | Terms and limitations |
|---|---|---|
| [DeepSeek-OCR](https://modelscope.cn/models/deepseek-ai/DeepSeek-OCR) 85e6bd6bd82f5afbcf9ed8513041b30932bb7fcd | experiment/ocr/p4_models/p4_deepseek_ocr | The top-level snapshot has an MIT notice. The modeling_deepseekv2.py component carries its own Apache 2.0 notice. Additional implementation hashes are in cord/v16/execution_lock.json |
| [DeepSeek-OCR-2](https://modelscope.cn/models/deepseek-ai/DeepSeek-OCR-2) 9f0b15f7f912cd9a0482885af6643215bbb1bafa | experiment/ocr5/p4_models/p4_deepseek_ocr2 and corresponding ocr3 and ocr4 locations | Apache 2.0 in the snapshot and the separate [implementation](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2/tree/aaa02f3811945a91062062994c5c4a3f4c0af2b0) at aaa02f3811945a91062062994c5c4a3f4c0af2b0 |
| [Qwen2.5-VL-7B-Instruct](https://modelscope.cn/models/Qwen/Qwen2.5-VL-7B-Instruct) cc594898137f460bfe9f0759e9844b3ce807cfb5 | models/p1_task14_qwen2_5_vl_7b | The [current card](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) lists Apache 2.0. The exact ModelScope snapshot notice remains unverified |

Check input_fingerprints.csv using the following examples with locally obtained files. All comparisons read bytes only. No model is loaded. Upstream access, project licensing and derived adapter rights require separate review.

~~~sh
python3 -IB analysis/verify_assets.py Salesforce/wikitext "$WIKI"
python3 -IB analysis/verify_assets.py deepseek-ai/DeepSeek-OCR "$DS"
python3 -IB analysis/verify_assets.py deepseek-ai/DeepSeek-OCR-2 "$DS2"
python3 -IB analysis/verify_assets.py Qwen/Qwen2.5-VL-7B-Instruct "$QWEN"
~~~

The current Qwen card does not establish the license at the recorded ModelScope commit. No matching license file was found in that snapshot. All 14 files match the independently available pinned Hugging Face source documented below. No historical weight or implementation license has been inferred from a current card. See [RIGHTS.md](RIGHTS.md) for unresolved items.

## Missing material and alternatives

| Required input | Reconstruction or remaining gap |
|---|---|
| Source pages, title filters and exclusions | Stage the three WikiText files, historical tokenizers and fonts, then follow the generators in PIPELINE.md. Match source order, eight-word overlap checks, geometry and exclusions against the original manifests. The 13 expected manifest names and aggregate constraints are in resources/exclusions.json. The ordered records and original run receipts are absent |
| Paired and altered pages | Regenerate paragraphs and fixed grids. Retain eligibility masks, unchanged positions, failure flags, source IDs and aligned outputs in private storage. Synthetic pages can still contain licensed source text |
| Adapter data and weights | Rebuild training sets and fit the recipes only with authorized inputs. Affiliated model terms must be checked. The nine hashes in cord/v16/adapters.csv identify specific historical fits. An independently trained fit need not match them |
| Per-page scores and likelihoods | The released distributions and counts support limited replay. They cannot uniquely reconstruct ordered inputs, logits, predictions, hardware traces or review evidence |
| Exact historical execution | Earlier provenance receipts, frozen device bindings, other stage protocols, stage 15 evidence, full DEV17 package and original run directories are missing from the distribution. Do not replace a missing lock with a new hash |
| Receipt validation | Aggregate summaries and regression tests are supplied. Historical predictions, private images, source IDs, answer keys and transcripts are excluded. Only authorized holders with the sealed inputs can replay the record-level checks |

## Controlled replay of the earlier 14 contrasts

For an authorized internal run, match each model to the frozen source index and variant, check target order and truth across models, and retain failed outputs. Sort by source within each condition. The input to replay.py has 800 rows, four blocks of 200 for the fitted 20261206 checkpoints. Use the following CSV header.

~~~text
cohort,condition,order,targets,words,a_substitution,a_deletion,a_word_edits,a_failure,b_substitution,b_deletion,b_word_edits,b_failure
~~~

Use validation with original and replaced, then permuted with original and permuted. The order column is an ordinal from 0 through 199 within each block. The two versions of a source share its ordinal. A is M0 and B is M1-Para. targets counts eligible target spans including unchanged controls only where the frozen target selection permits them. words counts reference words after masking numbers. Substitution includes format and other substitutions. Failure is a binary flag. No failed row is discarded. The optional script checks the counts against archived aggregate distributions. The ordered file remains on the server. It cannot be reconstructed uniquely from the public candidate aggregates.

## Finding and crediting the precise inputs

* **WikiText.** Credit Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher, [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843), and the contributors to the underlying English Wikipedia articles. The [pinned directory metadata](https://huggingface.co/api/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1) reports matching byte sizes and LFS SHA-256 values for all three files in input_fingerprints.csv. Use the three names in REBUILD.md only. Record article sources, revision histories, author credits, license versions and changes where applicable. Page rendering, number replacement, digit permutation and changes to context are modifications. The corpus citation alone cannot establish article-level compliance. Keep passages, page crops and derived images private unless cleared.
* **SROIE.** Select version 4 explicitly at the mirror. Check the [metadata endpoint](https://api.kaggle.com/v1/datasets/view/urbikn/sroie-datasetv2) for dataset ID 1569295, reference urbikn/sroie-datasetv2, version 4 dated 2021-12-12. Current metadata can move to a newer version. Confirm the version record on the version-specific page and retain the acquisition date, terms, URL and a local SHA-256 privately. The provider describes 973 scans and credits the ICDAR organizers. Those statements do not grant reuse rights. The old range downloader is historical code only. Use the offline reader in REBUILD.md only after authorization. Stop if the provider, version or scope is uncertain. Aggregate CPU checks do not require a download.
* **CORD.** The single validation entry in cord/v16/source.json matches the pinned provider's LFS size and hash. Use that entry's exact URL if eligible. Keep source and transformed data private. A complete corpus download is unnecessary.

## Alternative provider for model files

The following are separately identifiable sources for reconstruction. The paper records ModelScope acquisition. The [file comparison](resources/provider_matches.csv) uses the named Hugging Face repositories at fixed commits. LFS files were checked by SHA-256, regular files by Git blob ID against the local bytes. The final check always uses historical file SHA-256. No remote implementation is bundled.

| Tag | Official source | Direct matches and preparation |
|---|---|---|
| ds | [DeepSeek-OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR/tree/9f30c71f441d010e5429c532364a86705536c53a) | 13 of 15. The MIT notice matches after CRLF to LF conversion. Reconstruct the provider metadata file. Retain the original notices |
| ds2 | [DeepSeek-OCR-2](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2/tree/aaa02f3811945a91062062994c5c4a3f4c0af2b0) | 14 of 15. Reconstruct the provider metadata file. Check the Apache 2.0 notice and component terms |
| qwen | [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5) | 14 of 14 including five weight shards. The [pinned card](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/cc594898137f460bfe9f0759e9844b3ce807cfb5/README.md) declares Apache 2.0. Historical ModelScope terms remain unconfirmed |

Obtain the desired revision directly under its provider's terms. Keep the snapshot, all notices and its symlink targets available. Use an absolute path for the local snapshot and a fresh output path in an existing private directory outside the project. Run only the relevant lines.

~~~sh
python -IB analysis/check_provider.py ds "$HF_DS" "$DS"
python -IB analysis/check_provider.py ds2 "$HF_DS2" "$DS2"
python -IB analysis/check_provider.py qwen "$HF_QWEN" "$QWEN"
python -IB reproduce.py doctor --deepseek "$DS" --qwen "$QWEN"
~~~

The check creates a local symlink view. For both DeepSeek models it writes the 76-byte configuration.json required by the original inventory, including the historical allow_remote setting. It does not import any model, execute provider code or change a snapshot. Keep this view private and review code before any subsequent loading. The principal build needs only DS. See [REBUILD.md](REBUILD.md) for the next steps. A file match supplies no evidence about delivery of past adapters or exact GPU outputs.
