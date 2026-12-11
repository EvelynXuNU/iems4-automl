# Assignment 4: interpretable hyperparameter search

This project implements the AutoML assignment in `mlds_assignment4.pdf`: a custom Genetic Algorithm (GA), the required BayesianOptimization package, shared mini-batch SGD training, macro-F1 evaluation, and quantitative validation experiments. The held-out test file is read only by the explicit `final` command after decisions have been frozen.

## Setup

Use Python 3.9 or newer. From this repository:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

The exact environment used locally is recorded in `requirements-lock.txt` once setup succeeds. CPU execution with one BLAS thread is intentional for this small dataset and reproducibility. No specialized GA library is used. BayesianOptimization is pinned to 3.1.0 because mixed integer/categorical support is version-sensitive and experimental. This workspace uses `.venv-sgd` with preinstalled scientific libraries after large dependency downloads stalled; activate that environment locally with `source .venv-sgd/bin/activate`.

## Data conversion and provenance

The supplied course data differs from the filenames in the specification. `Assignment3-data/train_data.npy` contains 100 client records with `images` and `labels`; the raw file has 62 classes. [LEAF's original `relabel_class`](https://github.com/TalwalkarLab/leaf/blob/master/data/femnist/preprocess/data_to_json.py) explicitly maps labels 0–9 to digits, 10–35 to uppercase letters, and 36–61 to lowercase letters. We pool the supplied training clients and filter labels 0–9 before splitting. No replacement dataset is downloaded.

Only the supplied, trusted course object arrays are loaded with `allow_pickle=True`. Prepared numeric arrays use `allow_pickle=False`. Pixels are already in [0,1]. Training and prediction apply the fixed transform `1-x` to make ink positive against a zero background; no fitted or test-derived normalization is performed. Raw images remain in the prepared arrays for provenance and visualization. Source checksums, original row IDs, client IDs, split indices, and class counts are saved.

```bash
python -m automl.cli prepare
```

Expected training-only conversion: 9,517 digit examples, 7,613 training examples and 1,904 validation examples. `data/digits/digit_contact_sheet.png` supports visual inspection of the mapping. The primary split is class-stratified and image-level with seed 2026. Writers can overlap; writer-disjoint validation is a separate diagnostic, not silently substituted for the specified split.

An exact-image hash audit found 20 extra duplicate copies and six validation examples with exact training-image matches in this split. The primary split stays fixed; every candidate also reports validation macro-F1 with exact training matches excluded. The metadata records duplicate groups with conflicting labels. This sensitivity measure quantifies the small overlap rather than silently removing or relabeling data. It does not detect near-duplicates.

## Shared training protocol and convergence

The default network is 784 inputs → 64 hidden units → 10 softmax outputs, cross-entropy loss, SGD learning rate 0.05, momentum 0.9, no weight decay, and no data augmentation. The shared momentum setting was established in training/validation-only calibration before the main comparison; it is fixed for both methods. Only batch size and hidden activation are searched by GA/BO. A fresh scikit-learn `MLPClassifier(solver='sgd')` uses one `partial_fit` call per epoch, preserving SGD state. A persistent RandomState object prevents resetting the shuffle stream each epoch. Common seeds pair example order and initialization draws; scikit-learn's activation-specific Glorot scaling is retained, so initial weights are not identical across all activations. This choice is part of the fixed protocol.

Convergence uses **full-training cross-entropy**, not the maximum of a noisy validation curve. After at least 100 epochs, compare two rolling 25-epoch loss means. Their absolute difference must be within `0.0005 + 0.002 * abs(previous_mean)`, and the recent window's range must be at most twice that tolerance. This must hold for five successive checks. The returned fitness is validation macro-F1 at that stopping epoch, not a retrospectively selected best checkpoint. All ten labels are included in macro-F1, with undefined per-class F1 set to zero.

These are operational choices, not proof of mathematical convergence. Longer-training audits test whether they are adequate. The default cap is 4,000 epochs; strict searches **reject capped runs** and save their traces. If a pilot or audit fails, revise the shared configuration, use a new output directory, and rerun all compared methods under the revised protocol. Never weaken the criterion for one activation or method merely to finish a search.

```bash
python -m automl.cli pilot --batch-size 16 --activation relu --out runs/pilot
python -m automl.cli pilot --batch-size 128 --activation tanh --out runs/pilot
python -m automl.cli pilot --batch-size 1024 --activation sigmoid --out runs/pilot
```

Custom settings are supplied as a JSON object via `--config path.json`; omitted keys retain defaults. `configs/main.json` records the calibrated protocol. Cache keys include prepared-data checksum, training seed, every training setting, candidate, numerical-library versions, and training code checksum. Interrupted searches can be rerun with identical arguments: the deterministic search trajectory reuses completed evaluations. Settings changes cannot silently reuse a completed search result.

## Search methods

### Genetic Algorithm

- Chromosome `[integer batch size, categorical activation]` spans every integer 16–1024 and {relu, sigmoid, tanh}.
- Parents are sampled with replacement in proportion to nonnegative validation fitness. All-zero fitness gives uniform selection.
- One-point crossover cuts between the two genes. Each gene independently mutates with probability 0.25. Batch mutation samples uniformly over the full integer interval; activation mutation samples uniformly over the three choices, including its existing value.
- The initial population defaults to 10, with 5 offspring per generation. Incumbents age by one each generation; oldest individuals are replaced first, with older birth ID breaking equal-age ties. Fitness does not determine survival. Newborns start at age zero. There is no elitist archive in the population.
- Duplicate candidates are rejected before expensive evaluation. After 100 duplicate genetic proposals for one child, sample an unseen candidate uniformly and record `diversity_restart`. This explicit diversity mechanism is an implementation choice. Duplicate counts and parent IDs are logged.
- The winner is the highest fitness in the **last population**, not the historical best. The last generation can be partial if the evaluation budget is not a multiple of offspring count; its size is recorded. Population size remains fixed.

### Bayesian Optimization

Uses the linked `bayesian-optimization` package, a typed integer batch parameter, and a one-hot categorical activation parameter. The surrogate is an ARD Matérn kernel with separate length scales, avoiding a false numeric ordering of activations and an unscaled isotropic distance across batch sizes and one-hot categories. Acquisition uses expected improvement with xi=0.005. The initial design defaults to six unique random candidates. Duplicate suggestions are retried up to ten times and then replaced by an unseen random candidate; these fallbacks are recorded. Progress is retained both as structured JSON and console output in `progress.log`.

Both methods use the same evaluator. Random search is an equal-budget diagnostic baseline. Budget means **unique completed objective evaluations**, not proposals or epochs. Cached evaluations still count against a search's logical budget; new compute, duplicates, trial training durations, and elapsed time remain distinguishable. Wall-clock comparisons from resumed or shared-cache runs are not cold-start benchmarks.

```bash
python -m automl.cli search --method ga --budget 30 --seed 1
python -m automl.cli search --method bo --budget 30 --seed 1
python -m automl.cli search --method random --budget 30 --seed 1
python -m automl.cli compare runs/main/ga_seed1/result.json runs/main/bo_seed1/result.json runs/main/random_seed1/result.json
```

Repeat with search seeds 2 and 3 for search variability. Change `--training-seed` in a **new output directory** to study training randomness. Do not choose the reported GA candidate from a historical archive or use the test set to pick among search seeds. The reproducible default final selection uses search seed 1, with the other seeds providing stability evidence.

Required GA figures are `population_fitness.png` and final training curves. The original GA diagnostic is `genealogy.png`: connections show parentage, color shows fitness, and point area shows age. The BO `search_atlas.png` combines activation, batch size, proposal order, observed score, and incumbent improvement. These explain search behavior rather than just decorate the report.

### Fast integration checks

```bash
python -m pytest -q
python -m automl.cli search --method ga --budget 8 --population 4 --offspring 2 --config configs/smoke.json --allow-capped --out runs/smoke
python -m automl.cli search --method bo --budget 8 --initial-points 3 --config configs/smoke.json --allow-capped --out runs/smoke
```

The four-epoch configuration is deliberately exploratory. `freeze` rejects these runs. Smoke scores must not be presented as converged assignment results.

## Scientific validation: the primary grading evidence

Software tests protect invariants but do not establish that optimization or learning works. The following commands produce separate quantitative scientific evidence. Every experiment saves its hypothesis, observations, and interpretation, including unfavorable results.

```bash
python -m automl.cli validate --suite mechanics --out runs/evidence
python -m automl.cli validate --suite synthetic --seeds 1 2 3 --out runs/evidence
python -m automl.cli validate --suite ml --seeds 1 2 3 --out runs/evidence
```

| Experiment | What changes | Evidence and interpretation |
|---|---|---|
| Roulette and survival behavior | Known fitness ratios, all-zero fitness, controlled ages | 100,000 draws quantify probability errors; an older individual is removed independent of fitness. This only establishes operator behavior. |
| Exact synthetic mixed objective | Known optimum at B=23, tanh; flat fitness stress | Selected-solution regret and exact-recovery frequency across search seeds, compared with random search. GA historical-best and final-population outcomes remain separate. |
| Exact restricted ML objective | Exhaustive B={16,17,18} × three activations | Nine converged training runs establish a genuine finite-domain oracle; each search receives six evaluations. The narrow batch interval limits conclusions about full-range batch tuning. |
| Convergence audit | Double training duration for B=16/ReLU, 128/tanh, 1024/sigmoid | Changes in validation F1, training loss, and configuration ranking challenge premature stopping and activation-dependent bias. |
| Tiny balanced subset | 120 examples and 400 epochs | Training macro-F1 ≥0.98 is a diagnostic of capacity and optimization. A failure prompts investigation; it is not erased by unrelated passing checks. |
| Permuted training labels | Shuffle training labels while keeping true validation labels | Validation macro-F1 is compared with 500 label-permutation chance scores. Unexpectedly high scores prompt leakage investigation; one flag is not proof. |
| Training randomness | Repeat preselected boundary/activation probes with independent seeds | Report score spreads and convergence durations; differences smaller than seed variability cannot support strong superiority claims. |
| Writer-disjoint split | Hold out entire training writers | Per-class F1, confusion matrix, writer overlap, and pooled/group validation scores diagnose split sensitivity. Sample counts differ, so this is not a causal isolation of writer shift. |

Inspect `runs/evidence/validation/ml/summary.json` before launching expensive searches. Experiments checkpoint independently; strict evaluator caches permit rerunning interrupted work. Mechanic failures, material convergence changes, or negative-control surprises require investigation. No automatic pass label is attached to an entire assignment merely because the code runs.

## Additional audit experiments

The complete full-domain study is declared in `configs/study.json`: 30 unique converged objective evaluations for GA, BO, and random search at each of three search seeds. Seed 1 supplies both final choices. The other seeds are stability evidence, not extra chances to choose a favorable final model.

```bash
python -m scripts.extra_validation operators
python -m scripts.extra_validation grid
python scripts/run_study.py
python -m scripts.extra_validation winners
python -m scripts.extra_validation replay --ml-evidence runs/evidence/validation/ml
python -m scripts.extra_validation summary
```

Run the earlier ML suite first. The historical local ML outputs are under `runs/evidence_momentum/validation/ml`; a fresh reproduction using the documented commands writes `runs/evidence/validation/ml`.

- `operators`: all 120 assignments of fitness to fixed ages verify survival independence; 180 exact-objective runs intervene on mutation, population size, and replacement pressure. It reports both selected and historical regret without changing main-study settings.
- `grid`: train 21 actual models over B={16,32,64,128,256,512,1024} and all three activations. This is a broad reference landscape, not a full-domain oracle or a substitute final selection.
- `winners`: retrain the actual seed-1 GA/BO selections for double their stopping durations. It checks the predeclared 0.01 F1-change threshold and exact replay of the cached training-history prefix.
- `replay`: additionally verifies all three boundary-probe histories against independently trained extended runs, challenging stale caches and nondeterministic reuse on actual ML models.
- `summary`: checks all nine completed searches, their budgets and convergence, every trial's score against its objective trace, GA population statistics, and membership of its winner in the last generation. It reports all selected primary/duplicate-cleaned scores and search-seed variability.

For the observed run, some already-declared random-search seed-3 objectives were computed in parallel to fill the exact cache. The optional command, run in a second terminal, is `python -m scripts.prefetch_random --seed 3 --start 10 --workers 2`. The random proposal sequence, logical evaluation budget, fixed training seed, and numerical objective are unchanged. No cold-start speed comparison is inferred from these cached or concurrent runs.

## Freeze decisions and perform final evaluation

Only after reviewing validation evidence and finishing all model/protocol decisions:

```bash
python -m automl.cli freeze runs/main/ga_seed1/result.json runs/main/bo_seed1/result.json
python -m automl.cli final
```

The frozen manifest binds the prepared data, training protocol, source search results, selected hyperparameters, final seed, and epoch rule. The final rule is to train each fresh model for the same number of full-data epochs as its selected convergence run, now using all training and validation examples. This rule is fixed before test access and does not use test scores for stopping.

The manifest binds checksums of the CLI, shared configuration, data handling, search, and training implementations, plus numerical-library versions. A changed protocol is rejected before loading data. Model weights are saved as numeric `.npz` files with their preprocessing and activation metadata; `automl.training.predict_saved_model` reproduces predictions without unpickling an estimator.

The final command writes a test-access ledger, retrains both models, saves weights and prediction arrays, reports macro/per-class F1 and confusion matrices, and renders the required training-F1 curves. Rerunning identical final commands reuses existing final results rather than silently generating additional test-based choices. Do not rerun tuning after viewing test results and describe it as an untouched final evaluation.

Only after freezing, the final command also counts exact-image matches between test and combined training data and reports macro-F1 excluding those matches. This reporting-only diagnostic changes neither training nor the primary test metric. `python -m scripts.check_results` independently recomputes both metrics from saved predictions, checks frozen selections and durations, and verifies that saved weights reproduce the final training-curve endpoint. It never loads raw held-out images.

## Report and submission checklist

`AGENTS.md` retains the adopted guardrails. The report must have at most 10 pages, US Letter paper, 12-point font, and 1-inch margins. Conservatively include title material, figures, captions, tables, references, and appendices in that limit. Do not shrink text to fit. Render and inspect the final PDF.

Reserve roughly two pages for data/protocol/methods, four for validation and edge-case evidence, two for results/figures/comparison, one for limitations and the three-month extension, and one for reproduction details/references. Adjust allocation while keeping all requirements explicit. Implementation is 5%, plots/discussion 10%, validation/edge cases 75%, and formatting/readability 10%.

Include the actual GitHub username, repository name and public link, execution commands, every required plot, discussion of GA/BO pros and cons, and all requested answers. Repository identity is not invented by this project. Publishing the repository and submitting on Canvas are separate user-authorized actions. Course data is excluded from version control; document how to place the supplied data locally.

With three additional months: broaden search/training seeds and uncertainty estimates, use nested writer-aware validation to measure selection bias, investigate budget allocation and batch-dependent convergence, evaluate a much denser measured search reference, and test distribution shift on a separately authorized evaluation dataset. These are proposals, not completed experiments.

The PDF prints December 11, 2026 at 5:00 pm without a timezone. Verify any submission timing or extension separately.

## Completed audit and measured results

The final local audit completed **21 passing regression tests**, all six ML validation experiments, nine full-domain searches (30 unique converged objective evaluations each), 21 broad-grid models, 180 controlled GA ablations, and 120 fitness/age interventions. All five independent longer-training runs exactly reproduced their cached objective-history prefixes. The selected-model doubled-duration F1 changes were 0.000531 (GA) and 0.000005 (BO), within the predeclared 0.01 threshold. No main GA run needed a diversity restart; no main BO run needed a random duplicate fallback.

The final selections use search seed 1, as declared before test access. All searches and validation decisions finished before the decision manifest was frozen. Both final models were trained fresh with seed 101 on all 9,517 supplied training-file digit images, for the predeclared number of complete epochs. Test data was then evaluated once per method. No tuning followed test inspection.

| Method | Selected batch | Activation | Validation macro-F1 | Final epochs | Test macro-F1 | Test F1 excluding exact training matches |
|---|---:|---|---:|---:|---:|---:|
| GA | 530 | ReLU | 0.96266 | 429 | 0.96733 | 0.96718 |
| BO | 51 | ReLU | 0.96467 | 117 | 0.96737 | 0.96721 |

The test subset has 1,049 digit examples, including five exact-image matches with combined training data. Both primary and match-excluded scores are disclosed; this diagnostic did not change a training or selection decision. The two primary test scores differ by only 0.000034. Neither one test set nor three search seeds establishes general superiority. A simple measured B=16/ReLU grid point scored higher on validation than either designated search selection; the required GA last-generation rule was preserved.

The original 12-evaluation comparison remains under `runs/initial_comparison` as preliminary historical evidence. It is not the final study. Likewise, capped smoke and abandoned calibration results are not used as converged main results. Observed elapsed times include concurrent execution, exact cache reuse, and parallel preparation of declared random-search candidates; they are not cold-start benchmarks.

Curated, image-free evidence is retained under `evidence/`: all nine search results and progress logs, their numeric objective traces, scientific validation outputs, frozen decisions, and aggregated final diagnostics. Raw course data, test-label/prediction arrays, environment folders, and model weights are excluded from the shareable source package. Model weights and predictions remain available locally under `runs/final`.

The [10-page PDF report](reports/assignment4_report.pdf) is also available locally at `output/pdf/assignment4_report.pdf`. The complete source/evidence package is `output/iems4-automl-source.zip`. `reports/compliance.json`, `reports/final_checks.json`, and `reports/pdf_checks.json` record the audit, independent metric/weight checks, and PDF geometry/type checks. The PDF uses US Letter pages, actual 12-point native text and printed plot labels, and at least one-inch margins; all ten pages were rendered and visually inspected.

The GitHub username is **EvelynXuNU** and the repository is **iems4-automl**: [public source code and evidence](https://github.com/EvelynXuNU/iems4-automl). Publication was explicitly authorized by the user, and public visibility was verified through unauthenticated access. The PDF includes this confirmed public link. Canvas submission has not been performed. Full marks cannot be guaranteed.

## Rebuild the report and prepare a source package

After reproducing the documented experiments and frozen final evaluation, use Python with the optional report dependencies:

```bash
python -m pip install -e '.[report]'
python -m scripts.check_results
python -m scripts.report_figures
python scripts/build_report.py
python scripts/verify_report.py
mkdir -p tmp/pdfs
pdftoppm -png output/pdf/assignment4_report.pdf tmp/pdfs/report
python scripts/package_source.py
```

Inspect every latest rendered page for clipping, legibility, and plot labels. Automated PDF checks do not replace that visual review. Plot images are generated at their actual 6.5-inch print width and 12-point size, rather than scaling larger charts down to fit. A fresh reproduction writes ML evidence to `runs/evidence/validation/ml`; report/package tools also accept the historical local `runs/evidence_momentum/validation/ml` location.
