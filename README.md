# Decoherence

How much can early, noisy measurements tell us about the coherence lifetime of a qubit or a coupled spin pair? This repository contains a simulator, physical estimators and neural predictors for studying that question with synthetic measurements.

* **One qubit** — compare decay fitting and BiLSTM predictors with and without a physical estimate. A separate matched experiment compares amplitude damping and dephasing with the same transverse decay profiles.
* **Two spins** — study which local measurements identify the energy-basis coherence lifetime and how calibration uses part of a finite measurement budget. A separate Transformer benchmark uses an XXZ pair with a Kondo bath and time-dependent modulation.

The target is the first time coherence reaches its initial value divided by *e*. The simulator computes this label from the state. Predictors use measurement outcomes on a schedule fixed in advance. Filtering windows by the unknown lifetime would change the population being evaluated. The fixed-window studies below avoid that filter and keep trajectories separate across splits.

## Read the drafts

| Document | PDF | Source |
| --- | --- | --- |
| When do fitted decay features improve single-qubit coherence-time prediction? | [10 pages](paper/drafts/single-qubit.pdf) | [LaTeX](paper/paper_1/main.tex) |
| Local measurements and calibration for the coherence lifetime of an exchange-coupled spin pair | [27 pages](paper/drafts/spin-pair.pdf) | [LaTeX](paper/paper_2/main.tex) |
| Время когерентности одного кубита и пары взаимодействующих спинов | [164 страницы](paper/drafts/technical-report-ru.pdf) | [LaTeX](paper/description_ru.tex) |

These are working drafts based on simulated measurements. The PDFs are reading copies from 20 December 2026. Local builds with `make pdf` and `make pdf-ru` write to separate paths.

## Run a first experiment

Use Python 3.12 and a CPU. Run these commands in a shell on macOS or Linux.

```bash
git clone --depth 1 https://github.com/Mobo140/decoherence.git
cd decoherence
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.quickstart
```

The example generates 48 training, 12 validation and 20 independent test trajectories. For each of 20 times from 0 to 1.9 it simulates 1,000 measurements per Pauli axis. It trains a small BiLSTM for three epochs, reloads the saved predictor and evaluates it on the test set. No dataset download, trained model or GPU is needed.

Open `output/quickstart/metrics.json` for the seeds, schedule, mean absolute error (MAE) and signed bias in simulation time units. Positive bias means the predictor overestimates the lifetime. The same directory contains `development.npz`, `models/` and `test.npz`. This small run checks the pipeline. Its scores do not estimate manuscript performance.

Choose a new directory for each run. To try the dephasing channel instead of amplitude damping, run

```bash
python -m scripts.quickstart --channel C --output output/dephasing
python -m scripts.quickstart --help
```

## Rebuild the fixed-window benchmarks

Run either command independently from the repository root. Full runs simulate thousands of trajectories and train multiple networks. Start with the short example above to check your environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.regenerate one --out output/one
python -m scripts.regenerate two --out output/two
```

| Command | Comparison | Summary |
| --- | --- | --- |
| `one` | Constant damping, variable damping and variable dephasing. Decay fit and three BiLSTM variants. | `output/one/results.json` |
| `two` | Transformer trained on 480 or 3,200 trajectories, compared with slope and median baselines. | `output/two/study/results.json` |

Both commands generate the inputs, select settings on development data, freeze the fitted predictors and then generate independent test cohorts. The two-spin run builds 600 initial examples and 3,000 additional ones from the [simulation recipe](scripts/recipes/kondo_two_qubit.json). Training uses 480 of the first 600 and 2,720 of the additional 3,000 in the larger arm. The remaining examples are for validation. This benchmark uses Pauli means and correlations. The local measurement study below has a different acquisition budget.

See the [one-qubit protocol](notes/single_qubit_initial_protocol_20261213.md) and [two-spin protocol](notes/kondo_initial_size_protocol_20261213.md) for seeds, contrasts and uncertainty estimates. Numerical results can vary with library versions and hardware.

For a long two-spin run, `python -m scripts.regenerate two --help` lists individual stages. Run `origin`, `init`, `development`, `prepare`, `fit`, `freeze`, `test`, then `evaluate` with the same `--out`. The development stage accepts half-open ranges in multiples of ten, for example `--start 0 --stop 100`. Complete all 3,000 rows before preparation. Run `fit` once per seed from 20261350 through 20261352 and `test` once per seed from 20261360 through 20261362.

## Manuscript experiments

### One qubit · matched profiles and likelihood

The matched experiment shares transverse measurement counts across channels. The following commands train the predictors, freeze them, generate paired tests and compare the predictions with a likelihood estimator. Read each upper limit from its own training run.

```bash
(
  set -e
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  root=output/matched
  mkdir -p output
  for stage in train freeze test; do
    python -m scripts.single_matched "$stage" --root "$root"
  done
  read_cap() {
    python -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"]["cap"])' "$1"
  }
  cap_b=$(read_cap "$root/selection_B.json")
  cap_c=$(read_cap "$root/selection_C.json")
  for seed in 20262021 20262022 20262023; do
    python -m scripts.single_likelihood --input "$root/test_$seed.npz" \
      --output "$root/likelihood_$seed.npz" --seed "$seed" --cap-b "$cap_b" --cap-c "$cap_c"
  done
  python -m scripts.single_matched_stats --root "$root" \
    --seeds 20262021 20262022 20262023 --output "$root/summary.json"
)
```

The [matched protocol](notes/single_matched_protocol_20261220.md) defines the primary contrasts. To probe sensitivity to a change in the distribution of decay rates, use the frozen networks from that run and the [distribution shift protocol](notes/single_shift_protocol_20261220.md).

```bash
python -m scripts.single_shift --matched output/matched --root output/shift
for seed in 20262101 20262102 20262103; do
  python -m scripts.single_shift_likelihood --root output/shift --seed "$seed"
done
python -m scripts.single_shift_stats --root output/shift --output output/shift/summary.json
```

### Spin pair · measurements and calibration

Start with a pilot of the [target-only study](notes/research_20261215/TARGET_ONLY_PROTOCOL.md). The second command verifies the saved records and recomputes the summary.

```bash
python -m scripts.dimer_target_only_study --phase pilot --out output/pair-pilot
python -m scripts.dimer_target_only_study --summarize output/pair-pilot
```

For the full comparison, use `--phase final` and a new output directory. The [shared-budget study](notes/research_20261215/SHARED_BUDGET_PROTOCOL.md) and [pooling control](notes/research_20261215/POOLING_CONTROL_PROTOCOL.md) can also be run independently.

```bash
python -m scripts.dimer_shared_budget --phase final --out output/shared
python -m scripts.dimer_pooling_control --phase final --out output/pooling
```

To charge both generator calibration and target readout to a single budget, use the [prespecified allocations](notes/research_20261215/joint_plan.json) from the [joint-budget protocol](notes/research_20261215/JOINT_BUDGET_PROTOCOL.md).

```bash
python -m scripts.dimer_joint_budget --phase final \
  --plan notes/research_20261215/joint_plan.json --out output/joint
```

## Tests, workbench and papers

* Run `python -m pytest -q -rs` for the [test suite](tests/README.md). Checks of historical predictions, nested splits and the original evidence manifests require local archives and are skipped in a clean checkout. Table consistency checks use a compact numerical reference. Install `catboost` separately to test the optional tabular predictor.
* Run `python -m uvicorn src.application.workbench_server:create_app --factory --host 127.0.0.1 --port 7860` and open [the workbench](http://127.0.0.1:7860). The historical catalog has no stored results on a fresh checkout.
* Explore the historical [pipeline notebook](notebooks/pipeline.ipynb) and [Kondo constructor](notebooks/kondo_ml_constructor.ipynb) with a Jupyter kernel using the same environment. Jupyter is optional.
* Build the [one-qubit manuscript](paper/paper_1/main.tex) and [spin-pair manuscript](paper/paper_2/main.tex) with `make pdf`. Build the [Russian technical report](paper/description_ru.tex) with `make pdf-ru`. These targets require latexmk and a TeX installation with Russian language support.

## Repository layout and generated files

| Path | Contents |
| --- | --- |
| [src/](src/) | Physics, measurement simulation, datasets, model registry, training and evaluation |
| [scripts/](scripts/) | Study drivers, numerical checks and figure generation |
| [experiments/](experiments/) | Earlier experiments, including historical window-selection protocols. Use the fixed-window commands above for current comparisons. |
| [paper/](paper/) | Manuscript drafts, sources, figure inputs and compact plotting tables |
| [notes/](notes/) | Study protocols, notation and numerical references |

Generated trajectories, prediction archives, model checkpoints, caches and local exports stay outside version control. Use `output/` for new runs. Some older scripts write to `experiments/results/`. Small CSV tables under `notes/research_20261215/` provide reference values for the [Kondo bath checks](notes/research_20261215/bath_sources/README.md). The small files in [scripts/golden_cache/](scripts/golden_cache/) are regression fixtures for the golden checks. They are independent of the training runs above.
