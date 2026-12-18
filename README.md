# Available Guardrails

Code for ICLR 2027 Accepted Paper: *[Available Guardrails: Certifying Selective Prediction across ML Systems](https://arxiv.org/abs/2609.22048)*.

A selective predictor answers only when it looks reliable. When its precision
must be certified separately for many reporting units (tools, policy
categories, patient groups), finite labeled data limit how much traffic can be
certified. This code computes **certificate availability**, the probability
that a frozen system is certified on a fresh sample. It uses availability to
plan reporting units and the familywise error budget, and then certifies every
plan on held-out data.

## Layout

```
bandit_tool/
  core/          library code
    availability.py           availability identity, segment tables, dynamic-program planners
    boundary_planning.py      boundary-constrained and joint planning, posterior-predictive
                              availability, familywise procedures
    certifiers.py             exact (Clopper-Pearson) selective-precision certifiers
    traces.py                 loader for model prediction traces
    matched_certification.py  certification on held-out roles
    label_allocation.py       development and certification label splits
  synthetic/     studies on simulated data
  intent/        studies on intent-classifier traces (BANKING77, CLINC150, HWU64)
  applications/  frontiers for tool calling, moderation, dermatology, recommendation
  boundary/      planning within declared boundaries: HWU development, preregistered
                 confirmation (CLINC domains, CIFAR-100 superclasses), small groups
  tracegen/      model training and trace generation (GPU)
  reporting/     figures and LaTeX tables
  paths.py       data/, results/, figures/ locations
tests/
scripts/download_data.sh  downloads the public benchmarks
```

At run time, the code creates `data/` (benchmarks), `results/` (study outputs and
model traces in `results/models/`) and `figures/` at the repository root.

## Setup

The code needs Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                        # analyses (CPU only)
uv sync --extra training       # + training intent and CIFAR-100 models (CUDA 12.4)
uv sync --extra apps           # + application traces (vLLM, MedMNIST, Hugging Face datasets)
uv run pytest                  # unit tests
bash scripts/download_data.sh  # CLINC150, BANKING77, HWU64, CLINC domains, CIFAR-100
```

`training` and `apps` are alternative environments, so install one at a time.

## Reproducing the experiments

Every study is a module. Run it from the repository root as
`uv run python -m bandit_tool.<module> [options]`. Each study writes to
`results/<study>/`, and most refuse to overwrite existing output. All seeds are
fixed, so given the same traces the analyses reproduce exactly. For parallel
runs, set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`.

### 1. Synthetic studies (CPU)

| Study | Modules (`bandit_tool.` omitted) |
|---|---|
| Availability identity vs. simulation | `synthetic.granularity_scaling --mode support-law` |
| Availability planning vs. support balancing | `synthetic.power_frontier --workers 16`, then `synthetic.aggregate_power_frontier` |
| Held-out candidate selection | `synthetic.cross_validated_power --workers 16`, then `synthetic.aggregate_cross_validated_power` |
| Exact multinomial reference | `synthetic.objective_fidelity` |
| Matched-candidate selection mechanism | `synthetic.selection_mechanism --workers 16`, then `synthetic.selection_validity` |
| Familywise budget allocation | `synthetic.budget_allocation`, `synthetic.budget_allocation_deployable`, `synthetic.budget_estimators`, `synthetic.budget_matched` |
| Ablations: order, cross-fitting, pool size | `synthetic.order_robustness`, `synthetic.cross_fitting`, `synthetic.pool_size_sweep` |

For example: `uv run python -m bandit_tool.synthetic.objective_fidelity`.

### 2. Model traces (GPU)

Traces are written to `results/models/`.

**Intent classifiers.** Five DeBERTa-v3-base and five DistilRoBERTa-base
models per dataset, plus one auxiliary model (seed 100) that supplies
cross-model features:

```bash
for model in intent_deberta intent_distilroberta; do
  for d in banking clinc hwu; do
    uv run python -m bandit_tool.tracegen.$model --stage auxiliary --dataset $d --seed 100
    for s in 0 1 2 3 4; do
      uv run python -m bandit_tool.tracegen.$model --stage primary --dataset $d --seed $s
    done
  done
done
```

**CIFAR-100.** Five ResNet-18 models trained from scratch:

```bash
uv run python -m bandit_tool.tracegen.cifar100 --seeds 0 1 2 3 4 --device 0
```

**Application domains.** These run in the `apps` environment. MovieLens-1M,
DermaMNIST, and Civil Comments are downloaded automatically into `data/`. Set
`MOVIELENS_DIR` or `MEDMNIST_DIR` to store them elsewhere. BFCL correctness is
scored by the official checker, `bfcl-eval==2026.3.23`. That package pins its
own dependencies, so install it in a separate virtual environment and run
`tracegen.bfcl_ast` there, from the repository root. Point `BFCL_DATA` to the
package's `bfcl_eval/data` directory.

```bash
APPS=results/models/applications
uv run python -m bandit_tool.tracegen.bfcl --model Qwen/Qwen2.5-14B-Instruct --data $BFCL_DATA \
    --k 5 --tp 1 --enforce-eager --out $APPS/traces_bfcl14.jsonl
python -m bandit_tool.tracegen.bfcl_ast $APPS/traces_bfcl14.jsonl --data-dir $BFCL_DATA  # bfcl-eval env
uv run python -m bandit_tool.tracegen.moderation   # Civil Comments
uv run python -m bandit_tool.tracegen.dermamnist   # DermaMNIST
uv run python -m bandit_tool.tracegen.movielens    # MovieLens-1M
```

### 3. Studies on model traces (CPU)

Run these in order. Later rows read earlier outputs.

| Study | Modules (`bandit_tool.` omitted) |
|---|---|
| Availability planning on intent models | `intent.power_frontier --workers 16`, `intent.aggregate_power_frontier`, `intent.power_frontier_distilroberta`, `intent.aggregate_power_frontier_distilroberta` |
| Held-out selection on intent models | `intent.cross_validated_power`, then `intent.aggregate_cross_validated_power` |
| Controlled CLINC shifts | `intent.controlled_shift --model-seed S` for S = 0..4, then `intent.controlled_shift --aggregate` |
| Application frontiers | `applications.safety_gate` |
| Constrained HWU and application replay | `boundary.constrained_replay --workers 16`, then `boundary.planning_diagnostics` |
| HWU development study | `boundary.development --workers 16`, then `boundary.aggregate_development` |
| Preregistered confirmation (CLINC domains, CIFAR-100 superclasses) | `boundary.confirmation --dataset clinc`, `boundary.confirmation --dataset cifar100`, then `boundary.aggregate_confirmation` |
| Service for small boundary groups | `boundary.small_groups --cifar`, then `boundary.small_groups_by_group` |

### 4. Figures and tables

Outputs go to `figures/`.

```bash
uv run python -m bandit_tool.reporting.figures                # synthetic, intent, shift, application figures
uv run python -m bandit_tool.reporting.figure_unit_placement  # reporting units on HWU
uv run python -m bandit_tool.reporting.tables                 # LaTeX tables -> figures/generated_tables.tex
```

## Data

No data, model weights, or results are included in this repository. All
benchmarks are public and keep their original licenses: CLINC150, BANKING77,
HWU64, CIFAR-100, BFCL, Civil Comments, DermaMNIST (MedMNIST), and
MovieLens-1M.
