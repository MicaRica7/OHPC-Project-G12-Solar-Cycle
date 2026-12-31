# Solar Cycle Fitting with Simulated Annealing

Optimisation of the Volobuev (2009) sunspot model for solar cycles 6–15 using Simulated Annealing and High Performance Computing (HPC).

**Institution:** School of Life Sciences and Facility Management (ZHAW)\
**Study Programme:** Applied Digital Life Sciences(ADLS)\
**Module:** Optimisation and High Performance Computing (OHPC)\
**Semester:** Fall Semester 2026\
**Team:** 12

## Project Overview

This project fits a mathematical model to 40,670 historical sunspot observations by optimising 30 parameters (T0, Ts and Td for each of ten solar cycles).

The Simulated Annealing algorithm was implemented independently in Python without relying on an existing Simulated Annealing library.

The implementation includes:

- **Task 1:** Hyperparameter grid search (25 combinations, 75 optimisation runs)
- **Task 2:** Model calibration (16 independent runs)
- **Task 3:** Linear regression analysis (Ts vs Td correlation)
- **Performance benchmarks:** Incremental loss optimisation and parallel scaling
- **Reproducibility:** Independent verification of the scientific results and HPC benchmarks

## Project Structure

```text
OHPC-Project-G12-Solar-Cycle/
├── environment.yml                 # Shared Python environment
├── README.md                       # Project documentation
├── .gitignore                      # Git exclusion rules
├── src/
│   ├── __init__.py                 # Package initialisation
│   ├── solar.py                    # Solar model, loss functions and SA
│   ├── pipeline.py                 # Optimisation, calibration and benchmarks
│   └── plots.py                    # Scientific visualisations
├── tests/
│   └── test_solar.py               # Functional and consistency tests
├── data/
│   └── data_Team12.csv             # Original sunspot observations
├── results/
│   ├── analysis/                   # Scientific analysis notebook
│   ├── benchmark/                  # Computational performance results
│   ├── scaling/                    # Scaling results and SLURM accounting
│   ├── task1/                      # Hyperparameter optimisation results
│   ├── task2/                      # Model calibration results
│   └── task3/                      # Linear regression results
└── slurm/
    ├── task1_array.sh              # Hyperparameter optimisation job array
    ├── task2_array.sh              # Model calibration job array
    ├── aggregate.sh                # Result aggregation and analysis
    └── benchmark_scaling.sh       # Single-node parallel scaling benchmark
```

## Dataset

| Property | Value |
|---|---|
| Dataset | `data/data_Team12.csv` |
| Solar cycles | 6–15 |
| Number of solar cycles | 10 |
| Observation period | 1810.0137–1922.9822 |
| Number of observations | 40,670 |
| Number of variables | 2 |
| Temporal resolution | Nominally daily |
| Missing or non-finite values | None detected |
| Negative sunspot numbers | None detected |
| Duplicate observation times | None detected |

**Data variables:**

- `Time`: Observation time expressed in decimal years.
- `SN`: Observed Sunspot Number.

The original dataset is retained unchanged. All observations are used for optimisation and loss calculation. Monthly means are calculated only for visualisation of the final model fit.

## Mathematical Model and Optimisation

### Solar Cycle Model

The functional form introduced by Volobuev (2009) describes each solar cycle:

```math
x_k(t)=
\left(\frac{t-T_{0k}}{T_{sk}}\right)^2
\exp\left[-\left(\frac{t-T_{0k}}{T_{dk}}\right)^2\right]
```

| Parameter | Description | Unit |
|---|---|---|
| T0 | Starting time of the solar cycle | Decimal year |
| Ts | Shape parameter influencing the amplitude | Years |
| Td | Shape parameter controlling the time to maximum activity and decay | Years |

Each cycle is evaluated from its starting time until the beginning of the next cycle. The final cycle is evaluated until the end of the dataset. Before the first fitted cycle starts, the model prediction is zero.

For ten solar cycles, a total of 30 model parameters are optimised.

### Initial Parameters and Constraints

The initial cycle starting times are based on the historical solar cycle minima reported by Hathaway (2015). The reported months are converted into decimal years using their mid-month positions.

| Parameter | Initial Value | Lower Bound | Upper Bound |
|---|---|---|---|
| T0 | Historical minimum | Historical minimum − 2.5 years | Historical minimum + 2.5 years |
| Ts | 0.3 years | 0.07 years | 1.5 years |
| Td | 5.0 years | 1.0 year | 8.0 years |

These predefined bounds restrict the search space to plausible parameter ranges.

### Loss Function

The optimisation objective is to minimise the Mean Squared Error (MSE):

```math
MSE=\frac{1}{N}\sum_{i=1}^{N}(y_i-x(t_i))^2
```

where N is the number of observations, y is the observed Sunspot Number and x is the corresponding model prediction.

### Simulated Annealing

A custom Metropolis-based Simulated Annealing algorithm is implemented in `src/solar.py`.

At each iteration, the algorithm:

1. Randomly selects one of the 30 model parameters.
2. Generates a Gaussian perturbation.
3. Checks the parameter constraints.
4. Evaluates the candidate loss.
5. Accepts improvements or accepts worse solutions probabilistically.
6. Reduces the temperature and retains the best configuration encountered.

The Gaussian proposal standard deviation is calculated as sigma multiplied by a parameter-specific scaling factor:

| Parameter | Scaling Factor |
|---|---:|
| T0 | 1.0 |
| Ts | 0.12 |
| Td | 0.8 |

The acceptance probability for an increase in loss is:

```math
P=\exp\left(-\frac{\Delta MSE}{T}\right)
```

The geometric cooling schedule is:

```math
T_i=T_{\mathrm{init}}\cdot
0.0005^{\frac{i-1}{I-1}}
```

where I is the total number of iterations in the project runs.

The algorithm uses fixed random seeds to support reproducibility.

The hyperparameter `temperature` represents the initial SA temperature and must not be confused with the solar cycle starting time T0.

---

## Setup

### 0. Connect to the HPC Cluster

Connect using your personal ZHAW username:

```bash
ssh YOUR_ZHAW_USERNAME@login-rhel8.hpc.zhaw.ch
```

Each team member requires their own HPC account and authorised GitHub access. Private SSH keys and passphrases must not be shared.

### 1. Make Micromamba Available

```bash
source /cfs/earth/scratch/shared/adls-ohpc/etc/adls.sh
export MAMBA_ROOT_PREFIX="/cfs/earth/scratch/$USER/.conda"
eval "$(micromamba shell hook --shell bash)"
```

The environment and package cache are stored in the personal scratch directory.

### 2. Clone Repository

```bash
cd /cfs/earth/scratch/$USER
git clone git@github.com:MicaRica7/OHPC-Project-G12-Solar-Cycle.git
cd OHPC-Project-G12-Solar-Cycle
```

The repository is private. GitHub authentication is required.

If the repository has already been cloned, navigate to the existing project directory instead.

### 3. Create and Activate Environment

```bash
micromamba create -f environment.yml
micromamba activate solar_sa
```

The environment only needs to be created once.

| Property | Value |
|---|---|
| Environment name | `solar_sa` |
| Python version | 3.13 |
| Package channel | `conda-forge` |

The shared `environment.yml` includes NumPy, Pandas, Matplotlib, SciPy, Numba, Scikit-learn, Jupyter and Pytest.

The core optimisation primarily uses the Python standard library. NumPy is used for parameter aggregation, while SciPy and Jupyter support scientific analysis. Additional packages are retained in the environment for compatibility and further analysis.

### 4. Functional Test

```bash
python --version
python -m unittest discover -s tests -v
```

The five automated tests verify:

- Zero model prediction at the beginning of a solar cycle.
- Correct number of model predictions.
- Zero MSE for identical observations and predictions.
- Agreement between full and incremental loss calculations.
- Agreement between baseline and optimised SA in a deterministic test run.

All five tests passed on both Windows (Python 3.13.2) and the Earth HPC cluster (Python 3.13.18).

### 5. Create a Separate Output Directory

To reproduce the calculations without overwriting the original results:

```bash
RUN_DIR="results/reproduction/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN_DIR/logs"
```

Use the same output directory throughout the pipeline. All commands below must be executed from the project root.

Local experiments, reproduction directories, individual run files and automatically generated SLURM directories are excluded from Git.

### Local Execution

For local execution, the environment can also be created using Conda:

```bash
conda env create -f environment.yml
conda activate solar_sa
```

Run the scientific pipeline, excluding the scaling benchmark:

```bash
python -m src.pipeline all --output results/local --workers 4
```

Display available commands and options:

```bash
python -m src.pipeline --help
```

A reduced-iteration local pipeline test was completed successfully. The full reported scientific experiments and scaling benchmarks were executed on the HPC cluster.

---

## Pipeline

### Data Analysis

**Goal:** Explore the sunspot observations and assess the dataset before interpreting the optimisation results.

The scientific analysis notebook contains the data quality assessment, visualisations, model fit evaluation, regression analysis and performance interpretation.

Open the notebook using:

```bash
jupyter notebook results/analysis/Team12-Earth-Results.ipynb
```

**Notebook:** [`Team12-Earth-Results.ipynb`](results/analysis/Team12-Earth-Results.ipynb)

### TASK 1: Hyperparameter Grid Search

**Goal:** Identify suitable values for the initial SA temperature and sigma.

| Configuration | Value |
|---|---|
| Initial temperature | 0.3, 1.0, 3.0, 10.0, 30.0 |
| Sigma | 0.05, 0.1, 0.2, 0.4, 0.8 |
| Hyperparameter combinations | 25 |
| Runs per combination | 3 |
| Total optimisation runs | 75 |
| Iterations per run | 2,500 |
| Random seeds | 6000, 6001, 6002 |
| CPUs per array task | 1 |

The same three seeds are used for every hyperparameter combination, allowing comparisons under consistent random seed configurations.

**Step 1.1:** Submit the SLURM job array.

```bash
sbatch --array=0-74%16 \
    --output="$RUN_DIR/logs/task1-%A_%a.out" \
    slurm/task1_array.sh "$RUN_DIR"
```

The concurrency limit of 16 was used during the reproduction experiment.

**Step 1.2:** Monitor progress.

```bash
squeue -u "$USER"
```

**Step 1.3:** After all 75 runs have completed successfully, aggregate the results.

```bash
sbatch \
    --output="$RUN_DIR/logs/aggregate-task1-%j.out" \
    slurm/aggregate.sh task1 "$RUN_DIR"
```

**Step 1.4:** Review the selected hyperparameters.

The combinations are ranked by their median final MSE, with the standard deviation used as a secondary ranking criterion. The best individual parameter configuration within the selected combination is retained for Task 2.

| Result | Value |
|---|---:|
| Best initial temperature | 1.0 |
| Best sigma | 0.1 |
| Median final MSE | 660.2166 |

**Hyperparameter heatmap:**

![Hyperparameter heatmap](results/task1/hyperparameter_heatmap.svg)

**Output:**

- `results/task1/all_results.csv` — Results of all 25 combinations
- `results/task1/best_hyperparams.csv` — Selected hyperparameters
- `results/task1/best_params.csv` — Best model parameters
- `results/task1/selected.json` — Selected optimisation result required for Task 2
- `results/task1/hyperparameter_heatmap.svg` — Hyperparameter comparison
- `results/task1/loss_curves/` — 25 loss evolution plots containing three runs each

### TASK 2: Model Calibration

**Goal:** Obtain estimates for all 30 solar cycle model parameters using multiple independent SA optimisations.

**Prerequisite:** Task 1 and its aggregation must be completed successfully, including the generation of `task1/selected.json` in the selected output directory.

| Configuration | Value |
|---|---|
| Initial temperature | 1.0 |
| Sigma | 0.1 |
| Independent calibration runs | 16 |
| Iterations per run | 5,000 |
| Optimisation seeds | 7000–7015 |
| Initial perturbation seeds | 9000–9015 |
| CPUs per array task | 1 |

Each run starts from a slightly perturbed version of the selected model parameters from Task 1.

Gaussian noise with a standard deviation of 0.035 multiplied by the parameter-specific scaling factor is applied to the initial parameters. Perturbations outside the permitted bounds are rejected.

**Step 2.1:** Submit the calibration job array.

```bash
sbatch \
    --output="$RUN_DIR/logs/task2-%A_%a.out" \
    slurm/task2_array.sh "$RUN_DIR"
```

**Step 2.2:** Monitor progress and wait until all 16 runs have completed successfully.

```bash
squeue -u "$USER"
```

**Step 2.3:** Aggregate the calibration results.

```bash
sbatch \
    --output="$RUN_DIR/logs/aggregate-task2-%j.out" \
    slurm/aggregate.sh task2 "$RUN_DIR"
```

The aggregation script also executes the Task 3 regression and the computational performance benchmark.

**Center of Mass:**

The optimised parameter configurations are collected into a NumPy array. The final parameter estimates are calculated using the equally weighted arithmetic mean of the corresponding parameters across the 16 runs:

```math
\bar{\theta}_j=\frac{1}{R}\sum_{r=1}^{R}\theta_{r,j}
```

where R is the number of independent calibration runs.

**Calibration results:**

| Metric | Value |
|---|---:|
| Best individual MSE | 635.8570 |
| Mean individual MSE | 638.0219 |
| Standard deviation of individual MSE | 1.5255 |
| Initial model MSE | 2390.37 |
| Final Center of Mass MSE | 637.1499 |
| Final RMSE | 25.2418 |
| Model fit R² | 0.8326 |
| MSE reduction | 73.35% |

The initial MSE refers to the model based on the historical starting parameters before hyperparameter optimisation and calibration.

The calibrated model captures the dominant temporal structure of the observed solar cycles. These metrics describe the fit to the calibration dataset rather than independent predictive performance.

**Final model fit:**

![Final solar cycle fit](results/task2/final_fit.svg)

**Output:**

- `results/task2/calibration_runs.csv` — Individual calibration results
- `results/task2/center_of_mass_params.csv` — Final estimates of all 30 parameters
- `results/task2/fit.csv` — Observed and fitted Sunspot Number values
- `results/task2/summary.json` — Calibration performance metrics
- `results/task2/final_fit.svg` — Final model fit

### TASK 3: Linear Regression (Ts vs Td)

**Goal:** Investigate the linear relationship between the optimised solar cycle shape parameters Ts and Td.

**Prerequisite:** Task 2 must be completed successfully.

The regression is executed automatically by the Task 2 aggregation script. It can also be executed separately:

```bash
python -m src.pipeline regress --output "$RUN_DIR"
```

The selected output directory must contain `task2/center_of_mass_params.csv`.

**Regression model:**

```math
T_d=s_1T_s+s_2
```

**Results:**

| Metric | Value |
|---|---:|
| Number of solar cycles | 10 |
| Slope | 4.0376 |
| Intercept | 3.7386 years |
| Pearson correlation coefficient | 0.5087 |
| R² | 0.2588 |
| Slope standard error | 2.4158 |
| 95% confidence interval for slope | −1.5332 to 9.6084 |
| Approximate p-value | 0.1332 |

The fitted regression equation is:

```math
T_d=4.0376T_s+3.7386
```

**Comparison with literature:**

Penza et al. (2024), Equation (4), report:

| Parameter | Literature | Team 12 |
|---|---:|---:|
| Slope | 0.02 ± 0.01 | 4.0376 |
| Intercept | 3.14 ± 0.43 years | 3.7386 years |

The estimated slope differs substantially from the literature point estimate. However, its confidence interval includes both zero and the literature value.

The positive correlation is not statistically significant at the 5% significance level. The results therefore do not establish a strong linear relationship or confirm agreement with the literature.

**Units and comparability:**

The time variable is already expressed in decimal years. Both Ts and Td are measured in years, making the regression slope dimensionless. Converting both variables consistently from years to days does not change the slope.

Although the project instructions mention a potential conversion from days to years, no additional slope conversion is required for this implementation.

Direct comparison is also limited because Penza et al. use sunspot area coverage, whereas this project uses Sunspot Number observations.

**Regression visualisation:**

![Regression between Ts and Td](results/task3/ts_td_regression.svg)

**Output:**

- `results/task3/regression_results.json` — Regression coefficients and statistical metrics
- `results/task3/ts_td_regression.svg` — Scatter plot and regression line

### BENCHMARK 1: Computational Performance Optimisation

**Goal:** Reduce the computational cost of the model calibration and quantify the improvement.

**Baseline implementation:**

The baseline recalculates the model predictions and MSE across all 40,670 observations for each valid parameter proposal.

**Optimised implementation:**

The optimised algorithm uses incremental loss calculation instead of recalculating the complete MSE.

The incremental approach:

- Stores separate loss contributions for individual solar cycles.
- Recalculates only the affected cycle when Ts or Td changes.
- Recalculates the affected cycle and preceding interval when T0 changes.
- Uses binary search to locate the relevant observation intervals.
- Updates the total MSE using the changed loss contributions.

This reduces redundant calculations while preserving the mathematical objective function.

Numba compilation is not required for the implemented performance improvement.

**Benchmark configuration:**

| Configuration | Value |
|---|---|
| Iterations per run | 120 |
| Repetitions per implementation | 3 |
| Baseline | Full MSE calculation |
| Optimised | Incremental MSE calculation |

The benchmark verifies agreement between the resulting parameter configurations and best MSE values for identical seeds.

The benchmark is executed automatically during Task 2 aggregation. It can also be executed separately:

```bash
python -m src.pipeline benchmark --output "$RUN_DIR" --benchmark-iterations 120
```

**Results and reproduction:**

| Metric | Original | Reproduced |
|---|---:|---:|
| Compute node | node021 | node031 |
| Median baseline time per iteration | 14.9258 ms | 17.2849 ms |
| Median incremental time per iteration | 1.1611 ms | 1.3487 ms |
| Computational speedup | 12.85× | 12.82× |

The speedup is calculated as:

```math
Speedup=\frac{t_{\mathrm{baseline}}}{t_{\mathrm{optimised}}}
```

The reproduction experiment confirms that the incremental implementation provides a consistent performance improvement on different compute nodes.

**Output:**

- `results/benchmark/benchmark_results.json` — Individual iteration timing results and median speedup

### BENCHMARK 2: Parallel Scaling (Single Node)

**Goal:** Measure how the execution time of a fixed calibration workload changes with the number of parallel workers.

**Parallelisation techniques:**

- **SLURM Job Arrays:** Independent optimisation runs are distributed across available HPC resources. Each array task uses one allocated CPU.
- **Multiprocessing:** Python's `ProcessPoolExecutor` distributes independent calibration runs across multiple worker processes during local execution and the scaling benchmark.

Process-based parallelisation is suitable for the CPU-intensive Python implementation, as the individual optimisation runs are independent and do not require communication during optimisation.

**Benchmark configuration:**

| Configuration | Value |
|---|---|
| HPC cluster | ZHAW Earth |
| SLURM partition | earth-3 |
| Number of compute nodes | 1 |
| Maximum allocated CPUs | 32 |
| Worker counts | 1, 2, 4, 8, 16, 32 |
| Independent calibrations per measurement | 32 |
| Iterations per calibration | 5,000 |
| Repetitions per worker count | 3 |
| Reported execution time | Median wall time |

The same workload of 32 independent calibrations is processed for every worker count. The serial reference uses one worker without a process pool.

CPU affinity is adjusted according to the tested worker count. The benchmark verifies that the best MSE values remain identical across worker configurations.

**Step B.1:** Submit the scaling benchmark after Task 2 aggregation has completed successfully.

```bash
sbatch \
    --output="$RUN_DIR/logs/scaling-%j.out" \
    slurm/benchmark_scaling.sh "$RUN_DIR"
```

**Step B.2:** Monitor the job and retrieve the results after successful completion.

```bash
squeue -u "$USER"
cat "$RUN_DIR/scaling/scaling_summary.csv"
```

**Performance metrics:**

Parallel speedup:

```math
S_p=\frac{T_1}{T_p}
```

Parallel efficiency:

```math
E_p=\frac{S_p}{p}
```

where p represents the number of workers.

**Scaling results:**

| Workers | Original Wall Time (s) | Original Speedup | Original Efficiency | Reproduced Wall Time (s) | Reproduced Speedup | Reproduced Efficiency |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 124.71 | 1.00× | 100.00% | 124.46 | 1.00× | 100.00% |
| 2 | 64.66 | 1.93× | 96.43% | 65.57 | 1.90× | 94.91% |
| 4 | 33.61 | 3.71× | 92.75% | 34.06 | 3.65× | 91.35% |
| 8 | 17.18 | 7.26× | 90.72% | 17.43 | 7.14× | 89.26% |
| 16 | 9.72 | 12.83× | 80.20% | 9.65 | 12.89× | 80.59% |
| 32 | 5.12 | 24.37× | 76.15% | 5.02 | 24.79× | 77.46% |

The original benchmark was executed on `node022` and the reproduction benchmark on `node027`, with 32 allocated CPUs on a single compute node in both experiments.

The execution time decreases substantially as the number of workers increases. The observed sublinear scaling is consistent with potential process creation, scheduling, memory and communication overhead.

**Wall time vs. workers:**

![Wall time versus workers](results/scaling/wall_time_vs_cores.svg)

**Speedup vs. workers:**

![Speedup versus workers](results/scaling/speedup_vs_cores.svg)

**Output:**

- `results/scaling/wall_times.csv` — Individual execution time measurements
- `results/scaling/scaling_summary.csv` — Median wall times, speedup and efficiency
- `results/scaling/environment.json` — HPC execution configuration
- `results/scaling/wall_time_vs_cores.svg` — Wall time scaling plot
- `results/scaling/speedup_vs_cores.svg` — Parallel speedup plot

---

## HPC Execution Evidence and Reproducibility

The original computations were performed on 27 December 2026. An independent reproduction experiment was performed on 31 December 2026 using the provided SLURM scripts.

| Task | Original SLURM Job ID | Reproduction SLURM Job ID |
|---|---:|---:|
| Hyperparameter optimisation | 1564685 | 1609986 |
| Task 1 aggregation | 1564686 | 1610102 |
| Model calibration | 1564687 | 1610203 |
| Task 2 aggregation, regression and benchmark | 1564688 | 1610319 |
| Parallel scaling | 1564689 | 1610567 |

The SLURM accounting records confirm the successful execution of 75 hyperparameter optimisation tasks and 16 model calibration tasks.

The original job arrays contain overlapping execution times within each optimisation phase, confirming concurrent execution on the cluster.

All 94 allocation-level job records of the reproduction experiment, including 91 array tasks and three additional jobs, completed successfully with exit code `0:0`.

### Scientific Reproducibility

The selected hyperparameters, calibrated model parameters, model fit metrics and regression coefficients were reproduced successfully.

| Metric | Original | Reproduced |
|---|---:|---:|
| Initial temperature | 1.0 | 1.0 |
| Sigma | 0.1 | 0.1 |
| Median hyperparameter MSE | 660.216553 | 660.216553 |
| Best calibration MSE | 635.857039 | 635.857039 |
| Center of Mass MSE | 637.149919 | 637.149919 |
| Center of Mass RMSE | 25.241829 | 25.241829 |
| Regression slope | 4.037587 | 4.037587 |
| Regression R² | 0.258804 | 0.258804 |

The compared scientific results agree within negligible floating-point differences.

The performance benchmarks also produced comparable results on different compute nodes, as documented in the benchmark sections above. Exact runtime values are not expected to be identical because hardware and system conditions can affect performance.

The original scientific result files remain unchanged.

**SLURM execution evidence:**

- [`slurm_accounting.psv`](results/scaling/slurm_accounting.psv) — Original HPC execution
- [`reproduction_accounting.psv`](results/scaling/reproduction_accounting.psv) — Independent reproduction experiment

## Quick Reference

### Pipeline Commands

| Command | Purpose |
|---|---|
| `python -m src.pipeline all` | Execute Tasks 1–3 and the performance benchmark |
| `python -m src.pipeline task1` | Run hyperparameter optimisation |
| `python -m src.pipeline tune` | Aggregate Task 1 results |
| `python -m src.pipeline task2` | Run model calibration |
| `python -m src.pipeline calibrate` | Aggregate Task 2 results |
| `python -m src.pipeline regress` | Perform linear regression |
| `python -m src.pipeline benchmark` | Compare baseline and incremental computation |
| `python -m src.pipeline scaling` | Perform parallel scaling measurements |

The `--output` argument specifies the result directory. Without this argument, the pipeline uses `results/local/`.

### SLURM Commands

```bash
sbatch SCRIPT.sh
squeue -u "$USER"
sacct -j JOBID
scancel JOBID
```

Replace `SCRIPT.sh` and `JOBID` with the corresponding script path and numerical job ID.

### Check Job Status and Resource Usage

```bash
sacct -j JOBID \
    --format=JobID,JobName,Partition,NNodes,NodeList,AllocCPUS,Elapsed,TotalCPU,State,ExitCode
```

A successful job is indicated by the state `COMPLETED` and exit code `0:0`.

---

## Conclusions

### Scientific Findings

The custom Simulated Annealing algorithm successfully calibrated the Volobuev model across ten historical solar cycles and substantially reduced the fitting error.

The calibrated model captures the dominant temporal structure of the sunspot observations.

The regression analysis indicates a moderate positive correlation between Ts and Td. However, the relationship is not statistically significant, and agreement with the literature cannot be confirmed.

### Computational Performance

Incremental loss calculation substantially improves the computational efficiency of Simulated Annealing by avoiding redundant model and loss evaluations.

SLURM job arrays and process-based parallelisation enable efficient execution of independent optimisation runs.

The single-node scaling benchmark demonstrates substantial performance improvements up to 32 workers. The reproduction experiment confirms both numerical consistency and comparable computational performance.

### Limitations

- The scientific analysis is limited to ten solar cycles.
- Simulated Annealing does not guarantee identification of the global optimum.
- The model describes the overall solar cycle structure rather than short-term fluctuations.
- Predictions before the fitted starting time of the first cycle are zero.
- The reported model fit metrics are based on the calibration dataset.
- Regression estimates have considerable statistical uncertainty.
- The literature comparison involves different solar activity measures.
- HPC performance depends on hardware and system conditions.
- Exact package versions are not fully locked in the shared environment.

### Lessons Learned

The project demonstrates that reducing redundant calculations can substantially improve computational performance before parallelisation is applied.

Independent optimisation runs are particularly suitable for parallel execution using job arrays and multiprocessing.

Version-controlled code, fixed random seeds, a shared environment, automated tests and documented HPC execution scripts support collaborative development and reproducibility.

## References

- Volobuev, D. M. (2009). The Shape of the Sunspots Cycle: A One-Parameter Fit. *Solar Physics*, 258.
- Hathaway, D. H. (2015). The Solar Cycle. *Living Reviews in Solar Physics*, 12, 4. https://doi.org/10.1007/lrsp-2015-4
- Penza, V., et al. (2024). Reconstruction of the Total Solar Irradiance during the Last Millennium. arXiv:2409.12648. https://arxiv.org/abs/2409.12648
- ZHAW (2026). Optimisation and High Performance Computing – Final Project Introduction.

## Acknowledgements

The initial repository structure and workflow documentation were adapted from the example project provided by Team 7.

The computational experiments were performed using the LSFM Earth HPC infrastructure provided by ZHAW.

## AI Declaration
The following AI tools were used in this project:
- Claude (Anthropic), 2026. https://www.anthropic.com/ : Coding assistance, debugging and implementation troubleshooting.
- Chat GPT (OpenAI), 2026. https://chatgpt.com/ : Improvement of writing, syntax and completeness checks.
- Copilot (Microsoft), 2026. https://copilot.microsoft.com/ : Writing assistance, help in structuring of the presentation.

## Authors

**Team 12**

- Michelle Linares
- Annina Lauber
- Nikola Kroucil
