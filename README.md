# Solar Cycle Fitting with Simulated Annealing

Optimisation of the Volobuev (2009) sunspot model for solar cycles [Solar cycle numbers to be identified] using Simulated Annealing on an HPC cluster.

**Institution:** Zurich University of Applied Sciences (ZHAW)  
**Study Programme:** Applied Digital Life Sciences (ADLS)  
**Module:** Optimisation and High Performance Computing (OHPC)  
**Semester:** Fall Semester 2026  
**Team:** Team 12

## Project Overview

This project fits a mathematical model to historical sunspot observations (40,670 data points) by optimising 30 parameters (T0, Ts, Td for each of 10 solar cycles). The planned implementation includes:

- **Task 1:** Hyperparameter grid search ([25 combinations – to be confirmed])
- **Task 2:** Model calibration ([16 independent runs – to be confirmed])
- **Task 3:** Linear regression analysis (Ts vs Td correlation)
- **Performance benchmarks:** [Numba optimisation – to be confirmed] and parallel scaling

The Simulated Annealing algorithm will be implemented independently in Python without relying on an existing Simulated Annealing library.

**Project Status:** Initial project setup completed on the feature branch – scientific implementation pending.

**Documentation Note:** Information enclosed in square brackets represents preliminary decisions, unverified configurations, or results that must be confirmed or updated during project development.

## Project Structure

The following structure represents the planned final project organisation. The initial directory structure has been created. Files and directories will be implemented and populated progressively throughout the project.

[Remaining filenames and implementation details – to be confirmed during implementation]

```text
OHPC-Project-G12-Solar-Cycle/
├── environment.yml                 # Micromamba environment
├── README.md                       # This file
├── .gitignore                      # Git ignore rules
├── code/
│   ├── __init__.py                 # Package initialisation
│   ├── model.py                    # Volobuev sunspot model
│   ├── loss.py                     # MSE loss function
│   ├── init_params.py              # Initial parameters (Hathaway 2015)
│   ├── sa_core.py                  # Simulated Annealing algorithm
│   ├── sa_core_optimized.py        # Optimised SA
│   ├── model_optimized.py          # Optimised model
│   ├── loss_optimized.py           # Optimised loss
│   ├── task1_hyperopt.py           # Task 1: Single grid point
│   ├── task1_postprocess.py        # Task 1: Collect results
│   ├── task2_calibration.py        # Task 2: Single calibration run
│   ├── task2_postprocess.py        # Task 2: Center of Mass
│   ├── task3_linear_regression.py  # Task 3: Ts-Td regression
│   ├── analyze_data.py             # Data exploration
│   ├── benchmark_performance.py    # Performance benchmark
│   ├── benchmark_parallel.py       # Parallel scaling benchmark
│   ├── plot_scaling.py             # Scaling plots
│   └── test_modules.py             # Module tests
├── config/
│   └── hyperparameter_grid.csv     # Temperature × sigma grid
├── data/
│   └── data_Team12.csv             # Sunspot observations
├── results/
│   ├── analysis/                   # Data analysis plots
│   ├── benchmark/                  # Performance benchmark results
│   ├── scaling/                    # Parallel scaling results
│   ├── task1/                      # Hyperparameter search results
│   ├── task2/                      # Calibration results
│   └── task3/                      # Regression results
└── slurm/
    ├── task1_array.sh              # SLURM array job for Task 1
    ├── task2_array.sh              # SLURM array job for Task 2
    └── benchmark_scaling.sh        # Scaling benchmark job
```

## Dataset

| Property | Value |
|---|---|
| Dataset | `data_Team12.csv` |
| Dataset location | `data/data_Team12.csv` |
| Number of solar cycles | 10 |
| Solar cycle numbers | [To be identified] |
| Observation period | [Start year – End year] |
| Number of observations | 40,670 |
| Number of columns | 2 |
| File format | CSV |
| Delimiter | Comma |
| Temporal resolution | Daily |
| Data variables | `Time`, `SN` |
| Missing values | [To be investigated] |
| Data preprocessing | [To be determined] |

**Data variables:**

| Column | Description |
|---|---|
| `Time` | Time expressed in decimal years |
| `SN` | Sunspot number |

The original Team 12 dataset is stored unchanged in the `data/` directory. A detailed data quality assessment and exploratory data analysis will be performed before model implementation.

## Setup

[The following HPC setup commands are preliminary and must be verified on the current HPC cluster.]

### 0. Make Micromamba Available

[Verify the availability and location of Micromamba on the HPC cluster.]

```bash
export PATH=/cfs/earth/scratch/shared/adls-ohpc/bin:$PATH
```

### 1. Clone Repository

The project repository is private. Access is restricted to authorised users. GitHub authentication is required when cloning the repository on the HPC cluster.

```bash
cd /cfs/earth/scratch/$USER
git clone https://github.com/MicaRica7/OHPC-Project-G12-Solar-Cycle.git
cd OHPC-Project-G12-Solar-Cycle
```

[GitHub authentication method on the HPC cluster – to be configured and verified]

### 2. Create and Activate Environment

**Environment name:** `solar_sa`

**Python version:** 3.13

**Package channel:** `conda-forge`

**Dependencies:** Defined in `environment.yml`.

| Library | Purpose |
|---|---|
| NumPy | Numerical computations and array operations |
| Pandas | Data loading and processing |
| Matplotlib | Visualisation and plotting |
| SciPy | Scientific computations and statistical analysis |
| Numba | Performance optimisation |
| Scikit-learn | Machine learning and regression |
| Jupyter | Exploratory data analysis |
| Pytest | Automated testing |

The shared environment is intended to provide a consistent software configuration across local development machines and the HPC cluster.

Python 3.13 has been selected as the initial Python version. Compatibility with the HPC cluster and the required dependencies will be verified during environment installation and testing. The environment configuration may be adjusted if compatibility issues arise.

```bash
micromamba create -f environment.yml
eval "$(micromamba shell hook --shell bash)"
micromamba activate solar_sa
```

### 3. Create Directories

```bash
mkdir -p results/task1/logs results/task1/runs
mkdir -p results/task2/logs results/task2/runs
mkdir -p results/task3
mkdir -p results/scaling/logs
mkdir -p results/analysis
mkdir -p results/benchmark
```

### 4. Function Test

[Testing procedure and execution command – to be confirmed]

```bash
python code/test_modules.py
```

## Pipeline

### OPTIONAL: Data Analysis

**Goal:** Explore the sunspot data before optimisation.

```bash
python code/analyze_data.py --data-file data/data_Team12.csv
```

**Data analysis includes:**

- Visualisation of the complete sunspot time series
- Identification of the ten assigned solar cycles
- Investigation of the value distribution
- Identification of missing or invalid observations
- Determination of appropriate initial model parameters
- [Additional preprocessing steps, if required]

**Expected Output:**

- `results/analysis/data_full_series.png` — Full time series
- `results/analysis/data_histogram.png` — Value distribution
- `results/analysis/data_cycles_detail.png` — Individual cycles
- `results/analysis/data_statistics.json` — Data statistics

[Final output files and visualisations – to be confirmed]

### TASK 1: Hyperparameter Grid Search

**Goal:** Find optimal initial temperature and sigma values for Simulated Annealing.

The optimisation algorithm minimises the Mean Squared Error (MSE) between the observed sunspot numbers and the model predictions.

**Initial Model Parameters:**

| Parameter | Initial value |
|---|---|
| T0,k | [Cycle starting times based on Hathaway, 2015] |
| Ts,k | [0.3 – suggested initial value] |
| Td,k | [5.0 – suggested initial value] |

**Simulated Annealing Configuration:**

| Setting | Value |
|---|---|
| Initial temperature | [Temperature values to be tested] |
| Sigma (step size) | [Sigma values to be tested] |
| Grid combinations | [25 – to be confirmed] |
| Cooling schedule | [To be determined] |
| Cooling rate | [To be determined] |
| Number of iterations | [To be determined] |
| Stopping criteria | [To be determined] |
| Parameter constraints | [To be determined] |
| Random seeds | [To be determined] |
| Parallelisation method | [SLURM job arrays – to be confirmed] |

**Step 1.1:** Submit array job ([25 combinations – to be confirmed])

```bash
sbatch slurm/task1_array.sh
```

**Step 1.2:** Monitor progress

```bash
squeue -u $USER

# Check logs
ls results/task1/logs/
cat results/task1/logs/slurm_<JOBID>_0.out
```

**Step 1.3:** After completion, run postprocessing

```bash
python code/task1_postprocess.py
```

**Expected Output:**

- `results/task1/best_params.csv` — Best 30 parameters
- `results/task1/best_hyperparams.csv` — Selected initial temperature and sigma
- `results/task1/hyperparam_heatmap.png` — Heatmap visualisation
- `results/task1/all_results.csv` — Comparison of hyperparameter combinations
- `results/task1/runs/` — Individual optimisation results and loss curves

[Final output files – to be confirmed]

**Step 1.4:** Review results and select hyperparameters

The postprocessing script identifies promising hyperparameter combinations based on their final MSE loss. However, the lowest loss does not always indicate the best choice, as convergence stability is also important.

**Manual verification steps:**

1. Open `hyperparam_heatmap.png` to visualise all hyperparameter combinations.
2. Check `all_results.csv` for the final loss values of each combination.
3. Compare the evolution of the loss function for each run.
4. Evaluate convergence behaviour and final model fit.
5. Select the most suitable hyperparameter combination.
6. Update the following files if necessary:
   - `best_hyperparams.csv` — Selected initial temperature and sigma values.
   - `best_params.csv` — Corresponding 30 model parameters.

[Final hyperparameter selection procedure – to be confirmed]

**Example:** If the automatic selection chooses index 012 but index 007 provides more suitable convergence behaviour:

```bash
# Check the corresponding hyperparameters
cat results/task1/runs/result_007.json

# Copy the corresponding parameters
cp results/task1/runs/params_007.csv results/task1/best_params.csv
```

Update `best_hyperparams.csv` with the corresponding hyperparameter values.

[Example file indices and naming conventions – to be confirmed]

**Note:** Task 2 depends on `best_params.csv` and `best_hyperparams.csv`. Ensure these files contain the selected results before proceeding.

**Task 1 Results:**

| Metric | Result |
|---|---|
| Selected initial temperature | [To be determined] |
| Selected sigma | [To be determined] |
| Final MSE | [To be determined] |
| Convergence behaviour | [To be evaluated] |
| Selection rationale | [To be documented] |

### TASK 2: Model Calibration

**Goal:** Run multiple independent calibrations to obtain robust parameter estimates.

**Prerequisites:** Task 1 must be completed.

Required files:

- `best_params.csv`
- `best_hyperparams.csv`

The selected hyperparameters from Task 1 are used to perform multiple independent Simulated Annealing optimisations with slightly different initial conditions.

**Calibration Configuration:**

| Setting | Value |
|---|---|
| Independent runs | [16 – to be confirmed] |
| Initial parameters | Best model parameters from Task 1 |
| Initial parameter perturbation | [Noise distribution and magnitude to be determined] |
| Initial temperature | Selected value from Task 1 |
| Sigma | Selected value from Task 1 |
| Number of iterations | [To be determined] |
| Random seeds | [To be determined] |
| Center of Mass calculation | [Weighting method to be determined] |
| Parallelisation method | [To be determined] |
| Number of nodes | [To be determined] |
| HPC partition | [To be determined for calibration runs] |

**Step 2.1:** Submit array job ([16 runs – to be confirmed])

```bash
sbatch slurm/task2_array.sh
```

**Step 2.2:** Monitor progress

```bash
squeue -u $USER

# Check individual run
cat results/task2/logs/slurm_<JOBID>_0.out
```

**Step 2.3:** After completion, run postprocessing

```bash
python code/task2_postprocess.py
```

The results of the independent optimisation runs are collected in a NumPy array. The Center of Mass of each variable is calculated to obtain the final estimates of the 30 model parameters.

**Expected Output:**

- `results/task2/center_of_mass_params.csv` — Final 30 parameters
- `results/task2/final_fit.png` — Model vs data plot
- `results/task2/summary.json` — Loss statistics

[Final output files – to be confirmed]

**Task 2 Results:**

| Metric | Result |
|---|---|
| Number of completed runs | [To be determined] |
| Best individual MSE | [To be determined] |
| Mean MSE | [To be determined] |
| Standard deviation of MSE | [To be determined] |
| Final Center of Mass parameters | [To be determined] |
| MSE of final model | [To be determined] |
| Model fit quality | [To be evaluated] |

### TASK 3: Linear Regression (Ts vs Td)

**Goal:** Analyse the linear correlation between the solar cycle shape parameters Ts and Td.

**Prerequisites:** Task 2 must be completed.

Required file:

- `center_of_mass_params.csv`

**Regression Configuration:**

| Setting | Value |
|---|---|
| Variables | Ts and Td |
| Regression equation | [Exact functional form according to the project description – to be verified] |
| Regression method | [To be determined] |
| Time units | [To be verified] |
| Correlation metric | [To be determined] |

**Step 3.1:** Run regression analysis

```bash
python code/task3_linear_regression.py --params-file results/task2/center_of_mass_params.csv
```

**Expected Output:**

- `results/task3/ts_td_regression.png` — Scatter plot with fitted regression line
- `results/task3/regression_results.json` — Regression parameters, R² and correlation

[Final output files – to be confirmed]

**Step 3.2:** Compare with literature

Literature value reported by Penza et al. (2024):

- s1 = [0.02 ± 0.01 year – verify parameter definition and units]

Ensure that the regression equation, parameter definitions and time units are consistent with the scientific literature before comparing the results.

**Task 3 Results:**

| Metric | Result |
|---|---|
| Regression coefficient s1 | [To be determined] |
| Regression coefficient s2 | [To be determined] |
| Coefficient of determination (R²) | [To be determined] |
| Correlation coefficient | [To be determined] |
| Agreement with literature | [To be evaluated] |
| Scientific interpretation | [To be documented] |

### BENCHMARK 1: Computational Performance Optimisation

**Goal:** Compare the execution time of baseline and optimised functions involved in model calibration.

**Benchmark Configuration:**

| Setting | Value |
|---|---|
| Baseline implementation | [NumPy – to be confirmed] |
| Optimised implementation | [Numba – to be confirmed] |
| Number of benchmark iterations | [To be determined] |
| Number of repetitions | [To be determined] |
| Timing method | [To be determined] |
| Hardware configuration | [To be documented] |
| Compilation and warm-up handling | [To be determined] |

```bash
python code/benchmark_performance.py
```

**Expected Output:**

- `results/benchmark/benchmark_comparison.png` — Performance comparison
- `results/benchmark/benchmark_results.json` — Timing results

[Final output files – to be confirmed]

**What it measures:**

- Model function evaluation time
- Loss function (MSE) calculation time
- Full Simulated Annealing iteration time
- Wall time divided by the number of iterations
- Speedup factor (baseline time / optimised time)

**Benchmark 1 Results:**

| Metric | Result |
|---|---|
| Baseline time per iteration | [To be determined] |
| Optimised time per iteration | [To be determined] |
| Speedup factor | [To be determined] |
| Performance improvement | [To be determined] |
| Numerical consistency | [To be verified] |

### BENCHMARK 2: Parallel Scaling (Single Node)

**Goal:** Measure the wall time of model calibration as a function of the number of CPU cores.

**HPC Configuration:**

| Setting | Value |
|---|---|
| HPC cluster | ZHAW HPC Cluster |
| Partition | earth-3 |
| Number of nodes | 1 |
| Maximum number of CPU cores | 32 |
| Tested CPU configurations | [1, 2, 4, 8, 16, 32 – to be confirmed] |
| Serial reference | 1 CPU core |
| Parallelisation technique | [Multiprocessing, MPI or alternative – to be determined] |
| Computational workload | [To be determined] |
| Number of benchmark repetitions | [To be determined] |
| Memory allocation | [To be determined] |
| Job time limit | [To be determined] |

The serial and parallel implementations are compared using a consistent computational workload.

**Step B.1:** Submit benchmark job

```bash
sbatch slurm/benchmark_scaling.sh
```

**Step B.2:** After completion, generate plots

```bash
python code/plot_scaling.py --input-dir results/scaling --output-dir results/scaling
```

**Expected Output:**

- `results/scaling/wall_time_vs_cores.png` — Main scaling plot
- `results/scaling/speedup_vs_cores.png` — Speedup analysis
- `results/scaling/scaling_summary.csv` — Results table

[Final output files – to be confirmed]

**Benchmark 2 Results:**

[CPU configurations and results table to be updated after benchmarking]

| CPU Cores | Wall Time | Speedup | Parallel Efficiency |
|---:|---:|---:|---:|
| 1 | [TBD] | 1.0 | 100% |
| 2 | [TBD] | [TBD] | [TBD] |
| 4 | [TBD] | [TBD] | [TBD] |
| 8 | [TBD] | [TBD] | [TBD] |
| 16 | [TBD] | [TBD] | [TBD] |
| 32 | [TBD] | [TBD] | [TBD] |

## Quick Reference

### SLURM Commands

```bash
sbatch <script.sh>       # Submit job
squeue -u $USER          # Check job status
scancel <JOBID>          # Cancel job
sacct -j <JOBID>         # Job accounting information
```

### Check Failed Jobs

```bash
sacct -u $USER --format=JobID,JobName,State,ExitCode,Reason --starttime=today

cat results/taskX/logs/slurm_<JOBID>_<TASKID>.err
```

### Environment in SLURM Scripts

**Environment name:** `solar_sa`

[Micromamba path and environment activation on the HPC cluster – to be verified]

```bash
export PATH=/cfs/earth/scratch/shared/adls-ohpc/bin:$PATH
eval "$(micromamba shell hook --shell bash)"
micromamba activate solar_sa
```

## Output Summary

After completing the full pipeline, the following outputs are expected.

[Final output filenames and locations – to be confirmed]

| File | Description |
|---|---|
| `results/analysis/data_full_series.png` | Sunspot data time series |
| `results/task1/hyperparam_heatmap.png` | Hyperparameter grid search results |
| `results/task1/best_hyperparams.csv` | Selected hyperparameters |
| `results/task1/best_params.csv` | Best model parameters from Task 1 |
| `results/task1/all_results.csv` | Hyperparameter comparison |
| `results/task2/final_fit.png` | Model fit to sunspot data |
| `results/task2/center_of_mass_params.csv` | Final 30 parameters |
| `results/task3/ts_td_regression.png` | Ts vs Td correlation |
| `results/task3/regression_results.json` | Regression statistics |
| `results/benchmark/benchmark_comparison.png` | Baseline vs optimised performance |
| `results/benchmark/benchmark_results.json` | Timing results |
| `results/scaling/wall_time_vs_cores.png` | Parallel scaling plot |
| `results/scaling/speedup_vs_cores.png` | Speedup analysis |
| `results/scaling/scaling_summary.csv` | Speedup and efficiency table |

## Project Progress

### Project Setup

- [x] GitHub repository created
- [x] Team members invited
- [x] Private repository configured
- [x] Local repository cloned
- [x] Initial feature branch created
- [x] Initial directory structure created
- [x] Project-specific `.gitignore` configured
- [x] Shared Conda environment defined
- [x] Python 3.13 selected
- [x] Original Team 12 dataset added
- [x] Initial dataset structure and observation count verified
- [x] Python code directory prepared
- [x] Initial README updated
- [ ] Initial setup merged into the main branch

### HPC Setup

- [ ] HPC cluster access verified
- [ ] GitHub authentication configured on the HPC cluster
- [ ] Repository cloned on the HPC cluster
- [ ] Micromamba availability verified
- [ ] Shared environment installed
- [ ] Python and dependency compatibility verified
- [ ] SLURM configuration tested

### Scientific Implementation

- [ ] Exploratory data analysis
- [ ] Data quality assessment
- [ ] Identification of assigned solar cycles
- [ ] Solar cycle model implementation
- [ ] Loss function implementation
- [ ] Initial parameter estimation
- [ ] Simulated Annealing implementation
- [ ] Function and module testing
- [ ] Task 1: Hyperparameter optimisation
- [ ] Task 2: Model calibration
- [ ] Task 3: Linear regression

### Performance and Finalisation

- [ ] Baseline performance benchmarking
- [ ] Computational performance optimisation
- [ ] Optimised performance benchmarking
- [ ] Parallel scaling analysis
- [ ] Scientific interpretation of results
- [ ] Final documentation
- [ ] Final presentation

## Conclusions

### Scientific Findings

[Model fit quality, solar cycle characteristics, parameter correlation and comparison with scientific literature.]

### Computational Performance

[Performance improvements, measured speedup, parallel efficiency and scalability.]

### Limitations

[Scientific and computational limitations identified during project development.]

### Lessons Learned

[Technical challenges, optimisation decisions, teamwork experience and lessons learned.]

## References

- Volobuev, D. M. (2009). The Shape of the Sunspots Cycle: A One-Parameter Fit. Solar Physics, 258.
- Hathaway, D. H. (2015). The Solar Cycle. Living Reviews in Solar Physics, 12, 4. DOI: 10.1007/lrsp-2015-4.
- Penza, V. et al. (2024). Reconstruction of the Total Solar Irradiance during the Last Millennium. arXiv:2409.12648.
- ZHAW (2026). Optimisation and High Performance Computing – Final Project Introduction.
- [Additional references, if required.]

## Acknowledgements

The initial repository structure and workflow documentation were adapted from the example project provided by Team 7.

## Authors

**Team 12**

- Michelle Linares
- Annina Lauber
- Nikola Kroucil