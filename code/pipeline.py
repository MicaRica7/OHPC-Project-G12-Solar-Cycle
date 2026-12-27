import argparse
import csv
import json
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean, median, stdev, linear_regression, correlation
from time import perf_counter

from .solar import START, Loss, anneal, load_data, perturb, predict
from .plots import line_chart, heatmap

ROOT = Path(__file__).resolve().parents[1]
GRID = tuple(product((0.3, 1.0, 3.0, 10.0, 30.0), (0.05, 0.1, 0.2, 0.4, 0.8)))
REPLICATES = 3
CALIBRATIONS = 16
DATA = None


def setup():
    global DATA
    DATA = load_data(ROOT / "data/data_Team12.csv")


def save(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def params_table(path, params):
    table(path, ("cycle", "T0_year", "Ts_year", "Td_year"),
          ((i, *values) for i, values in enumerate(params, 6)))


def job(spec):
    phase, index, iterations, initial, temperature, sigma = spec
    if phase == 2:
        initial = perturb(initial, Random(9000 + index))
    seed = (6000 + index % REPLICATES) if phase == 1 else (7000 + index)
    result = anneal(DATA, initial, temperature, sigma, iterations, seed)
    return dict(result, index=index, seed=seed, temperature=temperature, sigma=sigma)


def specs(phase, root, iterations, calibrations=CALIBRATIONS):
    if phase == 1:
        return [(1, i, iterations, START, *GRID[i // REPLICATES])
                for i in range(len(GRID) * REPLICATES)]
    selected = read(root / "task1/selected.json")
    return [(2, i, iterations, selected["parameters"], selected["temperature"], selected["sigma"])
            for i in range(calibrations)]


def run_jobs(phase, root, iterations, workers, index):
    work = specs(phase, root, iterations)
    path = root / f"task{phase}/runs"
    if index is not None:
        if not 0 <= index < len(work):
            raise ValueError(f"Run index must be between 0 and {len(work)-1}")
        result = job(work[index])
        save(path / f"{index:03}.json", result)
        return
    with ProcessPoolExecutor(max_workers=workers, initializer=setup) as pool:
        for result in pool.map(job, work):
            save(path / f"{result['index']:03}.json", result)


def collect(phase, root, iterations):
    work = specs(phase, root, iterations)
    results = [read(root / f"task{phase}/runs/{i:03}.json") for _, i, *_ in work]
    for spec, result in zip(work, results):
        _, index, count, _, temperature, sigma = spec
        if any(result[key] != value for key, value in (
            ("index", index), ("iterations", count), ("temperature", temperature), ("sigma", sigma)
        )):
            raise ValueError(f"Run {index} does not match the requested experiment")
    return results


def tune(root, iterations):
    path = root / "task1"
    results = collect(1, root, iterations)
    groups = [results[i:i+REPLICATES] for i in range(0, len(results), REPLICATES)]
    scores = [(median(r["final_mse"] for r in group),
               stdev(r["final_mse"] for r in group)) for group in groups]
    chosen = min(range(len(groups)), key=lambda i: scores[i])
    best = min(groups[chosen], key=lambda run: run["best_mse"])
    save(path / "selected.json", dict(best, grid_median_final_mse=scores[chosen][0]))
    params_table(path / "best_params.csv", best["parameters"])
    table(path / "all_results.csv", ("temperature", "sigma", "median_final_mse", "sd_final_mse"),
          ((*grid, *score) for grid, score in zip(GRID, scores)))
    table(path / "best_hyperparams.csv", ("temperature", "sigma", "median_final_mse"),
          ((best["temperature"], best["sigma"], scores[chosen][0]),))
    heatmap(path / "hyperparameter_heatmap.svg", GRID, [score[0] for score in scores], chosen)
    for group in groups:
        line_chart(path / f"loss_curves/loss_{group[0]['index']//REPLICATES:02}.svg",
                   f"Temperature {group[0]['temperature']:g}, sigma {group[0]['sigma']:g}",
                   "SA iteration", "Current MSE (SN²)",
                   [(f"Seed {r['seed']}", [(n, loss) for n, loss, _ in r["history"]]) for r in group])


def calibrate(root, iterations):
    path = root / "task2"
    results = collect(2, root, iterations)
    try:
        import numpy as np
    except ModuleNotFoundError:
        parameters = [[mean(column) for column in zip(*cycle)]
                      for cycle in zip(*(r["parameters"] for r in results))]
    else:
        parameters = np.asarray([r["parameters"] for r in results]).mean(axis=0).tolist()
    times, observed = DATA
    fitted = predict(times, parameters)
    mse = Loss(DATA).full(parameters)
    individually = [r["best_mse"] for r in results]
    params_table(path / "center_of_mass_params.csv", parameters)
    table(path / "calibration_runs.csv", ("run", "seed", "initial_mse", "best_mse", "final_mse"),
          ((r["index"], r["seed"], r["initial_mse"], r["best_mse"], r["final_mse"]) for r in results))
    table(path / "fit.csv", ("time_year", "observed_SN", "fitted_SN"), zip(times, observed, fitted))
    save(path / "summary.json", {"runs": len(results), "iterations": iterations, "best_mse": min(individually),
         "mean_mse": mean(individually), "sd_mse": stdev(individually), "center_mse": mse,
         "center_rmse": mse ** 0.5})
    # Monthly bins keep the long daily series legible. All daily rows enter the loss.
    monthly = {}
    for time, actual, model in zip(times, observed, fitted):
        monthly.setdefault(int(12 * time), []).append((actual, model))
    plotted = [(m / 12, mean(a for a, _ in pairs), mean(b for _, b in pairs))
               for m, pairs in monthly.items()]
    line_chart(path / "final_fit.svg", "Solar cycles 6–15", "Decimal year", "Monthly mean SN",
               [("Observed", [(t, y) for t, y, _ in plotted]),
                ("Calibrated model", [(t, y) for t, _, y in plotted])])


def regress(root):
    path = root / "task3"
    with (root / "task2/center_of_mass_params.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    ts, td = ([float(row[key]) for row in rows] for key in ("Ts_year", "Td_year"))
    slope, intercept = linear_regression(ts, td)
    r = correlation(ts, td)
    residual = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(ts, td))
    se = (residual / (len(ts) - 2) / sum((x - mean(ts)) ** 2 for x in ts)) ** 0.5
    # Student t critical value for the ten assigned cycles (8 degrees of freedom).
    half = 2.306004 * se
    save(path / "regression_results.json", {"n": len(ts), "slope": slope, "intercept_year": intercept,
         "pearson_r": r, "r_squared": r*r, "slope_se": se, "slope_ci95": [slope-half, slope+half],
         "penza_slope": 0.02, "penza_reported_uncertainty": 0.01})
    limits = (min(ts), max(ts))
    line_chart(path / "ts_td_regression.svg", "Cycle shape parameter regression", "Ts (years)",
               "Td (years)", [("OLS", [(x, slope*x + intercept) for x in limits]),
                              ("Cycles 6–15", list(zip(ts, td)))], scatter_last=True)


def benchmark(root, iterations):
    series = {}
    outcomes = {}
    for incremental in (False, True):
        name = "incremental" if incremental else "baseline"
        elapsed = []
        for seed in range(20, 23):
            result = anneal(DATA, START, 3.0, 0.2, iterations, seed, incremental)
            elapsed.append(result["seconds"] / iterations)
            if incremental:
                prior = outcomes[seed]
                if prior["parameters"] != result["parameters"] or abs(prior["best_mse"]-result["best_mse"]) > 1e-7:
                    raise RuntimeError("Baseline and incremental annealing disagree")
            else:
                outcomes[seed] = result
        series[name] = elapsed
    save(root / "benchmark/benchmark_results.json", {
        "host": platform.node(), "platform": platform.platform(), "iterations": iterations,
        "seconds_per_iteration": series,
        "median_speedup": median(series["baseline"]) / median(series["incremental"])})


def scaling(root, iterations, counts, repeats):
    work = specs(2, root, iterations, calibrations=32)
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    if affinity and max(counts) > len(affinity):
        raise ValueError(f"Requested {max(counts)} workers but only {len(affinity)} CPUs are available")
    rows = []
    try:
        for workers in counts:
            if affinity:
                os.sched_setaffinity(0, affinity[:workers])
            for repeat in range(repeats):
                start = perf_counter()
                if workers == 1:
                    results = list(map(job, work))
                else:
                    with ProcessPoolExecutor(max_workers=workers, initializer=setup) as pool:
                        results = list(pool.map(job, work))
                elapsed = perf_counter() - start
                signature = [r["best_mse"] for r in results]
                if rows and signature != reference:
                    raise RuntimeError("Scaling workload changed across worker counts")
                reference = signature
                rows.append((workers, repeat + 1, elapsed))
                print(f"{workers} workers, repeat {repeat + 1}: {elapsed:.2f} s", flush=True)
    finally:
        if affinity:
            os.sched_setaffinity(0, affinity)
    path = root / "scaling"
    table(path / "wall_times.csv", ("workers", "repeat", "wall_seconds"), rows)
    medians = [(count, median(t for k, _, t in rows if k == count)) for count in counts]
    serial = dict(medians)[1]
    table(path / "scaling_summary.csv", ("workers", "median_seconds", "speedup", "efficiency"),
          ((n, t, serial/t, serial/t/n) for n, t in medians))
    save(path / "environment.json", {"host": platform.node(), "platform": platform.platform(),
         "slurm_job": os.getenv("SLURM_JOB_ID"), "partition": os.getenv("SLURM_JOB_PARTITION"),
         "allocated_cpus": os.getenv("SLURM_CPUS_PER_TASK"), "iterations_per_run": iterations,
         "affinity_cpus": len(affinity) if affinity else None,
         "independent_runs": len(work), "repeats": repeats})
    line_chart(path / "wall_time_vs_cores.svg", "Fixed-workload calibration scaling",
               "Allocated workers", "Median wall time (s)", [("Measured", medians)])
    line_chart(path / "speedup_vs_cores.svg", "Calibration speedup", "Allocated workers", "Speedup (×)",
               [("Measured", [(n, serial/t) for n,t in medians])])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("all", "task1", "tune", "task2", "calibrate",
                                          "regress", "benchmark", "scaling"))
    parser.add_argument("--output", type=Path, default=ROOT / "results/local")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--index", type=int)
    parser.add_argument("--grid-iterations", type=int, default=2500)
    parser.add_argument("--calibration-iterations", type=int, default=5000)
    parser.add_argument("--benchmark-iterations", type=int, default=120)
    parser.add_argument("--counts", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--repeats", type=int, default=3)
    a = parser.parse_args()
    if min(a.workers, a.grid_iterations, a.calibration_iterations, a.benchmark_iterations, a.repeats) < 1:
        parser.error("Worker, iteration and repeat counts must be positive")
    if a.index is not None and a.action not in ("task1", "task2"):
        parser.error("--index is only available for individual task runs")
    if a.action == "scaling" and (min(a.counts) != 1 or len(set(a.counts)) != len(a.counts)):
        parser.error("--counts must contain 1 and only distinct positive worker counts")
    setup()
    if a.action in ("all", "task1"):
        run_jobs(1, a.output, a.grid_iterations, a.workers, a.index)
    if a.action in ("all", "tune"):
        tune(a.output, a.grid_iterations)
    if a.action in ("all", "task2"):
        run_jobs(2, a.output, a.calibration_iterations, a.workers, a.index)
    if a.action in ("all", "calibrate"):
        calibrate(a.output, a.calibration_iterations)
    if a.action in ("all", "regress"):
        regress(a.output)
    if a.action in ("all", "benchmark"):
        benchmark(a.output, a.benchmark_iterations)
    if a.action == "scaling":
        scaling(a.output, a.calibration_iterations, sorted(a.counts), a.repeats)


if __name__ == "__main__":
    main()
