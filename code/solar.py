from bisect import bisect_left, bisect_right
from math import exp, isfinite, log
from random import Random
from time import perf_counter

# Mid-month fractional years from Hathaway (2015), Table 2, 13-month minima.
MINIMA = ((1810, 8), (1823, 5), (1833, 11), (1843, 7), (1855, 12),
          (1867, 3), (1878, 12), (1890, 3), (1902, 1), (1913, 7))
START = tuple((year + (month - 0.5) / 12, 0.3, 5.0) for year, month in MINIMA)
SCALES = (1.0, 0.12, 0.8)


def cycle_value(time, parameters):
    start, shape, decay = parameters
    age = time - start
    return (age / shape) ** 2 * exp(-(age / decay) ** 2)


def predict(times, parameters):
    starts = [row[0] for row in parameters]
    values = []
    for time in times:
        index = bisect_right(starts, time) - 1
        values.append(cycle_value(time, parameters[index]) if index >= 0 else 0.0)
    return values


def load_data(path):
    import csv

    with path.open(newline="") as stream:
        rows = [(float(row["Time"]), float(row["SN"])) for row in csv.DictReader(stream)]
    if not rows or any(not isfinite(t) or not isfinite(y) or y < 0 for t, y in rows):
        raise ValueError("Expected finite times and non-negative sunspot numbers")
    times, observed = map(tuple, zip(*rows))
    if any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("Expected strictly increasing observation times")
    return times, observed


class Loss:
    def __init__(self, data):
        self.times, self.observed = data

    def full(self, parameters):
        predicted = predict(self.times, parameters)
        return sum((y - p) ** 2 for y, p in zip(self.observed, predicted)) / len(predicted)

    def part(self, parameters, index):
        # The prefix before the first cycle has a fixed prediction of zero.
        if index == -1:
            end = bisect_left(self.times, parameters[0][0])
            return sum(y * y for y in self.observed[:end])
        start, shape, decay = parameters[index]
        left = bisect_left(self.times, start)
        right = (bisect_left(self.times, parameters[index + 1][0])
                 if index + 1 < len(parameters) else len(self.times))
        total = 0.0
        for t, y in zip(self.times[left:right], self.observed[left:right]):
            age = t - start
            relative_age = age / decay
            scaled_age = age / shape
            residual = y - scaled_age * scaled_age * exp(-relative_age * relative_age)
            total += residual * residual
        return total


def valid(value, cycle, column):
    reference = START[cycle][0]
    bounds = ((reference - 2.5, reference + 2.5), (0.07, 1.5), (1.0, 8.0))
    lower, upper = bounds[column]
    return lower <= value <= upper


def perturb(parameters, rng):
    return tuple(tuple(value + change if valid(value + change, i, j) else value
                       for j, (value, change) in enumerate(
                           zip(row, (rng.gauss(0, 0.035 * scale) for scale in SCALES))))
                 for i, row in enumerate(parameters))


def anneal(data, initial, temperature, sigma, iterations, seed, incremental=True):
    """Metropolis SA with one randomly selected coordinate per proposal."""
    if temperature <= 0 or sigma <= 0 or iterations < 1:
        raise ValueError("Temperature, sigma and iteration count must be positive")
    start_time = perf_counter()
    rng = Random(seed)
    loss = Loss(data)
    current = [list(row) for row in initial]
    initial_mse = loss.full(current)
    current_mse = best_mse = initial_mse
    best = tuple(tuple(row) for row in current)
    parts = {i: loss.part(current, i) for i in range(-1, len(current))} if incremental else {}
    history = [(0, current_mse, best_mse)]
    stride = max(1, iterations // 250)
    accepted = 0
    for step in range(1, iterations + 1):
        cycle, column = divmod(rng.randrange(3 * len(current)), 3)
        old = current[cycle][column]
        value = old + rng.gauss(0, sigma * SCALES[column])
        fraction = (step - 1) / max(1, iterations - 1)
        heat = temperature * 0.0005 ** fraction
        if valid(value, cycle, column):
            current[cycle][column] = value
            if incremental:
                affected = (cycle - 1, cycle) if column == 0 else (cycle,)
                updated = {i: loss.part(current, i) for i in affected}
                delta = sum(updated[i] - parts[i] for i in updated) / len(data[0])
                candidate = current_mse + delta
            else:
                candidate = loss.full(current)
                delta = candidate - current_mse
            if delta <= 0 or delta < -heat * log(1.0 - rng.random()):
                current_mse = candidate
                if incremental:
                    parts.update(updated)
                accepted += 1
                if current_mse < best_mse:
                    best_mse = current_mse
                    best = tuple(tuple(row) for row in current)
            else:
                current[cycle][column] = old
        if step % stride == 0 or step == iterations:
            history.append((step, current_mse, best_mse))
    return {"parameters": best, "initial_mse": initial_mse, "best_mse": loss.full(best),
            "final_mse": loss.full(current), "accepted": accepted, "iterations": iterations,
            "seconds": perf_counter() - start_time, "history": history}
