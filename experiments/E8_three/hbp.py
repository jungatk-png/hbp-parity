"""Online Hopping BP for HBP_XOR."""
import argparse
import math
from numba import njit
import sys
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUTPUT = Path(sys.executable).parent if getattr(sys, "frozen", False) else ROOT
ETA, ALPHA, MAX_ERR = 0.7, 0.8, 0.01


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def parser(limit):
    p = argparse.ArgumentParser()
    p.add_argument("--max-count", type=positive, default=limit)
    p.add_argument("--seed", type=int)
    p.add_argument("--output", type=Path, default=OUTPUT)
    return p


def dataset(bits, threshold=-1):
    # The last input changes fastest in the original nested loops.
    x = np.array([(threshold, *row) for row in product((0, 1), repeat=bits)], dtype=np.float32)
    # The bias in column zero is not part of the XOR input.
    targets = np.logical_xor.reduce(x[:, 1:], axis=1)
    return x, targets.astype(np.float32)


def reduction(bits, count):
    early, period = (60, 100) if bits == 8 else (70, 150)
    if count < early and count % 10 == 9:
        return 2
    if 60 < count < 500 and count % period == 99:
        return 2
    if count > 500 and count % 300 == 299:
        return 3
    return 1


def sigmoid(net):
    # Evaluate exp in double precision before storing float activations.
    return (1 / (1 + np.exp(-np.clip(net.astype(np.float64), -500, 500)))).astype(np.float32)


@njit(inline="always")
def _activation(value):
    v = min(500.0, max(-500.0, np.float64(value)))
    return np.float32(1.0 / (1.0 + math.exp(-v)))


@njit(cache=not getattr(sys, "frozen", False), nogil=True, fastmath=False)
def _online(x, targets, w1, w2, dw1, dw2, eta, alpha, threshold, total):
    h = np.empty_like(w2)
    h[0] = threshold
    one = np.float32(1)
    for n in range(len(x)):
        for j in range(w1.shape[1]):
            h[j + 1] = np.float32(0)
        for i in range(w1.shape[0]):
            for j in range(w1.shape[1]):
                h[j + 1] += x[n, i] * w1[i, j]
        net = h[0] * w2[0]
        for j in range(1, len(h)):
            h[j] = _activation(h[j])
            net += h[j] * w2[j]
        out = _activation(net)
        diff = targets[n] - out
        total += np.float32(0.5) * diff * diff
        delta = out * (one - out) * diff
        for j in range(len(h)):
            dw2[j] = alpha * dw2[j] + eta * delta * h[j]
            w2[j] += dw2[j]
        # Preserve the original online order: use the updated output weights.
        for j in range(w1.shape[1]):
            v = h[j + 1]
            h[j + 1] = eta * (v * (one - v) * delta * w2[j + 1])
        for i in range(w1.shape[0]):
            for j in range(w1.shape[1]):
                dw1[i, j] = alpha * dw1[i, j] + x[n, i] * h[j + 1]
                w1[i, j] += dw1[i, j]
    return total


class Network:
    def __init__(self, bits, rng, *, hidden=None, threshold=-1, weight=200.0,
                 eta=ETA, alpha=ALPHA, max_err=MAX_ERR, first=2.0, second=3.0,
                 schedule=None):
        self.bits = bits
        hidden = hidden or 2 * bits
        self.threshold, self.weight = threshold, weight
        self.eta, self.alpha, self.max_err = eta, alpha, max_err
        self.factors = {1: 1, 2: first, 3: second}
        self.schedule = bits if schedule is None else schedule
        self.w1 = np.empty((bits + 1, hidden), dtype=np.float32)
        self.w2 = np.empty(hidden + 1, dtype=np.float32)
        self.dw1 = np.zeros_like(self.w1)
        self.dw2 = np.zeros_like(self.w2)
        self.reset_weights(rng)
        # Compile before timing, without consuming samples or random numbers.
        if not _online.signatures:
            empty = np.empty((0, bits + 1), dtype=np.float32)
            _online(empty, np.empty(0, dtype=np.float32), self.w1, self.w2,
                    self.dw1, self.dw2, np.float32(eta), np.float32(alpha),
                    np.float32(threshold), np.float32(0))

    def reset_weights(self, rng):
        for w in (self.w1, self.w2):
            w[:] = rng.integers(10000, size=w.shape) * self.weight / 5000 - self.weight

    def predict(self, x):
        return sigmoid(sigmoid(x @ self.w1) @ self.w2[1:] + self.threshold * self.w2[0])

    def epoch(self, x, targets, cancel=None):
        total = np.float32(0)
        step = 32 if cancel is not None else max(1, len(x))
        for start in range(0, len(x), step):
            if cancel is not None and cancel.is_set():
                return None
            end = start + step
            total = np.float32(_online(x[start:end], targets[start:end],
                                       self.w1, self.w2, self.dw1, self.dw2,
                                       np.float32(self.eta), np.float32(self.alpha),
                                       np.float32(self.threshold), total))
        return float(total)

    def train(self, data, limit):
        for count in range(1, limit + 1):
            error = self.epoch(*data)
            yield count, error
            if error < self.max_err:
                return
            factor = self.factors[reduction(self.schedule, count)]
            if error > 0.3 and factor != 1:
                self.w1 /= factor
                self.w2 /= factor
