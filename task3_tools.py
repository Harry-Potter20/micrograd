"""Task 3 toolkit: tensor gradient checks, equivalence with the scalar engine, benchmark, training.

Prepared before the recording session. Builds on audit_tools.py (Task 1) and task2_tools.py (Task 2).
"""
import time
import random

import numpy as np

from engine import Value
from nn import MLP
import loss as L
import task2_tools as t2


def rel_error(a, b, floor=1e-12):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), floor)))


# ---------- vectorised loss (same formula as Task 2's scalar version) ----------

def bce_with_logits(z, y):
    """Mean stable BCE on a Tensor of logits z against 0/1 labels y (array of the same shape)."""
    x = z.data
    e = np.exp(-np.abs(x))
    loss = (np.maximum(x, 0) - x * y + np.log1p(e)).mean()
    s = np.where(x >= 0, 1, e) / (1 + e)
    return z.op(loss, (z,), (lambda g: g * (s - y) / x.size,))


# ---------- tensor gradient checks ----------

_rng = np.random.default_rng(0)
_Y = (_rng.random((5, 1)) > 0.5).astype(float)

# Shapes chosen to exercise every broadcasting rule: a missing leading axis,
# a size-1 axis in each position, and a full matrix multiply.
CASES = {
    "add (3,4)+(4,)":    (lambda a, b: a + b, [(3, 4), (4,)]),
    "add (3,4)+(1,4)":   (lambda a, b: a + b, [(3, 4), (1, 4)]),
    "mul (3,4)*(3,1)":   (lambda a, b: a * b, [(3, 4), (3, 1)]),
    "mul (3,4)*(3,4)":   (lambda a, b: a * b, [(3, 4), (3, 4)]),
    "matmul (5,3)@(3,2)": (lambda a, b: a @ b, [(5, 3), (3, 2)]),
    "tanh (3,4)":        (lambda a: a.tanh(), [(3, 4)]),
    "layer tanh(XW+b)":  (lambda X, W, b: (X @ W + b).tanh(), [(5, 3), (3, 2), (2,)]),
    "bce (5,1)":         (lambda z: bce_with_logits(z, _Y), [(5, 1)]),
}


def tensor_grad_check(build, shapes, h=1e-6, seed=0):
    """Worst relative error between backward() and central differences, over every element."""
    from tensor import Tensor
    rng = np.random.default_rng(seed)
    arrays = [rng.standard_normal(s) for s in shapes]
    ts = [Tensor(a.copy()) for a in arrays]
    out = build(*ts).sum()
    out.backward()
    worst = 0.0
    for k, (t, a) in enumerate(zip(ts, arrays)):
        num = np.zeros_like(a)
        for idx in np.ndindex(a.shape):
            for sign in (1, -1):
                shifted = [x.copy() for x in arrays]
                shifted[k][idx] += sign * h
                num[idx] += sign * build(*[Tensor(x) for x in shifted]).sum().data / (2 * h)
        worst = max(worst, rel_error(t.grad, num))
    return worst


def grad_table(cases=None, tol=1e-6):
    """Gradient-check every case. Errors are shown per row instead of stopping the table."""
    ok = True
    for name, (f, shapes) in (cases or CASES).items():
        try:
            e = tensor_grad_check(f, shapes)
            status = "PASS" if e < tol else "FAIL"
            print(f"{name:20s} {e:.2e}  {status}")
        except Exception as ex:
            status = "FAIL"
            print(f"{name:20s} {type(ex).__name__}: {ex}")
        ok &= status == "PASS"
    return ok


# ---------- equivalence with the scalar engine ----------

def tensor_params(model):
    """Copy a scalar MLP's weights into (W, b) Tensors: W[i, j] = weight i of neuron j."""
    from tensor import Tensor
    return [(Tensor([[n.w[i].data for n in layer.neurons] for i in range(len(layer.neurons[0].w))]),
             Tensor([n.b.data for n in layer.neurons]))
            for layer in model.layers]


def tensor_forward(params, X):
    """Same architecture as the scalar MLP: tanh hidden layers, linear output."""
    from tensor import Tensor
    h = Tensor(X)
    for i, (W, b) in enumerate(params):
        h = h @ W + b
        if i < len(params) - 1:
            h = h.tanh()
    return h


def equivalence(n=60, sizes=(8, 8, 1), seed=0):
    """Same weights, same data: compare the loss and every gradient between the two engines."""
    X, Y = t2.make_moons(n=n)
    random.seed(seed)
    model = MLP(2, list(sizes), linear_out=True)
    params = tensor_params(model)

    s_loss = sum((L.bce_with_logits(model(x), y) for x, y in zip(X, Y)), Value(0.0)) * (1.0 / n)
    model.zero_grad()
    s_loss.backward()

    t_loss = bce_with_logits(tensor_forward(params, np.array(X)), np.array(Y, float).reshape(-1, 1))
    t_loss.backward()

    worst = 0.0
    for layer, (W, b) in zip(model.layers, params):
        for j, neuron in enumerate(layer.neurons):
            worst = max(worst, rel_error([w.grad for w in neuron.w], W.grad[:, j]))
            worst = max(worst, rel_error(neuron.b.grad, b.grad[j]))
    count = sum(W.data.size + b.data.size for W, b in params)
    print(f"loss: scalar {s_loss.data:.12f}  tensor {float(t_loss.data):.12f}  rel err {rel_error(s_loss.data, t_loss.data):.1e}")
    print(f"gradients: {count} parameters, worst rel err {worst:.1e}")
    return worst


# ---------- speed ----------

def benchmark(sizes=(8, 8, 1), seed=0):
    """Time one forward + backward step: scalar vs tensor at 60 points, tensor at 2,000."""
    def scalar_step(n):
        X, Y = t2.make_moons(n=n); random.seed(seed)
        model = MLP(2, list(sizes), linear_out=True)
        t = time.perf_counter()
        loss = sum((L.bce_with_logits(model(x), y) for x, y in zip(X, Y)), Value(0.0)) * (1.0 / n)
        model.zero_grad(); loss.backward()
        return time.perf_counter() - t

    def tensor_step(n):
        X, Y = t2.make_moons(n=n); random.seed(seed)
        params = tensor_params(MLP(2, list(sizes), linear_out=True))
        best = float("inf")
        for _ in range(5):
            t = time.perf_counter()
            bce_with_logits(tensor_forward(params, np.array(X)), np.array(Y, float).reshape(-1, 1)).backward()
            best = min(best, time.perf_counter() - t)
        return best

    s60, t60, t2000 = scalar_step(60), tensor_step(60), tensor_step(2000)
    print(f"60 points:    scalar {s60*1e3:8.1f} ms   tensor {t60*1e3:6.2f} ms   speed-up {s60/t60:,.0f}x")
    print(f"2,000 points: tensor {t2000*1e3:6.2f} ms")
    return s60 / t60


# ---------- training at a scale the scalar engine can't reach ----------

def train_tensor(n=1000, sizes=(16, 16, 1), steps=300, lr=0.5, seed=0):
    """Train the tensor MLP on a larger moons set. Returns params, X, Y."""
    X, Y = t2.make_moons(n=n, seed=seed)
    Xa, Ya = np.array(X), np.array(Y, float).reshape(-1, 1)
    random.seed(seed)
    params = tensor_params(MLP(2, list(sizes), linear_out=True))
    flat = [t for pair in params for t in pair]
    t0 = time.perf_counter()
    for step in range(steps):
        for p in flat:
            p.grad = np.zeros_like(p.data)
        logits = tensor_forward(params, Xa)
        loss = bce_with_logits(logits, Ya)
        loss.backward()
        for p in flat:
            p.data -= lr * p.grad
    acc = float(((logits.data > 0) == (Ya == 1)).mean())
    print(f"{n} points, {steps} steps in {time.perf_counter() - t0:.1f} s: loss {float(loss.data):.4f}, accuracy {acc:.1%}")
    return params, X, Y


def plot_boundary(params, X, Y, path="figures/tensor_boundary.png", res=80):
    import os
    import matplotlib.pyplot as plt
    os.makedirs(os.path.dirname(path), exist_ok=True)
    xs, ys = np.linspace(-1.5, 2.5, res), np.linspace(-1.0, 1.5, res)
    grid = np.array([[x, y] for y in ys for x in xs])
    Z = (tensor_forward(params, grid).data.reshape(res, res) > 0).astype(int)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.contourf(xs, ys, Z, levels=[-0.5, 0.5, 1.5], alpha=0.3)
    Xa = np.array(X)
    ax.scatter(Xa[:, 0], Xa[:, 1], c=Y, s=6, edgecolors="k", linewidths=0.2)
    ax.set_title("tensor MLP decision boundary"); fig.tight_layout(); fig.savefig(path, dpi=120); plt.show()


# ---------- everything at once (for the test suite) ----------

def run_all():
    checks = {
        "tensor grads":  grad_table(),
        "equivalence":   equivalence() < 1e-9,
        "task 2":        t2.run_all(),
    }
    for k, v in checks.items():
        print(f"{k:14s} {'PASS' if v else 'FAIL'}")
    return all(checks.values())
