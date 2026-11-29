"""Task 2 toolkit: checks for the new ops and losses, synthetic data, training and plots.

Prepared before the recording session. Builds on audit_tools.py from Task 1.
"""
import math
import random

from engine import Value
from nn import MLP
import audit_tools as at


# ---------- op checks ----------

# Test points sit inside each op's domain: a positive base for the fractional power,
# a positive value for log, and sigmoid deep in its tail as well as near the middle.
NEW_CASES = {
    "pow3":     (lambda v: v[0] ** 3, [1.3]),
    "pow-0.5":  (lambda v: v[0] ** -0.5, [2.0]),
    "div":      (lambda v: v[0] / v[1], [2.0, -3.0]),
    "log":      (lambda v: v[0].log(), [0.7]),
    "sigmoid":  (lambda v: v[0].sigmoid(), [0.7]),
    "sig(-30)": (lambda v: v[0].sigmoid(), [-30.0]),
    "log(sig)": (lambda v: v[0].sigmoid().log(), [-2.0]),
}


def op_table(cases=None, tol=1e-6):
    """Gradient-check each new op at the Task 1 relative-error standard."""
    return at.pass_table(cases or NEW_CASES, tol)


def edge_probe():
    """Undefined inputs should raise a clear error, never return inf or nan silently."""
    at.probe("0 ** -1", lambda: (Value(0.0) ** -1).data)
    at.probe("1 / 0", lambda: (Value(1.0) / Value(0.0)).data)
    at.probe("log(0)", lambda: Value(0.0).log().data)
    at.probe("(-8) ** 0.5", lambda: (Value(-8.0) ** 0.5).data)


# ---------- baseline losses (for comparison only) ----------

def mse(z, y):
    """Squared error on the sigmoid probability."""
    return (z.sigmoid() - y) ** 2


def bce_naive(z, y):
    """Textbook binary cross-entropy on the probability: -(y log p + (1 - y) log(1 - p))."""
    p = z.sigmoid()
    return (p.log() * y + (p * -1 + 1).log() * (1 - y)) * -1


# ---------- loss probes ----------

def saturation_probe(loss_fn):
    """Evaluate a loss at confident logits, right and wrong. A stable loss stays finite."""
    for z, y in [(5.0, 1), (40.0, 1), (40.0, 0), (-800.0, 1)]:
        at.probe(f"z={z:g}, y={y}", lambda: round(loss_fn(Value(z), y).data, 6))


def loss_grad_table(loss_fn, tol=1e-6):
    """Gradient-check a loss with respect to the logit, for both labels."""
    cases = {f"y={y}, z={z:g}": (lambda v, y=y: loss_fn(v[0], y), [z])
             for y in (0, 1) for z in (-3.0, -0.5, 0.5, 3.0)}
    return at.pass_table(cases, tol)


def wrong_confidence_grads(z=-8.0, y=1):
    """Gradient of each loss with respect to the logit when the model is confidently wrong."""
    import loss as L
    for name, f in [("MSE on sigmoid", mse), ("BCE with logits", L.bce_with_logits)]:
        v = Value(z)
        f(v, y).backward()
        print(f"{name:16s} dL/dz = {v.grad:.2e}")


# ---------- data ----------

def make_moons(n=60, noise=0.15, seed=0):
    """Two interleaving half circles, generated in code (synthetic data)."""
    rng = random.Random(seed)
    X, Y = [], []
    for i in range(n):
        t = math.pi * rng.random()
        if i % 2 == 0:
            x, y, label = math.cos(t), math.sin(t), 0
        else:
            x, y, label = 1 - math.cos(t), 0.5 - math.sin(t), 1
        X.append([x + rng.gauss(0, noise), y + rng.gauss(0, noise)])
        Y.append(label)
    return X, Y


# ---------- training ----------

def train(loss_fn, X, Y, steps=60, lr=0.5, seed=0, sizes=(8, 8, 1)):
    """Train a fresh MLP (linear output = logit) with loss_fn(logit, label)."""
    random.seed(seed)
    model = MLP(2, list(sizes), linear_out=True)
    losses, accs = [], []
    for step in range(steps):
        logits = [model(x) for x in X]
        loss = sum((loss_fn(z, y) for z, y in zip(logits, Y)), Value(0.0)) * (1.0 / len(X))
        model.zero_grad()
        loss.backward()
        for p in model.parameters():
            p.data -= lr * p.grad
        acc = sum((z.data > 0) == (y == 1) for z, y in zip(logits, Y)) / len(Y)
        losses.append(loss.data); accs.append(acc)
    print(f"final loss {losses[-1]:.4f}  final accuracy {accs[-1]:.0%}")
    return model, losses, accs


def compare(X, Y):
    """Train the same model with MSE and with stable BCE, plot both, return the BCE model."""
    import loss as L
    print("MSE:", end=" "); _, l1, a1 = train(mse, X, Y)
    print("BCE:", end=" "); model, l2, a2 = train(L.bce_with_logits, X, Y)
    plot_curves({"MSE": (l1, a1), "BCE": (l2, a2)})
    return model


# ---------- plots ----------

def plot_curves(runs, path="figures/loss_curves.png"):
    """runs: {label: (losses, accs)}. Saves and shows loss and accuracy curves."""
    import os
    import matplotlib.pyplot as plt
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    for label, (losses, accs) in runs.items():
        a1.plot(losses, label=label); a2.plot(accs, label=label)
    a1.set_title("training loss"); a1.set_xlabel("step"); a1.legend()
    a2.set_title("training accuracy"); a2.set_xlabel("step"); a2.legend()
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.show()


def plot_boundary(model, X, Y, path="figures/decision_boundary.png", res=30):
    """Decision boundary of a trained model over the data, saved as a PNG."""
    import os
    import matplotlib.pyplot as plt
    os.makedirs(os.path.dirname(path), exist_ok=True)
    xs = [-1.5 + 4.0 * i / (res - 1) for i in range(res)]
    ys = [-1.0 + 2.5 * j / (res - 1) for j in range(res)]
    Z = [[1 if model([x, y]).data > 0 else 0 for x in xs] for y in ys]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.contourf(xs, ys, Z, levels=[-0.5, 0.5, 1.5], alpha=0.3)
    ax.scatter([p[0] for p in X], [p[1] for p in X], c=Y, s=12, edgecolors="k", linewidths=0.3)
    ax.set_title("decision boundary"); fig.tight_layout(); fig.savefig(path, dpi=120); plt.show()


# ---------- everything at once (for the test suite) ----------

def run_all():
    """True only if every Task 2 check and the Task 1 audit pass."""
    from loss import bce_with_logits as bce
    checks = {
        "new ops":       op_table(),
        "bce gradients": loss_grad_table(bce),
        "bce finite":    all(math.isfinite(bce(Value(z), y).data)
                             for z, y in [(40.0, 0), (-800.0, 1), (800.0, 0)]),
        "task 1 audit":  at.run_all(),
    }
    for k, v in checks.items():
        print(f"{k:14s} {'PASS' if v else 'FAIL'}")
    return all(checks.values())
