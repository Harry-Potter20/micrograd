"""Audit toolkit for the scalar autograd engine.

Prepared before the recording session. Works on both the original and the
repaired engine, so every check can be run before and after each fix.
"""
import math
import random

from engine import Value
from nn import MLP

X = [1.0, -2.0, 0.5]  # generic input used by the model-level checks


# ---------- the standard ----------

def rel_error(a, b, floor=1e-8):
    """|a - b| scaled by the larger magnitude, with a floor to avoid 0/0."""
    return abs(a - b) / max(abs(a), abs(b), floor)


def grad_check(build, values, h=1e-6):
    """Worst relative error between backward() and central differences.

    build: function taking a list of Values and returning one output Value.
    """
    inputs = [Value(v) for v in values]
    out = build(inputs)
    for x in inputs:
        x.grad = 0.0
    out.backward()
    worst = 0.0
    for x in inputs:
        orig = x.data
        x.data = orig + h; fp = build(inputs).data
        x.data = orig - h; fm = build(inputs).data
        x.data = orig  # always restore, or later inputs are checked at the wrong point
        worst = max(worst, rel_error(x.grad, (fp - fm) / (2 * h)))
    return worst


def h_sweep(build, values, hs=(1e-1, 1e-3, 1e-5, 1e-7, 1e-9, 1e-11)):
    """Truncation error falls with h, round-off error rises. Print both regimes."""
    for h in hs:
        print(f"h={h:.0e}  err={grad_check(build, values, h=h):.2e}")


CASES = {
    "add":    (lambda v: v[0] + v[1], [2.0, -3.0]),
    "sub":    (lambda v: v[0] - v[1], [2.0, -3.0]),
    "mul":    (lambda v: v[0] * v[1], [2.0, -3.0]),
    "square": (lambda v: v[0] ** 2, [1.3]),
    "tanh":   (lambda v: v[0].tanh(), [0.7]),
    "reuse":  (lambda v: v[0] * v[0] + v[0], [1.5]),
}


def pass_table(cases=CASES, tol=1e-6):
    ok = True
    for name, (f, v) in cases.items():
        e = grad_check(f, v)
        ok &= e < tol
        print(f"{name:7s} {e:.2e}  {'PASS' if e < tol else 'FAIL'}")
    return ok


# ---------- failure probes ----------

def probe(name, fn):
    try:
        print(f"{name:12s} ->", fn())
    except Exception as e:
        print(f"{name:12s} -> {type(e).__name__}: {e}")


def chain_grad(n):
    """y = x added to itself n times; dy/dx should be n + 1."""
    x = Value(1.0); y = x
    for _ in range(n):
        y = y + x
    y.backward()
    return x.grad


def _double_backward():
    a = Value(2.0); out = a * 3
    out.backward(); out.backward()
    return a.grad  # single-pass answer is 3.0


def _bias_grad():
    random.seed(0)
    m = MLP(3, [1])
    m(X).backward()
    return m.layers[0].neurons[0].b.grad


def run_probes():
    probe("tanh(360)", lambda: Value(360.0).tanh().data)
    probe("chain 2000", lambda: chain_grad(2000))
    probe("backward x2", _double_backward)
    probe("bias grad", _bias_grad)


# ---------- repeatability and accumulation ----------

def _zero(params):
    for p in params:
        p.grad = 0.0


def repeatability(runs=20, quiet=False):
    """Same seed, same graph, run many times. Are the gradients bit-identical?"""
    def once():
        random.seed(0)
        m = MLP(3, [16, 16, 1])
        xs = [[random.uniform(-1, 1) for _ in range(3)] for _ in range(20)]
        loss = sum((m(x) - 1.0) ** 2 for x in xs)
        _zero(m.parameters())
        loss.backward()
        return [p.grad for p in m.parameters()]
    rs = [once() for _ in range(runs)]
    same = all(r == rs[0] for r in rs)
    if not quiet:
        print("identical across", runs, "runs:", same)
        print("max diff:", max(abs(a - b) for r in rs for a, b in zip(r, rs[0])))
    return same


def accumulation_check():
    """Needs model.zero_grad(). Shows why the reset is required."""
    random.seed(0)
    m = MLP(3, [4, 1])
    m.zero_grad(); m(X).backward(); g1 = [p.grad for p in m.parameters()]
    m(X).backward();                g2 = [p.grad for p in m.parameters()]
    m.zero_grad(); m(X).backward(); g3 = [p.grad for p in m.parameters()]
    print("no reset doubles:      ", all(abs(b - 2 * a) < 1e-12 for a, b in zip(g1, g2)))
    print("after zero_grad matches:", g1 == g3)


# ---------- parameter usage and whole-model checks ----------

def usage_audit(sizes=(4, 4, 1), quiet=False):
    """After one ordinary pass, any gradient that is exactly 0 is a disconnected parameter.
    Gradient checks cannot catch this: both sides are 0 and they agree."""
    random.seed(0)
    m = MLP(3, list(sizes))
    _zero(m.parameters())
    m(X).backward()
    dead = [(li, ni, 'b' if p is n.b else 'w')
            for li, L in enumerate(m.layers) for ni, n in enumerate(L.neurons)
            for p in n.parameters() if p.grad == 0.0]
    if not quiet:
        print(f"{len(dead)} of {len(m.parameters())} parameters have zero grad:", dead)
    return dead


def mlp_grad_check(sizes=(4, 4, 1), h=1e-6):
    """Gradient check over every parameter of a whole MLP."""
    random.seed(0)
    m = MLP(3, list(sizes))
    _zero(m.parameters())
    m(X).backward()
    worst = 0.0
    for p in m.parameters():
        o = p.data
        p.data = o + h; fp = m(X).data
        p.data = o - h; fm = m(X).data
        p.data = o
        worst = max(worst, rel_error(p.grad, (fp - fm) / (2 * h)))
    print(f"MLP worst rel error: {worst:.2e}")
    return worst


# ---------- independent references (no finite differences of the engine) ----------

def reference_check():
    """Engine gradients vs derivatives worked out by hand and Python's math.tanh."""
    rows = []
    a, b = Value(2.0), Value(-3.0); (a * b).backward()
    rows += [("mul da", a.grad, -3.0), ("mul db", b.grad, 2.0)]
    x = Value(1.3); (x ** 2).backward()
    rows += [("square", x.grad, 2 * 1.3)]
    x = Value(0.7); t = x.tanh(); t.backward()
    rows += [("tanh fwd", t.data, math.tanh(0.7)),
             ("tanh grad", x.grad, 1 - math.tanh(0.7) ** 2)]
    # one neuron: out = tanh(w.x + b) so d/dw_i = (1 - out^2) x_i and d/db = 1 - out^2
    random.seed(0)
    n = MLP(3, [1]).layers[0].neurons[0]
    _zero(n.parameters())
    n(X).backward()
    z = sum(w.data * xi for w, xi in zip(n.w, X)) + n.b.data
    d = 1 - math.tanh(z) ** 2
    rows += [(f"neuron dw{i}", w.grad, d * xi) for i, (w, xi) in enumerate(zip(n.w, X))]
    rows += [("neuron db", n.b.grad, d)]
    for name, got, ref in rows:
        print(f"{name:12s} {rel_error(got, ref):.1e}")
    return max(rel_error(g, r) for _, g, r in rows)


# ---------- everything at once (for the test suite) ----------

def run_all():
    """True only if every check passes. Intended for the repaired engine."""
    checks = {
        "pass table":     pass_table(),
        "tanh(+-1000)":   Value(1000.0).tanh().data == 1.0 and Value(-1000.0).tanh().data == -1.0,
        "chain 10k":      chain_grad(10_000) == 10_001.0,
        "repeatable":     repeatability(quiet=True),
        "all params used": usage_audit(quiet=True) == [],
        "references":     reference_check() < 1e-12,
    }
    for k, v in checks.items():
        print(f"{k:16s} {'PASS' if v else 'FAIL'}")
    return all(checks.values())
