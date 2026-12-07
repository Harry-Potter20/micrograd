"""Task 4 toolkit: gradient checks for transformer ops, pitfall demos, and PyTorch reference checks.

Prepared before the recording session. Builds on task3_tools.py (Task 3).
"""
import numpy as np

import task3_tools as t3

D, T, H = 8, 5, 16                      # model width, sequence length, MLP hidden width
SHAPES = dict(Wq=(D, D), Wk=(D, D), Wv=(D, D), W1=(D, H), W2=(H, D))


def _block(x, Wq, Wk, Wv, W1, W2):
    from transformer import block
    return block(x, dict(Wq=Wq, Wk=Wk, Wv=Wv, W1=W1, W2=W2))


def _attention(x, Wq, Wk, Wv):
    from transformer import attention
    return attention(x, Wq, Wk, Wv)


# Inputs are random normals: relu is never evaluated exactly at 0, and no row is constant,
# so layer norm's variance is never zero.
CASES = {
    "transpose (5,3)":   (lambda a: a.T, [(5, 3)]),
    "relu (3,4)":        (lambda a: a.relu(), [(3, 4)]),
    "softmax (4,6)":     (lambda a: a.softmax(), [(4, 6)]),
    "layernorm (4,6)":   (lambda a: a.layernorm(), [(4, 6)]),
    "attention":         (_attention, [(T, D), (D, D), (D, D), (D, D)]),
    "block":             (_block, [(T, D)] + list(SHAPES.values())),
}


def weighted_grad_check(build, shapes, h=1e-5, seed=0):
    """Like Task 3's check, but reduces the output with random weights instead of a plain sum.

    h = 1e-5 rather than 1e-6: the block is a deep composition, so round-off error takes over
    at a larger step than for a single op (the trade-off from Task 1's h sweep).
    """
    from tensor import Tensor
    rng = np.random.default_rng(seed)
    arrays = [rng.standard_normal(s) for s in shapes]
    w = rng.standard_normal(np.shape(build(*[Tensor(a) for a in arrays]).data))
    loss = lambda ts: (build(*ts) * Tensor(w)).sum()
    ts = [Tensor(a.copy()) for a in arrays]
    loss(ts).backward()
    worst = 0.0
    for k, (t, a) in enumerate(zip(ts, arrays)):
        num = np.zeros_like(a)
        for idx in np.ndindex(a.shape):
            for sign in (1, -1):
                shifted = [x.copy() for x in arrays]
                shifted[k][idx] += sign * h
                num[idx] += sign * loss([Tensor(x) for x in shifted]).data / (2 * h)
        worst = max(worst, t3.rel_error(t.grad, num))
    return worst


def sum_check_table():
    """The new ops through Task 3's harness, which reduces each output with a plain sum."""
    return t3.grad_table(CASES)


def op_table(tol=1e-6):
    """Element-wise gradient checks with a random-weight reduction, for every new op and the block."""
    ok = True
    for name, (f, shapes) in CASES.items():
        e = weighted_grad_check(f, shapes)
        ok &= e < tol
        print(f"{name:20s} {e:.2e}  {'PASS' if e < tol else 'FAIL'}")
    return ok


def kink_demo(h=1e-6):
    """relu exactly at 0: the derivative is undefined, so a gradient check there is meaningless."""
    from tensor import Tensor
    x = Tensor([0.0])
    x.relu().sum().backward()
    numerical = (max(0.0, h) - max(0.0, -h)) / (2 * h)
    print(f"relu at 0: analytic {x.grad[0]}  numerical {numerical}")


def softmax_probe():
    """Large logits: the textbook formula overflows, the max-shifted one does not."""
    from tensor import Tensor
    z = np.array([[1000.0, 1001.0, 1002.0]])
    with np.errstate(over="ignore", invalid="ignore"):
        naive = np.exp(z) / np.exp(z).sum(axis=-1, keepdims=True)
    print("textbook:   ", naive.round(4))
    print("max-shifted:", Tensor(z).softmax().data.round(4))


def layernorm_pitfall():
    """Gradient check of layer norm if the mean and std are treated as constants in backward."""
    from tensor import Tensor

    def frozen_stats(t, eps=1e-5):
        mu = t.data.mean(axis=-1, keepdims=True)
        sigma = np.sqrt(t.data.var(axis=-1, keepdims=True) + eps)
        return t.op((t.data - mu) / sigma, (t,), (lambda g: g / sigma,))

    e = weighted_grad_check(frozen_stats, [(4, 6)])
    print(f"layer norm, mean and std frozen in backward: rel err {e:.1e}  {'PASS' if e < 1e-6 else 'FAIL'}")


def scale_demo(d=64, seed=0):
    """Why attention divides by sqrt(d): without it, dot products grow with d and softmax saturates."""
    from tensor import Tensor
    rng = np.random.default_rng(seed)
    q, k = rng.standard_normal((T, d)), rng.standard_normal((T, d))
    for name, c in [("unscaled", 1.0), ("scaled by 1/sqrt(d)", 1 / np.sqrt(d))]:
        p = Tensor(q @ k.T * c).softmax().data
        print(f"{name:20s} score std {np.std(q @ k.T * c):5.2f}   largest weight per row {p.max(axis=-1).mean():.2f}")


def pitfalls():
    """Each design choice, shown failing without it."""
    print("1. relu at its kink"); kink_demo()
    print("\n2. softmax at large logits"); softmax_probe()
    print("\n3. layer norm backward"); layernorm_pitfall()
    print("\n4. attention scale, head width 64"); scale_demo()


# ---------- PyTorch reference ----------

def torch_check(seed=0, tol=1e-9):
    """Same inputs and weights in float64: compare forward outputs and every gradient with PyTorch."""
    import torch
    import torch.nn.functional as F
    from tensor import Tensor
    from transformer import attention, block

    rng = np.random.default_rng(seed)
    arrays = {"x": rng.standard_normal((T, D))}
    arrays.update({k: rng.standard_normal(s) * 0.3 for k, s in SHAPES.items()})
    upstream = rng.standard_normal((T, D))           # random upstream gradient, so no term cancels

    def ours(fn, names):
        ts = {n: Tensor(arrays[n].copy()) for n in names}
        out = fn(ts)
        (out * Tensor(upstream)).sum().backward()
        return out.data, {n: ts[n].grad for n in names}

    def theirs(fn, names):
        ts = {n: torch.tensor(arrays[n], dtype=torch.float64, requires_grad=True) for n in names}
        out = fn(ts)
        (out * torch.tensor(upstream)).sum().backward()
        return out.detach().numpy(), {n: ts[n].grad.numpy() for n in names}

    def t_attention(t):
        q, k, v = t["x"] @ t["Wq"], t["x"] @ t["Wk"], t["x"] @ t["Wv"]
        return torch.softmax(q @ k.T / np.sqrt(D), dim=-1) @ v

    def t_block(t):
        ln = lambda z: F.layer_norm(z, (D,), eps=1e-5)
        x = t["x"] + t_attention({**t, "x": ln(t["x"])})
        return x + torch.relu(ln(x) @ t["W1"]) @ t["W2"]

    att = ["x", "Wq", "Wk", "Wv"]
    blk = att + ["W1", "W2"]
    rows = {
        "softmax":   (lambda t: t["x"].softmax(), lambda t: torch.softmax(t["x"], dim=-1), ["x"]),
        "layernorm": (lambda t: t["x"].layernorm(), lambda t: F.layer_norm(t["x"], (D,), eps=1e-5), ["x"]),
        "attention": (lambda t: attention(t["x"], t["Wq"], t["Wk"], t["Wv"]), t_attention, att),
        "block":     (lambda t: block(t["x"], {k: t[k] for k in SHAPES}), t_block, blk),
    }
    ok = True
    for name, (f_ours, f_torch, names) in rows.items():
        out_a, g_a = ours(f_ours, names)
        out_b, g_b = theirs(f_torch, names)
        fwd = t3.rel_error(out_a, out_b)
        bwd = max(t3.rel_error(g_a[n], g_b[n]) for n in names)
        good = fwd < tol and bwd < tol
        ok &= good
        print(f"{name:10s} forward {fwd:.1e}   gradients ({len(names)} inputs) {bwd:.1e}   {'PASS' if good else 'FAIL'}")
    return ok


def run_all():
    checks = {"op gradients": op_table(), "pytorch match": torch_check(), "task 3": t3.run_all()}
    for k, v in checks.items():
        print(f"{k:14s} {'PASS' if v else 'FAIL'}")
    return all(checks.values())
