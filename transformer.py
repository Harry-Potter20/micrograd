import numpy as np
from tensor import Tensor


def attention(x, Wq, Wk, Wv, causal=False):
    q, k, v = x@Wq, x@Wk, x@Wv
    scores = q@k.T * Tensor(1/np.sqrt(q.data.shape[-1]))
    if causal:
        T = x.data.shape[0]
        scores = scores + Tensor(np.triu(np.full((T, T), -np.inf), 1))
    return scores.softmax() @ v


def block(x, p):
    x = x + attention(x.layernorm(), p["Wq"], p["Wk"], p["Wv"])
    return x + (x.layernorm() @ p["W1"]).relu() @ p["W2"]


def mha(x, Wq, Wk, Wv, Wo, n):
    B, T , D = x.data.shape
    sp = lambda t: t.reshape(B, T, n, D // n).transpose(0, 2, 1, 3)
    q, k, v = sp(x@Wq), sp(x@Wk), sp(x@Wv)
    mask = Tensor(np.triu(np.full((T, T), -np.inf), 1))
    a = (q@k.T * Tensor((D // n)**-0.5)+mask).softmax()
    return (a@v).transpose(0, 2, 1, 3).reshape(B, T, D)@Wo