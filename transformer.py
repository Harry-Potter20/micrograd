import numpy as np
from tensor import Tensor

def attention(x, Wq, Wk, Wv):
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    scores = q @ k.T * Tensor(1 / np.sqrt(q.data.shape[-1]))
    return scores.softmax() @ v

def block(x, p):
    x = x + attention(x.layernorm(), p["Wq"], p["Wk"], p["Wv"])
    return x + (x.layernorm() @ p["W1"]).relu() @ p["W2"]