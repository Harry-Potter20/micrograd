#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 03:00:41 2026

@author: user
"""

# %%
import numpy as np, torch, torch.nn.functional as F
from tensor import Tensor
import task3_tools as t3
from transformer import attention

# %%
rng = np.random.default_rng(0)
att = lambda *t: attention(*t, causal=True)
w = Tensor(rng.standard_normal((5, 8)))
print(t3.tensor_grad_check(lambda *t: att(*t) * w, [(5, 8)] + [(8, 8)] * 3, h=1e-5))

# %%
x, W = rng.standard_normal((5, 8)), [rng.standard_normal((8,8)) * 0.3 for _ in range(3)]
Wt = [Tensor(p) for p in W]
x2 = x.copy(); x2[-1] += 10
print("earlier outputs moved by", np.abs(att(Tensor(x2), *Wt).data - att(Tensor(x), *Wt).data)[:-1].max())
xt = Tensor(x); out = att(xt, *Wt)
pick = np.zeros((5, 8)); pick[0] = 1
(out * Tensor(pick)).sum().backward()
print("gradient from pos 0 to later inputs", np.abs(xt.grad[1:]).max())

# %%
up = rng.standard_normal((5, 8))
ts = [Tensor(a.copy()) for a in [x] + W]
out = att(*ts)
(out * Tensor(up)).sum().backward()
tt = [torch.tensor(a, requires_grad=True) for a in [x] + W]
ref = F.scaled_dot_product_attention(tt[0]@tt[1], tt[0]@tt[2], tt[0]@tt[3], is_causal=True)
(ref * torch.tensor(up)).sum().backward()
print(t3.rel_error(out.data, ref.detach().numpy(), max(t3.rel_error(a.grad, b.grad.numpy()) for a, b in zip(ts, tt))))
