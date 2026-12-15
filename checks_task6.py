# %%
import numpy as np, torch, torch.nn.functional as F 
from tensor import Tensor
import task3_tools as t3
from transformer import mha

# %%
rng = np.random.default_rng(0)
w = Tensor(rng.standard_normal((4, 2, 3)))
print(t3.tensor_grad_check(lambda a: a.transpose(2, 0, 1)*w, [(2, 3, 4)], h=1e-5))
w = Tensor(rng.standard_normal((2, 5, 8)))
print(t3.tensor_grad_check(lambda *t: mha(*t, 2)*w, [(2, 5, 8)]+[(8, 8)]*4, h=1e-5))

# %%
ts = [Tensor(rng.standard_normal(s)) for s in [(2, 5, 8)]+[(8, 8)]*4]
out = mha(*ts, 2)
(out*w).sum().backward()
X, Wq, Wk, Wv, Wo = tt = [torch.tensor(t.data, requires_grad=True) for t in ts]
sp = lambda t: t.view(2, 5, 2, 4).transpose(1, 2)
ref = F.scaled_dot_product_attention(sp(X@Wq), sp(X@Wk), sp(X@Wv), is_causal=True)
ref = ref.transpose(1, 2).reshape(2, 5, 8)@Wo
(ref * torch.tensor(w.data)).sum().backward()
print(t3.rel_error(out.data, ref.data.numpy()), max(t3.rel_error(a.grad, b.grad.numpy()) for a, b in zip(ts, tt)))

# %%
x = ts[0].data.copy(); x[0, -1] += 10
d = np.abs(mha(Tensor(x), *ts[1:], 2).data - out.data)
print(d[1].max(), d[0, :-1].max())


