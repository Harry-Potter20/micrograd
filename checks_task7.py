# %%
import numpy as np, torch, torch.nn.functional as F 
from tensor import Tensor
from task3_tools import tensor_grad_check as gc, rel_error as err

# %%
rng = np.random.default_rng(0)
idx, y = np.array([[1, 3, 1], [3, 3, 0]]), rng.integers(0, 6, (2, 3))
w = Tensor(rng.standard_normal((2, 3, 4)))
e = [gc(lambda E: E.embed(idx)*w, [(5, 4)]), gc(lambda z: z.cross_entropy(y), [(2, 3, 6)])]
u = Tensor(np.zeros((2, 3, 6))).cross_entropy(y).data
print(e, u, np.log(6))
assert all(v<1e-6 for v in e) and abs(u-np.log(6)) < 1e-12

# %%
E, Z = Tensor(rng.standard_normal((5, 4))), Tensor(rng.standard_normal((2, 3, 6))*1000)
(E.embed(idx)*w).sum().backward()
loss = Z.cross_entropy(y); loss.backward()
Et, Zt = [torch.tensor(t.data, requires_grad=True)for t in (E, Z)]
(F.embedding(torch.tensor(idx), Et)*torch.tensor(w.data)).sum().backward()
ref = F.cross_entropy(Zt.reshape(-1, 6), torch.tensor(y.ravel())); ref.backward()
r = [err(E.grad, Et.grad.numpy()), err(loss.data, ref.item()), err(Z.grad, Zt.grad.numpy())]
print(r)
assert all(v<1e-9 for v in r)