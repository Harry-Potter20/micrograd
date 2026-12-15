import numpy as np
from engine import backprop

def rowsum(a):
    return a.sum(axis=-1, keepdims=True)

def rowmean(a):
    return a.mean(axis=-1, keepdims=True)
    
def unbroadcast(grad, shape):
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


        
class Tensor:
    def __init__(self, data, _children=()):
        self.data = np.asarray(data, dtype=float)
        self.grad = np.zeros_like(self.data)
        self._prev = tuple(_children)
        self._backward = lambda: None

    def backward(self):
        backprop(self)

    def op(self, data, parents, grad_fns):
        out = Tensor(data, parents)
        def _backward():
            for p, fn in zip(parents, grad_fns):
                p.grad += unbroadcast(fn(out.grad), p.data.shape)
        out._backward = _backward
        return out

    def __add__(self, o):
        return self.op(self.data + o.data, (self, o), (lambda g: g, lambda g: g))

    def __mul__(self, o):
        return self.op(self.data * o.data, (self, o), (lambda g: g * o.data, lambda g: g * self.data))

    def __matmul__(self, o):
        return self.op(self. data @ o.data, (self, o), (lambda g: g @ o.data.mT, lambda g: self.data.mT @ g))

    def tanh(self):
        t = np.tanh(self.data)
        return self.op(t, (self,), (lambda g: g * (1 - t**2),))

    def sum(self):
        return self.op(self.data.sum(), (self,), (lambda g: g * np.ones_like(self.data),))

    @property
    def T(self):
        return self.op(self.data.mT, (self,), (lambda g: g.mT,))

    def relu(self):
        return self.op(np.maximum(self.data, 0), (self,), (lambda g: g * (self.data > 0),))

    def softmax(self):
        e = np.exp(self.data - self.data.max(axis=-1, keepdims=True))
        s = e / rowsum(e)
        return self.op(s, (self,), (lambda g: s * (g - rowsum(g*s)),))

    def layernorm(self, eps=1e-5):
        x = self.data - rowmean(self.data)
        sigma = np.sqrt(rowmean(x**2) + eps)
        y = x / sigma
        return self.op(y, (self,), (lambda g: (g - rowmean(g) - y * rowmean(g * y)) / sigma,))
    
    
    def reshape(self, *shape):
        return self.op(self.data.reshape(shape), (self,), (lambda g: g.reshape(self.data.shape),))
    
    def transpose(self, *axes):
        return self.op(self.data.transpose(axes), (self,), (lambda g: g.transpose(np.argsort(axes)),))
    
    def embed(self, idx):
        def back(g):
            z = 0*self.data; np.add.at(z, idx, g); return z
        return self.op(self.data[idx], (self,), (back,))
            
    def cross_entropy(self, y):
        z = self.data - self.data.max(axis=-1, keepdims=True)
        logp = z - np.log(rowsum(np.exp(z)))
        hot = np.eye(z.shape[-1])[y]
        return self.op(-(logp*hot).sum()/y.size, (self,), (lambda g: g * (np.exp(logp)-hot)/y.size,))
        

        