import numpy as np
from engine import backprop

def unbroadcast(grad, shape):
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size ==1:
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
        return self.op(self.data @ o.data, (self, o), (lambda g: g @ o.data.T, lambda g: self.data.T @ g))

    def tanh(self):
        t = np.tanh(self.data)
        return self.op(t, (self,), (lambda g: g * (1 - t**2),))

    def sum(self):
        return self.op(self.data.sum(), (self,), (lambda g: g * np.ones_like(self.data),))

    @property
    def T(self): 
        return self.op(self.data.T, (self,), (lambda g: g.T,))

    def relu(self):
        return self.op(np.maximum(self.data, 0), (self,), (lambda g: g * (self.data > 0),))

    def softmax(self):
        e = np.exp(self.data - self.data.max(axis=-1, keepdims=True))
        s = e / e.sum(axis=-1, keepdims=True)
        return self.op(s, (self,), (lambda g: s * (g - (g * s).sum(axis=-1, keepdims=True)),))

    def layernorm(self, eps=1e-5):
        mu = self.data.mean(axis=-1, keepdims=True)
        sigma = np.sqrt(self.data.var(axis=-1, keepdims=True) + eps)
        y = (self.data - mu) / sigma
        return self.op(y, (self,), (lambda g: (g - g.mean(axis=-1, keepdims=True) - y * (g * y).mean(axis=-1, keepdims=True)) / sigma,))
        
        