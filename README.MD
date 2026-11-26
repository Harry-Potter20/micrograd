# Micrograd — Neural Networks: Zero to Hero

A from-scratch implementation of a backpropagation engine and neural network library, built while following [Andrej Karpathy's Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) series.

This is a re-implementation of Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd), written by hand while following the lectures; the design and the original code are his.

No PyTorch. No NumPy. Pure Python.

---

## Project Structure

```
micrograd/
├── engine.py            # The Value class — backpropagation engine
├── nn.py                # Neuron, Layer, MLP
├── loss.py              # Loss functions
├── train.py             # Training loop
├── notebooks/
│   └── demo.ipynb       # Scratch pad
└── tests/
    └── test_engine.py   # Gradient verification tests
```

---

## The Math

### 1. Derivatives

A derivative measures **rate of change at a single point**. It answers:

> "If I nudge input `x` by a tiny amount, how much does output `y` change?"

For `f(x) = x²`, the derivative is `f'(x) = 2x`. At `x=3`, the slope is `6`.

We can approximate it numerically using the **centered difference formula**:

```
f'(x) ≈ (f(x+h) - f(x-h)) / (2h)
```

This is more accurate than the one-sided formula `(f(x+h) - f(x)) / h` because errors on both sides cancel out.

### 2. Differentiation Rules

**Power rule:**
```
f(x) = xⁿ  →  f'(x) = n * x^(n-1)
```

**Addition rule:**
```
f(x) = g(x) + h(x)  →  f'(x) = g'(x) + h'(x)
```

**Product rule:**
```
f(x) = g(x) * h(x)  →  f'(x) = g'(x)*h(x) + g(x)*h'(x)
```

For a constant `w` multiplying a variable:
```
f(x) = w * x  →  f'(x) = w
```

### 3. Partial Derivatives

When a function has multiple inputs, a partial derivative asks:

> "If I nudge **only this one variable** and freeze everything else, how much does the output change?"

For `f(a, b) = a * b + b²`:
- `∂f/∂a = b` — treat `b` as frozen
- `∂f/∂b = a + 2b` — treat `a` as frozen

In our code, `value.grad` stores exactly this: `∂loss/∂value`.

### 4. The Chain Rule

For nested functions `f(g(x))`, the derivative is:

```
d/dx f(g(x)) = f'(g(x)) * g'(x)
```

In plain English: **differentiate the outside, multiply by the derivative of the inside.**

This is the mathematical foundation of backpropagation. At every node in the computation graph:

```
my_grad = local_derivative * gradient_from_above
```

### 5. tanh and Its Derivative

The activation function `tanh` squashes any input to the range `(-1, 1)`:

```
tanh(x) = (e^x - e^-x) / (e^x + e^-x)
```

Its derivative — which we need for backprop — is elegantly expressed using its own output:

```
d/dx tanh(x) = 1 - tanh(x)²
```

### 6. Mean Squared Error Loss

We use `(prediction - target)²` instead of `|prediction - target|` because:
- Squaring penalises large errors more than small ones
- The function is smooth and differentiable everywhere (no kink at zero)

For a batch of predictions:

```
loss = Σ (ypred_i - ytarget_i)²
```

---

## The Computation Graph

Every operation on `Value` objects builds a **Directed Acyclic Graph (DAG)**. Each node stores:
- `data` — its numeric value
- `grad` — `∂loss/∂self`, computed during backprop
- `_prev` — its parent nodes (the edges of the graph)
- `_op` — the operation that created it

For `d = a * b + c`:

```
a ─┐
   ├──► [a*b = -6] ─┐
b ─┘                 ├──► [d = 4]
c ───────────────────┘
```

---

## The Code

### engine.py — The Value Class

```python
class Value:
    def __init__(self, data, _children=(), _op=''):
        self.data = data
        self.grad = 0.0
        self._prev = set(_children)
        self._op = _op
        self._backward = lambda: None

    def __repr__(self):
        return f"Value(data={self.data})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, _children=(self, other), _op='+')

        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, _children=(self, other), _op='*')

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def tanh(self):
        import math
        x = self.data
        t = (math.exp(2*x) - 1) / (math.exp(2*x) + 1)
        out = Value(t, _children=(self,), _op='tanh')

        def _backward():
            self.grad += (1 - t**2) * out.grad

        out._backward = _backward
        return out

    def __sub__(self, other):
        return self + other * Value(-1.0)

    def __pow__(self, exp):
        assert exp == 2, "only supporting square for now"
        return self * self

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def backward(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()
```

**Key design decisions:**

- `grad` starts at `0.0` — no gradient until backprop runs
- `_backward` defaults to `lambda: None` — leaf nodes do nothing when called
- `+=` not `=` in `_backward` — a Value used multiple times accumulates gradients from all paths
- `_backward` is a **closure** — it captures `self`, `other`, and `out` from the enclosing scope and keeps them alive
- `isinstance` check in `__add__` and `__mul__` — allows mixing `Value` with plain Python numbers
- `__radd__` and `__rmul__` — allows `sum()` and other Python builtins to work with `Value`

**Topological sort:**

`build_topo` is a recursive DFS. It appends a node only after all its children are appended. `reversed(topo)` gives output-first order — the correct order for backprop because each node needs its parent's gradient already computed before it can compute its own.

### nn.py — Neuron, Layer, MLP

```python
import random
from engine import Value

class Neuron:
    def __init__(self, nin):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), Value(0.0))
        out = act.tanh()
        return out

    def parameters(self):
        return self.w + [self.b]

    def __repr__(self):
        return f"Neuron(nin={len(self.w)})"


class Layer:
    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]

    def __repr__(self):
        return f"Layer(neurons={self.neurons})"


class MLP:
    def __init__(self, nin, nouts):
        sizes = [nin] + nouts
        self.layers = [Layer(sizes[i], sizes[i+1]) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self):
        return f"MLP(layers={self.layers})"
```

**Key design decisions:**

- Weights initialised with `random.uniform(-1, 1)` — breaks symmetry. If all weights start at zero, every neuron computes the same thing, gets the same gradient, and never diverges.
- `Layer.__call__` unwraps single-element output — so `MLP` with a 1-neuron final layer returns a `Value`, not a list.
- `parameters()` at every level — collects all weights and biases for the gradient zeroing step and the update step.
- `MLP.__call__` passes output of each layer as input to the next — that's the forward pass in 3 lines.

### train.py — The Training Loop

```python
from engine import Value
from nn import MLP

model = MLP(3, [4, 4, 1])

xs = [
    [Value(2.0),  Value(3.0),  Value(-1.0)],
    [Value(3.0),  Value(-1.0), Value(0.5)],
    [Value(0.5),  Value(1.0),  Value(1.0)],
    [Value(1.0),  Value(1.0),  Value(-1.0)],
]
ys = [Value(1.0), Value(-1.0), Value(-1.0), Value(1.0)]

for step in range(20):
    # forward pass
    ypred = [model(x) for x in xs]
    loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))

    # zero gradients
    for p in model.parameters():
        p.grad = 0.0

    # backward pass
    loss.backward()

    # update weights
    for p in model.parameters():
        p.data -= 0.05 * p.grad

    print(f"step {step}: loss = {loss.data:.4f}")
```

**The training loop — four steps every iteration:**

1. **Forward pass** — run all inputs through the network, compute loss
2. **Zero gradients** — reset all `.grad` to `0.0` before backprop. Skipping this accumulates gradients across steps, corrupting every update after the first.
3. **Backward pass** — call `loss.backward()`, which traverses the full graph and populates every `.grad`
4. **Update weights** — nudge every parameter in the direction that reduces loss. `0.05` is the learning rate — how big each step is.

---

## Gradient Verification

We verify our gradients using the centered difference formula:

```python
def grad_check(val, inp):
    h = 0.0001
    original = inp.data

    inp.data = original + h
    fxph = val().data

    inp.data = original - h
    fxmh = val().data

    inp.data = original
    numerical = (fxph - fxmh) / (2 * h)
    return numerical
```

If `abs(analytical_grad - numerical_grad) < 0.001` for every parameter, the backprop implementation is correct.

---

## Results

After 20 training steps with learning rate `0.05`:

```
step 0:  loss = 3.2064
step 5:  loss = 0.0970
step 10: loss = 0.0545
step 19: loss = 0.0306

Predictions vs Targets:
target:  1.0  predicted:  0.9412
target: -1.0  predicted: -0.8947
target: -1.0  predicted: -0.9161
target:  1.0  predicted:  0.9131
```

---

## What's Next — Episode 2: Makemore

Building a character-level language model that learns to generate names. Introduces probability, tensors, and the architecture that leads to GPT.

---

## License

MIT. This project re-implements [karpathy/micrograd](https://github.com/karpathy/micrograd), so it carries Andrej Karpathy's original MIT copyright notice; see [LICENSE](LICENSE).
