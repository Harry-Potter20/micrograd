import math

class Value:
    def __init__(self, data, _children=(), _op=''):
        self.data = data
        self.grad = 0.0
        self._prev = tuple(_children)
        self._op = _op
        self._backward = lambda: None  # Function to compute the gradient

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
    
    def __sub__(self, other):
        return self + (other * Value(-1.0))

    def unary(self, value, local_grad, op):
        out = Value(value, (self,), op)
        def _backward():
            self.grad += local_grad * out.grad
        out._backward = _backward
        return out
    
    def __pow__(self, exp):
        assert isinstance(exp, (int, float)), "numeric exponents only"
        if self.data < 0 and exp!= int(exp):
            raise ValueError("negative base with fractional exponent")
        return self.unary(self.data ** exp, exp * self.data **(exp - 1), f'**{exp}')

    def __truediv__(self, other):
        return self * other ** -1

    def log(self):
        return self.unary(math.log(self.data), 1/self.data, 'log')

    def sigmoid(self): 
        e = math.exp(-abs(self.data))
        s = 1/(1+e) if self.data >= 0 else e/(1+e)
        return self.unary(s, s*(1-s), 'sigmoid')
    
    def __radd__(self, other):
        return self + other
    
    def __rmul__(self, other):
        return self * other
    
    def backward(self):
        topo = []
        visited = set()

        stack = [(self, False)]
        while stack:
            node, done = stack.pop()
            if done:
                topo.append(node)
            elif node not in visited:
                visited.add(node)
                stack.append((node, True))
                for child in node._prev:
                    stack.append((child, False))

       

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()

    
    def tanh(self):
    
        x = self.data
        e = math.exp(-2 * abs(x))
        t = math.copysign((1-e)/(1+e), x)
        out = Value(t, _children=(self,), _op='tanh')

        def _backward():
            self.grad += (1 - t**2) * out.grad

        out._backward = _backward
        return out

backprop = Value.backward
