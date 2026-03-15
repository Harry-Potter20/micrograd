from engine import Value
from nn import MLP

model = MLP(3, [4, 4, 1])

xs = [
    [Value(2.0),  Value(3.0),  Value(-1.0)],
    [Value(3.0),  Value(-1.0), Value(0.5)],
    [Value(0.5),  Value(1.0),  Value(1.0)],
    [Value(1.0),  Value(1.0),  Value(-1.0)],
]
ys = [Value(1.0), Value(-1.0), Value(-1.0), Value(1.0)]  # targets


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
    
print("\nPredictions vs Targets:")
for x, y in zip(xs, ys):
    pred = model(x)
    print(f"target: {y.data:.1f}  predicted: {pred.data:.4f}")