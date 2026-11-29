import math

def bce_with_logits(z, y):
    x = z.data
    loss = max(x, 0.0) -x * y + math.log1p(math.exp(-abs(x)))
    return z.unary(loss, z.sigmoid().data -y, 'bce')