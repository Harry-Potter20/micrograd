import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from engine import Value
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

def test_add():
    a = Value(2.0)
    b = Value(-3.0)

    def forward():
        return a + b

    out = forward()
    out.backward()

    assert abs(a.grad - grad_check(forward, a)) < 0.001, "a.grad wrong"
    assert abs(b.grad - grad_check(forward, b)) < 0.001, "b.grad wrong"
    print("test_add passed")

def test_mul():
    a = Value(2.0)
    b = Value(-3.0)

    def forward():
        return a * b

    out = forward()
    out.backward()

    assert abs(a.grad - grad_check(forward, a)) < 0.001, "a.grad wrong"
    assert abs(b.grad - grad_check(forward, b)) < 0.001, "b.grad wrong"
    print("test_mul passed")

def test_tanh():
    a = Value(2.0)

    def forward():
        return a.tanh()

    out = forward()
    out.backward()

    assert abs(a.grad - grad_check(forward, a)) < 0.001, "a.grad wrong"
    print("test_tanh passed")

import audit_tools as at
import task2_tools as t2
import task3_tools as t3
import task4_tools as t4

def test_audit():
    assert at.run_all()
def test_task2():
    assert t2.run_all()
def test_task3():
    assert t3.run_all()

def test_task4():
    assert t4.run_all()
    
if __name__ == "__main__":
    test_add()
    test_mul()
    test_tanh()
    test_audit()
    test_task2()
    test_task3()
    test_task4()