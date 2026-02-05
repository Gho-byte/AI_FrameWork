import math
import matplotlib.pyplot as plt
import numpy as np

class Value:
    def __init__(self, data, _children=(), _operation='', label=''):
        self.data = data
        self.grad = 0.0
        self._backword = lambda:None
        self._prev = set(_children)
        self._op = _operation
        self.label = label

    def __repr__(self):
        return f'data = ({self.data})'

    def __radd__(self, other):
        return self + other

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other, label=f'{other}')
        out = Value(self.data + other.data, (self, other), '+')
        def backword():
            self.grad += out.grad
            other.grad += out.grad
        out._backword = backword
        return out

    def __neg__(self):
        return self * -1
        

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return self + (-other)

    def __pow__(self, power):
        assert isinstance(power, (int, float))
        out = Value(self.data ** power, (self,), f'**{power}')
        def _backward():
            self.grad = power * (self.data**(power - 1)) * out.grad
        out._backword = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other, label=f'{other}')
        out = Value(self.data * other.data, (self, other), '*')
        def backword():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backword = backword
        return out

    def __rmul__(self, other):
        return self * other

    def tanh(self):
        out = Value((math.exp(2*self.data) - 1)/(math.exp(2*self.data) + 1), (self,))
        def backword():
            self.grad += (1 - (out.data ** 2)) * out.grad
        out._backword = backword
        return out

    def backward(self):
        topo = []
        self.grad = 1.0
        visited = set()
        def build_topo(self):
            if self not in visited:
                visited.add(self)
                for child in self._prev:
                    build_topo(child)
                topo.append(self)
        build_topo(self)
        for node in reversed(topo):
            node._backword()


class Neuron:
    def __init__(self, number_of_inputs):
        self.Ws = [Value(random.uniform(-1, 1)) for _ in range(number_of_inputs)]
        self.b = Value(random.uniform(-1, 1))

    def __repr__(self):
        return f'Ws = {self.Ws}\nb = {self.b}'

    def __call__(self, inputs):
        out = sum((w * inputs for w, inputs in zip(inputs, self.Ws)), start=self.b)
        return out.tanh()

    def parameters(self):
        return self.Ws + [self.b]


class Layer:
    def __init__(self, number_of_inputs, number_of_output_neurons):
        self.layer_neurons = [Neuron(number_of_inputs) for _ in range(number_of_output_neurons)]
    
    def __call__(self, inputs):
        outs = [neuron(inputs) for neuron in self.layer_neurons]
        return outs[0] if len(outs) == 1 else outs

    def __repr__(self):
        return f'this layer neurons are: {self.layer_neurons}'

    def parameters(self):
        return [parameter for neuron in self.layer_neurons for parameter in neuron.parameters()]

class MLP:
    def __init__(self, number_of_inputs, number_of_neurons_forEach_layer):
        size = [number_of_inputs] + number_of_neurons_forEach_layer
        self.layers = [Layer(size[i], size[i+1]) for i in range(len(number_of_neurons_forEach_layer))]
 
    def __call__(self, inputs):
        for layer in self.layers:
            inputs = layer(inputs)
        return inputs

    def __repr__(self):
        return f'the mlp layers: {self.layers}'

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]