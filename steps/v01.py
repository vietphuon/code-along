"""Video 1, micrograd: 19 code-along steps from build-along 01-micrograd step02 to step05.

Times come from those files and from the chapter transcripts. Reference code is Andrej Karpathy's (MIT).
The step ids a1 ... d5 are keys in the owner's saved code (db codealong/code): do not rename them.
"""
from ca_lib import Video, cut

V = Video(n=1, vid='VMj-3S1tku0', title='micrograd', folder='01-micrograd')
V.part('A', 'The Value object', 'step02_value.py', '0:19:10')
V.part('B', 'Backprop by hand', 'step03_manual_backprop.py', '0:32:11')
V.part('C', 'A neuron with tanh', 'step04_neuron_manual.py', '0:52:52')
V.part('D', 'Autograd: a _backward for each operation', 'step05_autograd.py', '1:09:03')

# ---------- Reference code, as in build-along 01-micrograd ----------
INIT = '''class Value:

    def __init__(self, data, _children=(), _op='', label=''):
        self.data = data
        self.grad = 0.0
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __repr__(self):
        return f"Value(data={self.data})"
'''
ADD = '''
    def __add__(self, other):
        out = Value(self.data + other.data, (self, other), '+')
        return out
'''
MUL = '''
    def __mul__(self, other):
        out = Value(self.data * other.data, (self, other), '*')
        return out
'''
TANH = '''
    def tanh(self):
        x = self.data
        t = (math.exp(2*x) - 1)/(math.exp(2*x) + 1)
        out = Value(t, (self, ), 'tanh')
        return out
'''
VALUE_A = INIT + ADD + MUL
VALUE_C = 'import math\n\n' + INIT + ADD + MUL + TANH

EXPR = '''a = Value(2.0, label='a')
b = Value(-3.0, label='b')
c = Value(10.0, label='c')
e = a*b; e.label = 'e'
d = e + c; d.label = 'd'
f = Value(-2.0, label='f')
L = d * f; L.label = 'L'
'''
NEURON_IN = '''# inputs x1, x2
x1 = Value(2.0, label='x1')
x2 = Value(0.0, label='x2')
# weights w1, w2
w1 = Value(-3.0, label='w1')
w2 = Value(1.0, label='w2')
# bias of the neuron
b = Value(6.8813735870195432, label='b')
'''
NEURON_N = '''x1w1 = x1*w1; x1w1.label = 'x1*w1'
x2w2 = x2*w2; x2w2.label = 'x2*w2'
x1w1x2w2 = x1w1 + x2w2; x1w1x2w2.label = 'x1*w1 + x2*w2'
n = x1w1x2w2 + b; n.label = 'n'
'''

# Step 05: every operation gets its _backward
INIT5 = '''import math

class Value:

    def __init__(self, data, _children=(), _op='', label=''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __repr__(self):
        return f"Value(data={self.data})"
'''
ADD5 = '''
    def __add__(self, other):
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward

        return out
'''
MUL5 = '''
    def __mul__(self, other):
        out = Value(self.data * other.data, (self, other), '*')

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward

        return out
'''
TANH5 = '''
    def tanh(self):
        x = self.data
        t = (math.exp(2*x) - 1)/(math.exp(2*x) + 1)
        out = Value(t, (self, ), 'tanh')

        def _backward():
            self.grad += (1 - t**2) * out.grad
        out._backward = _backward

        return out
'''
BACK5 = '''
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
'''
FULL5 = INIT5 + ADD5 + MUL5 + TANH5 + BACK5

# Hidden checks for part D: the neuron from the video, with backward()
NEURON_CHECK = '''
def _neuron():
    x1, x2, w1, w2 = Value(2.0), Value(0.0), Value(-3.0), Value(1.0)
    b = Value(6.8813735870195432)
    o = (x1*w1 + x2*w2 + b).tanh()
    o.backward()
    return x1, x2, w1, w2, o
'''

# ---------- Part A: the Value object ----------
A1_ANS = '''        self.data = data
        self.grad = 0.0
        self._prev = set(_children)
        self._op = _op'''
V.step(kind='here', id='a1', part='A', at='0:19:33', title='__init__: keep the number and its graph',
  say='Fill in <code>__init__</code>. Keep the number in <code>self.data</code>. Start <code>self.grad</code> at 0.0. Keep the children as a set in <code>self._prev</code>. Keep the operation in <code>self._op</code>.',
  box=cut(INIT, A1_ANS, '        # your code: data, grad, _prev and _op'),
  blanks=[('        # your code: data, grad, _prev and _op', A1_ANS)],
  hint='Write four assignments, one for each attribute. <code>set(...)</code> turns the tuple <code>_children</code> into a set.',
  holes='''        self.data = ____
        self.grad = ____
        self._prev = ____(_children)
        self._op = ____''',
  checks='''
_chk('Value(2.0).data is 2.0', lambda: Value(2.0).data == 2.0)
_chk('Value(2.0).grad starts at 0.0', lambda: Value(2.0).grad == 0.0)
def _t():
    a, b = Value(1.0), Value(2.0)
    return a, b, Value(3.0, (a, b), '+')
_chk('_prev is the set of the children (empty by default)', lambda: Value(2.0)._prev == set() and (lambda a, b, v: v._prev == {a, b})(*_t()))
_chk("_op keeps '' by default and '+' when passed", lambda: Value(2.0)._op == '' and _t()[2]._op == '+')
''')

A2_ANS = "        out = Value(self.data + other.data, (self, other), '+')"
V.step(kind='here', id='a2', part='A', at='0:20:39', title='__add__: a + b makes a new Value',
  say='Write the line that makes <code>out</code>. It is a Value whose data is the sum of the two numbers, with children <code>(self, other)</code> and operation <code>\'+\'</code>.',
  box=cut(INIT + ADD, A2_ANS, '        # your code: out'),
  blanks=[('        # your code: out', A2_ANS)],
  hint='<code>a + b</code> calls <code>a.__add__(b)</code>, so <code>self</code> is a and <code>other</code> is b. Read each number from <code>.data</code>.',
  holes="        out = Value(____ + ____, (____, ____), '+')",
  checks='''
def _t():
    a, b = Value(2.0), Value(-3.0)
    return a, b, a + b
_chk('Value(2.0) + Value(-3.0) has data -1.0', lambda: _t()[2].data == -1.0)
_chk('its children are the two inputs', lambda: (lambda a, b, o: o._prev == {a, b})(*_t()))
_chk("its op is '+'", lambda: _t()[2]._op == '+')
''')

A3_ANS = "        out = Value(self.data * other.data, (self, other), '*')"
V.step(kind='here', id='a3', part='A', at='0:21:21', title='__mul__: a * b works the same way',
  say='Write the line that makes <code>out</code> for multiply. It is the same as <code>__add__</code>, with the product and the operation <code>\'*\'</code>.',
  box=cut(INIT + ADD + MUL, A3_ANS, '        # your code: out'),
  blanks=[('        # your code: out', A3_ANS)],
  hint='Copy the shape of the <code>__add__</code> line above. Change two things.',
  holes="        out = Value(____ * ____, (self, other), ____)",
  checks='''
def _t():
    a, b = Value(2.0), Value(-3.0)
    return a, b, a * b
_chk('Value(2.0) * Value(-3.0) has data -6.0', lambda: _t()[2].data == -6.0)
_chk('its children are the two inputs', lambda: (lambda a, b, o: o._prev == {a, b})(*_t()))
_chk("its op is '*'", lambda: _t()[2]._op == '*')
''')

A4_ANS = '''e = a*b; e.label = 'e'
d = e + c; d.label = 'd'
L = d * f; L.label = 'L\''''
A4_BOX = '''a = Value(2.0, label='a')
b = Value(-3.0, label='b')
c = Value(10.0, label='c')
f = Value(-2.0, label='f')
# your code: e, d and L
'''
V.step(kind='here', id='a4', part='A', at='0:28:35', title='Build L = (a*b + c) * f',
  say='Build the expression one operation per line. Call the results <code>e</code> (a times b), <code>d</code> (e plus c) and <code>L</code> (d times f). The labels are only for the printout, so they are optional.',
  given=VALUE_A, box=A4_BOX,
  blanks=[('# your code: e, d and L', A4_ANS)],
  hint='Three lines: <code>e = ...</code>, then <code>d = ...</code>, then <code>L = ...</code>. Each line uses the result of the line before it.',
  holes='''e = ____ * ____
d = ____ + ____
L = ____ * ____''',
  checks='''
_chk('e is -6.0', lambda: e.data == -6.0)
_chk('d is 4.0', lambda: d.data == 4.0)
_chk('L is -8.0', lambda: L.data == -8.0)
_chk('the graph wires e = a*b, d = e+c and L = d*f', lambda: e._prev == {a, b} and d._prev == {e, c} and L._prev == {d, f})
''')

# ---------- Part B: backprop by hand ----------
B1_BOX = '''def lol():

    h = 0.001

    a = Value(2.0, label='a')
    b = Value(-3.0, label='b')
    c = Value(10.0, label='c')
    e = a*b; e.label = 'e'
    d = e + c; d.label = 'd'
    f = Value(-2.0, label='f')
    L = d * f; L.label = 'L'
    L1 = L.data

    a = Value(2.0, label='a')
    b = Value(-3.0, label='b')
    # your code: make b bigger by h
    c = Value(10.0, label='c')
    e = a*b; e.label = 'e'
    d = e + c; d.label = 'd'
    f = Value(-2.0, label='f')
    L = d * f; L.label = 'L'
    L2 = L.data

    # your code: return the slope
'''
V.step(kind='here', id='b1', part='B', at='0:32:45', title='lol(): measure dL/db with a small nudge',
  say='Two copies of the expression run. In the second copy, make <code>b</code> bigger by <code>h</code>. Then return the slope: how much L changed, divided by h. (The video prints it. Here you return it.)',
  given=VALUE_A, box=B1_BOX,
  blanks=[('    # your code: make b bigger by h', '    b.data += h'), ('    # your code: return the slope', '    return (L2 - L1)/h')],
  hint='Change <code>b.data</code>, not b itself. The slope is rise over run: the change in L over the change in b.',
  holes='''    b.data += ____
    return (____ - ____)/____''',
  checks='''
_chk('lol() returns about -4.0, the slope dL/db', lambda: _close(lol(), -4.0, 1e-6))
''')

B2_ANS = '''L.grad = 1.0
f.grad = d.data
d.grad = f.data'''
V.step(kind='here', id='b2', part='B', at='0:34:51', title='Start at L: L = d * f',
  say='Fill in the gradients from the output back. dL/dL is 1. Because L = d * f, dL/dd is f and dL/df is d. Set <code>L.grad</code>, <code>f.grad</code> and <code>d.grad</code> from the <code>.data</code> of the other input.',
  given=VALUE_A + '\n' + EXPR, box='# L = d * f, with d = 4.0 and f = -2.0\n# your code: L.grad, f.grad and d.grad\n',
  blanks=[('# your code: L.grad, f.grad and d.grad', B2_ANS)],
  hint='For a product, the derivative with respect to one input is the other input.',
  holes='''L.grad = ____
f.grad = ____.data
d.grad = ____.data''',
  checks='''
_chk('L.grad is 1.0', lambda: L.grad == 1.0)
_chk('f.grad is 4.0 (the value of d)', lambda: f.grad == 4.0)
_chk('d.grad is -2.0 (the value of f)', lambda: d.grad == -2.0)
''')

B3_ANS = '''c.grad = d.grad
e.grad = d.grad'''
V.step(kind='here', id='b3', part='B', at='0:41:50', title='A plus node: d = e + c',
  say='A plus node passes the gradient through with no change. So <code>c</code> and <code>e</code> get the same gradient as <code>d</code>.',
  given=VALUE_A + '\n' + EXPR + '\n' + B2_ANS, box='# d = e + c\n# your code: c.grad and e.grad\n',
  blanks=[('# your code: c.grad and e.grad', B3_ANS)],
  hint='The local derivative of a plus is 1.0. Chain rule: 1.0 times d.grad.',
  holes='''c.grad = ____
e.grad = ____''',
  checks='''
_chk('c.grad is -2.0', lambda: c.grad == -2.0)
_chk('e.grad is -2.0', lambda: e.grad == -2.0)
''')

B4_ANS = '''a.grad = b.data * e.grad
b.grad = a.data * e.grad'''
V.step(kind='here', id='b4', part='B', at='0:46:58', title='A times node: e = a * b',
  say='For a times node, the local derivative is the other input. Multiply it by <code>e.grad</code> (the chain rule). Set <code>a.grad</code> and <code>b.grad</code>.',
  given=VALUE_A + '\n' + EXPR + '\n' + B2_ANS + '\n' + B3_ANS, box='# e = a * b\n# your code: a.grad and b.grad\n',
  blanks=[('# your code: a.grad and b.grad', B4_ANS)],
  hint='de/da is b. So dL/da = b times dL/de.',
  holes='''a.grad = ____.data * e.grad
b.grad = ____.data * e.grad''',
  checks='''
_chk('a.grad is 6.0', lambda: a.grad == 6.0)
_chk('b.grad is -4.0', lambda: b.grad == -4.0)
''')

B5_ANS = '''a.data += 0.01 * a.grad
b.data += 0.01 * b.grad
c.data += 0.01 * c.grad
f.data += 0.01 * f.grad'''
V.step(kind='here', id='b5', part='B', at='0:51:10', title='One step along the gradient',
  say='Nudge each leaf <code>a</code>, <code>b</code>, <code>c</code> and <code>f</code>: add 0.01 times its gradient to its data. The code below then computes L again, and L goes up.',
  given=VALUE_A + '\n' + EXPR + '\n' + B2_ANS + '\n' + B3_ANS + '\n' + B4_ANS,
  box='# your code: nudge a, b, c and f\n\ne = a * b\nd = e + c\nL = d * f\n',
  blanks=[('# your code: nudge a, b, c and f', B5_ANS)],
  hint='Four lines of the same shape, one for each leaf. Change <code>.data</code>, and use <code>+=</code>.',
  holes='''a.data += 0.01 * ____
b.data += 0.01 * ____
c.data += 0.01 * ____
f.data += 0.01 * ____''',
  checks='''
_chk('L went up from -8.0', lambda: L.data > -8.0)
_chk('L is now -7.286496', lambda: _close(L.data, -7.286496, 1e-9))
''')

# ---------- Part C: a neuron with tanh ----------
V.step(kind='here', id='c1', part='C', at='0:55:31', title='The neuron: n = x1*w1 + x2*w2 + b',
  say='Build the neuron body, one operation per line. Call the results <code>x1w1</code>, <code>x2w2</code>, <code>x1w1x2w2</code> (their sum) and <code>n</code> (that sum plus the bias).',
  given=VALUE_A, box=NEURON_IN + '# your code: x1w1, x2w2, x1w1x2w2 and n\n',
  blanks=[('# your code: x1w1, x2w2, x1w1x2w2 and n', NEURON_N.rstrip('\n'))],
  hint='Multiply each input by its weight. Add the two products. Then add <code>b</code>.',
  holes='''x1w1 = ____ * ____
x2w2 = ____ * ____
x1w1x2w2 = ____ + ____
n = ____ + ____''',
  checks='''
_chk('x1w1 is -6.0', lambda: x1w1.data == -6.0)
_chk('x2w2 is 0.0', lambda: x2w2.data == 0.0)
_chk('x1w1x2w2 is -6.0', lambda: x1w1x2w2.data == -6.0)
_chk('n is 0.8813735870195432', lambda: _close(n.data, 0.8813735870195432, 1e-12))
_chk('the graph wires x1*w1, x2*w2, their sum, and + b', lambda: x1w1._prev == {x1, w1} and x2w2._prev == {x2, w2} and x1w1x2w2._prev == {x1w1, x2w2} and n._prev == {x1w1x2w2, b})
''')

C2_ANS = '''        t = (math.exp(2*x) - 1)/(math.exp(2*x) + 1)
        out = Value(t, (self, ), 'tanh')'''
V.step(kind='here', id='c2', part='C', at='0:58:54', title='tanh as one operation',
  say='Write <code>tanh</code>. Compute t = (e<sup>2x</sup> − 1) / (e<sup>2x</sup> + 1) with <code>math.exp</code>. Then make <code>out</code>: a Value with data t, one child <code>(self, )</code> and operation <code>\'tanh\'</code>.',
  box=cut(VALUE_C, C2_ANS, '        # your code: t and out'),
  blanks=[('        # your code: t and out', C2_ANS)],
  hint='<code>math.exp(2*x)</code> is e<sup>2x</sup>. The child tuple has one item, so it needs a comma.',
  holes='''        t = (math.exp(____) - 1)/(math.exp(____) + 1)
        out = Value(____, (self, ), ____)''',
  checks='''
_chk('Value(0.8813735870195432).tanh() is 0.7071', lambda: _close(Value(0.8813735870195432).tanh().data, 0.7071067811865476, 1e-9))
_chk('tanh(0) is 0 and tanh(-0.5) matches math.tanh(-0.5)', lambda: _close(Value(0.0).tanh().data, 0.0, 1e-9) and _close(Value(-0.5).tanh().data, math.tanh(-0.5), 1e-9))
_chk("its op is 'tanh'", lambda: Value(0.5).tanh()._op == 'tanh')
_chk('its only child is the input', lambda: (lambda v: v.tanh()._prev == {v})(Value(0.5)))
''')

C_GIVEN = VALUE_C + '\n' + NEURON_IN + NEURON_N + "o = n.tanh(); o.label = 'o'\n"
C3_ANS = '''o.grad = 1.0
n.grad = (1 - o.data**2) * o.grad'''
V.step(kind='here', id='c3', part='C', at='1:03:35', title='Back through tanh: o = tanh(n)',
  say='Start at the output: <code>o.grad</code> is 1.0. Because o = tanh(n), do/dn = 1 − o². Set <code>n.grad</code> from <code>o.data</code> and <code>o.grad</code>.',
  given=C_GIVEN, box='# o = n.tanh()\n# your code: o.grad, then n.grad\n',
  blanks=[('# your code: o.grad, then n.grad', C3_ANS)],
  hint='The local derivative of tanh is 1 − o². Chain rule: multiply it by o.grad. The video gets 0.5.',
  holes='''o.grad = ____
n.grad = (1 - ____**2) * ____''',
  checks='''
_chk('o.grad is 1.0', lambda: o.grad == 1.0)
_chk('n.grad is 0.5', lambda: _close(n.grad, 0.5, 1e-9))
''')

C4_ANS = '''x1w1x2w2.grad = n.grad
b.grad = n.grad
x1w1.grad = x1w1x2w2.grad
x2w2.grad = x1w1x2w2.grad'''
V.step(kind='here', id='c4', part='C', at='1:04:28', title='Back through the two plus nodes',
  say='Plus nodes pass the gradient through. The gradient of <code>n</code> goes to <code>x1w1x2w2</code> and <code>b</code>. Then the gradient of <code>x1w1x2w2</code> goes to <code>x1w1</code> and <code>x2w2</code>.',
  given=C_GIVEN + C3_ANS, box='# n = x1w1x2w2 + b\n# x1w1x2w2 = x1w1 + x2w2\n# your code: four gradients\n',
  blanks=[('# your code: four gradients', C4_ANS)],
  hint='Each one is a copy of the gradient one level up. Do n first, then x1w1x2w2.',
  holes='''x1w1x2w2.grad = ____
b.grad = ____
x1w1.grad = ____
x2w2.grad = ____''',
  checks='''
_chk('x1w1x2w2.grad and b.grad are 0.5', lambda: _close(x1w1x2w2.grad, 0.5, 1e-9) and _close(b.grad, 0.5, 1e-9))
_chk('x1w1.grad and x2w2.grad are 0.5', lambda: _close(x1w1.grad, 0.5, 1e-9) and _close(x2w2.grad, 0.5, 1e-9))
''')

C5_ANS = '''x2.grad = w2.data * x2w2.grad
w2.grad = x2.data * x2w2.grad
x1.grad = w1.data * x1w1.grad
w1.grad = x1.data * x1w1.grad'''
V.step(kind='here', id='c5', part='C', at='1:06:20', title='Back through the two times nodes',
  say='For a times node, the local derivative is the other input. Set <code>x2.grad</code>, <code>w2.grad</code>, <code>x1.grad</code> and <code>w1.grad</code>. Each one is the other input times the gradient of the product.',
  given=C_GIVEN + C3_ANS + '\n' + C4_ANS, box='# x2w2 = x2 * w2\n# x1w1 = x1 * w1\n# your code: x2.grad, w2.grad, x1.grad and w1.grad\n',
  blanks=[('# your code: x2.grad, w2.grad, x1.grad and w1.grad', C5_ANS)],
  hint='Same rule as part B, step 4: dL/dx2 = w2 times dL/d(x2w2).',
  holes='''x2.grad = ____.data * x2w2.grad
w2.grad = ____.data * x2w2.grad
x1.grad = ____.data * x1w1.grad
w1.grad = ____.data * x1w1.grad''',
  checks='''
_chk('x1.grad is -1.5', lambda: _close(x1.grad, -1.5, 1e-9))
_chk('w1.grad is 1.0', lambda: _close(w1.grad, 1.0, 1e-9))
_chk('x2.grad is 0.5 and w2.grad is 0.0', lambda: _close(x2.grad, 0.5, 1e-9) and w2.grad == 0.0)
def _w2_check():
    _ns = dict(_g0)
    _ns['x2'] = Value(4.0, label='x2')
    _ns['w2'] = Value(1.0, label='w2')
    _ns['x1'] = Value(2.0, label='x1')
    _ns['w1'] = Value(-3.0, label='w1')
    exec(_src, _ns)
    return _close(_ns['w2'].grad, 2.0, 1e-9)
_chk('w2.grad computes x2.data * x2w2.grad (checked with nonzero x2)', _w2_check)
''')

# ---------- Part D: autograd ----------
D1_ANS = '''            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad'''
V.step(kind='here', id='d1', part='D', at='1:10:47', title="_backward for plus",
  say='Inside <code>__add__</code>, fill in <code>_backward</code>. The local derivative of a plus is 1.0 for both inputs. Multiply it by <code>out.grad</code>. Use <code>+=</code>, so that a node used twice adds up its gradient.',
  box=cut(FULL5, D1_ANS, '            # your code: self.grad and other.grad\n            pass'),
  blanks=[('            # your code: self.grad and other.grad\n            pass', D1_ANS)],
  hint='This is part B, step 3, written once inside the operation. <code>out</code> is the result. self and other are the inputs.',
  holes='''            self.grad += ____ * out.grad
            other.grad += ____ * out.grad''',
  checks=NEURON_CHECK + '''
def _ab():
    a, b = Value(2.0), Value(-3.0)
    (a + b).backward()
    return a.grad, b.grad
def _aa():
    a = Value(3.0)
    (a + a).backward()
    g2 = a.grad
    a = Value(3.0)
    ((a + a) + a).backward()
    return g2, a.grad
_chk('a + b: a.grad and b.grad are 1.0', lambda: _ab() == (1.0, 1.0))
_chk('a + a: a.grad is 2.0, and (a + a) + a: 3.0 (this needs += on both lines)', lambda: _aa() == (2.0, 3.0))
_chk('neuron: x1.grad is -1.5', lambda: _close(_neuron()[0].grad, -1.5, 1e-9))
''')

D2_ANS = '''            self.grad += other.data * out.grad
            other.grad += self.data * out.grad'''
V.step(kind='here', id='d2', part='D', at='1:11:55', title='_backward for times',
  say='Inside <code>__mul__</code>, fill in <code>_backward</code>. The local derivative is the other input. Multiply it by <code>out.grad</code>, and use <code>+=</code>.',
  box=cut(FULL5, D2_ANS, '            # your code: self.grad and other.grad\n            pass'),
  blanks=[('            # your code: self.grad and other.grad\n            pass', D2_ANS)],
  hint='This is part B, step 4, written once inside the operation. self gets other.data, other gets self.data.',
  holes='''            self.grad += ____.data * out.grad
            other.grad += ____.data * out.grad''',
  checks=NEURON_CHECK + '''
def _ab():
    a, b = Value(2.0), Value(-3.0)
    (a * b).backward()
    return a.grad, b.grad
def _aa():
    a = Value(3.0)
    (a * a).backward()
    g2 = a.grad
    a = Value(3.0)
    ((a * a) * a).backward()
    return g2, a.grad
_chk('a * b: a.grad is -3.0 and b.grad is 2.0', lambda: _ab() == (-3.0, 2.0))
_chk('a * a: a.grad is 6.0, and (a * a) * a: 27.0 (this needs += on both lines)', lambda: _aa() == (6.0, 27.0))
_chk('neuron: w1.grad is 1.0', lambda: _close(_neuron()[2].grad, 1.0, 1e-9))
''')

D3_ANS = '            self.grad += (1 - t**2) * out.grad'
V.step(kind='here', id='d3', part='D', at='1:13:17', title='_backward for tanh',
  say='Inside <code>tanh</code>, fill in <code>_backward</code>. The local derivative is 1 − t². Multiply it by <code>out.grad</code>, and use <code>+=</code>.',
  box=cut(FULL5, D3_ANS, '            # your code: self.grad\n            pass'),
  blanks=[('            # your code: self.grad\n            pass', D3_ANS)],
  hint='This is part C, step 3, written once inside the operation. <code>t</code> is already computed above.',
  holes='            self.grad += (1 - ____**2) * ____',
  checks=NEURON_CHECK + '''
def _v():
    v = Value(0.8813735870195432)
    v.tanh().backward()
    return v.grad
def _reuse():
    a = Value(0.8813735870195432)
    (a.tanh() * Value(2.0) + a.tanh()).backward()
    return a.grad
_chk('tanh(0.8814): the input grad is 0.5', lambda: _close(_v(), 0.5, 1e-9))
_chk('reused input with out.grad != 1 accumulates via += and * out.grad', lambda: _close(_reuse(), 1.5, 1e-9))
_chk('neuron: x1.grad is -1.5', lambda: _close(_neuron()[0].grad, -1.5, 1e-9))
''')

D4_ANS = '''            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)'''
V.step(kind='here', id='d4', part='D', at='1:17:32', title='backward(): the topological sort',
  say='Fill in <code>build_topo</code>. Visit each node only once. Visit all its children first, then append the node. Then every node comes after the nodes it depends on.',
  box=cut(FULL5, D4_ANS, '            # your code: visit v once, children first, then append v\n            pass'),
  blanks=[('            # your code: visit v once, children first, then append v\n            pass', D4_ANS)],
  hint='Use the <code>visited</code> set. Call <code>build_topo</code> on each child (recursion). Append <code>v</code> last.',
  holes='''            if v not in ____:
                visited.add(____)
                for child in ____._prev:
                    build_topo(____)
                topo.append(____)''',
  checks=NEURON_CHECK + '''
def _df():
    a, b = Value(-2.0), Value(3.0)
    d = a * b; e = a + b; f = d * e
    f.backward()
    return a.grad, b.grad
_chk('neuron: x1.grad is -1.5 and w1.grad is 1.0', lambda: (lambda r: _close(r[0].grad, -1.5, 1e-9) and _close(r[2].grad, 1.0, 1e-9))(_neuron()))
def _shared():
    a, b = Value(2.0), Value(3.0)
    c = a * b
    f = (c + c) * c
    f.backward()
    return a.grad, b.grad
_chk('f = (a*b) * (a+b): a.grad is -3.0 and b.grad is -8.0', lambda: _df() == (-3.0, -8.0))
_chk('shared internal node c = a*b in (c+c)*c is visited once: (72.0, 48.0)', lambda: _shared() == (72.0, 48.0))
''')

D5_ANS = '''        self.grad = 1.0
        for node in reversed(topo):
            node._backward()'''
V.step(kind='here', id='d5', part='D', at='1:21:21', title='backward(): run every _backward',
  say='After the sort, set the output gradient to 1.0. Then call <code>_backward()</code> on each node, from the last node in <code>topo</code> to the first.',
  box=cut(FULL5, D5_ANS, '        # your code: the output grad, then _backward on each node, last first\n        pass'),
  blanks=[('        # your code: the output grad, then _backward on each node, last first\n        pass', D5_ANS)],
  hint='<code>self</code> is the output. <code>reversed(topo)</code> goes from the output back to the leaves.',
  holes='''        self.grad = ____
        for node in ____(topo):
            node.____()''',
  checks=NEURON_CHECK + '''
_chk('neuron: o.grad is 1.0', lambda: _neuron()[4].grad == 1.0)
_chk('neuron: x1.grad is -1.5', lambda: _close(_neuron()[0].grad, -1.5, 1e-9))
_chk('neuron: x2.grad is 0.5 and w2.grad is 0.0', lambda: (lambda r: _close(r[1].grad, 0.5, 1e-9) and r[3].grad == 0.0)(_neuron()))
''')
