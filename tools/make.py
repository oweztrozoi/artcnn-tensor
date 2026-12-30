#!/usr/bin/env python3
"""make.py ARTCNN [-o OUT.glsl] [--size 2048x1152]

Writes a user shader for mpv that runs one of ArtCNN's networks on the tensor cores of an NVIDIA RTX card.
ARTCNN is the authors' own file from https://github.com/Artoriuz/ArtCNN, a shader (GLSL/ArtCNN_C4F32.glsl, GLSL/Experiments/ArtCNN_R4F32_YCbCr.glsl
and their relatives) or a network (ONNX/ArtCNN_R8F64.onnx and its relatives that enlarge luma). Weights, order of passes and licence are taken
from there; number of channels and blocks may be any the file has, channels in steps of 16.
--size: the largest picture the new file accepts, which decides how much memory of the card it takes. Needs numpy.
"""
import argparse
import os
import re
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NUMBER = r'[-+]?[0-9][-+.0-9e]*'


class Conv:
    """One convolution: weights w [output][input][column][row], bias, act(ivation), what it reads (none: the layer before), save (its own
    name) and add (the name of a layer that is added to the result)"""

    def __init__(s, w, bias, act=None, save=None, add=None):
        s.w, s.bias, s.act, s.save, s.add = w, bias, act, save, add


class Network:
    """hook, name, licence, when (the authors' own condition), convs"""


# --- Reading the authors' files ------------------------------------------------------------------------------------------------------

def read(path):
    return (read_onnx if path.endswith('.onnx') else read_glsl)(path)


def read_glsl(path):
    net = Network()
    head, *blocks = re.split(r'(?m)^(?=//!DESC )', open(path, encoding='utf-8').read())
    net.licence, net.convs = head.strip(), []
    for b in blocks:
        keys = re.findall(r'(?m)^//!(\w+) (.*?)\s*$', b)
        one = dict(keys)
        net.hook, net.when = one['HOOK'], one.get('WHEN')
        starts = re.findall(r'\bV4 res(?:ult)?(\d+) = V4\(([^()]*)\);', b)
        if not starts:
            assert 'Depth-To-Space' in one['DESC'] and b is blocks[-1], one['DESC']
            continue
        bias = np.array([[float(x) for x in v.split(',')] for _, v in sorted(starts, key=lambda s: int(s[0]))]).ravel()
        terms = re.findall(rf'\bres(?:ult)?(\d+) \+= ([MV])4\(((?:{NUMBER}(?:, )?)+)\) \* \w*?_(\d+)_(\d+)_(\d+);', b)
        inputs = 4 * (1 + max(int(t[3]) for t in terms))
        assert len(terms) * 16 == len(bias) * inputs * 9, f"{one['DESC']}: {len(terms)} products"
        w = np.full((len(bias), inputs, 3, 3), np.nan)
        for r, kind, v, i, x, y in terms:
            v = np.array([float(a) for a in v.split(',')])
            if kind == 'V':                              # one input channel only
                v = np.concatenate([v, np.zeros(12)])
            w[4 * int(r):4 * int(r) + 4, 4 * int(i):4 * int(i) + 4, int(x), int(y)] = v.reshape(4, 4).T
        assert not np.isnan(w).any(), one['DESC']
        c = Conv(w, bias, 'silu' if re.search(r'\bexp\(', b) else 'relu' if re.search(r'\bmax\(', b) else None, one['SAVE'])
        others = [v for k, v in keys if k == 'BIND' and v != net.hook]
        if net.convs:
            others.remove(net.convs[-1].save)
        else:
            net.name = re.sub(r' \([^()]*\)$', '', one['DESC'])
        assert len(others) < 2, others
        c.add = others[0] if others else None
        net.convs.append(c)
    if net.convs[-1].add:                                # the last convolution reads a sum of two layers: here the one before adds them up
        assert not net.convs[-2].add
        net.convs[-2].add, net.convs[-1].add = net.convs[-1].add, None
    return net


def fields(b):
    """A message of protobuf, the format of ONNX files -> (number, value) of its fields"""
    def varint(i):
        r = s = 0
        while True:
            r |= (b[i] & 127) << s
            s, i = s + 7, i + 1
            if b[i - 1] < 128:
                return r, i
    i = 0
    while i < len(b):
        t, i = varint(i)
        if t & 7 == 0:
            v, i = varint(i)
        else:
            n, i = varint(i) if t & 7 == 2 else ({1: 8, 5: 4}[t & 7], i)
            assert i + n <= len(b)
            v, i = b[i:i + n], i + n
        yield t >> 3, v


def tensor(b):
    dims, name, raw, kind = [], '', None, None
    for n, v in fields(b):
        if n == 1:
            dims.append(v)
        elif n == 2:
            kind = v
        elif n == 8:
            name = v.decode()
        elif n == 9:
            raw = v
    return name, np.frombuffer(raw, '<f4').reshape(dims).astype('f8') if kind == 1 and raw is not None else None


def read_onnx(path):
    net = Network()
    graph = next(v for n, v in fields(open(path, 'rb').read()) if n == 7)
    values = dict(tensor(v) for n, v in fields(graph) if n == 5)
    net.convs, net.hook, net.when = [], 'LUMA', 'OUTPUT.w LUMA.w / 1.3 > OUTPUT.h LUMA.h / 1.3 > *'
    net.name = os.path.basename(path)[:-5].replace('_', ' ')
    net.licence = '\n'.join(('// ' + s).rstrip() for s in open(os.path.join(HERE, '../LICENSE.ArtCNN'), encoding='utf-8').read().strip().split('\n'))
    now, gate, done = None, None, False                  # name of the newest value; the sigmoid of it, if there is one
    for v in (v for n, v in fields(graph) if n == 1):
        f = list(fields(v))
        reads, (made,), kind = [x.decode() for n, x in f if n == 1], [x.decode() for n, x in f if n == 2], next(x for n, x in f if n == 4)
        last = net.convs[-1] if net.convs else None
        assert not done and (last is None or now in reads or kind == b'Clip'), made
        if kind == b'Conv':
            assert last is None or reads[0] == now
            w = values[reads[1]]
            assert w.shape[2:] == (3, 3)
            net.convs.append(Conv(w.transpose(0, 1, 3, 2), values[reads[2]], save=made))
        elif kind == b'Sigmoid':
            gate = made
            continue
        elif kind == b'Mul':                             # x * sigmoid(x)
            assert sorted(reads) == sorted([now, gate]) and not last.act and not last.add
            last.act, last.save = 'silu', made
        elif kind == b'Add':
            assert not last.act and not last.add
            last.add, last.save = next(r for r in reads if r != now), made
        elif kind == b'DepthToSpace':
            assert b'DCR' in v and last.w.shape[0] == 4
        elif kind == b'Clip':
            done = True
        else:
            raise SystemExit(f'{path}: {kind.decode()} is not known here')
        now = made
    assert done
    first = net.convs[0]
    assert first.w.shape[1] == 1
    first.w = np.concatenate([first.w, np.zeros((len(first.w), 3, 3, 3))], 1)
    return net


def plan(net):
    """Puts the results into as few layers as possible: c.at = where it reads, writes, what it adds, whether it adds. Returns their number"""
    convs, channels = net.convs, len(net.convs[0].bias)
    assert channels % 16 == 0 and convs[0].w.shape[1] == 4 and convs[-1].w.shape[:2] in ((4, channels), (12, channels))
    assert len({c.act for c in convs if c.act}) == 1 and not (convs[0].act or convs[-1].act or convs[0].add or convs[-1].add)
    for c in convs[1:-1]:
        assert c.w.shape == (channels, channels, 3, 3) and not (c.add and c.act)
    place, count = {}, 0
    for n, c in enumerate(convs[:-1]):
        needed = {d.save for d in convs[max(n - 1, 0):n]} | {d.add for d in convs[n:]}
        free = min(set(range(8)) - {place[x] for x in needed if x in place})
        place[c.save], count = free, max(count, free + 1)
        # Where a value is made that nobody asks for by its name before the next is made, its place is free again by itself
    for n, c in enumerate(convs):
        c.at = [place[convs[n - 1].save] if n else 0, place.get(c.save, 0), place[c.add] if c.add else 0, int(c.add is not None)]
    # Follow it once: does everybody find what is meant?
    holds = {}
    for n, c in enumerate(convs):
        assert (n == 0 or holds[c.at[0]] == convs[n - 1].save) and (not c.add or holds[c.at[2]] == c.add and c.at[1] != c.at[2]) and (n in (0, len(convs) - 1) or c.at[1] != c.at[0])
        holds[c.at[1]] = c.save
    return count


# --- How the weights lie in memory: as the shaders load them, matrix after matrix (rows are inputs, columns are outputs) -------------

def middle_weights(c):
    N = len(c.bias) // 16
    w = [c.w[q * 16:q * 16 + 16, h * 16:h * 16 + 16, x, y].T for x in range(3) for h in range(N) for y in range(3) for q in range(N)]
    return w + [np.tile(c.bias[q * 16:q * 16 + 16], (16, 1)) for q in range(N)]


def winograd_weights(c):
    """Taken apart into the 16 frequencies of F(2x2, 3x3), in 64 bits"""
    G = np.array([[1, 0, 0], [.5, .5, .5], [.5, -.5, .5], [0, 0, 1]])
    w = np.einsum('ix,jy,ocxy->ijoc', G, G, c.w).reshape(16, 64, 64)
    return [w[f, q * 16:q * 16 + 16, h * 16:h * 16 + 16].T for f in range(16) for h in range(4) for q in range(4)] + [c.bias]


def first_weights(c):
    w, N = [], len(c.bias) // 16
    for s in range(2):
        for y in range(3):
            for q in range(N):
                m = np.zeros((16, 16))
                for x in range(3):
                    m[(x + s) * 4:(x + s) * 4 + 4] = c.w[q * 16:q * 16 + 16, :, x, y].T
                w.append(m)
    return w + [np.tile(c.bias[q * 16:q * 16 + 16], (16, 1)) for q in range(N)]


def last_weights(c):
    """Four pixels come out for one: number s has its colours in columns 4 (s & 1) .. of matrix s / 2"""
    colours, N = len(c.bias) // 4, c.w.shape[1] // 16
    w, b = np.zeros((2, 8) + c.w.shape[1:]), np.zeros((2, 8))
    for s in range(4):
        for k in range(colours):
            w[s >> 1, (s & 1) * 4 + k], b[s >> 1, (s & 1) * 4 + k] = c.w[s * colours + k], c.bias[s * colours + k]
    return [w[t, :, h * 16:h * 16 + 16, x, y].T for x in range(3) for h in range(N) for y in range(3) for t in range(2)] + [np.tile(b[t], (16, 1)) for t in range(2)]


def halves(blocks):
    """Rounded once, from 64 bits to 16"""
    return np.concatenate([np.ascontiguousarray(b, '<f2').ravel() for b in blocks]).tobytes()


# --- The shaders ---------------------------------------------------------------------------------------------------------------------

def unroll(t):
    """EACH(i, n) statement -> the statement n times, and small arrays of a function -> single variables, wherever a template asks for it with
    //UNROLL in its first lines. The driver does the first by itself, but leaves arrays that live across a loop in slow memory."""
    if '//UNROLL\n' not in t:
        return t
    t = t.replace('//UNROLL\n', '')

    def end(i):                                          # of the statement that begins at i
        depth = 0
        while True:
            depth += {'{': 1, '(': 1, '}': -1, ')': -1}.get(t[i], 0)
            i += 1
            if not depth and (t[i - 1] == '}' or t[i - 1] == ';'):
                return i
    while m := list(re.finditer(r'\bEACH\((\w+), (\d+)\)\s*', t)):
        m = m[-1]                                        # the last one has no other inside
        e = end(m.end())
        t = t[:m.start()] + '{ ' + ' '.join(re.sub(rf'\b{m[1]}\b', str(i), t[m.end():e]) for i in range(int(m[2]))) + ' }' + t[e:]
    t = re.sub(r'\[([\d+* %]+)\]', lambda m: f'[{eval(m[1])}]', t)
    names = set()

    def split(m):
        out = []
        for name, sizes in re.findall(r'(\w+)((?:\[\d+\])*)', m[2]):
            all_ = ['']
            for n in re.findall(r'\d+', sizes):
                all_ = [a + f'_{i}' for a in all_ for i in range(int(n))]
            names.update({name} if sizes else ())
            out += [name + a for a in all_]
        return f'{m[1]} {", ".join(out)};'
    t = re.sub(r'(?m)(?<!shared )\b(uint|uvec2|F4|MA|MB|MC) ((?:\w+(?:\[\d+\])*, )*\w+(?:\[\d+\])+(?:, \w+(?:\[\d+\])*)*);', split, t)
    return re.sub(r'\b(\w+)((?:\[\d+\])+)', lambda m: m[1] + re.sub(r'\[(\d+)\]', r'_\1', m[2]) if m[1] in names else m[0], t)


def template(name, **values):
    def text(n):
        return open(os.path.join(HERE, 'templates', n + '.glsl'), encoding='utf-8').read()
    t = text(name).replace('@COMMON@', text('common').strip())
    for k, v in values.items():
        t = t.replace('@' + k + '@', str(v))
    assert not re.search('@[A-Z]+[0-9]*@', t), re.findall('.*@.*', t)
    return unroll(t).strip() + '\n'


def tiles(across, down, p=8):
    """A group of warps, so many beside and below each other, of which each calculates 16 x p pixels"""
    return dict(ACROSS=16 * across, DOWN=p * down, THREADS=32 * across * down, WARPS=across * down, P=p, P2=p + 2)


CHANGED = '''all of the code. The passes calculate with cooperative matrices (GL_KHR_cooperative_matrix), that is on the tensor cores; the
// weights are at the beginning of the file as a block of numbers, the layers lie in one buffer instead of textures, and a picture that is
// exactly the same as the one before is not calculated again.'''


def build(path, size, direct=False):
    net = read(path)
    layers = plan(net)
    first, *middle, last = net.convs
    C = len(first.bias)
    N, hook = C // 16, net.hook
    act = {'silu': 'x / (F(1.0) + exp(-x))', 'relu': 'max(x, F(0.0))'}[next(c.act for c in net.convs if c.act)]
    winograd = C == 64 and not direct
    element, per = 'uvec2', C // 4
    parts = [halves(first_weights(first))] + [halves((winograd_weights if winograd else middle_weights)(c)) for c in middle] + [halves(last_weights(last))]
    starts = np.cumsum([0] + [len(p) // 16 for p in parts])
    texels = (size[0] + 2) * (size[1] + 2)
    fits = f'{hook}.w 31 > {hook}.h 7 > * {hook}.w 2 + {hook}.h 2 + * {texels} > ! *' + (f' {net.when} *' if net.when else '')
    common = dict(HOOK=hook, WHEN=fits, NAME=net.name, C=C, N=N, U=per, H=per // N, ELEMENT=element, LAYERS=layers,
                  INPUT={'NATIVE': 'texelFetch(NATIVE_raw, p, 0).rgb', 'LUMA': 'vec3(texelFetch(LUMA_raw, p, 0).x, 0.0, 0.0)'}[hook])
    out = [template('head', LICENCE=net.licence, SOURCE=os.path.basename(path), CHANGED=CHANGED, SIZE='%dx%d' % size, TEXELS=texels, WEIGHTS=starts[-1],
                    ELEMENTS=layers * texels * per, HEX=b''.join(parts).hex(), MB=round(texels * (layers * C * 2 + 8) / 1e6), **common),
           template('picture', **common),
           template('first', OWN=starts[1], DOWN=8 if C <= 64 else 4, P=4 if C <= 64 else 2, P2=6 if C <= 64 else 4, **common),
           template('borders', **common)]
    for n, c in enumerate(middle):
        values = dict(PASS=n, STEP=n + 2, PASSES=len(middle), TABLE=', '.join('uvec4(%d, %d, %d, %d)' % tuple(d.at) for d in middle), WHAT={'silu': 'SiLU', 'relu': 'ReLU'}.get(c.act, 'sum' if c.add else 'plain'),
                      ACT=act, START=starts[1], OWN=len(parts[1]) // 16, **common)
        if C <= 32:
            out.append(template('middle', **tiles(4, 1), **values))
        elif winograd:
            out.append(template('middle_winograd', DOWN=216, **values))
        else:
            out.append(template('middle_large', **tiles(4, 1, 4), SECTIONS=3 * N, PART=3 * N * 32, **values))
    out.append(template('last', ACROSS=64, DOWN=32, THREADS=128, WARPS=4, FROM=last.at[0], START=starts[-2], OWN=len(parts[-1]) // 16,
                        RESULT={12: 'vec4(v.rgb, 1.0)', 4: 'vec4(v.r, 0.0, 0.0, 1.0)'}[len(last.bias)], **common))
    return '\n'.join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('source')
    p.add_argument('-o', '--out')
    p.add_argument('--size', default='2048x1152', type=lambda s: tuple(int(x) for x in s.split('x')))
    p.add_argument('--direct', action='store_true', help='64 channels: without the shorter way to multiply (Winograd)')
    a = p.parse_args()
    out = a.out or re.sub(r'\.\w+$', '', os.path.basename(a.source)) + '_tensor.glsl'
    text = build(a.source, a.size, a.direct)
    with open(out, 'w', encoding='utf-8') as f:
        f.write(text)
    print(f'{out}: {len(text) // 1000} kB')


if __name__ == '__main__':
    sys.exit(main())
