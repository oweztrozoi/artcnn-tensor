# network.py: the network as its author's file has it, in 32 bits and with nothing but numpy. What the shaders have to come close to.
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
import make


def conv(x, c):
    H, W = x.shape[:2]
    s = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    w, y = c.w.astype('f4'), np.zeros((H, W, len(c.bias)), 'f4') + c.bias.astype('f4')
    for r in range(3):
        for k in range(3):
            y += np.matmul(s[r:r + H, k:k + W], w[:, :, k, r].T)
    return y


ACT = {'silu': lambda x: x / (1 + np.exp(-np.maximum(x, -80))), 'relu': lambda x: np.maximum(x, 0), None: lambda x: x}


def run(source, x):
    "x: [y][x][colour] as the first pass sees it -> the picture of twice the size"
    net = make.read(source)
    make.plan(net)
    hook, convs = net.hook, net.convs
    if hook == 'LUMA':
        x = np.concatenate([x[..., :1], np.zeros(x.shape[:2] + (3,), 'f4')], -1)
    else:
        x = np.concatenate([x[..., :3], np.zeros(x.shape[:2] + (1,), 'f4')], -1)
    made = {}
    for n, c in enumerate(convs):
        x = conv(x, c)
        x = x + made[c.add] if c.add else ACT[c.act](x)
        made[c.save] = x
    H, W, n = x.shape
    out = np.zeros((2 * H, 2 * W, n // 4), 'f4')
    for a in range(2):
        for b in range(2):
            out[a::2, b::2] = np.clip(x[..., (2 * a + b) * (n // 4):][..., :n // 4], 0, 1)
    return hook, out
