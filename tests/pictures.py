# pictures.py: the test pictures, made of formulas and noise. write(FILE, NAME, W, H, bits, full, chroma) -> planes as plrun reads them
import sys

import numpy as np


def rgbless(name, W, H):
    "Y, Cb, Cr between 0 and 1"
    y, x = np.mgrid[0:H, 0:W].astype('f8')
    r = np.random.default_rng(1)
    if name == 'soft':                                                   # slopes, thin lines, rings, flat areas, as in drawn pictures
        Y = .5 + .3 * np.sin(x / 17) * np.cos(y / 11)
        Y[(x + 2 * y) % 41 < 2] = .06
        Y[np.hypot(x - W / 2, y - H / 2) % 23 < 1.5] = .9
        Y[H // 3:H // 2, W // 4:W // 3] = .7
        U, V = .5 + .15 * np.sin(x / 23 + y / 31), .5 + .15 * np.cos(x / 29 - y / 19)
    elif name == 'hard':                                                 # single pixels in black and white, stripes, noise
        Y = ((x + y) % 2 < 1) * 1.
        Y[:, W // 3:2 * W // 3] = r.random((H, 2 * W // 3 - W // 3))
        Y[H // 2:, 2 * W // 3:] = (x[H // 2:, 2 * W // 3:] % 5 < 2) * 1.
        U, V = .5 + .45 * np.sign(np.sin(x / 7)), .5 + .45 * np.sign(np.cos(y / 5))
    elif name == 'noise':
        Y, U, V = r.random((3, H, W))
    else:
        raise SystemExit(name + '?')
    return Y, U, V


def planes(name, W, H, bits=8, full=False, chroma=420):
    Y, U, V = rgbless(name, W, H)
    s, top = 1 << (bits - 8), (1 << bits) - 1
    out = [Y * top if full else (16 + 219 * Y) * s]
    for c in (U, V):
        if chroma == 420:
            c = np.pad(c, ((0, H % 2), (0, W % 2)), 'edge')
            c = (c[::2, ::2] + c[1::2, ::2] + c[::2, 1::2] + c[1::2, 1::2]) / 4
        out.append(c * top if full else (16 + 224 * c) * s)
    return b''.join(np.clip(p.round(), 0, top).astype('<u2').tobytes() for p in out)


if __name__ == '__main__':                                               # pictures.py OUT W H BITS lim|full CHROMA NAME...
    f, W, H, bits, full, chroma, *names = sys.argv[1:]
    open(f, 'wb').write(b''.join(planes(n, int(W), int(H), int(bits), full == 'full', int(chroma)) for n in names))
