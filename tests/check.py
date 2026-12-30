#!/usr/bin/env python3
# check.py PLRUN ARTCNN.glsl TENSOR.glsl [WxH,WxH..] [BITS:LEVELS,..] [--original]: is the result that of the network?
# Every picture goes through the shader in libplacebo (plrun) and through the network in 32 bits (network.py).
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

import network
import pictures

CACHE = os.environ.get('CACHE')          # a folder for compiled programs, to save time


def shader(plrun, file, stage, name, W, H, bits, levels, runs=1, more=()):
    with tempfile.TemporaryDirectory() as d:
        open(d + '/in', 'wb').write(pictures.planes(name, W, H, bits, levels == 'full'))
        r = subprocess.run([plrun, '-i', d + '/in', '-s', f'{W}x{H}', '-b', str(bits), '-k', stage, '-g', d + '/given', '-r', d + '/out', '-n', str(runs), *(['-f'] if levels == 'full' else []), *more,
                            *(['-C', os.path.join(CACHE, os.path.basename(file) + '.cache')] if CACHE else []), file],
                           capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(r.stdout[-2000:] + r.stderr[-3000:])
        w, h, mul = re.search(r'given (\d+)x(\d+) mul (\S+)', r.stdout).groups()
        given = np.fromfile(d + '/given', 'f4').reshape(int(h), int(w), 4) * np.float32(mul)
        size = re.search(r'run 0: (\d+)x(\d+)', r.stdout).groups()
        return given, np.fromfile(d + '/out', 'f4').reshape(int(size[1]), int(size[0]), 4), re.findall(r'hash (\w+)', r.stdout)


def main():
    original = '--original' in sys.argv
    plrun, source, tensor, *rest = [a for a in sys.argv[1:] if a != '--original']
    sizes = rest[0].split(',') if rest else ['192x96']
    kinds = rest[1].split(',') if len(rest) > 1 else ['8:lim']
    stage = {'NATIVE': 'native', 'LUMA': 'luma'}[network.make.read(source).hook]
    for size in sizes:
        W, H = map(int, size.split('x'))
        for kind in kinds:
            bits, levels = kind.split(':')
            for name in 'soft', 'hard':
                line = f'{size:>9} {bits:>2} bit {levels:4} {name}:'
                right = None
                for what, file in ([('author', source)] if original else []) + [('tensor', tensor)]:
                    given, got, _ = shader(plrun, file, stage, name, W, H, int(bits), levels)
                    if right is None:
                        right = network.run(source, given)[1]
                    if got.shape[:2] != right.shape[:2]:
                        line += f' {what} NOT RUN ({got.shape[1]}x{got.shape[0]})'
                        continue
                    e = np.abs(got[..., :right.shape[2]].astype('f8') - right)
                    edge = max(e[:4].max(), e[-4:].max(), e[:, :4].max(), e[:, -4:].max())
                    psnr = min(-10 * np.log10((e[..., k] ** 2).mean() + 1e-30) for k in range(e.shape[2]))
                    line += f' {what} {psnr:5.1f} dB, largest {e.max() * 255:.2f}/255 (edges {edge * 255:.2f})'
                print(line, flush=True)


if __name__ == '__main__':
    main()
