#!/usr/bin/env python3
# repeat.py PLRUN N TENSOR.glsl [WxH,..]: two pictures in turn, N times each: bit for bit the same every time? And then N times the same
# picture without another between, which is not calculated again: is the result still the same?
import collections
import re
import subprocess
import sys
import tempfile

import pictures

plrun, n, shader = sys.argv[1], int(sys.argv[2]), sys.argv[3]
stage = 'native' if '//!HOOK NATIVE' in open(shader, encoding='utf-8').read() else 'luma'
for size in (sys.argv[4] if len(sys.argv) > 4 else '640x384').split(','):
    W, H = map(int, size.split('x'))
    with tempfile.TemporaryDirectory() as d:
        def run(names, times):
            open(d + '/in', 'wb').write(b''.join(pictures.planes(k, W, H) for k in names))
            r = subprocess.run([plrun, '-i', d + '/in', '-s', size, '-k', stage, '-n', str(times), shader], capture_output=True, text=True)
            if r.returncode:
                raise SystemExit(r.stdout[-2000:] + r.stderr[-3000:])
            return re.findall(r'hash (\w+)', r.stdout)
        both = run(['noise', 'soft'], 2 * n)
        same = run(['noise'], n)
    a, b = collections.Counter(both[::2]), collections.Counter(both[1::2])
    print(f'{size}: {n} times each in turn: {len(a)} and {len(b)} different results; the same one {n} times: {len(set(same))}, '
          f'{"equal to the first" if set(same) == set(both[:1]) else "NOT the first"}', *([a.most_common(3), b.most_common(3)] if len(a) + len(b) > 2 else []), flush=True)
