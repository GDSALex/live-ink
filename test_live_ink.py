"""python test_live_ink.py: a made-up scan and a stand-in for the model, no downloads, less than a minute.

A surface grows on all sides, is corrected in one place, is caught half way through a save and shrinks. After each save the pictures
have to be the same, pixel by pixel, as reading that version from nothing, and only what has changed may be read again."""
import json
import os
import shutil
import sys
import tempfile
import types

import numpy as np
import tifffile
import zarr

import live_ink as L

T = tempfile.mkdtemp(prefix='live-ink-')
rng = np.random.default_rng(1)
FAILED = []


def check(name, ok, more=''):
    print(('ok    ' if ok else 'FAIL  ') + name + (f'  ({more})' if more else ''), flush=True)
    ok or FAILED.append(name)


class StandIn:
    """Instead of the network: something that depends on every layer, on their order and on the whole window."""

    def __init__(self, *_):
        self.n = 0

    def __call__(self, stacks, flip):
        self.n += len(stacks)
        x = np.stack([a[::-1] if flip else a for a in stacks]).astype(np.float32)
        return np.clip((x * np.linspace(0, 1, 17)[None, :, None, None]).mean(1) / 128 + x.mean((1, 2, 3))[:, None, None] / 2550, 0, 1)


def save(folder, a, b, c, d, bump=0, half=False, scale=.05):
    os.makedirs(folder, exist_ok=True)
    r, q = np.mgrid[a:b, c:d].astype(np.float32)
    P = dict(z=40 + 20 * r, y=60 + 20 * q, x=64 + 9 * np.sin(r / 9) + 6 * np.cos(q / 7))
    if bump:
        P['x'][(r >= 40) & (r < 46) & (q >= 40) & (q < 46)] += bump
    hole = (r > 30) & (r < 34) & (q > 50) & (q < 55)
    for k, v in P.items():
        tifffile.imwrite(f'{folder}/{k}.new', np.where(hole, -1, v).astype(np.float32)[:-3 if half and k == 'y' else None])
        os.replace(f'{folder}/{k}.new', f'{folder}/{k}.tif')
    json.dump(dict(scale=[scale, scale]), open(f'{folder}/meta.json', 'w'))


def live(surface, name, **k):
    a = types.SimpleNamespace(**{**dict(surface=surface, ct=CT, model='', out=f'{T}/{name}', level=0, surface_level=0, layers='as-is', device='cpu', batch=4, cache=600, threads=4, moved=1., every=0, voxel_um=9., once=True), **k})
    v = L.Live(a)
    v.say = lambda *_: None
    v.pool = __import__('concurrent.futures').futures.ThreadPoolExecutor(4)
    return v


def step(v):
    """One look at the folder and everything there is to read. How many windows were read."""
    n = v.stats['read']
    changed = v.look()
    while v.batch():
        pass
    v.save()
    return changed, v.stats['read'] - n


def same(v, name):
    w = live(v.a.surface, name)
    w.origin = v.surface.origin                                               # the windows have to fall on the same places
    step(w)
    return all(np.array_equal(tifffile.imread(f'{v.a.out}/{k}.tif'), tifffile.imread(f'{w.a.out}/{k}.tif')) for k in ('ink', 'ct')), w.stats['read']


L.Model = StandIn
CT = f'{T}/scan.zarr'
z = zarr.open_group(CT, mode='w', zarr_format=2)
z.create_array('0', shape=(1900, 1900, 128), chunks=(128, 128, 128), dtype='u1')[:] = (full := rng.integers(1, 255, (1900, 1900, 128), np.uint8))
z.create_array('1', shape=(950, 950, 64), chunks=(128, 128, 64), dtype='u1')[:] = full[::2, ::2, ::2]
S = f'{T}/s'

save(S, 20, 75, 25, 80)
v = live(S, 'live')
_, n = step(v)
ok, m = same(v, 'a')
check('first version', ok and n == m, f'{n} windows')
check('nothing new, nothing read', step(v) == (False, 0))

save(S, 10, 80, 20, 85)                                                       # rows and columns appear before the first ones
_, n = step(v)
ok, m = same(v, 'b')
check('grows on all sides: same as from nothing', ok, f'{n} of {m} windows read')
check('what was inside is not read again', n < m, f'{n} of {m}')
check('it has found the shift', v.surface.origin == (-10, -5), str(v.surface.origin))

save(S, 10, 80, 20, 85, bump=4)
_, n = step(v)
ok, m = same(v, 'c')
check('a place is corrected: same as from nothing', ok, f'{n} of {m} windows read')
check('only around the correction', 0 < n <= 16, f'{n} windows')

save(S, 10, 80, 20, 85, bump=4.4)
check('moves of less than a voxel are left alone', step(v)[1] == 0)

save(S, 5, 85, 15, 88, half=True)
check('half a save is not taken', step(v) == (False, 0))
save(S, 5, 85, 15, 88)
_, n = step(v)
check('and the whole one is', same(v, 'd')[0], f'{n} windows')

save(S, 20, 70, 25, 75)
step(v)
check('it can also shrink', same(v, 'e')[0])

p = v.surface
r, c = 150, 170                                                               # a pixel of the page, at half size
o = np.min([w for w, d in v.done.items() if d[1] is not None], 0) * L.STEP - 96
q = v.where(r, c)
check('a click gives the right voxel', q and abs(q[2] - (40 + 20 * 20 + 2 * r + o[0])) < 11 and abs(q[1] - (60 + 20 * 25 + 2 * c + o[1])) < 11, str(q))

check('nothing written in the surface', sorted(os.listdir(S)) == ['meta.json', 'x.tif', 'y.tif', 'z.tif'])
v.other_face()
w = live(S, 'g', layers='reversed')
w.origin = v.surface.origin
step(v), step(w)
check('the other face, asked for from the page', all(np.array_equal(tifffile.imread(f'{v.a.out}/{k}.tif'), tifffile.imread(f'{w.a.out}/{k}.tif')) for k in ('ink', 'ct')))
v.other_face()

save(S, 60, 90, 60, 90)
step(v)
check('another surface in the same folder starts again', v.surface.origin == (0, 0) and same(v, 'f')[0])
save(f'{T}/more/s2', 30, 50, 30, 50)
v = live(T, 'parent')
step(v)
check('given the parent folder, follows the last one saved', v.folder and v.folder.endswith('s2'), v.folder)

# the same surface at half size: with its coordinates in the full scan and already in those of the level
a, b = live(f'{T}/full', 'h', level=1), live(f'{T}/small', 'i', level=1, surface_level=1)
save(f'{T}/full', 20, 60, 20, 60)
save(f'{T}/small', 20, 60, 20, 60)
for k in 'xyz':
    tifffile.imwrite(f'{T}/small/{k}.tif', np.where((q := tifffile.imread(f'{T}/small/{k}.tif')) > 0, q / 2, q).astype(np.float32))
json.dump(dict(scale=[.1, .1]), open(f'{T}/small/meta.json', 'w'))
step(a), step(b)
p, q = a.where(100, 100), b.where(100, 100)
check('coordinates of the full scan or of a level', np.array_equal(tifffile.imread(f'{a.a.out}/ink.tif'), tifffile.imread(f'{b.a.out}/ink.tif')) and p and np.allclose(p, 2 * np.array(q), atol=.2), f'{p} {q}')

# the same sheet with its grid turned and mirrored in every way: the page always has to show it as the published segments are
r, c = np.mgrid[0:30, 0:40].astype(np.float32)
v.volume, good = types.SimpleNamespace(shape=(1000, 1000, 1000)), []
for turn in np.radians([0, 40, 90, 200, 310]):
    for m in (1, -1):
        z, y = 500 + 20 * (r * np.cos(turn) + c * np.sin(turn)), 500 + m * 20 * (c * np.cos(turn) - r * np.sin(turn))
        v.surface, v.turn = L.Surface(np.stack([z, y, np.full_like(z, 300)]), (20., 20.)), None
        v.flip, v.clear, v.todo = None, False, []
        v.flip = v.choose_side()
        x = np.reshape(v.pose(), (2, 2)) @ np.stack([c.ravel(), r.ravel()])
        good.append(v.flip == (m < 0) and np.allclose(x, np.stack([(500 - y).ravel(), (z - 500).ravel()]) / 20, atol=.05))
check('upright and the right way round, however the grid is', all(good), f'{sum(good)} of {len(good)}')

# near the middle of the scroll a small piece can face the other way than the whole surface
facing, L.Surface.facing = L.Surface.facing, lambda s, shape: .9 if s.ok.sum() < 1500 else -.9
save(f'{T}/axis', 40, 70, 40, 70)
v = live(f'{T}/axis', 'j', layers='auto')
step(v)
first = v.flip
save(f'{T}/axis', 25, 80, 30, 85)
step(v)
w = live(f'{T}/axis', 'k', layers='reversed')
w.origin = v.surface.origin
step(w)
check('the face is thought over as it grows', first is False and v.flip is True and np.array_equal(tifffile.imread(f'{v.a.out}/ink.tif'), tifffile.imread(f'{w.a.out}/ink.tif')))
L.Surface.facing = facing

shutil.rmtree(T, ignore_errors=True)
print('everything right' if not FAILED else f'{len(FAILED)} failed')
sys.exit(bool(FAILED))
