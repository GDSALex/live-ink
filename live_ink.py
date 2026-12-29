"""See the ink on a surface while it is being traced.

    python live_ink.py traces/s1 --ct https://.../PHerc0841/volumes/...zarr --model reader-v3.pth

It watches a tifxyz folder. Each time the tracer or VC3D saves it, only the places that are new or have moved are rendered and read
again, and a page in the browser shows them. Nothing is ever written into the surface's folder.
"""
import argparse
import hashlib
import json
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import tifffile
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

import net as N
from ct import Volume

STEP, SIDE = 192, 384                                # px between windows, and side of the window the model reads
HALF = N.LAYERS // 2
HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- the surface


def signature(folder):
    """Date and size of the three coordinate files, from the folder's listing: it does not open them."""
    try:
        with os.scandir(folder) as it:
            s = {e.name: (e.stat().st_mtime_ns, e.stat().st_size) for e in it if e.name in ('x.tif', 'y.tif', 'z.tif')}
    except OSError:
        return None
    return tuple(sorted(s.items())) if len(s) == 3 else None


def newest(folder):
    """The folder itself if it is a surface; if not, the surface below it (two levels) that was saved last."""
    if signature(folder):
        return folder
    best = None
    for root, dirs, files in os.walk(folder):
        if root[len(folder):].count(os.sep) >= 2:
            dirs[:] = []
        if 'x.tif' in files and (s := signature(root)):
            t = max(v[0] for _, v in s)
            if best is None or t > best[0]:
                best = (t, root)
    return best and best[1]


def read_surface(folder, level):
    """(3, h, w) float32 z, y, x, divided by 2 ** level, NaN where there is no surface, and the voxels between nodes.

    The files are read into memory in one go and decoded later: on Windows a program cannot replace a file that somebody has open."""
    raw = {}
    for k in ('z.tif', 'y.tif', 'x.tif', 'meta.json'):
        with open(os.path.join(folder, k), 'rb') as f:
            raw[k] = f.read()
    p = np.stack([tifffile.imread(BytesIO(raw[k])) for k in ('z.tif', 'y.tif', 'x.tif')]).astype(np.float32)
    p[:, ~(np.isfinite(p) & (p > 0)).all(0)] = np.nan
    scale = json.loads(raw['meta.json']).get('scale') or [.05, .05]
    k = 2. ** level
    return p / k, (1 / float(scale[1]) / k, 1 / float(scale[0]) / k)


def find_shift(old, new, gap):
    """Rows and columns to add to the old grid to get the new one. A growing surface gets rows and columns on every side, so the same
    node changes its place in the files. None if they are not the same surface."""
    a, b = np.argwhere(np.isfinite(old[0])), np.argwhere(np.isfinite(new[0]))
    if len(a) < 4 or len(b) < 4:
        return None
    a = a[np.random.default_rng(0).permutation(len(a))[:600]]
    d, k = cKDTree(new[:, b[:, 0], b[:, 1]].T).query(old[:, a[:, 0], a[:, 1]].T, distance_upper_bound=.45 * gap)
    ok = np.isfinite(d)
    if ok.sum() < .3 * len(a):
        return None
    s, n = np.unique(b[k[ok]] - a[ok], axis=0, return_counts=True)
    return tuple(int(v) for v in s[n.argmax()]) if n.max() > .5 * ok.sum() else None


class Surface:
    """The last version read. `origin` is the place of its first node in a grid that never moves."""

    def __init__(self, p, gap, origin=(0, 0)):
        self.gap, self.origin = gap, origin
        self.raw, self.ok = p, np.isfinite(p[0])
        if not self.ok.all() and self.ok.any():
            i = distance_transform_edt(~self.ok, return_distances=False, return_indices=True)
            p = p[:, i[0], i[1]]
        n = np.cross(np.gradient(p, axis=1), np.gradient(p, axis=2), axis=0)
        self.p, self.n = p, n / np.maximum(np.linalg.norm(n, axis=0), 1e-6)

    def follow(self, p, gap):
        """The next version, and True if it is the same surface as this one, grown or corrected."""
        s = find_shift(self.raw, p, np.mean(gap)) if gap == self.gap else None
        return Surface(p, gap, (0, 0) if s is None else (self.origin[0] - s[0], self.origin[1] - s[1])), s is not None

    def facing(self, shape):
        """From -1 (its normal points away from the middle of the scan) to 1 (towards it)."""
        v = np.stack([np.zeros_like(self.p[0]), shape[1] / 2 - self.p[1], shape[2] / 2 - self.p[2]])
        return float(((self.n * v).sum(0) / np.maximum(np.linalg.norm(v, axis=0), 1e-6))[self.ok].mean())

    def uphill(self):
        """Direction (columns, rows) in which z grows in the files, and how much of the way is z: 1 for a sheet parallel to the axis."""
        g = np.array([np.nanmean(np.diff(self.raw[0], axis=k)) if np.isfinite(np.diff(self.raw[0], axis=k)).any() else 0. for k in (1, 0)])
        n = float(np.linalg.norm(g))
        return g / max(n, 1e-6), n / np.mean(self.gap)

    def windows(self):
        """Windows with some surface in their central part. Window (i, j) starts at pixel (i * STEP - 96, j * STEP - 96) of the fixed grid."""
        r, c = np.nonzero(self.ok)
        i, j = ((v + o) * g // STEP for v, o, g in zip((r, c), self.origin, self.gap))
        k, n = np.unique(np.stack([i, j], 1).astype(int), axis=0, return_counts=True)
        return [tuple(int(v) for v in a) for a, b in zip(k, n) if b * self.gap[0] * self.gap[1] > .15 * STEP ** 2]

    def nodes(self, w):
        """Rows and columns of the files that window w needs, and where its pixels fall among them."""
        out = []
        for i, o, g, size in zip(w, self.origin, self.gap, self.ok.shape):
            q = (np.arange(SIDE) + i * STEP - (SIDE - STEP) // 2) / g - o
            out.append((np.arange(int(np.floor(q[0])), int(np.ceil(q[-1])) + 2), q, size))
        return out

    def patch(self, w):
        """Nodes of the window and two more around it (the normals need them), for comparing with those of its last reading. NaN: no surface."""
        (r, _, h), (c, _, v) = self.nodes(w)
        r, c = (np.arange(k[0] - 2, k[-1] + 3) for k in (r, c))
        p = np.full((3, len(r), len(c)), np.nan, np.float32)
        a, b = (r >= 0) & (r < h), (c >= 0) & (c < v)
        p[:, np.ix_(a, b)[0], np.ix_(a, b)[1]] = self.raw[:, r[a]][:, :, c[b]]
        return p


# ---------------------------------------------------------------- one window


def render(s, w, volume, device):
    """The 17 layers of window w, uint8 (17, SIDE, SIDE), and where there is surface. Layer 0 is on the side the normal points away from."""
    (r, y, h), (c, x, v) = s.nodes(w)
    u = np.ix_(np.clip(r, 0, h - 1), np.clip(c, 0, v - 1))
    ok = s.ok[u] & ((r >= 0) & (r < h))[:, None] & ((c >= 0) & (c < v))[None]
    f = lambda a, mode='bilinear': F.grid_sample(torch.from_numpy(a.astype(np.float32))[None].to(device), g, mode=mode, align_corners=True)[0]
    g = torch.stack(torch.meshgrid(torch.as_tensor((y - r[0]) / (len(r) - 1) * 2 - 1), torch.as_tensor((x - c[0]) / (len(c) - 1) * 2 - 1), indexing='ij'), -1).flip(-1)[None].float().to(device)
    p, n = f(s.p[:, u[0], u[1]]), f(s.n[:, u[0], u[1]])
    n = n / n.norm(dim=0).clamp_min(1e-6)
    mask = f(ok[None])[0] > .99
    if not mask.any():
        return None
    d = torch.arange(-HALF, HALF + 1, device=device).float()
    out = torch.zeros(N.LAYERS, SIDE, SIDE, device=device)
    for i in range(0, SIDE, 96):                                              # small pieces: a bent sheet needs a large box of the scan
        for j in range(0, SIDE, 96):
            a = np.s_[:, i:i + 96, j:j + 96]
            if not mask[a[1:]].any():
                continue
            q = p[a][:, None] + n[a][:, None] * d[None, :, None, None]
            lo, hi = q.amin((1, 2, 3)).floor().int().cpu().numpy() - 1, q.amax((1, 2, 3)).ceil().int().cpu().numpy() + 2
            if np.prod((hi - lo).astype(float)) > 6e7:
                continue
            box = torch.from_numpy(volume.read(lo, hi)).to(device)[None, None].float()
            e = torch.tensor(box.shape[2:], device=device).float() - 1
            q = (q - torch.from_numpy(lo).to(device).float()[:, None, None, None]) / e[:, None, None, None] * 2 - 1
            out[a] = F.grid_sample(box, q.permute(1, 2, 3, 0).flip(-1)[None], mode='bilinear', align_corners=True)[0, 0]
    return (out * mask).round().byte().cpu().numpy(), mask.cpu().numpy()


class Model:
    def __init__(self, path, device):
        self.net, self.device = N.load(path, device), device
        self.half = device.startswith('cuda')

    @torch.inference_mode()
    def __call__(self, stacks, flip):
        x = np.stack([N.normalise(a[::-1] if flip else a) for a in stacks])[:, None]
        with torch.autocast('cuda', torch.float16, enabled=self.half):
            return self.net(torch.from_numpy(x).to(self.device)).float().sigmoid().cpu().numpy()


# ---------------------------------------------------------------- the job


class Live:
    def __init__(self, a):
        self.a, self.lock = a, threading.Lock()
        self.volume = Volume(a.ct, a.level, ram_mb=a.cache, threads=a.threads)
        self.um = (a.voxel_um or self.volume.voxel_um() or 0) * 2 ** a.level       # micrometres per pixel
        self.model = Model(a.model, a.device)
        self.flip = {'auto': None, 'as-is': False, 'reversed': True}[a.layers]
        self.fixed, self.clear, self.asked = self.flip is not None, False, -1
        self.surface = self.folder = self.sig = None
        self.done, self.todo, self.log, self.origin = {}, [], [], (0, 0)
        self.ahead, self.turn = {}, None
        self.version, self.busy, self.stats, self.started = 0, 0, dict(read=0, seconds=0., saves=0), time.time()
        w = np.hanning(SIDE + 1)[:-1].astype(np.float32)
        self.w = np.maximum(w[:, None] * w[None], 1e-4)

    # -- following the files

    def look(self):
        """Takes the last saved version if there is one. True if something has changed."""
        folder = newest(self.a.surface)
        sig = folder and signature(folder)
        if not sig or (folder, sig) == (self.folder, self.sig):
            return False
        try:
            p, gap = read_surface(folder, self.a.level - self.a.surface_level)
        except (OSError, ValueError, KeyError, tifffile.TiffFileError):
            return False                                                      # half way through a save: next time
        if signature(folder) != sig or not np.isfinite(p[0]).any():
            return False
        with self.lock:
            if self.surface is None:
                self.surface, same = Surface(p, gap, self.origin), True
            else:
                self.surface, same = self.surface.follow(p, gap)
            if not same:
                self.done.clear()
            self.folder, self.sig, self.stats['saves'] = folder, sig, self.stats['saves'] + 1
            self.plan()
        self.say(f"{'surface' if self.stats['saves'] == 1 else 'saved again' if same else 'another surface'}: {self.area(self.surface.ok.sum()):.1f} cm2, {len(self.todo)} windows to read")
        return True

    def plan(self):
        """What has to be read: windows that are new, or whose nodes have moved or changed since their last reading."""
        s, now = self.surface, set()
        self.todo = []
        for w in s.windows():
            now.add(w)
            p = s.patch(w)
            if w in self.done:
                old = self.done[w][0]
                if old.shape == p.shape and np.array_equal(np.isfinite(old), np.isfinite(p)) and not (np.linalg.norm(old - p, axis=0) >= self.a.moved).any():
                    continue
            self.todo.append(w)
        for w in set(self.done) - now:                                        # the surface is not there any more
            del self.done[w]
        r = [w for w in self.done] or [tuple(np.median(self.todo, 0))] if self.todo else []
        if r:                                                                 # from what is already read outwards
            d = cKDTree(np.array(r, float)).query(np.array(self.todo, float))[0]
            self.todo = [self.todo[k] for k in np.argsort(d, kind='stable')]
        self.version += 1

    def area(self, nodes):
        return nodes * self.surface.gap[0] * self.surface.gap[1] * (self.um / 1e4) ** 2

    # -- reading

    def choose_side(self):
        """The models see letters with the layers in one order and little in the other: reversed or not. The written face looks towards the
        middle of the scroll. When the surface does not say well where that is, a few windows are read both ways, which is less safe: the
        page has a button for reading the other face."""
        f = self.surface.facing(self.volume.shape)
        if abs(f) > .45:
            if self.flip is None or self.flip != (f < 0):
                self.say('layers %s: the grid faces %s' % (('reversed', 'outwards') if f < 0 else ('as they are', 'inwards')))
            return f < 0
        if self.clear:
            return self.flip
        W = self.todo[:400:max(1, min(len(self.todo), 400) // 12)][:12]
        X = [r for r in self.pool.map(lambda w: render(self.surface, w, self.volume, self.a.device), W) if r and r[1].mean() > .5][:8]
        if len(X) < 3:
            return f < 0 if self.flip is None else self.flip
        v = []
        for flip in (False, True):
            p = np.concatenate([self.model([x[0] for x in X[k:k + self.a.batch]], flip) for k in range(0, len(X), self.a.batch)])
            v.append(np.mean([np.quantile(q[x[1]], .97) - np.quantile(q[x[1]], .5) for q, x in zip(p, X)]))
        self.clear = max(v) > 1.6 * min(v)
        flip = bool(v[1] > v[0]) if self.clear or abs(f) < .15 else f < 0
        self.say('layers %s: contrast %.2f as they are, %.2f reversed%s' % ('reversed' if flip else 'as they are', *v, '' if self.clear else ', not clear yet: look at the other face too'))
        return flip

    def batch(self):
        with self.lock:
            s, version = self.surface, self.version
            W, soon = self.todo[:self.a.batch], self.todo[:3 * self.a.batch]
        if not W:
            return False
        t = time.time()
        if self.asked != version and not self.fixed:                          # asked again at each save: near the middle of the scroll a small piece can say the opposite of the whole
            flip = self.choose_side()
            self.asked = version
            if flip != self.flip and self.done:                               # what was read the wrong way round is read again
                with self.lock:
                    self.flip = flip
                    self.done.clear()
                    self.plan()
                    self.asked = self.version
                return True
            self.flip = flip
        flip = self.flip
        with self.lock:
            if self.version != version:
                return True
            nodes = [s.patch(w) for w in W]
        if self.ahead.get('version') != version:
            self.ahead = dict(version=version)
        for w in soon:                                                        # the next ones are cut out of the scan while the model reads
            if w not in self.ahead:
                self.ahead[w] = self.pool.submit(render, s, w, self.volume, self.a.device)
        R = [self.ahead.pop(w).result() for w in W]
        good = [k for k, r in enumerate(R) if r]
        P = self.model([R[k][0] for k in good], flip) if good else []
        with self.lock:
            if self.flip != flip:                                             # the other face was asked for meanwhile
                return True
            for k, w in enumerate(W):
                self.done[w] = (nodes[k], None, None, None, time.time())
            for k, p in zip(good, P):
                x, m = R[k]
                self.done[W[k]] = (nodes[k], np.round(p * 255).astype(np.uint8), x[HALF], m, time.time())
            self.todo = [w for w in self.todo if w not in set(W)] if self.version == version else self.todo
            if self.version != version:
                self.plan()
            self.stats['read'] += len(W)
            self.stats['seconds'] += time.time() - t
            self.busy += 1
        return True

    def run(self):
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(max(4, self.a.batch))
        idle = saved = 0
        while True:
            if time.time() - idle > self.a.every:
                self.look()
                idle = time.time()
            if self.surface is not None and self.batch():
                saved = 0
                continue
            if self.surface is not None and not saved:
                self.save()
                saved = 1
                if self.a.once:
                    return
            time.sleep(.1)

    # -- pictures

    def canvas(self, half=True):
        """Ink and middle layer of everything read, uint8, 0 = nothing. `half`: at half size, for the page."""
        with self.lock:
            D = [(w, self.done[w]) for w in sorted(self.done) if self.done[w][1] is not None]
            if not D:
                return None
        k = np.array([w for w, _ in D])
        a, b = k.min(0), k.max(0) + 2
        z = 2 if half else 1
        S, T = SIDE // z, STEP // z
        w = self.w[z // 2::z, z // 2::z]
        ink, ct, u = (np.zeros((b - a) * T, np.float32) for _ in range(3))
        for (i, j), d in D:
            y, x = (i - a[0]) * T, (j - a[1]) * T
            g = [cv2.resize(q, (S, S), interpolation=cv2.INTER_AREA) if half else q for q in (d[1], d[2], d[3].astype(np.uint8))]
            m = w * (g[2] > 0)
            q = np.s_[y:y + S, x:x + S]
            ink[q] += g[0] * m
            ct[q] += g[1] * m
            u[q] += m
        ok = u > 1e-3
        for c in (ink, ct):
            c[ok] = np.maximum(c[ok] / u[ok], 1)
            c[~ok] = 0
        o = a * STEP - (SIDE - STEP) // 2
        return ink.round().astype(np.uint8), ct.round().astype(np.uint8), tuple(int(t) for t in o)

    def save(self):
        """ink.tif and ct.tif, one pixel per voxel, on the grid of the surface's files (as `vc_render_tifxyz --scale 1`)."""
        c = self.canvas(half=False)
        if c is None:
            return
        s = self.surface
        h, w = (int(round(n * g)) for n, g in zip(s.ok.shape, s.gap))
        o = [int(round(v * g)) for v, g in zip(s.origin, s.gap)]
        os.makedirs(self.a.out, exist_ok=True)
        for name, im in zip(('ink', 'ct'), c):
            full = np.zeros((h, w), np.uint8)
            y, x = c[2][0] - o[0], c[2][1] - o[1]
            a, b = max(0, y), max(0, x)
            part = im[a - y:a - y + h - a, b - x:b - x + w - b]
            full[a:a + part.shape[0], b:b + part.shape[1]] = part
            tifffile.imwrite(f'{self.a.out}/{name}.tif.part', full, compression='deflate')
            os.replace(f'{self.a.out}/{name}.tif.part', f'{self.a.out}/{name}.tif')
        self.say(f"up to date: {self.stats['read']} windows read so far, {self.stats['seconds'] / max(1, self.stats['read']):.2f} s each. {self.a.out}")

    def say(self, text):
        line = time.strftime('%H:%M:%S ') + text
        self.log = self.log[-6:] + [line]
        print(line, flush=True)

    def other_face(self):
        with self.lock:
            if self.flip is None:
                return
            self.flip, self.fixed = not self.flip, True
            self.done.clear()
            self.plan()
        self.say('the other face: %d windows to read' % len(self.todo))

    def pose(self):
        """2 x 2 matrix from the picture's (x, y) to the page's: the axis of the scroll upright and the writing the right way round, as in
        the published segments. Which end is up depends on how the scroll was put in the scanner: the page has a box for that."""
        g, steep = self.surface.uphill()
        m = np.diag([1. if self.flip is not False else -1., 1.])
        x, y = m @ g if steep > .3 else (0., 1.)
        r = np.array([[y, -x], [x, y]]) @ m
        if self.turn is None or np.abs(r - self.turn).max() > .05:            # small changes of angle would shake the page
            self.turn = r
        return [round(float(v), 4) for v in self.turn.ravel()]

    def state(self):
        with self.lock:
            s = self.surface
            t = time.time()
            c = [(w, d[4]) for w, d in self.done.items() if d[1] is not None]
            a = np.min([w for w, _ in c], 0) if c else (0, 0)
            return dict(n=self.busy * 100000 + self.version, area=round(float(self.area(s.ok.sum())), 1) if s else 0, todo=len(self.todo), read=len(self.done), saves=self.stats['saves'],
                        um=self.um, folder=self.folder or '', log=self.log, flip=self.flip, step=STEP // 2, at=[int(v) for v in a], pose=self.pose() if s else [1, 0, 0, 1],
                        fresh=[[int(w[0] - a[0]), int(w[1] - a[1]), round(t - k, 1)] for w, k in c if t - k < 20])

    def where(self, y, x):
        """Voxel x, y, z of pixel (y, x) of the page's picture."""
        with self.lock:
            s, k = self.surface, [w for w, d in self.done.items() if d[1] is not None]
            if not k:
                return None
            o = np.min(k, 0) * STEP - (SIDE - STEP) // 2
            r, c = ((2 * v + b) / g - q for v, b, g, q in zip((y, x), o, s.gap, s.origin))
            r, c = int(round(r)), int(round(c))
            return [round(float(v) * 2. ** (self.a.level - self.a.surface_level), 1) for v in s.raw[::-1, r, c]] if 0 <= r < s.ok.shape[0] and 0 <= c < s.ok.shape[1] and s.ok[r, c] else None


def serve(live, port):
    page = open(os.path.join(HERE, 'page.html'), 'rb').read()
    pictures, drawing = {}, threading.Lock()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, kind):
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == '/':
                    return self.send(page, 'text/html; charset=utf-8')
                if u.path == '/state':
                    return self.send(json.dumps(live.state()).encode(), 'application/json')
                if u.path == '/where':
                    return self.send(json.dumps(live.where(float(q['y']), float(q['x']))).encode(), 'application/json')
                if u.path == '/other-face':
                    live.other_face()
                    return self.send(b'{}', 'application/json')
                if u.path in ('/ink.jpg', '/ct.jpg'):
                    with drawing:                                             # the page asks for both at once: they are made once
                        n = live.busy
                        if pictures.get('n') != n:
                            c = live.canvas()
                            if c is None:
                                return self.send_error(404)
                            pictures.update({'/ink.jpg': cv2.imencode('.jpg', c[0], [1, 88])[1].tobytes(), '/ct.jpg': cv2.imencode('.jpg', c[1], [1, 88])[1].tobytes(), 'n': n})
                        data = pictures[u.path]
                    return self.send(data, 'image/jpeg')
                self.send_error(404)
            except (ConnectionError, KeyError, ValueError):
                pass

    try:                                                                      # 127.0.0.1: only this computer can open it
        s = ThreadingHTTPServer(('127.0.0.1', port), H)
    except OSError:                                                           # taken, or reserved by Windows: any free one
        s = ThreadingHTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    a.add_argument('surface', help='a tifxyz folder, or a folder where a tracer leaves them: then the one saved last')
    a.add_argument('--ct', required=True, help='the scan: OME-Zarr in a folder, https:// or s3://')
    a.add_argument('--model', required=True, help='checkpoint of Reader V3, Argus V3 or ink_9um')
    a.add_argument('--out', help='where ink.tif and ct.tif go (default: SURFACE.ink)')
    a.add_argument('--level', type=int, default=0, help='pyramid level of the scan; the models want 8 to 9.4 um, so 2 for a 2.4 um scan')
    a.add_argument('--surface-level', type=int, default=0, help='level the coordinates of the surface are in: 2 if it was traced on a prediction made at L2')
    a.add_argument('--layers', choices=('auto', 'as-is', 'reversed'), default='auto', help='order of the layers')
    a.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a.add_argument('--batch', type=int, help='windows read at once (default: 4, or 1 without a graphics card)')
    a.add_argument('--cache', type=int, default=1200, help='MB of the scan kept in memory')
    a.add_argument('--threads', type=int, default=16, help='downloads at once')
    a.add_argument('--moved', type=float, default=1., help='read a place again when its nodes have moved this many voxels')
    a.add_argument('--every', type=float, default=1., help='seconds between two looks at the folder')
    a.add_argument('--voxel-um', type=float, help='voxel size of the full scan, if its name does not say it')
    a.add_argument('--port', type=int, default=8765)
    a.add_argument('--no-browser', action='store_true')
    a.add_argument('--once', action='store_true', help='read it once, save the pictures and finish')
    a = a.parse_args(argv)
    a.surface = os.path.normpath(a.surface)
    a.out = a.out or a.surface + '.ink'
    a.batch = a.batch or (1 if a.device == 'cpu' else 4)
    if a.device == 'cpu':
        torch.set_num_threads(max(1, min(8, (os.cpu_count() or 4) - 2)))
    try:
        live = Live(a)
    except (OSError, KeyError, ValueError) as e:                              # zarr's "not found" is one of these
        raise SystemExit(f'live_ink: cannot open {a.ct} or {a.model}: {str(e).splitlines()[0][:200]}')
    if not a.once:
        s = serve(live, a.port)
        url = f'http://127.0.0.1:{s.server_address[1]}'
        live.say(f'{url}   (Ctrl+C to stop)')
        if not a.no_browser:
            webbrowser.open(url)
    try:
        live.run()
    except KeyboardInterrupt:
        live.save() if live.surface is not None else None


if __name__ == '__main__':
    main()
