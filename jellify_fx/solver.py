# SPDX-License-Identifier: GPL-3.0-or-later
"""Soft body on a coarse cage of cells. Pure numpy, no Blender in here.

The body is a block of cells. Every step solves one implicit system for all
nodes at once (constant matrix, so it cannot blow up), with a rotation and a
volume target per cell. The real mesh follows the cage through smooth weights.
"""
import numpy as np

STEP = 1.0 / 240.0          # seconds per step, the same at every frame rate
CORNERS = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)])
NEXT = np.array([[i ^ 4, i ^ 2, i ^ 1] for i in range(8)])      # the three corners beside every corner
AIR = 0.05                  # strength and weight of the cells that only carry the surface
# what stands and sways on its base:
SLOW = 0.85                 # a little slower than something that hangs together freely, so the eye can follow
FIRM = 4.0                  # how much its slices like to stay level
LATE, SMALL = 0.3, 0.04     # swings smaller than this share of its size die out sooner
LAG = 1.5, 0.15             # how far the top follows behind the base: share of a swing (rad), most seconds
TOP = 0.2                   # how slanted the top gets when it sways: the base stays upright, the middle bends, a cap keeps its shape
SQUASH = 0.7                # how much lower and wider it gets at the end of a swing
FOLD, BEND = 100.0, 30.0    # degrees: two cells side by side turned this far against each other are a fold, and how far they may bend until it is open again
ROUNDS, QUICK = 12, 3.0     # how hard one step tries to open it, and how fast a point may move for that, against the fastest push of a contact
PART = 0.06                 # so much of a piece has to be turned over, a cell that is crushed for a moment is no fold
ROUND = np.stack([f(np.arange(16) * np.pi / 8) for f in (np.cos, np.sin)], 1)
KNOT, HOME = 0.08, 25.0     # still folded after this many seconds: then it goes back to its own shape, this fast (per second)

# feel: wobbles per second at 30 cm, damping, volume keeping, stretch limit, grip, bounce
FEELS = {
    "JELLY": (2.7, 0.075, 6.0, 0.45, 0.5, 0.68),
    "PUDDING": (1.9, 0.20, 4.0, 0.40, 0.7, 0.36),
    "RUBBER": (5.0, 0.05, 4.0, 0.30, 0.8, 0.84),
    "BALLOON": (1.6, 0.05, 14.0, 0.55, 0.35, 0.52),
    "SLIME": (1.05, 0.50, 9.0, 0.80, 0.9, 0.0),
}


def tune(feel, size, softness, wobble, settle, stretch, drop):
    """Turn the sliders into numbers: speed (rad/s), damping, volume, stretch limit, grip, drive, bounce."""
    hz, damp, vol, lim, grip, bounce = FEELS[feel]
    small = (0.3 / max(size, 1e-6)) ** 0.35      # small things wobble faster, big things slower
    hz *= min(max(small, 0.3), 1.5 if drop else 1.15) * 2.0 ** (1.0 - 2.0 * softness)
    damp *= 4.0 ** (2.0 * settle - 1.0)
    drive = wobble * min(max(small, 1.0), 2.2)   # and small moves still have to show
    if drop:
        hz *= max(wobble, 0.05) ** -0.35
        damp *= max(wobble, 0.05) ** -0.6
        drive = 1.0
    return 2 * np.pi * min(max(hz, 0.15), 14.0), min(damp, 1.5), vol, lim * (0.3 + 1.4 * stretch), grip, drive, bounce


def fall_speed(size):
    """Gravity. Small things fall a bit slower, or the drop is over in two frames."""
    return 9.81 * min(1.0, max(size / 0.25, 1e-4) ** 0.5)


def weights(u, dims):
    """Smooth weights of points u (in cage units). Returns node numbers and weights, 27 per point."""
    base = np.clip(np.floor(u + 0.5).astype(int), 1, np.array(dims) - 2)
    f = np.clip(u - base, -0.5, 0.5)
    w = np.stack((0.5 * (0.5 - f) ** 2, 0.75 - f * f, 0.5 * (0.5 + f) ** 2), 1)
    o = np.array([(i, j, k) for i in range(3) for j in range(3) for k in range(3)])
    n = base[:, None, :] + o[None] - 1
    idx = (n[..., 0] * dims[1] + n[..., 1]) * dims[2] + n[..., 2]
    return idx, w[:, o[:, 0], 0] * w[:, o[:, 1], 1] * w[:, o[:, 2], 2]


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-30)


def cross(a, b):
    ax, ay, az = a[:, 0], a[:, 1], a[:, 2]
    bx, by, bz = b[:, 0], b[:, 1], b[:, 2]
    return np.stack((ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx), 1)


def _cof9(f):
    a, b, c, d, e, g, h, i, j = f
    return np.stack((e * j - g * i, g * h - d * j, d * i - e * h, c * i - b * j, a * j - c * h, b * h - a * i, b * g - c * e, c * d - a * g, a * e - b * d))


def cof(F):
    return _cof9(F.reshape(-1, 9).T).T.reshape(-1, 3, 3)


def rotation(F):
    """Nearest rotation of every 3x3, safe for flat and turned inside out cells."""
    r = F.reshape(-1, 9).T.copy()
    first = None
    for turn in range(5):
        C = _cof9(r)
        det = r[0] * C[0] + r[1] * C[1] + r[2] * C[2]
        if first is None:
            first = det
        Y = C / np.where(np.abs(det) < 1e-9, 1e-9, det)
        s = np.sqrt(np.sqrt((Y * Y).sum(0) / np.maximum((r * r).sum(0), 1e-30)))
        new = 0.5 * (s * r + Y / s)
        step = np.abs(new - r).max(0)
        r = new
        if turn > 1 and step.max() < 1e-7:
            break
    R = r.T.reshape(-1, 3, 3)
    bad = ~((step < 1e-3) & (first > 1e-4))
    if bad.any():
        U, _, V = np.linalg.svd(np.nan_to_num(F[bad]))
        U[:, :, 2] *= np.sign(np.linalg.det(np.matmul(U, V)))[:, None]
        R[bad] = np.matmul(U, V)
    return R


def _turn(R):
    """Axis and angle of every rotation."""
    w = np.stack((R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]), 1)
    s = np.linalg.norm(w, axis=1)
    return w / np.maximum(s, 1e-9)[:, None], np.arctan2(s, np.trace(R, axis1=1, axis2=2) - 1)


def _spun(w):
    """Rotation by the vector w."""
    a = np.linalg.norm(w, axis=1)
    n = w / np.maximum(a, 1e-12)[:, None]
    K = np.zeros((len(w), 3, 3))
    K[:, 2, 1], K[:, 0, 2], K[:, 1, 0] = n.T
    K = K - K.transpose(0, 2, 1)
    return np.eye(3) + np.sin(a)[:, None, None] * K + (1 - np.cos(a))[:, None, None] * np.matmul(K, K)


class Cage:
    """Where the cells are. pts: surface points in anchor space, B: anchor axes in the world."""

    def __init__(self, pts, B, detail=6):
        self.B = B = np.asarray(B, float)
        lo, hi = pts.min(0), pts.max(0)
        axis = np.maximum(np.linalg.norm(B, axis=0), 1e-12)
        ext = (hi - lo) * axis
        self.size = big = max(ext.max(), 1e-9)
        budget = detail ** 3
        most = int(2.4 * detail)
        h = big
        for _ in range(60):
            if np.prod(np.maximum(ext / (h * 0.93), 1.0)) > budget or big / (h * 0.93) > most:
                break
            h *= 0.93
        n = np.clip(np.round(ext / h), 1, most).astype(int)
        ext = np.maximum(ext, 0.5 * h)
        mid = (lo + hi) / 2
        self.sp = ext / axis / n                    # cell size in anchor space
        self.org = mid - ext / axis / 2 - 0.5 * self.sp   # node 0
        self.dims = tuple(int(v) for v in n + 2)
        self.h = h
        d = self.dims
        c = np.array(d) - 1
        u = (pts - self.org) / self.sp
        cell = np.clip(np.floor(u).astype(int), 0, c - 1)
        full = np.zeros(c, bool)
        full[tuple(cell.T)] = True
        outside = np.zeros(c + 2, bool)             # closed shapes are filled
        outside[0], outside[-1], outside[:, 0], outside[:, -1], outside[:, :, 0], outside[:, :, -1] = (True,) * 6
        free = np.ones(c + 2, bool)
        free[1:-1, 1:-1, 1:-1] = ~full
        while True:
            g = outside.copy()
            for ax in range(3):
                a = np.moveaxis(outside, ax, 0)
                b = np.moveaxis(g, ax, 0)
                b[1:] |= a[:-1]
                b[:-1] |= a[1:]
            g &= free
            if (g == outside).all():
                break
            outside = g
        full |= ~outside[1:-1, 1:-1, 1:-1]
        used = full.copy()                          # neighbours the smooth weights reach into
        side = np.where(u - cell < 0.5, -1, 1)
        for o in CORNERS[1:]:
            used[tuple(np.clip(cell + side * o, 0, c - 1).T)] = True
        at = np.argwhere(used)
        solid = full[tuple(at.T)]
        nodes = at[:, None, :] + CORNERS[None]
        flat = (nodes[..., 0] * d[1] + nodes[..., 1]) * d[2] + nodes[..., 2]
        self.ids, inv = np.unique(flat, return_inverse=True)
        self.cells = inv.reshape(flat.shape)
        self.solid = solid
        self.total = d[0] * d[1] * d[2]
        full_at = np.stack(np.unravel_index(np.arange(self.total), d), 1)
        self.rest = self.org + full_at[self.ids] * self.sp      # node rest places, anchor space
        self.back = np.full(self.total, -1)
        self.back[self.ids] = np.arange(len(self.ids))
        miss = np.nonzero(self.back < 0)[0]         # unused nodes copy the nearest used one
        for s in range(0, len(miss), 512):
            q = miss[s:s + 512]
            dist = (((full_at[q][:, None] - full_at[self.ids][None]) * self.sp * axis) ** 2).sum(2)
            self.back[q] = dist.argmin(1)
        self.offs = (CORNERS - 0.5) * self.sp       # corner offsets, anchor space
        self._parts()

    def _parts(self):
        """Number the pieces that hang together. Pieces closer than a cell are joined, they share the same smooth weights."""
        while True:
            c = self.cells[self.solid]
            lab = np.arange(len(self.ids))
            while True:
                low = lab[c].min(1)
                new = lab.copy()
                np.minimum.at(new, c.ravel(), np.repeat(low, 8))
                if (new == lab).all():
                    break
                lab = new
            solid = np.zeros(len(lab), bool)
            solid[c.ravel()] = True
            here = solid[self.cells]
            lo = np.where(here, lab[self.cells], len(lab)).min(1)
            hi = np.where(here, lab[self.cells], -1).max(1)
            link = ~self.solid & (hi > lo)
            if not link.any():
                break
            self.solid = self.solid | link
        names = np.unique(lab[solid])
        self.part = np.full(len(lab), -1)
        self.part[solid] = np.searchsorted(names, lab[solid])
        self.nparts = len(names)
        # carrier nodes join the closest piece
        for i in np.nonzero(~solid)[0]:
            w = np.nonzero(solid)[0]
            self.part[i] = self.part[w[(((self.rest[w] - self.rest[i]) / self.sp) ** 2).sum(1).argmin()]]

    def embed(self, pts):
        """Weight matrix points x nodes."""
        idx, w = weights((pts - self.org) / self.sp, self.dims)
        W = np.zeros((len(pts), len(self.ids)))
        np.add.at(W, (np.repeat(np.arange(len(pts)), 27), self.back[idx].ravel()), w.ravel())
        return W

    def beside(self):
        """Pairs of solid cells that share a face."""
        k = np.nonzero(self.solid)[0]
        c = self.cells[k]
        out = []
        for ax in range(3):
            a, b = c[:, CORNERS[:, ax] == 1], c[:, CORNERS[:, ax] == 0]
            at = {n: i for i, n in enumerate(b[:, 0].tolist())}       # its first corner on that side is no other cell's
            out += [(i, at[n]) for i, n in enumerate(a[:, 0].tolist()) if n in at]
        return k[np.array(out, int).reshape(-1, 2)]

    def distance(self, start):
        """Way through the body from the start nodes, in world units."""
        c = self.cells
        wo = self.offs @ self.B.T
        a, b = np.triu_indices(8, 1)
        ln = np.tile(np.linalg.norm(wo[a] - wo[b], axis=1), len(c))
        ln = ln * np.repeat(np.where(self.solid, 1.0, 1.5), len(a))
        i, j = c[:, a].ravel(), c[:, b].ravel()
        d = np.full(len(self.ids), np.inf)
        d[start] = 0
        for _ in range(200):
            n = d.copy()
            np.minimum.at(n, i, d[j] + ln)
            np.minimum.at(n, j, d[i] + ln)
            if (n == d).all():
                break
            d = n
        return d

    def core(self):
        """Nodes that hold the body to its own animation when nothing is kept in place."""
        w = self.rest @ self.B.T
        pin = np.zeros(len(w))
        reach = np.zeros(len(w))
        for p in range(self.nparts):
            me = np.nonzero(self.part == p)[0]
            q = w[me]
            r = np.linalg.norm(q - q.mean(0), axis=1)
            near = r <= r.min() + 0.15 * r.max() + 1e-12
            low = near & (q[:, 2] <= q[near, 2].min() + 0.3 * self.h)
            d = self.distance(me[low])[me]
            far = max(d[np.isfinite(d)].max(), 1e-12)
            d = np.where(np.isfinite(d), d, far)
            pin[me] = np.clip(1.0 - d / (0.35 * far), 0, 1)
            reach[me] = d
        return pin, reach

    def keep(self, pin):
        """Same for nodes the user keeps. Pieces with nothing kept hold on at their core."""
        cp, cr = self.core()
        reach = np.zeros(len(pin))
        for p in range(self.nparts):
            me = self.part == p
            hard = np.nonzero(me & (pin > 0.5))[0]
            if len(hard) == 0:
                pin[me], reach[me] = cp[me], cr[me]
                continue
            d = self.distance(hard)
            far = max(d[me & np.isfinite(d)].max(), 1e-12)
            reach[me] = np.where(np.isfinite(d[me]), d[me], far)
        return pin, reach


class Levels:
    """Flat slices through a body that is held at one end. They like to stay level, so it sways like jelly on a plate, not like a rod."""

    def __init__(self, cage, up):
        w = cage.rest @ cage.B.T
        solid = cage.cells[cage.solid]
        n = len(w)
        a = np.bincount(solid.ravel(), minlength=n) / 8.0
        z = np.round((w @ up - (w @ up).min()) / cage.h).astype(int)
        _, lay = np.unique(np.stack((cage.part, z)), axis=1, return_inverse=True)
        lay = lay.reshape(-1)
        count = lay.max() + 1
        x = unit(np.cross(up, (0.0, 1.0, 0.0) if abs(up[1]) < 0.7 else (1.0, 0.0, 0.0)))
        flat = w @ np.stack((x, np.cross(up, x)), 1)
        area = np.maximum(np.bincount(lay, a, count), 1e-9)
        q = flat - np.stack([np.bincount(lay, a * flat[:, i], count) for i in (0, 1)], 1)[lay] / area[lay][:, None]
        self.slope, self.force = [], []         # how much a slice tips, from the heights of its nodes
        for i in (0, 1):
            d = np.bincount(lay, a * q[:, i] ** 2, count)
            ok = np.nonzero(d > 1e-3 * area * cage.h ** 2)[0]
            C = np.zeros((count, n))
            C[lay, np.arange(n)] = a * q[:, i] / np.maximum(d, 1e-30)[lay]
            self.slope.append(C[ok])
            self.force.append(area[ok] * cage.h ** 2 * FIRM)
        self.slope, self.force = np.concatenate(self.slope), np.concatenate(self.force)
        self.piece = cage.part[np.abs(self.slope).argmax(1)] if len(self.slope) else np.zeros(0, int)
        # a thin neck or stem gets as much stronger as it is thinner than what it carries. An even body stays even: then it bends,
        # the base follows at once and the top last. With the strength of every slice made for its load it only slanted, stiff and straight
        load = np.ones(count)
        high, piece = np.zeros(count, int), np.zeros(count, int)
        high[lay], piece[lay] = z, cage.part
        for i in range(count):
            over = (piece == piece[i]) & (high > high[i])
            load[i] = (area[over].sum() + 0.5 * area[i]) / (over.sum() + 0.5) / area[i]
        self.strong = np.clip(load[lay[cage.cells].astype(int)].mean(1), 1.0, 40.0)
        c = w - w.mean(0)
        self.fit = np.stack((x, np.cross(up, x), up)) @ np.linalg.pinv(c)        # finds the way up again when the goal turns
        self.up = up

    def way(self, goal):
        F = self.fit @ goal
        return unit(np.cross(F[0], F[1]))


def _speed(cage, part, vol, pin, levels=None):
    """Slowest wobble (rad/s squared) of one piece at stiffness 1, mass 1 per cell."""
    mine = cage.solid & (cage.part[cage.cells[:, 0]] == part)
    c = cage.cells[mine]
    ids, inv = np.unique(c, return_inverse=True)
    inv = inv.reshape(c.shape)
    n = len(ids)
    o = cage.offs @ cage.B.T
    o = o / max(np.abs(o).max(), 1e-30)
    Z = []
    for a in range(3):
        t = np.zeros((8, 3)); t[:, a] = 1; Z.append(t.ravel())
        e = np.zeros(3); e[a] = 1; Z.append(np.cross(e, o).ravel())
    Q, s, _ = np.linalg.svd(np.array(Z).T, full_matrices=False)
    Q = Q[:, s > 1e-9 * s[0]]
    g = (o @ np.linalg.pinv(o.T @ o)).ravel()
    Kc = np.eye(24) - Q @ Q.T + vol * np.outer(g, g) / max(g @ g, 1e-30)
    dof = (inv[:, :, None] * 3 + np.arange(3)).reshape(len(c), 24)
    K = np.zeros((3 * n, 3 * n))
    s = levels.strong[mine] if levels else np.ones(len(c))
    np.add.at(K, (np.repeat(dof, 24, 1).ravel(), np.tile(dof, (1, 24)).ravel()), (s[:, None] * Kc.ravel()[None]).ravel())
    if levels:
        me = levels.piece == part
        C = (levels.slope[me][:, ids][:, :, None] * levels.up).reshape(me.sum(), -1)
        K += C.T @ (C * levels.force[me][:, None])
    m = np.bincount(inv.ravel(), minlength=n) / 8.0
    hold = pin[ids] * 40.0 * (1 + vol)
    K[np.arange(3 * n), np.arange(3 * n)] += np.repeat(hold, 3)
    if levels:                                  # the sway itself, not a wide shade twisting on its stem: how far it hangs over when its weight pulls sideways
        F = np.stack([(m[:, None] * a).ravel() for a in np.eye(3) - np.outer(levels.up, levels.up)], 1)
        U = np.linalg.solve(K + 1e-9 * np.eye(3 * n), F)
        return float(min((F[:, i] @ U[:, i]) / (U[:, i] ** 2 @ np.repeat(m, 3)) for i in range(3) if np.abs(F[:, i]).max() > 0.5 * m.max()))
    im = np.repeat(1 / np.sqrt(m), 3)
    K = K * im[:, None] * im[None]
    if 3 * n <= 400:
        w = np.linalg.eigvalsh(K)
    else:
        A = np.linalg.inv(K + 1e-4 * np.eye(3 * n))
        X = np.random.default_rng(1).normal(size=(3 * n, 16))
        for _ in range(14):
            X, _ = np.linalg.qr(A @ X)
        w = np.linalg.eigvalsh(X.T @ K @ X)
    w = w[w > 2e-6]
    return float(w[0]) if len(w) else 1.0


class Body:
    """The moving cage. Give it goal places frame by frame, it returns node places."""

    def __init__(self, cage, W, omega, damp, vol, limit, grip, drive, bounce, gravity, dt, pin=None, reach=None, accuracy=1, stand=False, up=None):
        self.cage, self.W = cage, W
        self.sub = max(1, int(np.ceil(dt / STEP * accuracy - 1e-6)))
        self.h = h = dt / self.sub
        self.vol, self.limit, self.grip, self.drive, self.g = vol, limit, grip, drive, gravity
        if up is not None:
            omega = omega * SLOW
        self.omega = omega
        n = len(cage.ids)
        cells = cage.cells
        s = np.where(cage.solid, 1.0, AIR)
        self.m = m = np.bincount(cells.ravel(), np.repeat(s, 8), n) / 8.0
        self.pinned = pin is not None
        p = pin if self.pinned else np.zeros(n)
        self.levels = Levels(cage, np.asarray(up, float)) if self.pinned and up is not None else None
        k = np.zeros(cage.nparts)
        big = np.argsort(-np.bincount(cage.part, minlength=cage.nparts))
        for i in big[:16]:
            k[i] = omega ** 2 / _speed(cage, i, vol, p, self.levels)
        k[big[16:]] = np.median(k[big[:16]])
        kc = k[cage.part[cells[:, 0]]] * s
        if self.levels:
            kc = kc * self.levels.strong
        self.kc = kc
        A = np.zeros((n, n))
        tot = kc * (1 + vol)
        np.add.at(A, (np.repeat(cells, 8, 1).ravel(), np.tile(cells, (1, 8)).ravel()), (tot[:, None] * (np.eye(8) - 1 / 8.0).ravel()[None]).ravel())
        self.hold = k[cage.part] * p * 40.0 * (1 + vol)
        A[np.arange(n), np.arange(n)] += m / h ** 2 + self.hold
        self.inv = np.linalg.inv(A)
        if self.levels:                         # along the way up the slices add their own resistance
            C = self.levels.slope
            self.lift = C.T @ (C * (self.levels.force * k[self.levels.piece])[:, None])
            self.tall = np.linalg.inv(A + self.lift)
        self.fixed = p > 0.99
        self.free = 1 - p
        if self.pinned:
            self.cap = (0.35 + 0.75 * limit) * (reach + 0.3 * cage.h)
        self.damp = max(0.0, damp - 0.5 * omega * h) if omega * h < 1 else 0.0
        self.bounce, self.stand = bounce, stand is not None and stand is not False
        self.level = stand if self.stand else None      # turns the start position so that the base is level
        part = cage.part
        self.pm = np.zeros((cage.nparts, n))
        self.pm[part, np.arange(n)] = m
        self.mass = self.pm.sum(1)
        self.of = part[W.argmax(1)]             # piece of every surface point
        self.hit = np.zeros(cage.nparts)        # speed of the last landing
        self.hitn = np.tile((0.0, 0.0, 1.0), (cage.nparts, 1))
        self.on, self.driven = np.zeros(cage.nparts, bool), np.zeros(cage.nparts, bool)     # touches something, something that moves
        self.calm = np.ones(cage.nparts)
        self.rise = np.zeros(cage.nparts)
        self.slide, self.stay = None, np.zeros(cage.nparts)     # the way back to its own shape, and how long it has been calm
        self.lid = np.full(cage.nparts, np.inf)         # how fast it may leave the floor again
        self.quick = np.ones(cage.nparts)
        self.near = np.ones(cage.nparts)                # 1 while it is upright, 0 once it fell over
        self.air, self.jumps = np.zeros(cage.nparts), np.zeros(cage.nparts)     # time since it touched something, landings so far
        self.push = 1.5 * np.sqrt(gravity * cage.size)
        self.beside = np.zeros((0, 2), int) if self.pinned else cage.beside()
        self.struck = np.zeros(cage.nparts, bool)       # has it hit something else than the floor
        self.floor = 0                                  # that many of the contacts, the first ones, are the floor
        self.hangs, self.falls = np.zeros(cage.nparts, bool), np.zeros(cage.nparts, bool)       # is its middle over nothing, and does it tip off for that
        self.loose, self.tips = np.zeros(cage.nparts), np.zeros(cage.nparts)    # how long it has been still like that, and how often it tipped off
        self.top = np.zeros((cage.nparts, 2))           # which way it leans
        self.place, self.under = None, None             # where its surface is in the world, and how high something else is below a spot there
        self.folded, self.tied = np.zeros(cage.nparts, bool), np.zeros(cage.nparts)     # is a piece folded over, and for how long
        self.x = self.v = None

    def start(self, goal, speed):
        self.x, self.v = goal.copy(), speed.copy()
        self.last = self.before = goal.copy()
        c = self.cage.part
        self.x0 = goal - (self.pm @ goal / self.mass[:, None])[c]
        if self.stand:                          # level slices of every piece
            self.x0 = self.x0 @ self.level.T
            z = np.round((goal @ self.level.T)[:, 2] / self.cage.h).astype(int)
            _, lay = np.unique(np.stack((c, z)), axis=1, return_inverse=True)
            self.slice = lay.reshape(-1)
            S = np.zeros((self.slice.max() + 1, len(goal)))
            S[self.slice, np.arange(len(goal))] = self.m
            self.sm = S / S.sum(1)[:, None]
            self.smid = self.sm @ self.x0

    def shape(self, off):
        """off: rest corner offsets in the world, (8,3) for a rigid object or (cells,8,3) for a rigged one."""
        off = off if off.ndim == 3 else off[None]
        q = np.matmul(off.transpose(0, 2, 1), off)
        t = np.trace(q, axis1=1, axis2=2)[:, None, None]
        self.off, self.offt = off, off.transpose(0, 2, 1)
        self.oinv = np.matmul(off, np.linalg.inv(q + np.eye(3) * (1e-7 * t + 1e-30)))

    def _solve(self, y, goal):
        cells = self.cage.cells
        rhs0 = y * (self.m / self.h ** 2)[:, None] + goal * self.hold[:, None]
        x = y
        n = len(x)
        flat = cells.ravel()
        if self.levels:
            up = self.levels.way(goal)
            level = self.lift @ (goal @ up)
        for _ in range(2):
            X = x[cells]
            X = X - X.mean(1, keepdims=True)
            F = np.matmul(X.transpose(0, 2, 1), self.oinv)
            R = rotation(F)
            V = np.zeros_like(F)
            G = F
            for _ in range(2):              # nearest shape with the same volume
                C = cof(G)
                J = (G[:, :, 0] * C[:, :, 0]).sum(1)
                q = (C * C).sum((1, 2))
                D = C * (np.clip(1 - J, -0.7, 0.7) / np.maximum(q, 0.3))[:, None, None]
                V += D
                G = G + D
            T = np.matmul(self.off, (R + self.vol * V).transpose(0, 2, 1)) + self.vol * X
            T *= self.kc[:, None, None]
            T = T.reshape(-1, 3)
            rhs = rhs0 + np.stack([np.bincount(flat, T[:, a], n) for a in range(3)], 1)
            x = self.inv @ rhs
            self.R = R
            if self.levels:
                x = x + (self.tall @ (rhs @ up + level) - x @ up)[:, None] * up
        return x

    def _limit(self, x):
        """Cells may not stretch or flatten past the limit, and never turn inside out."""
        cells = self.cage.cells
        lo, hi = 1 / (1 + 1.3 * self.limit), 1 + self.limit
        edge = min(hi * hi - 1, 1 - lo * lo) * 0.98
        for turn in range(8):
            X = x[cells]
            X = X - X.mean(1, keepdims=True)
            F = np.matmul(X.transpose(0, 2, 1), self.oinv)
            C = cof(F)
            det = (F[:, :, 0] * C[:, :, 0]).sum(1)
            off = np.abs(np.matmul(F.transpose(0, 2, 1), F) - np.eye(3)).sum(2).max(1)
            bad = np.nonzero((off > edge) | (det < 0.3))[0]
            thin = np.nonzero((np.abs(det - 1) > 0.05) & (det >= 0.3))[0]
            if (len(bad) == 0 and len(thin) == 0) or (turn > 2 and not (np.abs(det - 1) > 0.25).any()):
                return x
            dF = np.zeros_like(F)
            if len(bad):
                U, s, Vt = np.linalg.svd(F[bad])
                sg = np.sign(np.linalg.det(np.matmul(U, Vt)))
                U[:, :, 2] *= sg[:, None]
                s[:, 2] *= sg
                s = np.clip(s, lo, hi)
                for _ in range(3):              # same volume again
                    s = np.clip(s * np.cbrt(1 / s.prod(1))[:, None], lo, hi)
                dF[bad] = np.matmul(U * s[:, None, :], Vt) - F[bad]
            if len(thin):
                gap = 1 - det[thin]
                gap -= np.sign(gap) * 0.05
                dF[thin] += C[thin] * (gap / np.maximum((C[thin] ** 2).sum((1, 2)), 0.3))[:, None, None]
            i = np.nonzero(np.abs(dF).max((1, 2)) > 0)[0]
            o = self.off if len(self.off) == 1 else self.off[i]
            d = np.matmul(o, dF[i].transpose(0, 2, 1)).reshape(-1, 3)
            w = np.repeat(np.where(self.cage.solid[i], 1.0, AIR), 8)
            f = cells[i].ravel()
            tot = np.maximum(self.m, np.bincount(f, w, len(x)) + 1e-9)
            x = x + np.stack([np.bincount(f, w * d[:, a], len(x)) for a in range(3)], 1) / tot[:, None] * (0.9 * self.free)[:, None]
        return x

    def _unfold(self, x):
        """A hard hit on one side can turn a few layers right over, as one block. No cell is inside out then, so nothing above sees it, and two
        cells turned by 180 degrees do not pull on each other any more: the foot of a bottle stayed inside the bottle. So once two neighbours are
        a fold, that piece bends over more cells instead, like a joint with a stop, until it is open. Nothing else is touched, and
        nothing at all in a drop on the bare floor."""
        a, b = self.beside.T
        if not len(a) or not self.struck.any():
            return x
        part = self.cage.part[self.cage.cells[a, 0]]
        t = (self.R[a] * self.R[b]).sum((1, 2))             # 1 + 2 cos of the angle between them
        turned = np.cos(np.radians((FOLD, BEND))) * 2 + 1
        if not self.folded.any() and t.min() > turned[0]:
            self.tied[:] = 0
            return x
        new = np.zeros(self.cage.nparts, bool)
        new[part[t < turned[0]]] = True
        for p in np.nonzero(new & self.struck & ~self.folded)[0]:
            R = self.R[self.cage.solid & (self.cage.part[self.cage.cells[:, 0]] == p)]
            self.folded[p] = ((R * rotation(R.mean(0)[None])).sum((1, 2)) < 2).mean() > PART      # turned more than 60 degrees against the rest
        me = self.folded[part]
        if not me.any():
            return x
        a, b, bent = a[me], b[me], t[me] < turned[1]
        ids, inv = np.unique(np.concatenate((a, b)), return_inverse=True)
        a, b = np.split(inv.reshape(-1), 2)
        cells = self.cage.cells[ids]
        off = self.off if len(self.off) == 1 else self.off[ids]
        oinv = self.oinv if len(self.oinv) == 1 else self.oinv[ids]
        e = off[:, NEXT] - off[:, :, None]
        hand = (e[:, :, 0] * np.cross(e[:, :, 1], e[:, :, 2])).sum(2)       # volume at every corner of a cell at rest, with its sign
        most, n, flat = np.radians(BEND), len(x), cells.ravel()
        tot = np.maximum(self.m, np.bincount(flat, minlength=n))
        y = x
        for turn in range(ROUNDS):
            X = y[cells]
            X = X - X.mean(1, keepdims=True)
            F = np.matmul(X.transpose(0, 2, 1), oinv)
            R0 = R = rotation(F)
            for _ in range(24):
                w, ang = _turn(np.matmul(R[b], R[a].transpose(0, 2, 1)))
                over = np.maximum(ang - most, 0)
                if over.max() < 0.02:
                    break
                go = w * (0.5 * over)[:, None]
                k = np.maximum(np.bincount(a, over > 0, len(ids)) + np.bincount(b, over > 0, len(ids)), 1)
                go = np.stack([np.bincount(a, go[:, i], len(ids)) - np.bincount(b, go[:, i], len(ids)) for i in range(3)], 1) / k[:, None]
                R = np.matmul(_spun(go), R)
            e = X[:, NEXT] - X[:, :, None]       # the three edges at every corner: which corners are turned over?
            crossed = ((e[:, :, 0] * np.cross(e[:, :, 1], e[:, :, 2])).sum(2) / np.where(hand == 0, 1e-30, hand) < 0.05).any(1)
            if turn == 0:                                       # open again, and stays so until the next one
                piece = self.cage.part[cells[:, 0]]
                self.folded[:] = False
                self.folded[piece[crossed]] = self.folded[piece[a[bent]]] = True
                hard = np.zeros(self.cage.nparts, bool)
                hard[piece[crossed]] = hard[piece[a[t[me] < turned[0]]]] = True
                self.tied = np.where(hard, self.tied + self.h, 0)
                knot = np.clip((self.tied - KNOT) / KNOT, 0, 1)
                free = knot[piece] > 0
            R = np.where(free[:, None, None], R0, R)            # a knot is not held by its joints, they pull it tight
            crossed &= ~free
            if not crossed.any() and (R == R0).all():
                break
            G = np.matmul(np.matmul(R, R0.transpose(0, 2, 1)), F)
            d = np.matmul(off, (G - F).transpose(0, 2, 1))
            if crossed.any():                                   # those get straight edges again
                d[crossed] = (np.matmul(off, G.transpose(0, 2, 1)) - X)[crossed]
            d = d.reshape(-1, 3)
            y = y + np.stack([np.bincount(flat, d[:, i], n) for i in range(3)], 1) / tot[:, None]
        if knot.any():                                          # it does not open by itself: back to its own shape as a whole
            part = self.cage.part
            c = (self.pm @ y / self.mass[:, None])[part]
            A = np.einsum("pn,na,nb->pab", self.pm, y - c, self.x0, optimize=True)
            own = np.einsum("nab,nb->na", rotation(A / np.maximum(np.trace(A, axis1=1, axis2=2), 1e-30)[:, None, None])[part], self.x0) + c
            y = y + (own - y) * (knot * min(1, HOME * self.h))[part][:, None]
        if y is x:
            return x
        y = self._inner(x, y)
        d = y - x
        far = np.linalg.norm(d, axis=1).max()
        return x + d * min(1.0, QUICK * self.push * self.h / max(far, 1e-30))

    def _contact(self, x, prev, hits):
        """hits(points, moved) gives (which, normal, depth, how the other surface moved)."""
        self.on[:] = self.driven[:] = False
        self.dip = np.zeros(0, int), np.zeros((0, 3)), np.zeros(0)
        was = self.W @ prev
        for it in range(3):
            p = self.W @ x
            moved = p - was
            r = hits(p, moved, it)
            if r is None:
                break
            i, nrm, deep, other = r
            if it == 0:
                self.dip = i, nrm, deep
            rel = moved[i] - other
            come = np.maximum(-(rel * nrm).sum(1), 0)
            deep = np.minimum(deep, np.maximum(come, 0) + self.push * self.h)
            side = rel - (rel * nrm).sum(1)[:, None] * nrm
            ln = np.linalg.norm(side, axis=1)
            stick = np.minimum(1.0, self.grip * deep / np.maximum(ln, 1e-12))
            d = nrm * deep[:, None] - side * stick[:, None]
            Wi = self.W[i]
            slip = self._slip(x - prev, i, nrm, -side * stick[:, None], other) if self.stand else 0
            x = x + (Wi.T @ d) / (Wi.sum(0) + 0.03)[:, None] * self.free[:, None] - slip
            who = self.of[i]
            self.on[who] = True
            self.driven[who[np.abs(other).max(1) > 0.01 * self.push * self.h]] = True      # an older jelly at rest still trembles a hair, that does not count
            for a in range(3):
                self.hitn[:, a] = np.where(self.on, np.bincount(who, nrm[:, a] * deep + 1e-12 * nrm[:, a], len(self.on)), self.hitn[:, a])
        return x

    def _tip(self, x):
        """Its middle is not over the thing it touches, and it leans away from it: that cannot carry it. If it hardly moves there, held upright on
        the last bit of its rim, that lets go and its own weight tips it off. Never on the bare floor."""
        i, nrm, _ = self.dip
        up = self.struck.copy()
        up[self.of[i[:self.floor]]] = False
        up |= self.falls & (self.tips > 1)              # held up twice and tipped off twice: now it stays let go where it leans on the floor too
        i, nrm = i[self.floor:], nrm[self.floor:]
        self.hangs[:] = False
        self.falls &= up & (self.air < 0.04)
        self.loose[~up] = 0
        if not len(i):
            return
        mid, go = self.pm @ x / self.mass[:, None], np.linalg.norm(self.pm @ self.v / self.mass[:, None], axis=1)
        for k in np.unique(self.of[i]):
            j = i[(self.of[i] == k) & (nrm[:, 2] > 0.3)]
            if len(j):
                far = ((self.W[j] @ x - mid[k])[:, :2] @ ROUND.T).min(0)        # is all of it to one side of its middle?
                d = far.argmax()
                self.hangs[k] = up[k] and far[d] > 0.02 * self.cage.size and (ROUND[d] @ self.top[k] < 0 or not self.top[k].any())
                if self.hangs[k]:               # a wobbly one touches with a few points only: is there really nothing below its middle?
                    w = self.place[j]
                    self.hangs[k] = self.under(w[0] + mid[k] - self.W[j[0]] @ x) < w[:, 2].min() - 0.08 * self.cage.size
                self.loose[k] = self.loose[k] + self.h if self.hangs[k] and (self.falls[k] or go[k] < 0.02 * self.push) else 0
                self.tips[k] += self.loose[k] > 0.1 and not self.falls[k]
                self.falls[k] = self.loose[k] > 0.1

    def _slip(self, moved, i, nrm, grip, other):
        """What stands lands where it stood: the grip of a level floor may stop a piece as a whole, but not push it aside.
        A lopsided one tips a little as it lands and its foot swings out. Held by the floor, that threw it to the other side, and the bounce carried it on."""
        flat = (nrm[:, 2] > 0.999) & (np.abs(other).max(1) < 1e-3 * self.push * self.h)
        Wi, M = self.W[i], self.mass[:, None]
        push = self.pm @ ((Wi.T @ (grip * flat[:, None])) / (Wi.sum(0) + 0.03)[:, None]) / M * (1, 1, 0)
        go = self.pm @ moved / M * (1, 1, 0)
        stop = np.clip(-(push * go).sum(1) / np.maximum((go * go).sum(1), 1e-30), 0, 1)
        return ((push + go * stop[:, None]) * self.near[:, None])[self.cage.part]

    def _spin(self, r, v):
        """How fast every piece turns as a whole. r: places around its centre, v: speeds without the drift."""
        L = self.pm @ cross(r, v)
        I = -np.einsum("pn,na,nb->pab", self.pm, r, r, optimize=True)
        tr = -np.trace(I, axis1=1, axis2=2)
        I[:, (0, 1, 2), (0, 1, 2)] += (tr + 1e-9 * tr + 1e-30)[:, None]
        return np.linalg.solve(I, L[:, :, None])[:, :, 0]

    def _inner(self, x, y):
        """From x to y without moving or turning a piece as a whole: what holds a body together cannot push it around."""
        if y is x:
            return x
        part, M = self.cage.part, self.mass[:, None]
        r, d = x - (self.pm @ x / M)[part], y - x
        d = d - (self.pm @ d / M)[part]
        return x + d - cross(self._spin(r, d)[part], r)

    OWN = 0.25, 5.0         # how calm it has to be, and how fast it finds its own shape again (per second)

    def _still(self):
        """0 while it wobbles, 1 once it lies calm for a while: then nothing inside holds it back from its own shape, like a limb that folded over."""
        t = np.clip((self.stay - 0.3) / 0.4, 0, 1)
        return t * t * (3 - 2 * t)

    def _carry(self, x, y):
        """The floor pushes from x to y. Once it calms down its weight lifts the body as a whole and it goes back to its own shape, or it would stay squashed."""
        part, own = self.cage.part, self.mass * self.g * self.h ** 2
        calm = np.exp(-(self.calm / self.OWN[0]) ** 2) * self.on
        push = np.maximum((self.pm @ (y - x) * unit(self.hitn)).sum(1), 0)
        self.stay = np.where(self.driven | (push > 4 * own + 0.02 * self.push * self.h * self.mass), 0, np.maximum(self.stay + self.h * np.where(self.on, calm, -8), 0))
        if calm.max() < 1e-3:
            return y
        share = np.maximum(calm * np.minimum(1, own / np.maximum(push, 1e-30)), self._still())
        y = y - share[part][:, None] * (self._inner(x, y) - x)
        i, nrm, deep = self.dip                 # and all of it comes out of the floor, even if it stands on a single point
        left = np.zeros(len(own))
        np.maximum.at(left, self.of[i], deep - ((self.W[i] @ (y - x)) * nrm).sum(1))
        left[self.hangs] = 0                    # but nothing is hoisted straight up onto an edge that cannot carry it, there the push turns it too
        left = np.maximum(left - 0.004 * self.cage.size, 0)     # a hair may stay, or something on two points starts to rock
        y = y + (unit(self.hitn) * (left * share)[:, None])[part]
        c = (self.pm @ y / self.mass[:, None])[part]
        A = np.einsum("pn,na,nb->pab", self.pm, y - c, self.x0, optimize=True)
        R = rotation(A / np.maximum(np.trace(A, axis1=1, axis2=2), 1e-30)[:, None, None])
        back = np.einsum("nab,nb->na", R[part], self.x0) + c - y
        self.slide = back * np.minimum(1, calm * self.OWN[1] * self.h)[part][:, None]
        return y

    def _flat(self, r):
        """How long the push back of a landing lasts, 1 for anything at least half as thick as it is long. A flat thing is off the floor sooner, it would go on rising by itself in the air."""
        A = np.einsum("pn,na,nb->pab", self.pm, r, self.x0, optimize=True)
        R = rotation(A / np.maximum(np.trace(A, axis1=1, axis2=2), 1e-30)[:, None, None])
        n = np.einsum("pab,pa->pb", R, unit(self.hitn))         # the way up as its own shape sees it
        z = ((self.W @ self.x0) * n[self.of]).sum(1)
        hi, lo = np.full(len(n), -np.inf), np.full(len(n), np.inf)
        np.maximum.at(hi, self.of, z)
        np.minimum.at(lo, self.of, z)
        return np.clip(np.where(hi > lo, hi - lo, np.inf) / (0.5 * self.cage.size), 0.1, 1.0)

    def _calm(self, v, vg):
        """Take energy out of the wobble only. The fall and the spin of the whole body stay."""
        amt = 2 * self.damp * self.omega * self.h
        if self.pinned:
            low, much = (SMALL, LATE) if self.levels else (0.01, 0.1)      # the last small swings die out sooner
            slow = np.exp(-np.abs(self.x - self.last).max() / (low * self.cage.size))
            return vg + (v - vg) * np.exp(-amt - much * slow * self.omega * self.h)
        part, h = self.cage.part, self.h
        x, m, M = self.x, self.m[:, None], self.mass[:, None]
        c, vc = self.pm @ x / M, self.pm @ v / M
        r = x - c[part]
        w = self._spin(r, v - vc[part])
        flat = v - (vc[part] + cross(w[part], r))
        fade = np.full(len(x), np.exp(-amt))
        on = self.on
        new = on & (self.air > 0.04)
        self.jumps += new
        if new.any():
            self.quick = np.where(new, self._flat(r), self.quick)
        self.air = np.where(on, 0, self.air + h)
        keen = self.bounce * 0.75 ** np.maximum(self.jumps - 2, 0)      # from the third landing on it gets tired, or a very soft one bounces for ever
        if on.any():
            lively = np.sqrt((self.pm @ (flat * flat)).sum(1) / self.mass) / max(self.push, 1e-12)
            self.calm += (lively - self.calm) * min(1, 6 * h)       # small shivers on the floor die out
            quiet = on & (self.rise <= 0)
            fade = fade * np.exp(-np.where(quiet, 14 * h * np.exp(-(self.calm / 0.05) ** 2), 0))[part]
            n = unit(self.hitn)
            up = (vc * n).sum(1)
            small = 0.12 * self.push
            down = on & (-up > np.maximum(self.hit, small))
            self.hit[down] = -up[down]
            self.lid[down] = (keen * self.hit)[down]
            fast = np.where(on & ~self.driven, np.maximum(up - self.lid, 0), 0)
            vc, up = vc - n * fast[:, None], up - fast
            self.rise = np.where(on & (up > -0.02 * self.push) & (self.hit > small) & (self.rise <= 0), 2.0 / self.omega * self.quick, self.rise)
            self.hit[on & (self.rise <= 0)] *= 1 - 3 * h
            sp = (np.linalg.norm(vc, axis=1) + np.linalg.norm(w, axis=1) * self.cage.size / 2) / max(self.push, 1e-12)
            slow = np.where(quiet & (self.hit <= small), 1 - np.minimum(0.5, h * (0.8 + 4 * np.exp(-sp / 0.05))), 1.0)
            vc, w = vc * slow[:, None], w * slow[:, None]
        if self.stand:                      # a flat base keeps standing instead of tipping over by itself
            A = np.einsum("pn,na,nb->pab", self.pm, r, self.x0, optimize=True)
            Rz = rotation(A / np.maximum(np.trace(A, axis1=1, axis2=2), 1e-30)[:, None, None])[:, :, 2]
            lean = np.stack((Rz[:, 1], -Rz[:, 0], np.zeros(len(Rz))), 1)
            near = np.clip((Rz[:, 2] - 0.5) / 0.3, 0, 1)[:, None]    # also in the air, or it lands on its side after a bounce
            self.top = Rz[:, :2] * (near > 0)
            near = near * ~self.falls[:, None]
            self.near = near[:, 0]
            w = w + near * (lean * h * 6 * self.g / self.cage.size - w * (1, 1, 0) * min(0.5, 5 * h * np.sqrt(self.g / self.cage.size)))
            k = 14 * self.g / self.cage.size
            lean = (self.sm @ r - self.smid) * (1, 1, 0)
            sway = self.sm @ flat * (1, 1, 0)
            k2 = (near * on[:, None])[part[self.sm.argmax(1)]] * h
            flat = flat - (k2 * (k * lean + 1.2 * np.sqrt(k) * sway))[self.slice]
        go = self.rise > 0                      # the push back, spread over the time the body needs to unfold
        if go.any():
            n = unit(self.hitn)
            want, up = keen * self.hit, (vc * n).sum(1)
            add = np.where(go, np.clip(want - up, 0, self.hit * h * self.omega / 1.3 / self.quick), 0)
            high = (r * n[part]).sum(1)
            far = np.zeros(len(M))
            np.maximum.at(far, part, np.abs(high))
            flat = flat + n[part] * (add[part] * (1 + 0.4 * high / np.maximum(far[part], 1e-12)))[:, None]
            self.rise = self.rise - h
            over = go & ((self.rise <= 0) | (up >= 0.97 * want))
            self.rise[over], self.hit[over] = 0, 0
        if self.stay.max() > 0.3:
            fade = fade * (1 - self._still())[part]
        return vc[part] + cross(w[part], r) + flat * fade[:, None]

    def frame(self, goals, hits=None, tick=None):
        """Run one frame. goals: node goals at every step of it, first one = where the last frame ended."""
        h = self.h
        top = 60 * self.push + 1e-9
        for s in range(self.sub):
            if tick:
                tick(s)
            g0, g1 = goals[s], goals[s + 1]
            y = self.x + h * self.v
            if self.pinned:
                gm = goals[s - 1] if s else self.before
                y = y + (1 - self.drive) * (g1 - 2 * g0 + gm)
            else:
                y[:, 2] -= self.g * h * h
            x = self._solve(y, g1)
            x = self._limit(x) if self.pinned else self._unfold(self._inner(x, self._limit(x)))
            if not self.pinned and self.stay.max() > 0.3:
                x = x + self._still()[self.cage.part][:, None] * (y - self._inner(y, x))
            if self.pinned:
                u = x - g1
                r = np.linalg.norm(u, axis=1) / self.cap
                k = np.where(r > 0.6, (0.6 + 0.4 * np.tanh((r - 0.6) / 0.4)) / np.maximum(r, 1e-9), 1.0)
                x = g1 + u * k[:, None]
                x[self.fixed] = g1[self.fixed]
            if hits is not None:
                y = x
                x = self._contact(x, self.x, hits)
                if not self.pinned:
                    self._tip(x)
                    x = self._carry(y, x)
            v = (x - self.x) / h
            if not np.isfinite(x).all():    # never let a bad number through
                x, v = g1.copy(), (g1 - g0) / h
            vg = (g1 - g0) / h
            if not self.pinned:
                n = np.linalg.norm(v, axis=1)
                f = n > top + np.abs(vg).max()
                if f.any():
                    v[f] *= ((top + np.abs(vg).max()) / n[f])[:, None]
            self.x, self.last = x, g1
            self.v = self._calm(v, vg)
            if self.slide is not None:          # a slow way back, it does not add any speed
                self.x, self.slide = self.x + self.slide, None
            self.before = g0
        return self.x


def trail(X, G, cage, levels, omega, dt):
    """What stands and sways bends like jelly: the base follows at once, the middle later, the top last. And it gets a bit
    lower and wider at the end of a swing, longer and thinner on the way through, with the same volume.
    X: node places of every frame, G: where the nodes belong. Slices only move as a whole, so nothing can fold."""
    U = X - G
    n = len(U)
    w = cage.rest @ cage.B.T @ levels.up
    low = np.full(cage.nparts, np.inf)
    np.minimum.at(low, cage.part, w)
    tall = np.zeros(cage.nparts)
    np.maximum.at(tall, cage.part, w - low[cage.part])
    high = (w - low[cage.part]) / np.maximum(tall[cage.part], 1e-12)
    t = np.clip(np.arange(n)[:, None] - min(LAG[0] / omega, LAG[1]) / dt * high * (1.5 - 0.5 * high), 0, n - 1)
    i = np.minimum(t.astype(int), max(n - 2, 0))
    f = (t - i)[:, :, None]
    a, b, c, d = (U[np.clip(i + k, 0, n - 1), np.arange(U.shape[1])] for k in (-1, 0, 1, 2))
    V = b + f * ((c - a) / 2 + f * (a - 2.5 * b + 2 * c - d / 2 + f * (1.5 * (b - c) + (d - a) / 2)))
    V = V * (high * (3 - TOP - (2 - TOP) * high))[None, :, None]
    m = np.bincount(cage.part, minlength=cage.nparts)
    S = np.zeros((cage.nparts, len(w)))
    S[cage.part, np.arange(len(w))] = 1 / m[cage.part]
    ups = np.stack([levels.way(g) for g in G])
    side = np.einsum("pn,fna->fpa", S, V)
    side = 2 * (side - np.einsum("fpa,fa->fp", side, ups)[:, :, None] * ups[:, None]) / cage.size
    go = np.gradient(side, axis=0) / (omega * dt) if n > 1 else side * 0
    wide = 0.5 * SQUASH * ((side ** 2).sum(2) - (go ** 2).sum(2))
    wide = 0.05 * np.tanh(wide / 0.05)
    r = np.clip(high / 0.3, 0, 1)
    r = r * r * (3 - 2 * r)
    q = np.linspace(0, 1, 33)
    rq = np.clip(q / 0.3, 0, 1)
    rq = rq * rq * (3 - 2 * rq)
    for k in np.nonzero(np.abs(wide).max(1) > 1e-6)[0]:
        up = ups[k]
        g = G[k] - (S @ G[k])[cage.part]
        g = g - (g @ up)[:, None] * up
        V[k] += g * (wide[k][cage.part] * r)[:, None]
        for p in range(cage.nparts):
            me = cage.part == p
            y = (1 + wide[k, p] * rq) ** -2 - 1
            y = np.concatenate(([0], np.cumsum((y[1:] + y[:-1]) / 2))) / 32
            V[k][me] += (np.interp(high[me], q, y) * tall[p])[:, None] * up
    return G + V
