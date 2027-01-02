# SPDX-License-Identifier: GPL-3.0-or-later
"""Reads the scene, runs the solver and stores the result in the file."""
from contextlib import contextmanager
import json
import math
import random
import time
import zlib
import numpy as np
import bpy
from mathutils.bvhtree import BVHTree
from . import lean, nodes, skin, solver

TYPES = {"MESH", "CURVE", "SURFACE", "FONT"}
RIGS = {"ARMATURE", "HOOK", "LATTICE", "MESH_DEFORM", "SURFACE_DEFORM", "CURVE"}
# these move the points but not Blender's undeformed coordinates, so for the textures the place before them is kept. Not with modifiers that want to come first
SHAPERS = {"SIMPLE_DEFORM", "DISPLACE", "CAST", "SMOOTH", "CORRECTIVE_SMOOTH", "LAPLACIANSMOOTH", "LAPLACIANDEFORM", "WARP", "WAVE", "SHRINKWRAP"}
FIRST = {"MULTIRES", "SOFT_BODY", "CLOTH", "COLLISION", "PARTICLE_SYSTEM"}
VIEW, RENDER = 120000, 1500000 if nodes.FREE else 400000      # most triangles after splitting: per part in the viewport, per jelly in the render. Less where they are stored in the file, before Blender 4.5
PANEL = {"show_expanded", "is_active", "use_pin_to_last", "type", "is_override_data", "execution_time", "persistent_uid"}      # of a modifier, has nothing to do with the shape
NONE = -1e9                 # "no floor" value in the stored frames
LIVE = ("mode", "feel", "softness", "wobble", "settle", "stretch", "keep", "group", "floor_on", "floor",
        "bounce", "gravity", "stand", "drop_from", "touch", "detail", "accuracy", "add_detail", "scene_range", "start", "end")


class Problem(Exception):
    """Something the user has to know, in plain words."""


# ---------------------------------------------------------------- who belongs to what

def owner(ob):
    """The object that carries the settings of the jelly this object is in, or None."""
    if ob is None or not hasattr(ob, "jellify_fx"):
        return None
    p = ob.jellify_fx
    if p.role == "MAIN":
        return ob
    if p.role == "PART" and p.main is not None and p.main.jellify_fx.role == "MAIN":
        return p.main
    return None


def members(main):
    return [main] + [o for o in bpy.data.objects if o != main and o.jellify_fx.role == "PART" and o.jellify_fx.main == main]


def ours(ob, name=nodes.MOVE):
    return next((m for m in ob.modifiers if nodes.is_ours(m, name)), None)


def cache_of(main):
    m = ours(main)
    return nodes.get(m, "Cache") if m else None


def span(main, scene):
    p = main.jellify_fx
    a, b = (scene.frame_start, scene.frame_end) if p.scene_range else (p.start, p.end)
    return a, max(a + 1, b)


def rate(scene):
    return scene.render.fps / scene.render.fps_base


def hitters(main, scene):
    """Objects this jelly bumps into: the picked ones, and jellies made before it."""
    p = main.jellify_fx
    mine = set(members(main))
    out = [c.ob for c in p.colliders if c.ob and c.ob not in mine and c.ob.name in scene.objects and c.ob.type in TYPES]
    if p.touch and p.mode == "DROP":
        for o in scene.objects:
            m = owner(o)
            if m and m != main and o not in out and (m.jellify_fx.born, m.name) < (p.born, main.name):
                out.append(o)
    return out


def line_up(main, scene):
    """What has to be baked for this jelly, in order: older ones it bumps into come first."""
    out = []

    def visit(m):
        for o in hitters(m, scene):
            h = owner(o)
            if h and h not in out and h != main and h.jellify_fx.born < m.jellify_fx.born and state(h, scene)[0] != "READY":
                visit(h)
        if m not in out:
            out.append(m)
    visit(main)
    return out


def made_of(o, maps=True):
    """Short text that changes with the shape of an object, its UV maps and the modifiers before the jelly."""
    out = []
    if o.type == "MESH":
        for data, name, n in [(o.data.vertices, "co", 3)] + [(u.uv, "vector", 2) for u in o.data.uv_layers if maps]:
            a = np.empty(len(data) * n, np.float32)
            data.foreach_get(name, a)
            out.append(zlib.crc32(a.tobytes()))
    moves = o.animation_data is not None and (o.animation_data.action or o.animation_data.drivers)
    for m in o.modifiers:
        if nodes.is_ours(m):
            break
        out.append([m.type] if moves else [m.type] + [round(x, 5) if isinstance(x, float) else x for x in (getattr(m, p.identifier) for p in m.bl_rna.properties if p.type in {"INT", "FLOAT", "BOOLEAN", "ENUM"} and p.identifier not in PANEL and not getattr(p, "is_array", False) and not (p.type == "ENUM" and p.is_enum_flag))])
    return out


def faces_of(o):
    """Short number that changes with the faces of a mesh: what bumps into it meets the faces, not the points."""
    if o.type != "MESH":
        return 0
    a = np.empty(len(o.data.loops), np.int32)
    o.data.loops.foreach_get("vertex_index", a)
    b = np.empty(len(o.data.polygons), np.int32)
    o.data.polygons.foreach_get("loop_start", b)
    return zlib.crc32(b.tobytes(), zlib.crc32(a.tobytes()))


def recipe(main, scene, new=False):
    """Everything the bake depends on, as text. If it changes, the bake is old. new: for a bake that is about to be made."""
    p = main.jellify_fx
    d = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in ((k, getattr(p, k)) for k in LIVE)}
    d["range"], d["fps"] = span(main, scene), round(rate(scene), 4)
    if not p.floor_on:
        d.pop("floor")
    who = members(main)
    d["who"] = sorted((o.name, len(o.data.vertices) if o.type == "MESH" else -1) for o in who)
    on = lean.all_of(who)
    if on:
        d["leaning"] = sorted((o.name, [s.material.name if s.material else "" for s in o.material_slots] if whole else 0) for o, (_, whole, _) in on.items())
    split = [o for o in who if ours(o) and (nodes.get(ours(o), "Kept") or 0) >= nodes.SPLIT]
    if split and not new:
        d["split"] = sorted((o.name, made_of(o)) for o in split)
    hit = []
    for o in hitters(main, scene):
        m = owner(o)
        c = cache_of(m) if m else None
        hit.append((o.name, c.get("stamp", "") if c else "") if m else (o.name, "", made_of(o, False), faces_of(o)))
    d["hit"] = hit
    return json.dumps(d, sort_keys=True)


def adopt(main, scene):
    """A bake from before the shape of what it bumps into was kept: when the file opens it gets the shape of now, so later edits count."""
    c = cache_of(main)
    if c is None or not c.get("recipe") or main.library:
        return
    try:
        x, now = json.loads(c["recipe"]), json.loads(recipe(main, scene))
        if x["hit"] != now["hit"] and _older(x["hit"], now["hit"]):
            c["recipe"] = json.dumps(dict(x, hit=now["hit"]), sort_keys=True)
    except Exception:                           # a damaged bake is shown as one, see state
        pass


def _older(x, y):
    """The same things to bump into, but less was written down about them."""
    return len(x) == len(y) and all(h == k[:len(h)] for h, k in zip(x, y)) and any(len(h) < len(k) for h, k in zip(x, y))


def state(main, scene):
    """NONE, OLD or READY, with a line for the panel. Never fails, whatever is in the file."""
    try:
        return _state(main, scene)
    except Exception:
        return "OLD", "Stored bake damaged. Bake again"


def _state(main, scene):
    c = cache_of(main)
    if c is None or not c.get("recipe"):
        return "NONE", "Not baked yet"
    a, b = c["recipe"], recipe(main, scene)
    if a != b:                                  # a bake from before the shape of what it bumps into was kept: that cannot be compared
        x, y = json.loads(a), json.loads(b)
        if _older(x["hit"], y["hit"]):
            b = json.dumps(dict(y, hit=x["hit"]), sort_keys=True)
    if a != b and nodes.FREE:                   # baked before Blender 4.5: modifiers have other settings there, only the mesh can be compared
        a, b = (json.dumps(dict(x, split=[[n, [i for i in v if isinstance(i, int)]] for n, v in x.get("split", ())]), sort_keys=True) for x in (json.loads(a), json.loads(b)))
    if a != b:
        a, b = json.loads(a), json.loads(b)
        if a.get("fps") != b.get("fps") and {k: v for k, v in a.items() if k != "fps"} == {k: v for k, v in b.items() if k != "fps"}:
            return "OLD", "Frame rate changed. Bake again"
        return "OLD", "Settings changed. Bake again"
    k = scene.frame_current - c["first"]
    names = c["watch"].split("\n")
    path = c.get("path")
    if path is not None and 0 <= k < c["frames"]:
        n = len(names)
        old = np.frombuffer(path, np.float32).reshape(c["frames"], n, 16)
        for i, nm in enumerate(names):
            o = bpy.data.objects.get(nm)
            if o is None:
                return "OLD", "An object is missing. Bake again"
            new = np.array(o.matrix_world, np.float32).ravel()
            if np.abs(new - old[k, i]).max() > 2e-3 * max(c["size"], 1e-6) + 1e-5 * np.abs(new).max():
                return "OLD", "Something moved. Bake again"
    return "READY", "Baked, frames %d to %d" % (c["first"], c["first"] + c["frames"] - 1)


# ---------------------------------------------------------------- reading meshes

def grab(ob, dg, attr=None):
    """Points, triangles and edges of an object as it is now, in its own space."""
    e = ob.evaluated_get(dg)
    try:
        me = e.to_mesh()
    except RuntimeError:
        me = None
    if me is None:
        return None
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    me.calc_loop_triangles()
    tri = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", tri)
    ed = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", ed)
    rest = None
    if attr and attr in me.attributes and len(me.attributes[attr].data) == n:
        rest = np.empty(n * 3, np.float32)
        me.attributes[attr].data.foreach_get("vector", rest)
        rest = rest.reshape(-1, 3).astype(float)
    r = {"co": co.reshape(-1, 3).astype(float), "tri": tri.reshape(-1, 3), "edge": ed.reshape(-1, 2), "rest": rest,
         "faces": len(me.polygons), "own_normals": bool(getattr(me, "has_custom_normals", False))}
    e.to_mesh_clear()
    ok = np.isfinite(r["co"]).all(1)
    if not ok.all():
        r["co"][~ok] = r["co"][ok].mean(0) if ok.any() else 0
    return r


def spread(co, tri, n, seed=0):
    """Even points on the surface, as triangle number and corner shares."""
    a, b, c = co[tri[:, 0]], co[tri[:, 1]], co[tri[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if not len(tri) or area.sum() <= 0:
        return np.zeros((0, 3), int), np.zeros((0, 3))
    cum = np.cumsum(area)
    r = np.random.default_rng(seed)
    t = np.minimum(np.searchsorted(cum, (np.arange(n) + 0.5) / n * cum[-1]), len(tri) - 1)
    s, v = np.sqrt(r.random(n)), r.random(n)
    return tri[t], np.stack((1 - s, s * (1 - v), s * v), 1)


def thin(p, n):
    """Pick about n points that cover p evenly, the outermost ones always in."""
    if len(p) <= n:
        return np.arange(len(p))
    mid = p.mean(0)
    ext = max(np.ptp(p, 0).max(), 1e-12)
    dirs = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if i or j or k], float)
    must = np.unique((p @ dirs.T).argmax(0))
    lo, hi = ext / 200, ext
    best = must
    order = np.argsort(-np.linalg.norm(p - mid, axis=1), kind="stable")
    low, back = p.min(0), np.arange(len(p), dtype=np.int32)[::-1]
    for _ in range(14):
        s = math.sqrt(lo * hi)
        key = np.floor((p - low) / s).astype(np.int64)
        d = key.max(0) + 1
        key = ((key[:, 0] * d[1] + key[:, 1]) * d[2] + key[:, 2])[order]
        box = np.full(d[0] * d[1] * d[2], -1, np.int32)
        box[key[::-1]] = back                   # the outermost point of every little box wins
        first = box[box >= 0]
        if len(first) > n:
            lo = s
        else:
            hi, best = s, order[first]
    return np.unique(np.concatenate((best, must)))


def apply4(M, p):
    return p @ M[:3, :3].T + M[:3, 3]


def mat(m):
    return np.array(m, float)


# ---------------------------------------------------------------- things to bump into

RAYS = [tuple(solver.unit(np.array([r]))[0].tolist()) for r in ((1, .13, .07), (.1, 1, .23), (-.17, -.21, 1))]
HOLD = 0.45     # how far something may push a wobbling jelly out of its own place, in parts of its size

class Hitter:
    """One collider. It may move, and it may bend."""

    def __init__(self, g, M, bends):
        self.ref, self.bends = M, bends
        co = apply4(M, g["co"])
        self.pick = None
        tri = g["tri"]
        if bends and len(tri) > 20000:          # a lighter copy, it has to be rebuilt every frame
            ext = max(np.ptp(co, 0).max(), 1e-9)
            key = np.floor((co - co.min(0)) / (ext / 60)).astype(np.int64)
            key = (key[:, 0] * 1000003 + key[:, 1]) * 1000003 + key[:, 2]
            _, first, inv = np.unique(key, return_index=True, return_inverse=True)
            tri = inv.reshape(-1)[tri]
            tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
            self.pick = first
            co = co[first]
        self.tri = tri
        e = np.sort(np.concatenate((tri[:, :2], tri[:, 1:], tri[:, ::2])), 1)
        e, cnt = np.unique(e, axis=0, return_counts=True)
        self.border = e[cnt == 1]               # where an open surface ends
        a, b, c = co[tri[:, 0]], co[tri[:, 1]], co[tri[:, 2]]
        mid = co.mean(0) if len(co) else 0
        vol = np.einsum("ij,ij->", a - mid, np.cross(b - mid, c - mid)) / 6
        big = max(np.ptp(co, 0).max(), 1e-12) ** 3 if len(co) else 1
        self.closed = bool(len(cnt) and (cnt % 2 == 0).all() and abs(vol) > 1e-6 * big)
        if vol < 0:
            self.tri = tri[:, ::-1]
        self.count = len(g["co"])
        self.build(co)
        self.free = None

    def build(self, co):
        self.co = co
        self.tree = BVHTree.FromPolygons(co.tolist(), self.tri.tolist(), epsilon=0.0)
        self.lo, self.hi = co.min(0), co.max(0)

    def begin(self, M0, M1, co=None):
        """Get ready for one frame, from place M0 to M1."""
        if self.bends:
            if co is not None and len(co) == self.count:
                old = self.co
                co = apply4(M1, co)
                co = co[self.pick] if self.pick is not None else co
                self.build(co)
                self.shift = co - old
            else:
                self.shift = np.zeros_like(self.co)
            self.r0 = self.r1 = np.eye(4)
        else:
            inv = np.linalg.pinv(self.ref)
            self.r0, self.r1 = M0 @ inv, M1 @ inv

    def within(self, p):
        """Is p really inside? Being behind the closest face does not prove it: beyond a sharp rim, or where a thin leaf is folded through
        itself, points far outside are behind one too. So count the way out along three rays, into it and out of it again."""
        yes = 0
        hop = 1e-6 * max((self.hi - self.lo).tolist())
        for n, r in enumerate(RAYS):
            q, turns = p, 0
            for _ in range(99):
                hit, nor, _, _ = self.tree.ray_cast(q, r)
                if hit is None:
                    break
                turns += 1 if nor[0] * r[0] + nor[1] * r[1] + nor[2] * r[2] > 0 else -1
                q = (hit[0] + r[0] * hop, hit[1] + r[1] * hop, hit[2] + r[2] * hop)
            yes += turns != 0
            if yes != 1 and n:                  # two of the three agree
                break
        return yes > 1

    def rim(self, a, b, most):
        """The surface points a and b of the jelly are both free, but does something thin stick in between them, like the edge of a sheet
        or a leaf? Gives which way the line between them comes free of that edge, how far, and the face. None: nothing there, or deeper in than most."""
        d = [y - x for x, y in zip(a, b)]
        hit, nor, fi, _ = self.tree.ray_cast(a, d, math.dist(a, b))
        if hit is None:
            return None
        if not self.closed:
            if not len(self.border):
                return None
            u, v = self.co[self.border[:, 0]], self.co[self.border[:, 1]] - self.co[self.border[:, 0]]
            t = np.clip(((np.array(hit) - u) * v).sum(1) / np.maximum((v * v).sum(1), 1e-30), 0, 1)
            way = u + t[:, None] * v - np.array(hit)
            far = np.linalg.norm(way, axis=1)
            k = far.argmin()
            return self.off(d, nor, way[k], fi) if 1e-9 < far[k] < most else None
        back, other, _, _ = self.tree.ray_cast(b, [-x for x in d], math.dist(a, b))
        if back is None or nor.dot(other) > -0.3:       # a corner of something thick
            return None
        mid, best = (hit + back) / 2, None
        n = (nor - other).normalized()
        x = n.orthogonal().normalized()
        y = n.cross(x)
        for k in range(16):
            t = x * math.cos(k * math.pi / 8) + y * math.sin(k * math.pi / 8)
            _, out, _, far = self.tree.ray_cast(mid, t, most)
            if out is not None and out.dot(t) > 0.5 and (best is None or far < best.length):
                best = t * far
        return best and self.off(d, n, best, fi)

    @staticmethod
    def off(line, nor, way, fi):
        """An edge that lies `way` from the spot: a line that crosses over it goes square to both, not along the surface.
        So what hangs over the edge of a shelf rests on it, and what falls past it is pushed aside."""
        n = solver.unit(np.cross(line, np.cross(nor, way)))
        far = float(n @ np.array(way))
        return (n, far, fi) if far >= 0 else (-n, -far, fi)

    def inside(self, p, gap):
        """How deep points p are in the surface as the frame begins, counted from the gap. 0: not touching."""
        q, out = apply4(np.linalg.pinv(self.r0), p), np.zeros(len(p))
        for s in np.nonzero(((q > self.lo - gap) & (q < self.hi + gap)).all(1))[0]:
            a = q[s].tolist()
            loc, nor, _, dist = self.tree.find_nearest(a)
            if loc is not None:
                deep = self.closed and sum((a[x] - loc[x]) * nor[x] for x in range(3)) < 0 and self.within(a)
                out[s] = max(gap + (dist if deep else -dist), 0)
        return out

    def under(self, p):
        """How high the surface is right below the spot p, as the frame ends. Nothing there: minus infinity."""
        try:
            I = np.linalg.inv(self.r1)
        except np.linalg.LinAlgError:
            return -np.inf
        hit = self.tree.ray_cast(apply4(I, p[None])[0].tolist(), (-I[:3, 2]).tolist())[0]
        return -np.inf if hit is None else apply4(self.r1, np.array(hit)[None])[0, 2]

    def test(self, p, was, a0, a1, reach, gap, let=0, links=None):
        """Where points p (at time a1 of the frame) go into the surface.
        let: a point that has been clear on the other side for this many steps is let go, the thing went through it. 0: never.
        links: pairs of points next to each other. The edge of something thin can slip in between."""
        R1 = self.r0 + (self.r1 - self.r0) * a1
        R0 = self.r0 + (self.r1 - self.r0) * a0
        try:
            I1 = np.linalg.inv(R1)
        except np.linalg.LinAlgError:
            return None
        q = apply4(I1, p)
        if self.free is None:
            self.free = apply4(np.linalg.pinv(R0), was)
            self.stuck = np.zeros(len(p), bool)
            self.past = np.zeros(len(p), int)
            self.fresh, self.quick = True, False
        if not self.quick:                      # has it ever shot along, far in a single step?
            box = np.array((self.lo, self.hi), float)
            self.quick = np.linalg.norm(apply4(R1, box) - apply4(R0, box), axis=1).max() > reach
        near = ((q > self.lo - reach) & (q < self.hi + reach)).all(1)
        far = ((self.free > self.lo - reach) & (self.free < self.hi + reach)).all(1)
        look = np.nonzero(near | far)[0]
        skip = ~(near | far)
        self.free[skip] = q[skip]
        self.stuck[skip] = False
        self.past[skip] = 0
        if len(look) == 0:
            self.fresh = False
            return None
        out, C, N, face = [], [], [], []
        off = np.full(len(p), np.inf)           # how far every free point is from the surface
        nearest, ray = self.tree.find_nearest, self.tree.ray_cast
        ql, fl = q[look].tolist(), self.free[look].tolist()
        for s, a, f in zip(look.tolist(), ql, fl):
            loc, nor, fi, dist = nearest(a)
            if loc is None:
                continue
            side = (a[0] - loc[0]) * nor[0] + (a[1] - loc[1]) * nor[1] + (a[2] - loc[2]) * nor[2]
            inside = self.closed and side < 0 and self.within(a)
            if self.fresh and inside:
                self.stuck[s] = True            # it already starts inside
            d = (a[0] - f[0], a[1] - f[1], a[2] - f[2])
            ln = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
            hit = (None,) * 4
            if ln > 1e-12 and not self.stuck[s] and dist <= ln * 1.001 + 1e-12:
                hit = ray(f, d, ln)
                if self.bends and self.closed and hit[0] is not None and hit[1][0] * d[0] + hit[1][1] * d[1] + hit[1][2] * d[2] > 0:
                    hit = (None,) * 4           # the surface moved over its last free spot: it comes out from inside, it did not go through
                if hit[0] is not None and not let and self.closed and not inside and not self.quick:
                    back = ray(a, (-d[0], -d[1], -d[2]), ln)
                    if (back[0] is None or hit[1].dot(back[1]) > -0.3) and ray(hit[0] - hit[1] * 1e-3 * reach, -hit[1], reach)[0] is None:
                        hit = (None,) * 4       # only round a corner of something thick: held to its last free spot there, a bottle hung from it in the air
            if hit[0] is None:
                self.past[s] = 0
                if inside and dist < 4 * reach:
                    out.append(s); C.append(loc); N.append(nor); face.append(fi)
                else:
                    if not inside:
                        self.stuck[s] = False
                    if dist > 0.25 * gap or ln > 4 * gap:
                        self.free[s] = a
                    off[s] = dist
                    if dist < gap and abs(side) > 0.5 * dist:
                        out.append(s); C.append(loc); N.append(nor if side >= 0 else -nor); face.append(fi)
                continue
            if let and not inside and dist > 0.4 * reach:
                self.past[s] += 1
                if self.past[s] > let:
                    self.free[s], self.past[s] = a, 0
                    continue
            else:
                self.past[s] = 0
            h, hn, hf = hit[0], hit[1], hit[2]
            if hn[0] * d[0] + hn[1] * d[1] + hn[2] * d[2] > 0:
                hn = -hn
            fs = (f[0] - loc[0]) * nor[0] + (f[1] - loc[1]) * nor[1] + (f[2] - loc[2]) * nor[2]
            if fs < 0 and not self.closed:
                nor = -nor
            if nor.dot(hn) > 0.2:
                h, hn, hf = loc, nor, fi        # the closest spot slides along better
            out.append(s); C.append(h); N.append(hn); face.append(hf)
        self.fresh = False
        if links is not None:
            i, j = links.T
            old = None
            for a, b in links[off[i] + off[j] < np.linalg.norm(q[i] - q[j], axis=1)].tolist():
                r = self.rim(q[a].tolist(), q[b].tolist(), reach)
                if r:
                    n, far, f = r
                    if old is None:
                        old = apply4(np.linalg.pinv(R0), was)
                    go = self.shift[self.tri[f]].mean(0) * (a1 - a0) if self.bends else 0
                    for s in (a, b):            # it stops them, and lets them out calmly: a leaf that slipped in deep would shoot the jelly away
                        come = max(-float((q[s] - old[s] - go) @ n), 0)
                        out.append(s); C.append(q[s] + n * (min(far + gap, come + 0.5 * gap) - gap)); N.append(n); face.append(f)
        if not out:
            return None
        i = np.array(out)
        C, N = np.array(C, float), np.array(N, float)
        cw = apply4(R1, C)
        nw = solver.unit(N @ I1[:3, :3])
        if self.bends:
            other = self.shift[self.tri[np.array(face)]].mean(1) * (a1 - a0)
        else:
            other = cw - apply4(R0, C)
        return i, nw, cw, other


# ---------------------------------------------------------------- the bake

class Bake:
    """One jelly. steps() does the work in small bites and tells how far it is."""

    def __init__(self, scene, layer, main):
        self.scene, self.layer = scene, layer
        self.name = main.name
        self.cancelled = False
        self.p = {k: getattr(main.jellify_fx, k) for k in LIVE}
        self.fps = rate(scene)
        self.first, self.last = span(main, scene)
        self.text = recipe(main, scene, True)         # as it is now: a setting changed while baking makes the bake old
        self.took = 0.0

    def main(self):
        o = bpy.data.objects.get(self.name)
        if o is None or o.jellify_fx.role != "MAIN" or ours(o) is None:
            raise Problem("The jelly was removed while baking")
        return o

    def steps(self):
        began = time.time()
        shown = self.scene.frame_current, self.scene.frame_subframe
        hidden = []
        for r in self._reading(hidden, shown):
            yield r
        for r in self._run():                   # the last finished bake shows until the new one is stored
            yield r
        self._store()
        self.took = time.time() - began

    def _reading(self, hidden, shown):
        try:
            for r in self._read(hidden):
                yield r
        finally:
            for n in hidden:
                o = bpy.data.objects.get(n)
                m = ours(o) if o else None
                if m:
                    m.show_viewport = True
                    o.jellify_fx.paused = False
            self.scene.frame_set(shown[0], subframe=shown[1])

    # -- reading the scene

    def _read(self, hidden):
        yield 0.0, "Reading the shape"
        sc, p = self.scene, self.p
        main = self.main()
        drop = p["mode"] == "DROP"
        who = members(main)
        if main.name not in sc.objects:
            raise Problem("The main object of this jelly is not in this scene. Press Remove and apply again")
        who = lean.first([o for o in who if o.name in sc.objects])      # the others are measured from the first one
        self.who = [o.name for o in who]
        hits = hitters(main, sc)
        self.hitn = [o.name for o in hits]
        if any(ours(o) is None for o in who):
            raise Problem("The Jellify FX modifier was deleted. Press Remove and apply again")
        pre = 1 if drop else int(math.ceil(1.5 * self.fps))
        frames = list(range(self.first - pre, self.last + 1))
        self.pre, self.frames = pre, frames
        on = lean.all_of(who)
        self.lean = {k: on[o][:2] for k, o in enumerate(who) if o in on}
        with self._plain(who):                  # put back before anybody else gets a turn
            sc.frame_set(self.first)
            dg = self.layer.depsgraph
            dg.update()
            parts = []
            for k, o in enumerate(who):
                g = grab(o, dg, nodes.ATTR)
                if g is None or len(g["co"]) == 0:
                    g = {"co": np.zeros((0, 3)), "tri": np.zeros((0, 3), int), "edge": np.zeros((0, 2), int), "rest": None, "faces": 0, "own_normals": True}
                g["bends"] = g["rest"] is not None and ours(o, nodes.REST) is not None and any(x.type in RIGS for x in o.modifiers)
                g["home"] = g["rest"] if g["bends"] else g["co"]
                parts.append(g)
            self.parts = parts
            if not any(len(g["tri"]) for g in parts):
                raise Problem("This object has no surface to turn into jelly")
            self.H, self.Hco, self.placed = [], [], None
            for o in hits:
                e = o.evaluated_get(dg)
                bends = o.is_deform_modified(sc, "PREVIEW") or bool(o.type == "MESH" and o.data.shape_keys)
                g = grab(o, dg)
                self.H.append(Hitter(g, mat(e.matrix_world), bends) if g is not None and len(g["tri"]) else None)
        for o in who:                           # not needed while the motion is read, and faster without
            ours(o).show_viewport = False
            o.jellify_fx.paused = True
            hidden.append(o.name)
        n = len(frames)
        self.M = np.empty((n, len(who), 4, 4))
        self.C = np.empty((n, len(hits), 4, 4))
        self.pose = {k: [] for k, g in enumerate(parts) if g["bends"]}
        self.meet = {k: [] for k, h in enumerate(self.H) if h and h.bends}
        # points followed on rigged parts
        for k, g in enumerate(parts):
            if g["bends"]:
                g["track"] = thin(g["home"], 500)
        seen_as = {}                            # leaning parts: the first shape, and whether it changes later
        self.alive = set()
        self.alter = set()                      # not before Blender 4.5: parts whose own shape changes
        loose = [] if nodes.FREE else [k for k, o in enumerate(who) if k not in self.lean and not parts[k]["bends"] and (len(o.modifiers) > 1 or o.type != "MESH" or o.data.shape_keys)]
        some = set(np.linspace(pre, n - 1, 13).round().astype(int).tolist())
        still = False
        if pre > 6:                             # nothing moves before the start: no need to read all of it
            seen = []
            for f in np.linspace(frames[0], self.first, 5).round().astype(int):
                sc.frame_set(int(f))
                dg = self.layer.depsgraph
                seen.append([mat(bpy.data.objects[nm].evaluated_get(dg).matrix_world) for nm in self.who + self.hitn if nm in bpy.data.objects])
                yield 0.02, "Reading the motion"
            still = not self.pose and all(np.array_equal(a, seen[0]) for a in seen[1:])
        for i, f in enumerate(frames):
            if still and 0 < i < pre:
                self.M[i], self.C[i] = self.M[0], self.C[0]
                for k in self.meet:
                    self.meet[k].append(self.meet[k][0])
                continue
            sc.frame_set(f)
            dg = self.layer.depsgraph
            for k, nm in enumerate(self.who):
                o = bpy.data.objects.get(nm)
                if o is None:
                    raise Problem("An object was deleted while baking")
                self.M[i, k] = mat(o.evaluated_get(dg).matrix_world)
                if k in self.pose:
                    me = o.evaluated_get(dg).data
                    t = parts[k]["track"]
                    if o.type == "MESH" and len(me.vertices) == len(parts[k]["home"]):
                        co = np.empty(len(me.vertices) * 3, np.float32)
                        me.vertices.foreach_get("co", co)
                        self.pose[k].append(co.reshape(-1, 3)[t].astype(float))
                    else:
                        self.pose[k].append(self.pose[k][-1] if self.pose[k] else parts[k]["co"][t])
            for k in self.lean:
                if i >= pre and k not in self.alive:
                    g = grab(bpy.data.objects[self.who[k]], dg)
                    a = seen_as.setdefault(k, g)
                    if g and a and g["co"].shape == a["co"].shape and len(g["co"]) and self._other(k, a["co"], g["co"], i):
                        self.alive.add(k)
            for k in loose if i in some else ():
                g = grab(bpy.data.objects[self.who[k]], dg)
                a = parts[k]["co"]
                if g is None or g["co"].shape != a.shape or np.abs(g["co"] - a).max(initial=0) > 1e-5 * max(np.ptp(a, 0).max(initial=0), 1e-9):
                    self.alter.add(k)
            for k, nm in enumerate(self.hitn):
                o = bpy.data.objects.get(nm)
                if o is None:
                    raise Problem("An object was deleted while baking")
                self.C[i, k] = mat(o.evaluated_get(dg).matrix_world)
                if k in self.meet:
                    g = grab(o, dg)
                    self.meet[k].append(g["co"] if g else None)
            if not (np.isfinite(self.M[i]).all() and np.isfinite(self.C[i]).all()):
                raise Problem("An object has a broken position at frame %d" % f)
            yield 0.25 * (i + 1) / n, "Reading the motion"
        self.same = not drop and not self.alive and np.array_equal(self.M[pre:], np.repeat(self.M[pre:pre + 1], n - pre, 0))
        if self.same:                           # the places never change: does the shape, by a wave or another modifier?
            for k, nm in enumerate(self.who):
                a, b = parts[k]["co"], grab(bpy.data.objects[nm], self.layer.depsgraph)
                self.same &= len(b["co"]) == len(a) and np.abs(b["co"] - a).max(initial=0) <= 1e-5 * max(np.ptp(a, 0).max(initial=0), 1e-9) if b else not len(a)
        # leaning parts that change their shape by themselves: every frame of it, as in the viewport and as in the render
        self.steps = {k: ([], []) for k in self.alive}
        for i in range(pre, n if self.alive else 0):
            for turn in (0, 1):
                obs = {k: bpy.data.objects.get(self.who[k]) for k in self.alive}
                if None in obs.values():
                    raise Problem("An object was deleted while baking")
                with self._turn(obs, turn) as differ:
                    if differ:
                        sc.frame_set(frames[i])
                        for k in differ:
                            g = grab(obs[k], self.layer.depsgraph)
                            self.steps[k][turn].append(g["co"] if g else np.zeros((0, 3)))
            yield 0.25 + 0.01 * (i - pre) / (n - pre), "Reading the motion"

    def _other(self, k, a, b, i):
        """True if a leaning part does not look the same as in the first frame, or was moved against the first part."""
        tol = 1e-4 * max(np.ptp(a, 0).max(), 1e-9)
        if self.lean[k][0]:
            r = [np.linalg.pinv(self.M[j, 0]) @ self.M[j, k] for j in (self.pre, i)]
            return np.abs(apply4(r[0], a) - apply4(r[1], b)).max() > tol * np.linalg.norm(r[0][:3, :3], axis=0).max()
        return np.abs(a - b).max() > tol

    @contextmanager
    def _turn(self, obs, render):
        """Leaning parts as the jelly gets them in the viewport, or in the render. Gives those to read: in the render only the ones that look different there."""
        look = {}
        for k, o in obs.items() if render else ():
            l = lean.look(o, {bpy.data.objects.get(n) for n in self.who})
            look[k] = lean.as_rendered(self.scene, [o] + [x for x in (l[2] if l else ()) if x != o])
        todo = [x for l in look.values() for x in l] + [x for o in obs.values() for x in lean.later(o)]
        with lean.held(todo):
            yield [k for k in obs if not render or look[k]]

    @contextmanager
    def _plain(self, who):
        """The parts without the last bake, whatever is stored."""
        was = [(ours(o), {n: nodes.get(ours(o), n) for n in ("Frames", "Detail", "Rest Kept")}) for o in who]
        shown = [ours(o).show_viewport for o in who]
        try:
            for m, _ in was:
                nodes.put(m, Frames=0, Detail=0, Rest_Kept=False)
                m.show_viewport = True
            yield
        finally:
            for (m, v), a in zip(was, shown):
                nodes.put(m, **{n.replace(" ", "_"): x for n, x in v.items() if x is not None})
                m.show_viewport = a

    # -- the solver

    def _setup(self):
        p, M, parts = self.p, self.M, self.parts
        drop = p["mode"] == "DROP"
        A = M[:, 0]
        for k in list(self.pose):               # a rig that holds one pose: the jelly is built around that pose
            q = np.stack(self.pose[k])
            if np.abs(q - q[self.pre]).max() <= 1e-5 * max(np.ptp(q[self.pre], 0).max(), 1e-9):
                parts[k]["bends"], parts[k]["home"] = False, parts[k]["co"]
                del self.pose[k]
        det = np.abs(np.linalg.det(A[:, :3, :3]))
        ref = self.pre if det[self.pre] > 0.05 * det.max() else int(det.argmax())
        if det[ref] < 1e-24:
            size = np.linalg.norm(A[ref][:3, :3], axis=0).min()
            if size < 1e-9:
                raise Problem("The object has a scale of zero. Give it a size first")
        Ai = np.linalg.inv(A[ref])
        self.T = [Ai @ M[ref, k] for k in range(len(parts))]    # every part in the space of the main one
        dense, src = [], []
        for k, g in enumerate(parts):
            if not len(g["co"]):
                continue
            share = max(4000, 40000 // len(parts))
            tri, w = spread(g["home"], g["tri"], share, k)
            q = apply4(self.T[k], g["home"])
            v = np.arange(len(q)) if len(q) <= 60000 else np.arange(0, len(q), len(q) // 60000 + 1)
            idx = np.concatenate((np.repeat(v[:, None], 3, 1), tri))
            wt = np.concatenate((np.tile((1.0, 0, 0), (len(v), 1)), w))
            dense.append((q[idx] * wt[:, :, None]).sum(1))
            src.append((np.full(len(idx), k), idx, wt))
            yield 0.26 + 0.02 * k / len(parts), "Building the jelly"
        pts = np.concatenate(dense)
        who = np.concatenate([s[0] for s in src])
        idx = np.concatenate([s[1] for s in src])
        wt = np.concatenate([s[2] for s in src])
        for k, g in enumerate(parts):           # the cage must cover every vertex
            if len(g["home"]):
                q = apply4(self.T[k], g["home"])
                e = np.concatenate((q.argmin(0), q.argmax(0)))
                pts = np.concatenate((pts, q[e]))
                who = np.concatenate((who, np.full(6, k)))
                idx = np.concatenate((idx, np.repeat(e[:, None], 3, 1)))
                wt = np.concatenate((wt, np.tile((1.0, 0, 0), (6, 1))))
        B = A[ref][:3, :3]
        self.cage = cage = solver.Cage(pts, B, p["detail"])
        self.size = size = cage.size
        world = pts @ B.T
        yield 0.285, "Building the jelly"
        s = thin(world, 520)
        self.spts = pts[s]
        self.W = cage.embed(self.spts)
        # node goals for every frame, in the world
        n = len(M)
        rest = cage.rest
        moves = bool(self.pose)
        Ainv = np.stack([np.linalg.pinv(a) for a in A])
        slack = 1e-3 * np.ptp(pts, 0).max()
        for k in range(1, len(parts)):
            r, box = Ainv @ M[:, k], self._corners(k)
            if np.abs(apply_all(r, box) - apply4(self.T[k], box)[None]).max() > slack:
                moves = True
        yield 0.29, "Building the jelly"
        self.gap = None
        if not moves:
            self.G = rest @ A[:, :3, :3].transpose(0, 2, 1) + A[:, None, :3, 3]
            self.P = self.spts @ A[:, :3, :3].transpose(0, 2, 1) + A[:, None, :3, 3]
        else:
            # parts that move against each other or bend: every node follows the surface next to it
            tq, seq = [], []
            for k, g in enumerate(parts):
                if not len(g["home"]):
                    continue
                t = g["track"] if g["bends"] else thin(g["home"], max(40, 500 // len(parts)))
                tq.append(apply4(self.T[k], g["home"][t]))
                loc = np.stack(self.pose[k]) if g["bends"] else np.repeat(g["home"][t][None], n, 0)
                R = Ainv @ M[:, k]
                seq.append(loc @ R[:, :3, :3].transpose(0, 2, 1) + R[:, None, :3, 3])
            tq, seq = np.concatenate(tq), np.concatenate(seq, 1)
            S = follow(self.spts, tq, cage.sp * 0.4)
            du = seq - tq[None]
            for wide in (1.0, 1.6, 2.6, 5.0):   # far from its rest shape a close fit folds the cells over: then a looser one
                C = follow(rest, tq, cage.sp * wide)
                Gl = rest[None] + np.einsum("ns,fsa->fna", C, du)
                if self._sound(Gl, B):
                    break
            else:                               # bent double: the cage only turns and moves along as a whole
                a, b = (tq - tq.mean(0)) @ B.T, (seq - seq.mean(1, keepdims=True)) @ B.T
                R = solver.rotation(np.einsum("fsa,sb->fab", b, a) / max((a * a).sum(), 1e-30))
                Gl = ((rest - tq.mean(0)) @ B.T) @ R.transpose(0, 2, 1) @ np.linalg.pinv(B).T + seq.mean(1, keepdims=True)
            Pl = self.spts[None] + np.einsum("ns,fsa->fna", S, du)
            self.G = Gl @ A[:, :3, :3].transpose(0, 2, 1) + A[:, None, :3, 3]
            self.P = Pl @ A[:, :3, :3].transpose(0, 2, 1) + A[:, None, :3, 3]
            self.gap = self.P - np.einsum("sn,fna->fsa", self.W, self.G)
        self.A, self.moves = A, moves
        self.good = det > 1e-6 * det[ref]
        # jumps between two frames are cuts, not motion
        mid = self.P.mean(1)
        step = np.linalg.norm(np.diff(mid, axis=0), axis=1)
        self.off = np.zeros((n, 3))
        around = np.maximum(np.concatenate(([0], step[:-1])), np.concatenate((step[1:], [0])))
        for i in np.nonzero((step > 1.0 * size) & (step > 6 * around))[0]:
            keep = 0.5 * ((mid[i] - mid[i - 1] if i else 0) + (mid[i + 2] - mid[i + 1] if i + 2 < n else 0))
            self.off[i + 1:] += mid[i + 1] - mid[i] - keep
        if drop:
            self.off[self.pre:] = self.off[self.pre]
        self.G = self.G - self.off[:, None]
        self.up = np.array((0.0, 0.0, p["drop_from"] if drop else 0.0))     # it starts to fall this much higher than it is
        self.G, self.P = self.G + self.up, self.P + self.up
        # what holds it
        pin = reach = up = None
        if not drop:
            keep = p["keep"]
            if keep == "AUTO":                  # what can stand sways on its base, anything else around its middle
                b = base_of(self.P[ref], size)
                tall = np.ptp(self.P[ref][:, 2]) > 0.25 * size      # a sheet that lies flat is all bottom
                keep = "BOTTOM" if b is not None and b[2, 2] > 0.996 and tall else "NONE"
            if keep == "NONE":
                pin, reach = cage.core()
            else:
                pin = np.zeros(len(rest))
                if keep == "BOTTOM":
                    up = (0.0, 0.0, 1.0)
                    z = (rest @ B.T)[:, 2] + A[ref][2, 3]
                    low = (world[:, 2] + A[ref][2, 3]).min()
                    tall = (np.abs(B[2]) * cage.sp).max()
                    pin[z <= low + 0.55 * tall] = 1
                else:
                    pin = self._painted(pin)
                pin, reach = cage.keep(pin)
        om, damp, vol, lim, grip, drive, bounce = solver.tune(p["feel"], size, p["softness"], p["wobble"], p["settle"], p["stretch"], drop)
        stand = base_of(self.P[self.pre], size) if drop and p["stand"] else None
        g = solver.fall_speed(size) * p["gravity"]
        self.body = solver.Body(cage, self.W, om, damp, vol, lim, grip, drive, min(0.93, bounce * p["bounce"]), max(g, 1e-6), 1 / self.fps, pin, reach, p["accuracy"], stand, up)
        self.body.push = 1.5 * math.sqrt(9.81 * size) * min(1.0, max(size / 0.25, 1e-4) ** 0.25)
        self.drop = drop
        d = np.linalg.norm(world[s][:, None] - world[s][None], axis=2)
        d[self.body.of[:, None] != self.body.of[None]] = np.inf
        np.fill_diagonal(d, np.inf)
        k = np.argsort(d, 1, kind="stable")[:, :6]
        i = np.repeat(np.arange(len(d)), k.shape[1])
        i, k = i[np.isfinite(d[i, k.ravel()])], k.ravel()[np.isfinite(d[i, k.ravel()])]
        self.links = np.unique(np.sort(np.stack((i, k), 1), 1), axis=0)

    def _sound(self, Gl, B):
        """True if no cell is folded over or squeezed flat in any frame."""
        off = self.cage.offs @ B.T
        back = off @ np.linalg.pinv(off.T @ off)
        for f in np.unique(np.concatenate(([self.pre], np.linspace(0, len(Gl) - 1, 24).astype(int)))):
            g = (Gl[f] @ B.T)[self.cage.cells]
            F = np.matmul(g.transpose(0, 2, 1), back)
            s = np.linalg.svd(F, compute_uv=False)
            if np.linalg.det(F).min() < 0.3 or s.min() < 0.4 or s.max() > 2.5:
                return False
        return True

    def _corners(self, k):
        c = self.parts[k]["home"]
        if not len(c):
            return np.zeros((1, 3))
        lo, hi = c.min(0), c.max(0)
        return np.array([[(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[l][2]] for i in (0, 1) for j in (0, 1) for l in (0, 1)])

    def _painted(self, pin):
        name, seen, cage = self.p["group"], False, self.cage
        for k, nm in enumerate(self.who):
            o = bpy.data.objects[nm]
            g = o.vertex_groups.get(name) if o.type == "MESH" else None
            if g is None:
                continue
            co, wt = [], []
            for v in o.data.vertices:
                for e in v.groups:
                    if e.group == g.index and e.weight > 0.02:
                        co.append(v.co[:]); wt.append(e.weight)
            if co:
                seen = True
                idx, w = solver.weights((apply4(self.T[k], np.array(co, float)) - cage.org) / cage.sp, cage.dims)
                far = np.where(w > 0.02, np.array(wt)[:, None], 0)
                np.maximum.at(pin, cage.back[idx].ravel(), far.ravel())
        if not seen:
            raise Problem("Pick a painted vertex group first, or it is empty" if not name else 'Nothing is painted in "%s"' % name)
        return pin

    def _hits(self, k):
        """Contact rules for the frame that ends at sample k."""
        body, off, p = self.body, self.off[k], self.p
        sub = body.sub
        size, gap = self.size, 0.004 * self.size
        G0 = self.gap[k - 1] if self.gap is not None else 0
        G1 = self.gap[k] if self.gap is not None else 0
        live = [(i, h) for i, h in enumerate(self.H) if h]
        for i, h in live:
            h.begin(self.C[k - 1, i], self.C[k, i], self.meet[i][k] if i in self.meet else None)
        floor = self.floor_at(k)
        if floor is None and not live:
            return None
        if not self.drop and self.placed is None:
            self.placed = {i: h.inside(self.P[k - 1], gap) for i, h in live}
        allow = {}
        up = np.array((0.0, 0.0, 1.0))
        mem = {}
        body.under = lambda c: max((h.under(c) for _, h in live), default=-np.inf)

        def hits(q, moved, turn):
            s = self.now
            extra = G0 + (G1 - G0) * ((s + 1) / sub) if self.gap is not None else 0
            w = q + off + extra
            I, N, D, O = [], [], [], []
            if turn == 0:
                body.floor, body.place = 0, w
            if floor is not None:
                d = floor - w[:, 2]
                i = np.nonzero(d > 0)[0]
                if len(i):
                    body.floor = len(i) if turn == 0 else body.floor
                    I.append(i); N.append(np.tile(up, (len(i), 1))); D.append(d[i]); O.append(np.zeros((len(i), 3)))
            if turn == 0:
                mem["c"] = []
                for i, h in live:
                    r = h.test(w, w - moved, s / sub, (s + 1) / sub, 0.12 * size, gap, 0 if self.drop else sub, self.links if self.drop else None)
                    if r is not None:
                        mem["c"].append((i, *r))
            for j, i, n, c, o in mem["c"]:
                d = ((c - w[i]) * n).sum(1) + gap
                if not self.drop:
                    # Its own place may be in there too. What touched from the start is left alone. What comes later pushes it away by up to
                    # HOLD of its size. Deeper than that it gives way, so a jelly that is moved right through something does not hang on it.
                    if (id(n), s) not in allow:
                        gp = self.P0[i] + (self.P1[i] - self.P0[i]) * ((s + 1) / sub)
                        deep = np.maximum(((c - gp) * n).sum(1) + gap, 0)
                        come = np.maximum(deep - self.placed[j][i], 0) / (HOLD * size)
                        allow[(id(n), s)] = deep - HOLD * size * np.where(come < 1, come, np.maximum(1 - (come - 1) / 1.2, 0))
                    d = d - allow[(id(n), s)]
                ok = d > 0
                if ok.any():
                    I.append(i[ok]); N.append(n[ok]); D.append(d[ok]); O.append(o[ok])
                    body.struck[body.of[i[ok]]] = True
            if not I:
                return None
            return np.concatenate(I), np.concatenate(N), np.concatenate(D), np.concatenate(O)
        return hits

    def floor_at(self, k):
        if not self.p["floor_on"]:
            return None
        z = self.p["floor"]
        if self.drop:                           # it may start under the floor: lift it out calmly
            return min(z, self.low0 + self.lift[min(max(0, k - self.pre), len(self.lift) - 1)]) if len(self.lift) > 1 else z
        return min(z, self.P[k][:, 2].min(), self.P[k - 1][:, 2].min())

    def _lift(self):
        """Height gained per frame when it starts under the floor. It is carried up without a push, then let go."""
        self.low0 = self.P[self.pre][:, 2].min()
        deep = self.p["floor"] - self.low0 if self.drop and self.p["floor_on"] else 0
        self.lift = [0.0]
        if deep > 0.002 * self.size:
            pull = 8.0 * self.size              # soft start, at most two sizes per second, soft end
            ramp = min(0.25, math.sqrt(deep / pull))
            took = deep / (pull * ramp) + ramp
            n = max(1, math.ceil(took * self.fps))
            t = np.arange(n + 1) / n * took
            up = np.where(t < ramp, t * t / 2, ramp * (t - ramp / 2))
            self.lift = np.where(t > took - ramp, deep - pull * (took - t) ** 2 / 2, pull * up).tolist()

    def _run(self):
        yield 0.26, "Building the jelly"
        for r in self._setup():
            yield r
        body, cage, G, pre = self.body, self.cage, self.G, self.pre
        n = len(G)
        yield 0.3, "Simulating"
        self._lift()
        dt = 1 / self.fps
        first = pre
        if not self.drop:                       # start where the first motion is
            move = np.abs(np.diff(self.P - self.off[:, None], axis=0)).max((1, 2)) > 1e-6 * self.size
            first = int(np.argmax(move)) if move[:pre].any() else pre
            body.start(G[first], G[first] * 0)
            if first == 0:
                body.start(G[0], (G[1] - G[0]) / dt)
        else:
            v = (G[pre] - G[pre - 1]) / dt if self.good[pre - 1] else G[pre] * 0
            top = 12 * body.push
            sp = np.linalg.norm(v, axis=1).max()
            body.start(G[pre], v * min(1, top / max(sp, 1e-9)))
        X = G.copy()
        for k in range(first + 1, n):
            i = k - 1
            if self.good[k] and self.good[i]:
                hits = self._hits(k)
                if self.drop and k - pre < len(self.lift):
                    X[k] = G[pre] + (0, 0, self.lift[k - pre])
                    body.start(X[k], G[pre] * 0)
                    yield 0.3 + 0.68 * (k - first) / max(1, n - first - 1), "Simulating"
                    continue
                body.shape(self._offsets(k))
                m0 = (G[i + 1] - G[i - 1]) / 2 if i > 0 else G[i + 1] - G[i]
                m1 = (G[i + 2] - G[i]) / 2 if i + 2 < n else G[i + 1] - G[i]
                t = np.arange(body.sub + 1)[:, None, None] / body.sub
                if self.drop:
                    goals = np.repeat(G[pre][None], body.sub + 1, 0)
                else:
                    goals = ((1 + 2 * t) * G[i] + t * m0) * (1 - t) ** 2 + ((3 - 2 * t) * G[i + 1] + (t - 1) * m1) * t * t
                    if body.before is None or k == first + 1:
                        body.before = 2 * goals[0] - goals[1] if first == 0 else goals[0]
                    self.P0, self.P1 = self.P[i], self.P[k]
                X[k] = body.frame(goals, hits, self._tick)
            else:
                X[k] = G[k]
                body.start(G[k], G[k] * 0)
            yield 0.3 + 0.68 * (k - first) / max(1, n - first - 1), "Simulating"
        if body.levels and not any(self.H):     # next to something it could bump into, every slice stays where the solver put it
            X = solver.trail(X, G, cage, body.levels, body.omega, dt)
        self.X = X

    def _tick(self, s):
        self.now = s

    def _offsets(self, k):
        if not self.moves:
            return self.cage.offs @ self.A[k][:3, :3].T
        g = self.G[k][self.cage.cells]
        return g - g.mean(1, keepdims=True)

    # -- storing it

    def _store(self):
        main = self.main()
        cage, pre = self.cage, self.pre
        X, G = self.X[pre:], self.G[pre:] - self.up
        U = X - G
        big = np.linalg.norm(U, axis=2).max(1) / self.size
        if not self.drop:                       # tiny leftovers fade to exactly nothing
            t = np.clip((big - 2e-4) / 8e-4, 0, 1)
            U = U * (t * t * (3 - 2 * t))[:, None, None]
        Ai = np.stack([np.linalg.pinv(a[:3, :3]) for a in self.A[pre:]])
        D = U @ Ai.transpose(0, 2, 1)
        D = np.nan_to_num(D, nan=0.0, posinf=0.0, neginf=0.0)
        F = len(D)
        stride = cage.total + 1
        out = np.zeros((F, stride, 3), np.float32)
        out[:, :-1] = D[:, cage.back]
        clamp = np.full(F, NONE)
        if self.p["floor_on"]:
            for i in range(F):
                z = self.floor_at(max(i + pre, 1))
                P = self.W @ self.X[i + pre] + self.off[i + pre] + (self.gap[i + pre] if self.gap is not None else 0)
                clamp[i] = z - max(0.0, z - P[:, 2].min() - 0.03 * self.size)
        out[:, -1, 2] = clamp
        # everything that can still fail comes before the first change to the file: half a bake must never stay behind
        who = [bpy.data.objects.get(n) for n in self.who]
        if None in who or any(ours(o) is None for o in who):
            raise Problem("The jelly was changed while baking. Bake again")
        show, render = self._detail(who, D)
        split = {} if nodes.FREE else {k: (show[k], render[k]) for k, g in enumerate(self.parts) if show[k] and not g["bends"] and k not in self.alive}
        dress = {} if nodes.FREE else {k: (show[k], render[k]) for k in self.alive if show[k]}
        shapes = self._shapes(who, split, dress)
        for k in set(split) - self.alter:
            show[k] = render[k] = 0             # done already
        kept = [ours(o, nodes.REST) is not None for o in who]
        path = np.concatenate((self.M[pre:], self.C[pre:]), 1).astype(np.float32)
        old = cache_of(main)
        shared = old is not None and any(cache_of(o) == old for o in bpy.data.objects if o not in who and o.jellify_fx.role != "NONE" and ours(o))
        name = "Jellify FX Cache " + main.name
        me = bpy.data.meshes.new(name)
        me[nodes.TAG] = 1
        me.vertices.add(F * stride)
        me.vertices.foreach_set("co", out.ravel())
        if old is None or shared:
            ob = bpy.data.objects.new(name, me)
            nodes.tag(ob)
        else:
            ob, was = old, old.data
            ob.data = me
            if was.users == 0:
                bpy.data.meshes.remove(was)
        ob["first"], ob["frames"], ob["size"] = self.first, F, float(self.size)
        ob["still"] = int(self.same and not self.pose and not U.any())      # nothing at all moves: the panel says what to do
        ob["stamp"] = "%08x" % random.getrandbits(32)
        names = self.who + self.hitn            # a part that is carried moves with the bent one it hangs on, that is no change
        watch = [i for i in range(len(names)) if not (i in self.lean and self.lean[i][0])][:12]
        ob["watch"] = "\n".join(names[i] for i in watch)
        if "path" in ob:                        # bytes written over older ones are cut at their first zero
            del ob["path"]
        ob["path"] = path[:, watch].tobytes()
        d = cage.dims
        gone = set().union(*(nodes.stored(ours(o)) for o in who))
        for k, o in enumerate(who):
            T = self.T[k]
            nodes.renew(ours(o))
            nodes.put(ours(o), Cache=ob, Anchor=None if k == 0 else who[0], Start=float(self.first), Frames=F,
                      Nodes_X=d[0], Nodes_Y=d[1], Nodes_Z=d[2], Origin=tuple(cage.org), Cell=tuple(cage.sp),
                      Axis_X=tuple(T[:3, 0]), Axis_Y=tuple(T[:3, 1]), Axis_Z=tuple(T[:3, 2]), Axis_O=tuple(T[:3, 3]),
                      Detail=show[k], Detail_Render=render[k], Posed=bool(self.parts[k]["bends"]), Rest_Kept=kept[k],
                      **self._keep(o, k, shapes.get(k), nodes.LEAN if k in dress else nodes.FOLLOW if k in self.alter else nodes.SPLIT if k in split else 0))
        nodes.sweep(gone)
        if split or dress:
            now = json.loads(recipe(main, self.scene))
            self.text = json.dumps(dict(json.loads(self.text), split=now["split"]), sort_keys=True)
        ob["recipe"] = self.text
        skin.sync()

    def _shapes(self, who, split, dress):
        """The unbent shape of every leaning part, as in the viewport and as in the render: meshes, and points for every frame if it changes.
        split: parts to store with their faces split already, and how often. Those that change by themselves come whole as well, to be split again on every frame.
        dress: leaning parts that change. They get a split copy beside the whole one."""
        out = {k: [None] * 6 for k in {**self.lean, **split}}
        if not out:
            return out
        sc, shown = self.scene, (self.scene.frame_current, self.scene.frame_subframe)
        obs = {k: who[k] for k in out}
        with self._plain(who):
            for turn in (0, 1):
                with self._turn(obs, turn) as differ:
                    if not differ:
                        continue
                    sc.frame_set(self.first)
                    dg = self.layer.depsgraph
                    dg.update()
                    for k in differ:
                        out[k][turn] = bpy.data.meshes.new_from_object(obs[k].evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
        for k, (show, render) in split.items():
            a, b = out[k][:2]
            old = {a, b} - {None}
            if k in self.alter:
                a, b = out[k][2:4] = self._split(a, 0), self._split(b or a, 0)
            out[k][:2] = self._split(a, show), self._split(b or a, render)
            for me in out[k][:2]:
                me["jellify_fx_slots"] = list(me.materials) == [s.material for s in who[k].material_slots]
            for me in old:
                bpy.data.meshes.remove(me)
        for k, (show, render) in dress.items():
            a, b = out[k][:2]
            if a is None:
                continue
            out[k][4:] = self._split(a, show), self._split(b or a, render)
            out[k][:2] = self._split(a, 0), b and self._split(b, 0)
            for me in out[k]:
                if me:
                    me["jellify_fx_slots"] = list(me.materials) == [s.material for s in who[k].material_slots]
            for me in {a, b} - {None}:
                bpy.data.meshes.remove(me)
        for k, both in self.steps.items():
            for turn, seq in enumerate(both):
                me = out[k][turn]
                if me is None or not seq or any(len(c) != len(me.vertices) for c in seq):
                    continue
                seq = np.stack(seq)
                if self.lean[k][0]:             # measured from the first part
                    R = np.linalg.pinv(self.T[k]) @ np.stack([np.linalg.pinv(a) for a in self.A[self.pre:]]) @ self.M[self.pre:, k]
                    seq = seq @ R[:, :3, :3].transpose(0, 2, 1) + R[:, None, :3, 3]
                me = out[k][2 + turn] = bpy.data.meshes.new("Jellify FX Steps")
                me.vertices.add(seq.shape[0] * seq.shape[1])
                me.vertices.foreach_set("co", seq.astype(np.float32).ravel())
        sc.frame_set(shown[0], subframe=shown[1])
        return out

    def _split(self, me, level):
        """A copy with every face split, shaded like the whole one. Splitting alone makes the pieces of a round wall look flat,
        and only from here can an older Blender be told otherwise. The jelly turns this shading along."""
        was = np.empty(len(me.loops) * 3, np.float32)
        me.corner_normals.foreach_get("vector", was)
        me.attributes.new("jellify_fx_shade", "FLOAT_VECTOR", "CORNER").data.foreach_set("vector", was)
        ob, tree = bpy.data.objects.new("Jellify FX Split", me), nodes.split_group(level)
        try:
            ob.modifiers.new("Split", "NODES").node_group = tree
            self.scene.collection.objects.link(ob)
            self.layer.update()
            dg = self.layer.depsgraph
            new = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
        finally:
            bpy.data.objects.remove(ob)
            bpy.data.node_groups.remove(tree)
        n = np.empty(len(new.loops) * 3, np.float32)
        new.attributes["jellify_fx_shade"].data.foreach_get("vector", n)
        for m in (me, new):
            m.attributes.remove(m.attributes["jellify_fx_shade"])
        new.polygons.foreach_set("use_smooth", np.ones(len(new.polygons), bool))
        new.normals_split_custom_set(solver.unit(n.reshape(-1, 3).astype(float)).tolist())
        return new

    def _keep(self, o, k, shapes, split=0):
        """Hidden objects for the stored shapes, as inputs for the modifier."""
        obs = []
        for me, name in zip(shapes or (None,) * 6, ("Shape", "Shape", "Steps", "Steps", "Dress", "Dress")):
            if me is not None:
                me.name = "Jellify FX %s %s" % (name, o.name)
                me[nodes.TAG] = 1
                me = bpy.data.objects.new(me.name, me)
                nodes.tag(me)
            obs.append(me)
        a, b, c, d, e, f = obs
        return {**({} if nodes.FREE else {"Dress": e, "Dress_Render": f}), "Shape": a, "Shape_Render": b or a, "Steps": c, "Steps_Render": d if b else c,
                "Kept": 0 if a is None else split or (2 if self.lean[k][1] else 1), "Carried": bool(a and k in self.lean and self.lean[k][0])}

    @staticmethod
    def _finer(o):
        """How many subdivision levels the render has more than the viewport: before the jelly, and after it."""
        r, out, k = bpy.context.scene.render, [0, 0], 0
        cap = (r.simplify_subdivision, r.simplify_subdivision_render) if r.use_simplify else (99, 99)
        for m in o.modifiers:
            if nodes.is_ours(m):
                k = 1
            elif m.type in {"SUBSURF", "MULTIRES"}:
                out[k] += min(m.render_levels, cap[1]) if m.show_render else 0
                out[k] -= min(m.levels, cap[0]) if m.show_viewport and not k else 0
        return out

    def _detail(self, who, D):
        """How often big faces are split so they can bend: for the viewport, and finer for the render.

        Parts that touch, like a drink in its glass, only stay together if both bend in small enough pieces."""
        show, faces, off, n = [], [], [], len(who)
        for k, o in enumerate(who):
            g = self.parts[k]
            faces.append(max(len(g["tri"]), 1))
            show.append(0)
            off.append(0.0)
            if not self.p["add_detail"] or not len(g["edge"]) or (g["own_normals"] and g["bends"]) or any(m.type == "PARTICLE_SYSTEM" for m in o.modifiers):
                continue
            w = apply4(self.M[self.pre, k], g["home"])
            ln = np.linalg.norm(w[g["edge"][:, 0]] - w[g["edge"][:, 1]], axis=1)
            want = int(math.ceil(math.log2(max(ln.max() / (0.6 * self.cage.h), 1.0))))
            show[k] = min(want, int(math.log(max(VIEW / faces[k], 1), 4)), 5)
            if ln.max() > 0.15 * self.cage.h and not g["bends"]:
                off[k] = self._bent(k, ln, D, max(12, 1500 // n))
        # a part with a finer subdivision in the render comes in with more and smaller faces there, so it needs fewer splits
        render = []
        for k, o in enumerate(who):
            more, after = self._finer(o)
            render.append(min(max(show[k] - more, 0), 6) if show[k] else 0)
            off[k] /= 4.0 ** more
            faces[k] *= 4.0 ** (more + after)
        total = sum(f * 4 ** a for f, a in zip(faces, render))
        fine = (2e-4 if n > 1 else 1e-3) * self.size
        while True:                             # the part that is furthest off goes first
            todo = [(off[k] / 4 ** render[k], k) for k in range(n)
                    if off[k] / 4 ** render[k] > fine and render[k] < 6 and total + 3 * faces[k] * 4 ** render[k] <= RENDER]
            if not todo:
                return show, render
            k = max(todo)[1]
            total += 3 * faces[k] * 4 ** render[k]
            render[k] += 1

    def _bent(self, k, ln, D, most):
        """How far the longest edges of a part would be off if they stayed straight while the jelly bends. A split makes it four times smaller."""
        g, cage = self.parts[k], self.cage
        e = np.nonzero(ln > 0.5 * ln.max())[0]
        e = g["edge"][e[np.linspace(0, len(e) - 1, min(len(e), most)).astype(int)]]
        a, b = (apply4(self.T[k], g["home"][e[:, i]]) for i in (0, 1))
        t = np.linspace(0, 1, 9)[:, None, None]
        W = cage.embed((a + (b - a) * t).reshape(-1, 3))
        f = np.unique(np.linspace(0, len(D) - 1, 40).astype(int))
        u = np.einsum("pn,fna->fpa", W, D[f], optimize=True).reshape(len(f), 9, -1, 3) @ self.A[self.pre][:3, :3].T
        return 16 * float(np.linalg.norm(u[:, :-2] - 2 * u[:, 1:-1] + u[:, 2:], axis=3).max()) / 2


def base_of(w, size):
    """The turn that sets the flat base of these points level, or None if it has no base to stand on, or leans too far."""
    n = np.array((0.0, 0.0, 1.0))
    for _ in range(6):
        d = w @ n
        base = w[d - d.min() < 0.025 * size]
        if len(base) < 3:
            return None
        for _ in range(4):                      # the plane of the base, without the points of the walls above it
            new = np.linalg.svd(base - base.mean(0), full_matrices=False)[2][2]
            far = np.abs((base - base.mean(0)) @ new)
            keep = far <= max(np.median(far) * 2, 1e-4 * size)
            if keep.all() or keep.sum() < 8:
                break
            base = base[keep]
        new = new if new[2] > 0 else -new
        if new[2] < 0.94:                       # about 20 degrees
            return None
        done = new @ n > 0.99999
        n = new
        if done:
            break
    if n[2] > 0.9998:                           # one degree
        n = np.array((0.0, 0.0, 1.0))
    x = solver.unit(np.array((1.0, 0.0, 0.0)) - n * n[0])
    R = np.stack((x, np.cross(n, x), n))
    q = w @ R.T
    base = q[q[:, 2] - q[:, 2].min() < 0.025 * size]
    # round shapes touch with 0.31 of their width at this height, whatever their size: those may roll
    return R if len(base) > 2 and (np.ptp(base, 0)[:2] > 0.36 * np.ptp(q, 0)[:2]).all() else None


def apply_all(R, p):
    return p @ R[:, :3, :3].transpose(0, 2, 1) + R[:, None, :3, 3]


def follow(nodes_at, pts, cell):
    """Weights that carry the shift of surface points to other places, exact for moves and turns nearby."""
    q, r = nodes_at / cell, pts / cell
    C = np.empty((len(q), len(r)))
    for s in range(0, len(q), 256):
        e = q[s:s + 256][:, None] - r[None]
        d = (e * e).sum(2)
        w = np.exp(-(d - d.min(1, keepdims=True)) / 1.2) + 1e-12
        w /= w.sum(1, keepdims=True)
        m = w @ r
        c = r[None] - m[:, None]
        K = np.einsum("ns,nsa,nsb->nab", w, c, c, optimize=True) + np.eye(3) * 0.02
        t = np.linalg.solve(K, (q[s:s + 256] - m)[:, :, None])[:, :, 0]
        C[s:s + 256] = w * (1 + np.einsum("nsa,na->ns", c, t))
    return C
