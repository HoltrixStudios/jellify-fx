# SPDX-License-Identifier: GPL-3.0-or-later
"""The node groups that play a bake back on the real mesh.

They only read the stored cage, so playback, scrubbing, motion blur and
rendering work without any script running.
"""
import bpy

TAG = "jellify_fx"
MOVE, REST = "Jellify FX", "Jellify FX Rest"
VERSION = 3
ATTR = "jellify_fx_rest"
SKIN, ON, SHIFT = "jellify_fx_skin", "jellify_fx_on", "jellify_fx_shift"      # read by the materials, see skin.py

INPUTS = (
    ("Cache", "Object", None), ("Anchor", "Object", None),
    ("Start", "Float", 1.0), ("Frames", "Int", 0),
    ("Nodes X", "Int", 3), ("Nodes Y", "Int", 3), ("Nodes Z", "Int", 3),
    ("Origin", "Vector", (0, 0, 0)), ("Cell", "Vector", (1, 1, 1)),
    ("Axis X", "Vector", (1, 0, 0)), ("Axis Y", "Vector", (0, 1, 0)), ("Axis Z", "Vector", (0, 0, 1)), ("Axis O", "Vector", (0, 0, 0)),
    ("Detail", "Int", 0), ("Detail Render", "Int", 0), ("Posed", "Bool", False), ("Rest Kept", "Bool", False),
    ("Shape", "Object", None), ("Shape Render", "Object", None), ("Steps", "Object", None), ("Steps Render", "Object", None),
    ("Kept", "Int", 0), ("Carried", "Bool", False), ("Skin Scale", "Vector", (0, 0, 0)),
)
STORED = ("Cache", "Shape", "Shape Render", "Steps", "Steps Render")


class _Net:
    """Small helper to write node maths line by line."""

    def __init__(self, tree):
        self.t, self.n = tree, 0

    def add(self, kind, **props):
        n = self.t.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        n.location = ((self.n // 12) * 190, -(self.n % 12) * 170)
        self.n += 1
        return n

    def plug(self, node, *vals):
        socks = [s for s in node.inputs if s.enabled]
        for s, v in zip(socks, vals):
            if isinstance(v, bpy.types.NodeSocket):
                self.t.links.new(v, s)
            elif v is not None:
                s.default_value = v
        return next(s for s in node.outputs if s.enabled)

    def m(self, op, *v):
        return self.plug(self.add("ShaderNodeMath", operation=op), *v)

    def i(self, op, *v):
        return self.plug(self.add("FunctionNodeIntegerMath", operation=op), *v)

    def v(self, op, *v):
        n = self.add("ShaderNodeVectorMath", operation=op)
        if op == "SCALE":
            for s, x in ((n.inputs[0], v[0]), (n.inputs["Scale"], v[1])):
                if isinstance(x, bpy.types.NodeSocket):
                    self.t.links.new(x, s)
                else:
                    s.default_value = x
            return n.outputs[0]
        return self.plug(n, *v)

    def split(self, v):
        n = self.add("ShaderNodeSeparateXYZ")
        self.t.links.new(v, n.inputs[0])
        return n.outputs[0], n.outputs[1], n.outputs[2]

    def join(self, *v):
        return self.plug(self.add("ShaderNodeCombineXYZ"), *v)

    def switch(self, kind, cond, no, yes):
        return self.plug(self.add("GeometryNodeSwitch", input_type=kind), cond, no, yes)


def _new(name):
    g = bpy.data.node_groups.new(name, "GeometryNodeTree")
    g[TAG] = VERSION
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    g.is_modifier = True
    return g


def _find(name):
    for g in bpy.data.node_groups:
        if g.get(TAG) == VERSION and g.name.split(".")[0] == name and g.library is None:
            return g


def rest_group():
    """Remembers where every point was before a rig bends the mesh."""
    g = _find(REST)
    if g:
        return g
    g = _new(REST)
    N = _Net(g)
    a = N.add("NodeGroupInput")
    s = N.add("GeometryNodeStoreNamedAttribute", data_type="FLOAT_VECTOR", domain="POINT")
    s.inputs["Name"].default_value = ATTR
    g.links.new(a.outputs[0], s.inputs["Geometry"])
    g.links.new(N.add("GeometryNodeInputPosition").outputs[0], s.inputs["Value"])
    g.links.new(s.outputs[0], N.add("NodeGroupOutput").inputs[0])
    return g


def move_group():
    g = _find(MOVE)
    if g:
        return g
    g = _new(MOVE)
    for name, kind, value in INPUTS:
        s = g.interface.new_socket(name, in_out="INPUT", socket_type="NodeSocket" + kind)
        if value is not None:
            s.default_value = value
    N = _Net(g)
    L = g.links.new
    gi = N.add("NodeGroupInput")
    I = {s.name: s for s in gi.outputs}
    position = N.add("GeometryNodeInputPosition").outputs[0]

    real = N.add("GeometryNodeRealizeInstances")
    L(I["Geometry"], real.inputs["Geometry"])

    # which two stored frames, and how far between them
    count = N.i("ADD", N.i("MULTIPLY", N.i("MULTIPLY", I["Nodes X"], I["Nodes Y"]), I["Nodes Z"]), 1)
    last = N.m("SUBTRACT", I["Frames"], 1.0)
    now = N.m("SUBTRACT", N.add("GeometryNodeInputSceneTime").outputs["Frame"], I["Start"])
    now = N.m("MAXIMUM", N.m("MINIMUM", now, last), 0.0)
    f0 = N.m("FLOOR", now)
    f1 = N.m("MINIMUM", N.m("ADD", f0, 1.0), last)
    part = N.m("SUBTRACT", now, f0)
    toint = lambda x: N.plug(N.add("FunctionNodeFloatToInt", rounding_mode="ROUND"), x)
    cache = N.add("GeometryNodeObjectInfo", transform_space="ORIGINAL")
    L(I["Cache"], cache.inputs["Object"])
    index = N.add("GeometryNodeInputIndex").outputs[0]

    def sample(source, idx):
        s = N.add("GeometryNodeSampleIndex", data_type="FLOAT_VECTOR", domain="POINT", clamp=True)
        L(source, s.inputs["Geometry"])
        L(position, s.inputs["Value"])
        if isinstance(idx, int):
            s.inputs["Index"].default_value = idx
        else:
            L(idx, s.inputs["Index"])
        return s.outputs[0]

    s0 = sample(cache.outputs["Geometry"], N.i("ADD", N.i("MULTIPLY", toint(f0), count), index))
    s1 = sample(cache.outputs["Geometry"], N.i("ADD", N.i("MULTIPLY", toint(f1), count), index))
    pts = N.add("GeometryNodePoints")
    L(count, pts.inputs["Count"])
    L(N.v("ADD", s0, N.v("SCALE", N.v("SUBTRACT", s1, s0), part)), pts.inputs["Position"])
    cage = pts.outputs[0]

    # a part that leans on another one: its own stored shape counts, not the one that comes in
    view = N.add("GeometryNodeIsViewport").outputs[0]
    baked = N.plug(N.add("FunctionNodeCompare", data_type="INT", operation="GREATER_THAN"), I["Frames"], 0)
    kept = N.plug(N.add("FunctionNodeBooleanMath", operation="AND"), baked, N.plug(N.add("FunctionNodeCompare", data_type="INT", operation="GREATER_THAN"), I["Kept"], 0))

    def stored(a, b):
        o = N.add("GeometryNodeObjectInfo", transform_space="ORIGINAL")
        L(N.switch("OBJECT", view, I[b], I[a]), o.inputs["Object"])
        n = N.add("GeometryNodeAttributeDomainSize", component="MESH")
        L(o.outputs["Geometry"], n.inputs["Geometry"])
        return o.outputs["Geometry"], n.outputs["Point Count"]

    shape, points = stored("Shape", "Shape Render")
    steps, many = stored("Steps", "Steps Render")
    come = N.add("GeometryNodeAttributeDomainSize", component="MESH")
    L(real.outputs[0], come.inputs["Geometry"])
    fits = N.plug(N.add("FunctionNodeCompare", data_type="INT", operation="EQUAL"), come.outputs["Point Count"], points)
    fits = N.plug(N.add("FunctionNodeBooleanMath", operation="AND"), fits, N.plug(N.add("FunctionNodeCompare", data_type="INT", operation="EQUAL"), I["Kept"], 1))
    p0 = sample(steps, N.i("ADD", N.i("MULTIPLY", toint(f0), points), index))
    p1 = sample(steps, N.i("ADD", N.i("MULTIPLY", toint(f1), points), index))
    moving = N.plug(N.add("FunctionNodeCompare", data_type="INT", operation="GREATER_THAN"), many, 0)
    own_shape = N.add("GeometryNodeSetPosition")
    L(N.switch("GEOMETRY", fits, shape, real.outputs[0]), own_shape.inputs["Geometry"])
    L(N.switch("VECTOR", moving, sample(shape, index), N.v("ADD", p0, N.v("SCALE", N.v("SUBTRACT", p1, p0), part))), own_shape.inputs["Position"])
    mesh = N.switch("GEOMETRY", kept, real.outputs[0], own_shape.outputs[0])

    # finer mesh where the faces are too big to bend
    def capture(source, domain, *values):
        c = N.add("GeometryNodeCaptureAttribute", domain=domain)
        L(source, c.inputs[0])
        for i, v in enumerate(values):
            c.capture_items.new("VECTOR", "v%d" % i)
            L(v, c.inputs["v%d" % i])           # by name: 5.2 has one socket more in front than 5.0
        return [c.outputs[0]] + [c.outputs["v%d" % i] for i in range(len(values))]

    whole, shading = capture(mesh, "CORNER", N.add("GeometryNodeInputNormal").outputs[0])     # how it is shaded before it is split
    tri = N.add("GeometryNodeTriangulate")
    L(whole, tri.inputs["Mesh"])
    L(N.plug(N.add("FunctionNodeCompare", data_type="INT", operation="GREATER_THAN"), N.add("GeometryNodeInputMeshFaceNeighbors").outputs["Vertex Count"], 4), tri.inputs["Selection"])
    fine = N.add("GeometryNodeSubdivideMesh")
    L(tri.outputs[0], fine.inputs["Mesh"])
    level = N.switch("INT", view, I["Detail Render"], I["Detail"])
    L(level, fine.inputs["Level"])
    more = N.plug(N.add("FunctionNodeCompare", data_type="INT", operation="GREATER_THAN"), level, 0)
    geo = N.switch("GEOMETRY", more, mesh, fine.outputs[0])

    # place of every vertex in the cage
    att = N.add("GeometryNodeInputNamedAttribute", data_type="FLOAT_VECTOR")
    att.inputs["Name"].default_value = ATTR
    posed = N.plug(N.add("FunctionNodeBooleanMath", operation="AND"), I["Posed"], att.outputs["Exists"])
    def turned(x, y, z):                        # into the axes of the cage
        return N.v("ADD", N.v("ADD", N.v("SCALE", I["Axis X"], x), N.v("SCALE", I["Axis Y"], y)), N.v("SCALE", I["Axis Z"], z))

    def shift(at):
        """How far the jelly moves what is at this place, and how that changes along the three axes of the cage."""
        px, py, pz = N.split(at)
        q = N.v("ADD", N.v("ADD", N.v("SCALE", I["Axis X"], px), N.v("SCALE", I["Axis Y"], py)), N.v("ADD", N.v("SCALE", I["Axis Z"], pz), I["Axis O"]))
        u = N.split(N.v("DIVIDE", N.v("SUBTRACT", q, I["Origin"]), I["Cell"]))
        base, wts, slopes = [], [], []
        for a, size in zip(u, (I["Nodes X"], I["Nodes Y"], I["Nodes Z"])):
            b = N.m("MAXIMUM", N.m("MINIMUM", N.m("FLOOR", N.m("ADD", a, 0.5)), N.m("SUBTRACT", size, 2.0)), 1.0)
            f = N.m("MAXIMUM", N.m("MINIMUM", N.m("SUBTRACT", a, b), 0.5), -0.5)
            lo, hi = N.m("SUBTRACT", 0.5, f), N.m("ADD", 0.5, f)
            base.append(toint(b))
            wts.append((N.m("MULTIPLY", N.m("MULTIPLY", lo, lo), 0.5), N.m("SUBTRACT", 0.75, N.m("MULTIPLY", f, f)), N.m("MULTIPLY", N.m("MULTIPLY", hi, hi), 0.5)))
            slopes.append((N.m("SUBTRACT", f, 0.5), N.m("MULTIPLY", f, -2.0), hi))
        plus = lambda a, b: b if a is None else N.v("ADD", a, b)
        total = along_x = along_y = along_z = None
        for i in range(3):
            sx, sy_, sz_, bx = None, None, None, N.i("MULTIPLY", N.i("ADD", base[0], i - 1), I["Nodes Y"])
            for j in range(3):
                v, dv, by = None, None, N.i("MULTIPLY", N.i("ADD", bx, N.i("ADD", base[1], j - 1)), I["Nodes Z"])
                for k in range(3):
                    c = sample(cage, N.i("ADD", by, N.i("ADD", base[2], k - 1)))
                    v, dv = plus(v, N.v("SCALE", c, wts[2][k])), plus(dv, N.v("SCALE", c, slopes[2][k]))
                sx, sy_, sz_ = plus(sx, N.v("SCALE", v, wts[1][j])), plus(sy_, N.v("SCALE", v, slopes[1][j])), plus(sz_, N.v("SCALE", dv, wts[1][j]))
            total, along_x = plus(total, N.v("SCALE", sx, wts[0][i])), plus(along_x, N.v("SCALE", sx, slopes[0][i]))
            along_y, along_z = plus(along_y, N.v("SCALE", sy_, wts[0][i])), plus(along_z, N.v("SCALE", sz_, wts[0][i]))
        return total, along_x, along_y, along_z

    total, along_x, along_y, along_z = shift(N.switch("VECTOR", posed, position, att.outputs[0]))

    # from the anchor's space into this object's
    anchor = N.add("GeometryNodeObjectInfo", transform_space="RELATIVE")
    L(I["Anchor"], anchor.inputs["Object"])

    def own(v):
        turn = N.add("FunctionNodeTransformDirection")
        L(v, turn.inputs["Direction"])
        L(anchor.outputs["Transform"], turn.inputs["Transform"])
        return turn.outputs[0]

    me = N.add("GeometryNodeObjectInfo", transform_space="ORIGINAL")
    L(N.add("GeometryNodeSelfObject").outputs[0], me.inputs["Object"])
    floor = N.split(sample(cage, N.i("SUBTRACT", count, 1)))[2]
    inv = N.add("FunctionNodeInvertMatrix")
    L(me.outputs["Transform"], inv.inputs[0])

    def moved_to(at, total):
        """Where the jelly puts what is at this place."""
        # carried: another part decides where it is, and that one is bent already. So its place is taken from the anchor
        there = N.add("FunctionNodeTransformPoint")
        L(N.v("ADD", N.v("ADD", turned(*N.split(at)), I["Axis O"]), total), there.inputs["Vector"])
        L(anchor.outputs["Transform"], there.inputs["Transform"])
        moved = N.switch("VECTOR", I["Carried"], N.v("ADD", at, own(total)), there.outputs[0])
        # nothing dips under the floor
        tw = N.add("FunctionNodeTransformPoint")
        L(moved, tw.inputs["Vector"])
        L(me.outputs["Transform"], tw.inputs["Transform"])
        wx, wy, wz = N.split(tw.outputs[0])
        tb = N.add("FunctionNodeTransformPoint")
        L(N.join(wx, wy, floor), tb.inputs["Vector"])
        L(inv.outputs[0], tb.inputs["Transform"])
        under = N.plug(N.add("FunctionNodeCompare", data_type="FLOAT", operation="LESS_THAN"), wz, floor)
        under = N.plug(N.add("FunctionNodeBooleanMath", operation="AND"), under, inv.outputs["Invertible"])
        return N.switch("VECTOR", under, moved, tb.outputs[0])

    shaded = N.plug(N.add("FunctionNodeBooleanMath", operation="AND"), more, N.plug(N.add("FunctionNodeBooleanMath", operation="NIMPLY"), baked, I["Posed"]))
    ready, along_x, along_y, along_z = capture(geo, "POINT", along_x, along_y, along_z)
    ready, was, place = capture(N.switch("GEOMETRY", shaded, geo, ready), "POINT", position, moved_to(position, total))
    out = N.add("GeometryNodeSetPosition")
    L(ready, out.inputs["Geometry"])
    L(place, out.inputs["Position"])

    def store(geometry, name, kind, value):     # for the textures, see skin.py
        return N.plug(N.add("GeometryNodeStoreNamedAttribute", data_type=kind, domain="POINT"), geometry, None, name, value)

    # Blender sends its undeformed coordinates through here as well. A rig does not touch those, so there it counts what happens to the place before the rig
    skin = store(store(out.outputs[0], SKIN, "FLOAT_VECTOR", was), ON, "FLOAT", 1.0)
    before = att.outputs[0]
    rigged = N.plug(N.add("FunctionNodeBooleanMath", operation="NIMPLY"), I["Rest Kept"], kept)
    skin = N.switch("GEOMETRY", rigged, *(store(skin, SHIFT, "FLOAT_VECTOR", N.v("MULTIPLY", N.v("SUBTRACT", a, b), I["Skin Scale"]))
                                          for a, b in ((place, was), (moved_to(before, shift(before)[0]), before))))

    # split pieces of a round wall are flat: the shading from before the split comes back, bent the way the jelly bends there
    look = N.v("NORMALIZE", shading)
    nx, ny, nz = N.split(look)
    steep = N.plug(N.add("FunctionNodeCompare", data_type="FLOAT", operation="GREATER_THAN"), N.m("ABSOLUTE", nz), 0.8)
    side = N.v("NORMALIZE", N.v("CROSS_PRODUCT", look, N.switch("VECTOR", steep, (0, 0, 1), (1, 0, 0))))

    def bent(t):
        x, y, z = N.split(t)
        q = turned(x, y, z)
        x, y, z = N.split(N.v("DIVIDE", q, I["Cell"]))
        turn = N.v("ADD", N.v("ADD", N.v("SCALE", along_x, x), N.v("SCALE", along_y, y)), N.v("SCALE", along_z, z))
        return N.switch("VECTOR", I["Carried"], N.v("ADD", t, own(turn)), own(N.v("ADD", q, turn)))

    shade = N.add("GeometryNodeSetMeshNormal", mode="FREE", domain="CORNER")
    L(skin, shade.inputs["Mesh"])
    L(N.v("NORMALIZE", N.v("CROSS_PRODUCT", bent(side), bent(N.v("CROSS_PRODUCT", look, side)))), shade.inputs["Custom Normal"])
    done = N.switch("GEOMETRY", baked, geo, N.switch("GEOMETRY", shaded, skin, shade.outputs[0]))
    clean = N.add("GeometryNodeRemoveAttribute")
    L(done, clean.inputs["Geometry"])
    clean.inputs["Name"].default_value = ATTR
    keep = N.switch("GEOMETRY", I["Rest Kept"], done, clean.outputs[0])
    L(keep, N.add("NodeGroupOutput").inputs[0])
    return g


def _ids(mod):
    return {s.name: s.identifier for s in mod.node_group.interface.items_tree if s.item_type == "SOCKET" and s.in_out == "INPUT"}


def value(mod, identifier):
    new = getattr(getattr(mod, "properties", None), "inputs", None)
    x = getattr(new, identifier, None) if new is not None else None
    return getattr(x, "value", None) if new is not None else mod.get(identifier)


def put(mod, **values):
    """Set modifier inputs by name (underscores for spaces). 5.2 moved where they are stored."""
    ids = _ids(mod)
    new = getattr(getattr(mod, "properties", None), "inputs", None)
    for k, v in values.items():
        i = ids[k.replace("_", " ")]
        if new is not None:
            getattr(new, i).value = v
        else:
            mod[i] = v
    if "Cache" in values or "Anchor" in values:
        mod.node_group = mod.node_group         # makes Blender look up the linked objects again
    mod.id_data.update_tag()


def get(mod, name):
    i = _ids(mod).get(name)                     # a file from an older version may not have it
    return value(mod, i) if i else None


def stored(mod):
    """The hidden objects a modifier plays from."""
    return {o for o in (get(mod, n) for n in STORED) if o is not None}


def renew(mod):
    """Give a modifier from an older file the node group of this version, with everything set as it was."""
    old = mod.node_group
    if old.get(TAG) == VERSION and old.library is None:
        return
    was = {n: get(mod, n) for n in _ids(mod) if n != "Geometry"}
    mod.node_group = move_group()
    put(mod, **{n.replace(" ", "_"): v for n, v in was.items() if v is not None})
    if old.users == 0 and old.library is None:
        bpy.data.node_groups.remove(old)


def sweep(obs):
    """Remove stored objects that no jelly plays from any more."""
    used = {c for o in bpy.data.objects for m in o.modifiers if is_ours(m) for c in stored(m)}
    for c in set(obs) - used:
        me = c.data
        bpy.data.objects.remove(c)
        if me and me.users == 0:
            bpy.data.meshes.remove(me)


def is_ours(mod, name=MOVE):
    return mod.type == "NODES" and mod.node_group is not None and mod.node_group.get(TAG) is not None and mod.node_group.name.split(".")[0] == name
