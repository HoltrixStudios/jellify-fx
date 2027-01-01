# SPDX-License-Identifier: GPL-3.0-or-later
"""Keeps procedural textures on the skin.

The jelly moves the points with geometry nodes, and Blender's Object and Generated
coordinates move along with them: the pattern would stay in the air while the body goes
through it. So the jelly stores where every point is at rest, and in the materials it
uses, these two coordinates (and textures with nothing plugged in, which use Generated)
go through a small node that takes the jelly out again. On anything that is no jelly
that node changes nothing. No script is needed for it to work."""
import bpy
from . import lean, nodes

SKIN, PLAIN = "Jellify FX Skin", "Jellify FX Skin Plain"
NAMES = ("Object", "Generated")
# textures that use Generated when nothing is plugged in
OWN = {"ShaderNodeTexNoise", "ShaderNodeTexVoronoi", "ShaderNodeTexWave", "ShaderNodeTexMagic", "ShaderNodeTexGradient",
       "ShaderNodeTexChecker", "ShaderNodeTexBrick", "ShaderNodeTexGabor"}


# ---------------------------------------------------------------- the node

def _group(name):
    g = nodes._find(name)
    if g:
        return g
    g = bpy.data.node_groups.new(name, "ShaderNodeTree")
    g[nodes.TAG] = nodes.VERSION
    N, L = nodes._Net(g), g.links.new

    def stored(attribute, output):
        a = N.add("ShaderNodeAttribute")
        a.attribute_name = attribute
        return a.outputs[output]

    if name == PLAIN:
        g.interface.new_socket("Generated", in_out="OUTPUT", socket_type="NodeSocketVector")
        L(N.v("SUBTRACT", N.add("ShaderNodeTexCoord").outputs["Generated"], stored(nodes.SHIFT, "Vector")), N.add("NodeGroupOutput").inputs[0])
        return g
    for way in ("INPUT", "OUTPUT"):
        for n in NAMES:
            g.interface.new_socket(n, in_out=way, socket_type="NodeSocketVector")
    a, b = N.add("NodeGroupInput"), N.add("NodeGroupOutput")
    # the place at rest itself, not a difference: with motion blur Object is read in between two frames
    L(N.plug(N.add("ShaderNodeMix", data_type="VECTOR"), stored(nodes.ON, "Fac"), a.outputs["Object"], stored(nodes.SKIN, "Vector")), b.inputs["Object"])
    L(N.v("SUBTRACT", a.outputs["Generated"], stored(nodes.SHIFT, "Vector")), b.inputs["Generated"])
    return g


def _ours(n, name=None):
    g = n.node_tree if n.bl_idname == "ShaderNodeGroup" else None
    return g is not None and g.get(nodes.TAG) is not None and g.name.split(".")[0] in ((name,) if name else (SKIN, PLAIN))


# ---------------------------------------------------------------- one node tree

def _source(n):
    """A Texture Coordinate node that gives the coordinates of the object itself."""
    return n.bl_idname == "ShaderNodeTexCoord" and n.object is None and not n.from_instancer


def _right(n):
    """Is this node of ours still where it belongs? The user may have put something in between, or taken something away."""
    if not any(s.is_linked for s in n.outputs):
        return False
    if _ours(n, PLAIN):
        return True
    for s in n.outputs:
        came = n.inputs[s.name].links
        if came and not (_source(came[0].from_node) and came[0].from_socket.name == s.name) or s.is_linked and not came:
            return False
    return True


def _todo(tree):
    """What is missing in a tree: nodes of ours that are out of place, coordinates and textures without one."""
    wrong = [n for n in tree.nodes if _ours(n) and not _right(n)]
    direct = [l for l in tree.links if l.from_socket.name in NAMES and not l.is_muted and _source(l.from_node) and not _ours(l.to_node)]
    vectors = [(n, n.inputs.get("Vector")) for n in tree.nodes if n.bl_idname in OWN]       # a 1D texture has none
    bare = [n for n, s in vectors if s is not None and s.enabled and not s.is_linked]
    return wrong, direct, bare


def _at(n):
    """Where a node is, also inside a frame."""
    if hasattr(n, "location_absolute"):
        return n.location_absolute
    x, y = n.location
    while n.parent:                             # before Blender 4.4
        n = n.parent
        x, y = x + n.location[0], y + n.location[1]
    return x, y


def _place(n, beside, dx, dy):
    n.hide, n.select = True, False
    n.location = _at(beside)[0] + dx, _at(beside)[1] + dy


def _out(tree, n):
    """Take one of ours out, the links go back to where they came from."""
    if _ours(n, SKIN):
        for s in n.outputs:
            came = n.inputs[s.name].links
            came = came[0].from_socket if came else None
            for to in [l.to_socket for l in s.links]:
                if came is not None:
                    tree.links.new(came, to)
    else:                                       # led on by hand to something that has no Generated of its own
        for to in [l.to_socket for l in n.outputs[0].links if l.to_node.bl_idname not in OWN]:
            c = tree.nodes.new("ShaderNodeTexCoord")
            _place(c, n, 0, 0)
            tree.links.new(c.outputs["Generated"], to)
    tree.nodes.remove(n)


def _lead(tree):
    for n in _todo(tree)[0]:
        _out(tree, n)
    _, direct, bare = _todo(tree)

    def add(name):
        n = tree.nodes.new("ShaderNodeGroup")
        n.node_tree = _group(name)
        n.name, n.label = name, "Jellify FX"
        return n
    for src, sock, to in [(l.from_node, l.from_socket, l.to_socket) for l in direct]:
        n = next((l.to_node for s in src.outputs for l in s.links if _ours(l.to_node, SKIN)), None)
        if n is None:
            n = add(SKIN)
            _place(n, src, src.width + 20, -60)
        if not n.inputs[sock.name].is_linked:
            tree.links.new(sock, n.inputs[sock.name])
        tree.links.new(n.outputs[sock.name], to)
    if bare:
        n = next((n for n in tree.nodes if _ours(n, PLAIN)), None)
        if n is None:
            n = add(PLAIN)
            _place(n, bare[0], -n.width - 40, -60)
        for t in bare:
            tree.links.new(n.outputs[0], t.inputs["Vector"])


# ---------------------------------------------------------------- which materials

def _free(x):
    return x.library is None and x.override_library is None and x.is_editable


def _in_tree(tree, seen):
    """Materials a geometry node tree puts on."""
    if tree is None or tree in seen:
        return
    seen.add(tree)
    for n in tree.nodes:
        yield from _in_tree(getattr(n, "node_tree", None), seen)
        yield getattr(n, "material", None)
        for s in n.inputs:
            if s.type == "MATERIAL":
                yield s.default_value


def _materials(o, seen):
    """Materials that can show on this object: its own, and those its modifiers bring in."""
    if o in seen:
        return
    seen.add(o)
    yield from (s.material for s in o.material_slots)
    for m in o.modifiers:
        if nodes.is_ours(m):
            for t in nodes.stored(m):           # a stored shape keeps the materials it had
                yield from t.data.materials
            continue
        if m.type == "NODES" and m.node_group:
            for s in m.node_group.interface.items_tree:
                if s.item_type == "SOCKET" and s.in_out == "INPUT" and s.socket_type == "NodeSocketMaterial":
                    yield nodes.value(m, s.identifier)
            yield from _in_tree(m.node_group, set())
        if m.type in {"NODES", "BOOLEAN"}:
            for t, deep in lean._modifier(m):
                if deep and t is not None:
                    yield from _materials(t, seen)


def _trees(mats):
    """Every node tree in these materials that may be changed, groups included."""
    out = {}

    def take(t):
        if t is None or t.as_pointer() in out:
            return
        out[t.as_pointer()] = t
        for n in t.nodes:
            if n.bl_idname == "ShaderNodeGroup" and not _ours(n) and n.node_tree and _free(n.node_tree):
                take(n.node_tree)
    for m in mats:
        if _free(m):
            take(m.node_tree)
    return out


def _parts():
    """Everything that plays a bake with the stored place at rest."""
    for o in bpy.data.objects:
        if o.jellify_fx.role != "NONE" and o.library is None:
            m = next((m for m in o.modifiers if nodes.is_ours(m)), None)
            if m and m.node_group.get(nodes.TAG) >= 3 and nodes.get(m, "Frames"):
                yield o, m


def _scale(o):
    """Generated runs from 0 to 1 over the texture space of the object."""
    return tuple(0.5 / s if abs(s) > 1e-12 else 0.0 for s in o.data.texspace_size)


def _paint():
    """Parts that are stored split, see engine.py, and do not show the materials the object has now: mesh, number, material."""
    for o, m in _parts():
        for t in nodes.stored(m) if (nodes.get(m, "Kept") or 0) >= nodes.SPLIT else ():
            have = list(t.data.materials)
            if t.data.get("jellify_fx_slots"):
                yield from ((t.data, i, s.material) for i, s in enumerate(o.material_slots) if i >= len(have) or have[i] != s.material)


def _plan():
    seen, mats, scales = set(), set(), []
    for o, m in _parts():
        mats.update(x for x in _materials(o, seen) if x is not None)
        k = _scale(o)
        if any(abs(a - b) > 1e-5 * max(abs(a), abs(b)) for a, b in zip(k, nodes.get(m, "Skin Scale"))):
            scales.append((m, k))
    want = _trees(mats)
    lead = [t for t in want.values() if any(_todo(t))]
    back = []
    if any(g.get(nodes.TAG) is not None and g.name.split(".")[0] in (SKIN, PLAIN) for g in bpy.data.node_groups):
        every = [m.node_tree for m in bpy.data.materials if m.node_tree and _free(m)] + [g for g in bpy.data.node_groups if g.bl_idname == "ShaderNodeTree" and _free(g)]
        back = [t for t in every if t.as_pointer() not in want and any(_ours(n) for n in t.nodes)]
    return scales, lead, back


def pending():
    """What sync() would do, as something to compare. Empty if everything is in place."""
    scales, lead, back = _plan()
    return tuple([m.id_data.name for m, _ in scales] + [(me.name, i) for me, i, _ in _paint()] + [(t.as_pointer(), 1) for t in lead] + [(t.as_pointer(), 0) for t in back])


def sync():
    """Bring every material in line: those on a jelly get the node, all others are as they were."""
    for me, i, x in list(_paint()):
        if i < len(me.materials):
            me.materials[i] = x
        else:
            me.materials.append(x)
    scales, lead, back = _plan()
    for m, k in scales:
        nodes.put(m, Skin_Scale=k)
    for t in lead:
        _lead(t)
    for t in back:
        for n in [n for n in t.nodes if _ours(n)]:
            _out(t, n)
    for g in list(bpy.data.node_groups):
        if g.get(nodes.TAG) is not None and g.users == 0 and g.library is None and g.name.split(".")[0] in (SKIN, PLAIN):
            bpy.data.node_groups.remove(g)
