# SPDX-License-Identifier: GPL-3.0-or-later
"""Parts that take their shape or place from another part of the same jelly, like a label wrapped onto a bottle.

Such a part would follow the bent bottle and then be bent once more. So its own unbent
shape is stored with the bake, and that is what gets bent."""
from contextlib import contextmanager
import bpy
from . import nodes

# modifier inputs that read the surface of another object. All others only read where it is
SURFACE = {"SHRINKWRAP": ("target", "auxiliary_target"), "SURFACE_DEFORM": ("target",), "MESH_DEFORM": ("object",), "LATTICE": ("object",),
           "CURVE": ("object",), "BOOLEAN": ("object",), "DATA_TRANSFER": ("object",), "ARRAY": ("start_cap", "end_cap", "curve"),
           "VERTEX_WEIGHT_PROXIMITY": ("target",), "PARTICLE_INSTANCE": ("object",), "VOLUME_TO_MESH": ("object",), "MESH_TO_VOLUME": ("object",)}
HOLDS = {"SHRINKWRAP", "FOLLOW_PATH", "CLAMP_TO", "SPLINE_IK", "GEOMETRY_ATTRIBUTE"}      # constraints that read a surface or a path
# modifiers that keep the points of the mesh in the same order whatever its shape is
STEADY = {"SHRINKWRAP", "SURFACE_DEFORM", "MESH_DEFORM", "LATTICE", "CURVE", "ARMATURE", "HOOK", "CAST", "SIMPLE_DEFORM", "SMOOTH", "CORRECTIVE_SMOOTH",
          "LAPLACIANSMOOTH", "LAPLACIANDEFORM", "DISPLACE", "WARP", "WAVE", "SUBSURF", "MULTIRES", "VERTEX_WEIGHT_EDIT", "VERTEX_WEIGHT_MIX",
          "VERTEX_WEIGHT_PROXIMITY", "UV_PROJECT", "UV_WARP"}
_links = {}


def _objects(x):
    """The object inputs of a modifier or constraint: name and object."""
    t = x.bl_rna.identifier
    if t not in _links:
        _links[t] = [p.identifier for p in x.bl_rna.properties if p.type == "POINTER" and p.fixed_type.identifier == "Object"]
    return [(n, o) for n in _links[t] for o in (getattr(x, n),) if o is not None]


def _place(o):
    """What decides where an object is: (object, True if its surface counts and not only its place)."""
    p = o.parent
    if p is not None:
        yield p, o.parent_type in {"VERTEX", "VERTEX_3", "LATTICE"} or (p.type == "CURVE" and p.data.use_path)
    for c in o.constraints:
        if c.mute:
            continue
        for n, t in _objects(c):
            yield t, c.type in HOLDS or (bool(getattr(c, "subtarget", "")) and t.type in {"MESH", "LATTICE"})
        for t in getattr(c, "targets", ()):
            if getattr(t, "target", None):
                yield t.target, False


def _tree(tree, socket=None, seen=()):
    """Objects a node tree reads. With socket: only whether that input ends in a node that reads a surface."""
    if tree is None or tree in seen:
        return
    seen = seen + (tree,)
    if socket is None:
        for n in tree.nodes:
            if n.mute:
                continue
            if getattr(n, "node_tree", None):
                yield from _tree(n.node_tree, None, seen)
            o = getattr(n, "object", None) if n.bl_idname == "GeometryNodeInputObject" else None
            if o is not None:
                yield o, True
            for s in n.inputs:
                v = getattr(s, "default_value", None) if s.type in {"OBJECT", "COLLECTION"} and not s.is_linked else None
                for o in ([v] if isinstance(v, bpy.types.Object) else v.all_objects if v is not None else ()):
                    yield o, _shows(n)
        return
    for n in tree.nodes:
        if n.type != "GROUP_INPUT":
            continue
        todo = [l for s in n.outputs if s.identifier == socket for l in s.links]
        while todo:
            l = todo.pop()
            if l.to_node.type == "REROUTE":
                todo.extend(l.to_node.outputs[0].links)
            elif getattr(l.to_node, "node_tree", None):
                yield from _tree(l.to_node.node_tree, l.to_socket.identifier, seen)
            else:
                yield None, _shows(l.to_node)


def _shows(node):
    return node.bl_idname != "GeometryNodeObjectInfo" or node.outputs["Geometry"].is_linked


def _modifier(m):
    """What one modifier reads: (object, True if its surface counts)."""
    if m.type == "NODES":
        if m.node_group is None:
            return
        for s in m.node_group.interface.items_tree:
            if s.item_type != "SOCKET" or s.in_out != "INPUT" or s.socket_type not in {"NodeSocketObject", "NodeSocketCollection"}:
                continue
            v = nodes.value(m, s.identifier)
            obs = [v] if isinstance(v, bpy.types.Object) else list(v.all_objects) if isinstance(v, bpy.types.Collection) else []
            if obs:
                deep = any(d for _, d in _tree(m.node_group, s.identifier))
                yield from ((o, deep) for o in obs)
        yield from _tree(m.node_group)
        return
    for n, o in _objects(m):
        if m.type == "BOOLEAN" and m.operand_type != "OBJECT":
            continue
        yield o, n in SURFACE.get(m.type, ())
    if m.type == "BOOLEAN" and m.operand_type == "COLLECTION" and m.collection:
        yield from ((o, True) for o in m.collection.all_objects)


def _mine(m):
    return nodes.is_ours(m) or nodes.is_ours(m, nodes.REST)


def _shape(o, before=False):
    """What decides the shape of an object. before: only the modifiers in front of the jelly."""
    for m in o.modifiers:
        if nodes.is_ours(m) and before:
            break
        if not _mine(m) and (m.show_viewport or m.show_render):
            yield from _modifier(m)
    if o.type in {"CURVE", "SURFACE", "FONT"}:
        for n in ("bevel_object", "taper_object", "follow_curve"):
            t = getattr(o.data, n, None)
            if t is not None:
                yield t, True


def _reach(o, start, parts):
    """Every object whose surface counts, directly or through others, from these first ones on. And whether another part is one of them."""
    todo = [(t, d) for t, d in start if t is not None and t != o]
    seen = set()
    while todo:
        k = todo.pop()
        if k in seen:
            continue
        seen.add(k)
        t, deep = k
        todo += _place(t)
        if deep:
            todo += [x for x in _shape(t) if x[0] is not None]
    surf = {t for t, d in seen if d}
    return surf, any(t in parts and t != o for t in surf)


def look(o, parts):
    """How a part leans on others: None, or (its place too, stored whole, the objects its shape depends on)."""
    shape, a = _reach(o, _shape(o, True), parts)
    place, b = _reach(o, _place(o), parts)
    if not a and not b:
        return None
    whole, on = o.type != "MESH", False
    for m in o.modifiers:
        if nodes.is_ours(m):
            break
        if _mine(m) or not (m.show_viewport or m.show_render):
            continue
        on = on or any(True for _ in _modifier(m))
        if on and m.type not in STEADY:
            whole = True                        # another shape could give it other points
    return b, whole, shape


def all_of(parts):
    """Every part that leans on another one, and how."""
    s, free, out = set(parts), {}, {}
    for o in parts:
        plain = len(o.modifiers) < 2 and not o.constraints and o.type == "MESH"      # nothing but the jelly: only what it hangs on counts
        k = (o.parent, o.parent_type)
        if plain and free.get(k):
            continue
        r = look(o, s)
        if r:
            out[o] = r
        elif plain:
            free[k] = True
    return out


def first(parts):
    """The parts with one in front that needs no other: everything is measured from there, so nothing goes round in circles."""
    s = set(parts)
    for o in parts:
        if not _reach(o, list(_place(o)) + list(_shape(o)), s)[1]:
            return [o] + [x for x in parts if x != o]
    return parts


@contextmanager
def held(todo):
    """Settings changed for a moment: (owner, name, value)."""
    was = []
    try:
        for x, n, v in todo:
            was.append((x, n, getattr(x, n)))
            setattr(x, n, v)
        yield
    finally:
        for x, n, v in reversed(was):
            setattr(x, n, v)


def later(o):
    """Switches off what comes after the jelly."""
    m = list(o.modifiers)
    i = next((i for i, x in enumerate(m) if nodes.is_ours(x)), len(m))
    return [(x, "show_viewport", False) for x in m[i + 1:] if x.type != "PARTICLE_SYSTEM"]


def as_rendered(scene, obs):
    """What has to be switched so that the viewport shows these objects as the render does. Empty if it does already."""
    out = []
    for o in obs:
        if o.library is not None:
            continue
        for m in o.modifiers:
            if _mine(m) or m.type == "PARTICLE_SYSTEM":
                continue
            if m.show_viewport != m.show_render:
                out.append((m, "show_viewport", m.show_render))
            if m.type in {"SUBSURF", "MULTIRES"} and m.show_render and m.levels != m.render_levels:
                out.append((m, "levels", m.render_levels))
        if o.type in {"CURVE", "SURFACE", "FONT"} and o.data.render_resolution_u not in (0, o.data.resolution_u):
            out.append((o.data, "resolution_u", o.data.render_resolution_u))
    r = scene.render
    if r.use_simplify and r.simplify_subdivision != r.simplify_subdivision_render:
        out.append((r, "simplify_subdivision", r.simplify_subdivision_render))
    return out
