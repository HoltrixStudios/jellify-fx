# SPDX-License-Identifier: GPL-3.0-or-later
"""Jellify FX: any object wobbles, squashes and bounces like jelly."""
from contextlib import nullcontext
import time
import uuid
import bpy
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty,
                       PointerProperty, StringProperty)
from . import engine, nodes, skin


MODES = (
    ("WOBBLE", "Wobble", "The object keeps its own animation, the body lags behind, jiggles and settles"),
    ("DROP", "Drop", "The object falls from where it is, squashes, bounces and comes to rest"),
)
FEELS = (
    ("JELLY", "Jelly", "Lively, medium soft"),
    ("PUDDING", "Pudding", "Soft and slower, calms down quickly"),
    ("RUBBER", "Rubber", "Firm, fast and very bouncy"),
    ("BALLOON", "Water Balloon", "Very soft, spreads wide, sloshes for a long time"),
    ("SLIME", "Slime", "Heavy and slow, sags and does not bounce"),
)

_jobs = []          # jellies waiting for a bake, by name
_now = {"name": "", "part": 0.0, "text": "", "stop": False, "work": None}
_due = {}         # names of the jellies to bake again, and when
_skin = {"at": 0.0, "left": ()}
_quiet = False


def tag_redraw():
    wm = bpy.context.window_manager
    for w in wm.windows if wm else ():
        for a in w.screen.areas:
            if a.type == "VIEW_3D":
                a.tag_redraw()


def halt():
    """End the running bake at once, while everything it holds is still there. The frame and the modifiers go back."""
    work, _now["work"] = _now["work"], None
    if work:
        _now["stop"] = True
        _jobs.clear()
        work.close()


def changed(self, context):
    """A setting changed: bake again by itself a moment later, when that is quick."""
    if _quiet or bpy.app.background or self.role != "MAIN" or not self.auto:
        return
    ob = self.id_data
    if self.took > 12.0 or engine.cache_of(ob) is None:
        return
    if _now["name"] == ob.name:
        _now["stop"] = True
    _due[ob.name] = time.time() + 0.45
    if not bpy.app.timers.is_registered(_later):
        bpy.app.timers.register(_later, first_interval=0.2)


def _later():
    if not _due:
        return None
    name = next((n for n, at in _due.items() if time.time() >= at), None)
    if name is None or _now["name"]:
        return 0.2
    del _due[name]
    again = 0.2 if _due else None
    ob = bpy.data.objects.get(name)
    if ob is None or ob.jellify_fx.role != "MAIN" or not ob.jellify_fx.auto:
        return again
    for w in bpy.context.window_manager.windows:
        if ob.name in w.scene.objects:
            with bpy.context.temp_override(window=w, screen=w.screen, scene=w.scene, view_layer=w.view_layer):
                if engine.state(ob, w.scene)[0] == "OLD":
                    if not bpy.ops.jellify_fx.bake.poll():      # in Edit Mode: it waits until that is over
                        _due[name] = time.time() + 0.5
                        return 0.5
                    bpy.ops.jellify_fx.bake("INVOKE_DEFAULT", target=name)
            break
    return again


@bpy.app.handlers.persistent
def _edited(scene, dg):
    """Something was edited: look a moment later whether a jelly got a new material or texture."""
    if bpy.app.background or not any(dg.id_type_updated(t) for t in ("MATERIAL", "NODETREE", "OBJECT", "MESH", "CURVE")):
        return
    _skin["at"] = time.time() + 0.4
    if not bpy.app.timers.is_registered(_follow):
        bpy.app.timers.register(_follow, first_interval=0.4)


def _follow():
    """Its textures have to stay on the skin as well."""
    if time.time() < _skin["at"] or _now["name"] or bpy.context.mode != "OBJECT" or bpy.app.is_job_running("RENDER"):
        return 0.3
    windows = bpy.context.window_manager.windows
    if any(op.bl_idname.startswith(("NODE_OT", "TRANSFORM_OT")) for w in windows for op in w.modal_operators):
        return 0.3
    todo = skin.pending()
    if todo == _skin["left"]:
        return None
    _skin["left"] = ()
    if todo:
        skin.sync()
        with bpy.context.temp_override(window=windows[0]) if len(windows) else nullcontext():
            bpy.ops.ed.undo_push(message="Jellify FX")
    return None


class JFX_Collider(bpy.types.PropertyGroup):
    ob: PointerProperty(type=bpy.types.Object, name="Object")


def slider(name, text, default=0.5, lo=0.0, hi=1.0, **kw):
    return FloatProperty(name=name, description=text, default=default, min=lo, max=hi, update=changed, options=set(), **kw)


class JFX_Settings(bpy.types.PropertyGroup):
    role: EnumProperty(items=(("NONE", "None", ""), ("MAIN", "Main", ""), ("PART", "Part", "")), options={"HIDDEN"})
    main: PointerProperty(type=bpy.types.Object, options={"HIDDEN"})
    born: IntProperty(options={"HIDDEN"})
    took: FloatProperty(options={"HIDDEN"})
    mode: EnumProperty(options=set(), name="Mode", items=MODES, update=changed)
    feel: EnumProperty(options=set(), name="Feel", items=FEELS, update=changed)
    softness: slider("Softness", "How soft it is. Softer moves slower and squashes more", subtype="FACTOR")
    wobble: slider("Wobble", "How strongly it jiggles", 1.0, 0.0, 3.0)
    settle: slider("Settle", "How quickly it calms down", subtype="FACTOR")
    stretch: slider("Stretch", "How far it may stretch and squash", subtype="FACTOR")
    keep: EnumProperty(options=set(), name="Keep in Place", description="What stays put while the rest jiggles", update=changed, items=(
        ("AUTO", "Automatic", "The bottom of things that can stand, the middle of all others"),
        ("NONE", "Nothing", "The whole surface jiggles, it only holds on in its middle"),
        ("BOTTOM", "Bottom", "The bottom stays put, like jelly on a plate"),
        ("GROUP", "Painted Area", "The area painted in a vertex group stays put")))
    group: StringProperty(options=set(), name="Vertex Group", description="Painted area that stays in place", update=changed)
    floor_on: BoolProperty(options=set(), name="Floor", description="Stop at a flat floor, no floor object needed", default=True, update=changed)
    floor: FloatProperty(options=set(), name="Floor Height", description="Height of the floor in the scene", subtype="DISTANCE", unit="LENGTH", update=changed)
    colliders: CollectionProperty(type=JFX_Collider)
    touch: BoolProperty(options=set(), name="Bump into Other Jellies", description="Also collide with jellies that were made before this one. Bake those first", default=True, update=changed)
    bounce: slider("Bounce", "How high it jumps back after it lands", 1.0, 0.0, 1.6)
    gravity: slider("Gravity", "How fast it falls. Small objects fall a little slower than in reality, so the drop can be seen", 1.0, 0.05, 4.0)
    stand: BoolProperty(options=set(), name="Stay Upright", description="Lands on its feet, wobbles and stays standing. Off: it can fall over. Round things roll either way", default=True, update=changed)
    drop_from: FloatProperty(options=set(), name="Drop From", description="How far above its place it starts to fall. Your object itself is not moved. 0: it falls from where it is", min=0.0, soft_max=100.0, subtype="DISTANCE", unit="LENGTH", update=changed)
    detail: IntProperty(options=set(), name="Bend Detail", description="How fine the hidden cage is. Higher bends in smaller places and bakes slower", default=5, min=3, max=9, update=changed)
    accuracy: IntProperty(options=set(), name="Accuracy", description="Steps per frame. Raise it only if something very fast looks wrong", default=1, min=1, max=4, update=changed)
    add_detail: BoolProperty(options=set(), name="Split Big Faces", description="Splits faces that are too big to bend, only in the result. Your mesh stays as it is", default=True, update=changed)
    scene_range: BoolProperty(options=set(), name="Use Scene Frames", description="Bake the frame range of the scene", default=True, update=changed)
    start: IntProperty(options=set(), name="Start", description="First baked frame. A drop starts falling here", default=1, update=changed)
    end: IntProperty(options=set(), name="End", description="Last baked frame", default=250, update=changed)
    auto: BoolProperty(options=set(), name="Bake After Changes", description="Bake again by itself when a setting changes and the last bake was quick", default=True)
    paused: BoolProperty(options={"HIDDEN"})


class JFX_New(bpy.types.PropertyGroup):
    mode: EnumProperty(name="Mode", items=MODES)
    feel: EnumProperty(name="Feel", items=FEELS)
    group: EnumProperty(name="Selected Objects", description="What several selected objects become", items=(
        ("AUTO", "Automatic", "Objects that touch or share a parent stay together as one jelly, the others get their own"),
        ("ONE", "One Jelly", "Everything selected moves as one piece"),
        ("EACH", "One Each", "Every object becomes its own jelly")))


# ---------------------------------------------------------------- finding what to use

def usable(o):
    return o.type in engine.TYPES and not (o.hide_render and o.display_type in {"WIRE", "BOUNDS"})


def jellies(ob):
    """The jellies meant when this object is clicked, the oldest first: the one it is in, or, for a parent that cannot be jelly itself, those that hang under it."""
    m = engine.owner(ob)
    if m or ob is None or usable(ob):
        return [m] if m else []
    return sorted({engine.owner(o) for o in ob.children_recursive} - {None}, key=lambda o: (o.jellify_fx.born, o.name))


def meant(ob):
    """The one jelly the panel and its buttons work on."""
    return next(iter(jellies(ob)), None)


def wanted(context):
    """Selected objects plus everything that hangs under them."""
    out = []

    def take(o, top):
        if usable(o) and o not in out and (top or o.visible_get()):
            out.append(o)
        for c in o.children:
            take(c, False)
    for o in context.selected_objects:
        take(o, True)
    return [o for o in out if o.name in context.view_layer.objects]


def world_box(o):
    from mathutils import Vector
    p = [o.matrix_world @ Vector(c) for c in o.bound_box]
    return [min(v[i] for v in p) for i in range(3)], [max(v[i] for v in p) for i in range(3)]


def bundles(obs, how):
    """Split the selection into jellies."""
    if how == "ONE" or len(obs) == 1:
        return [obs]
    if how == "EACH":
        return [[o] for o in obs]
    lead = list(range(len(obs)))

    def root(i):
        while lead[i] != i:
            i = lead[i]
        return i
    box = [world_box(o) for o in obs]
    tops = []
    for o in obs:
        while o.parent:
            o = o.parent
        tops.append(o)
    for i in range(len(obs)):
        for j in range(i):
            size = min(max(b[1][a] - b[0][a] for a in range(3)) for b in (box[i], box[j]))
            tol = 0.03 * size
            if tops[i] == tops[j] or all(box[i][0][a] <= box[j][1][a] + tol and box[j][0][a] <= box[i][1][a] + tol for a in range(3)):
                lead[root(i)] = root(j)
    out = {}
    for i, o in enumerate(obs):
        out.setdefault(root(i), []).append(o)
    return list(out.values())


def lead_of(obs, active):
    """The object that carries the settings: one the others hang on, else the active, else the biggest."""
    for o in obs:
        if any(c in obs for c in o.children) and o.parent not in obs:
            return o
    if active in obs:
        return active
    return max(obs, key=lambda o: o.dimensions.length)


# ---------------------------------------------------------------- setting up and taking away

def wrap(main, parts, copy=None):
    """Put the modifiers on and connect the parts."""
    global _quiet
    _quiet = True
    try:
        for o in parts:
            m = o.modifiers.new(nodes.MOVE, "NODES")
            m.node_group = nodes.move_group()
            m.show_in_editmode = False
            m.show_expanded = False
            hair = next((i for i, x in enumerate(o.modifiers) if x.type == "PARTICLE_SYSTEM"), None)
            if hair is not None:
                o.modifiers.move(len(o.modifiers) - 1, hair)
            else:
                if any(x.use_pin_to_last for x in o.modifiers if x != m):
                    m.use_pin_to_last = True
                i = list(o.modifiers).index(m)
                if i != len(o.modifiers) - 1:
                    o.modifiers.move(i, len(o.modifiers) - 1)
            rig = next((i for i, x in enumerate(o.modifiers) if x.type in engine.RIGS), None)
            if rig is None and not any(x.type in engine.FIRST for x in o.modifiers):
                rig = next((i for i, x in enumerate(o.modifiers) if x.type in engine.SHAPERS), None)
            if rig is not None and rig < list(o.modifiers).index(m):
                r = o.modifiers.new(nodes.REST, "NODES")
                r.node_group = nodes.rest_group()
                r.show_expanded = False
                o.modifiers.move(list(o.modifiers).index(r), rig)
                o.modifiers.active = m
            p = o.jellify_fx
            p.role = "MAIN" if o == main else "PART"
            p.main = None if o == main else main
        p = main.jellify_fx
        p.born = 1 + max((x.jellify_fx.born for x in bpy.data.objects), default=0)
        for k, v in (copy or {}).items():
            setattr(p, k, v)
    finally:
        _quiet = False


def unwrap(main):
    """Take a jelly off again, back to exactly how it was."""
    global _quiet
    if _now["name"] == main.name:
        halt()
    _quiet = True
    try:
        caches = set()
        for o in engine.members(main):
            for m in list(o.modifiers):
                if nodes.is_ours(m) or nodes.is_ours(m, nodes.REST):
                    if nodes.is_ours(m):
                        caches |= nodes.stored(m)
                    o.modifiers.remove(m)
            o.property_unset("jellify_fx")
            o.jellify_fx.colliders.clear()
        sweep(caches)
    finally:
        _quiet = False


def sweep(caches=()):
    """Remove stored bakes and node groups nobody uses any more."""
    nodes.sweep(caches)
    skin.sync()
    for g in list(bpy.data.node_groups):
        if g.get(nodes.TAG) is not None and g.users == 0:
            bpy.data.node_groups.remove(g)


def default_floor(obs):
    """Ground level, or the bottom of the object when it already reaches below the ground."""
    lo = min(world_box(o)[0][2] for o in obs)
    size = max(max(world_box(o)[1][i] - world_box(o)[0][i] for i in range(3)) for o in obs)
    return 0.0 if lo > -0.02 * size else lo


def drop_heights(parts):
    """How high to start each jelly: about its own height if it stands on the floor, or there would be nothing to see. 0 if it is in the air."""
    out, low = [], []
    for obs in parts:
        b = [world_box(o) for o in obs]
        lo, hi = ([f(x[i][a] for x in b) for a in range(3)] for i, f in ((0, min), (1, max)))
        tall = hi[2] - lo[2]
        size = max(hi[a] - lo[a] for a in range(3))
        out.append(max(tall, 0.5 * size) if lo[2] - default_floor(obs) < 0.05 * max(tall, 0.1 * size) else 0.0)
        low.append((lo, hi))
    for i, (lo, hi) in enumerate(low):          # what is stacked on it goes up with it
        if not out[i]:
            out[i] = max([d for d, (l, h) in zip(out, low) if d and h[2] <= lo[2] + 0.05 * (h[2] - l[2]) and all(l[a] < hi[a] and lo[a] < h[a] for a in (0, 1))], default=0.0)
    return out


def in_object_mode(context):
    return context.mode == "OBJECT"


class JFX_OT_apply(bpy.types.Operator):
    bl_idname = "jellify_fx.apply"
    bl_label = "Make It Jelly"
    bl_description = "Turn the selected objects into jelly. Materials and textures stay as they are"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        if not in_object_mode(context):
            cls.poll_message_set("Leave Edit Mode first")
            return False
        return True

    def work(self, context):
        obs = wanted(context)
        if not obs:
            self.report({"ERROR"}, "Select the object first" if not context.selected_objects else "This type of object cannot become jelly. Use a mesh, a curve or a text")
            return []
        locked = [o for o in obs if o.library is not None or not o.is_editable]
        if locked:
            self.report({"ERROR"}, '"%s" is linked from another file. Make it local first' % locked[0].name)
            return []
        new = [o for o in obs if engine.owner(o) is None]
        if not new:
            self.report({"INFO"}, "This is jelly already. Change the sliders or press Bake")
            return []
        dg = context.evaluated_depsgraph_get()
        empty = [o for o in new if o.dimensions.length < 1e-9 or any(abs(s) < 1e-9 for s in o.matrix_world.to_scale())]
        new = [o for o in new if o not in empty]
        if not new:
            self.report({"ERROR"}, "The object has no size. Check its scale and its mesh")
            return []
        opt = context.scene.jellify_fx_new
        done = []
        copy = None
        old = {engine.owner(o) for o in obs} - {None}
        if old:                                 # new parts join the jelly they were selected with
            m = next(iter(old))
            copy = {k: getattr(m.jellify_fx, k) for k in engine.LIVE}
            cols = [c.ob for c in m.jellify_fx.colliders]
            for m in old:
                new += [o for o in engine.members(m) if o not in new]
                unwrap(m)
        parts = bundles(new, "ONE" if old else opt.group)
        for part, high in zip(parts, drop_heights(parts)):
            main = lead_of(part, context.view_layer.objects.active)
            wrap(main, part, copy or {"mode": opt.mode, "feel": opt.feel, "floor": default_floor(part), "drop_from": high})
            if copy:
                for c in cols:
                    main.jellify_fx.colliders.add().ob = c
            done.append(main)
        context.view_layer.update()
        dg = context.evaluated_depsgraph_get()
        bad = []
        for main in list(done):
            if not any(self.solid(o, dg) for o in engine.members(main)):
                bad.append(main.name)
                unwrap(main)
                done.remove(main)
        if bad and not done:
            self.report({"ERROR"}, '"%s" has no surface to turn into jelly' % bad[0])
        if done and context.view_layer.objects.active not in {o for m in done for o in engine.members(m)}:
            context.view_layer.objects.active = done[0]
        return done

    @staticmethod
    def solid(o, dg):
        e = o.evaluated_get(dg)
        try:
            me = e.to_mesh()
            n = len(me.polygons) if me else 0
            e.to_mesh_clear()
            return n > 0
        except RuntimeError:
            return False

    def execute(self, context):
        done = self.work(context)
        return {"FINISHED"} if done else {"CANCELLED"}

    def invoke(self, context, event):
        done = self.work(context)
        if not done:
            return {"CANCELLED"}
        if _now["name"]:                        # one is running: these wait for their turn
            _jobs.extend(m.name for m in done)
            return {"FINISHED"}
        _jobs[:] = [m.name for m in done[1:]]
        bpy.ops.jellify_fx.bake("INVOKE_DEFAULT", target=done[0].name)
        return {"FINISHED"}


class JFX_OT_bake(bpy.types.Operator):
    bl_idname = "jellify_fx.bake"
    bl_label = "Bake"
    bl_description = "Work out the motion and keep it in this file. Esc stops it"
    bl_options = {"REGISTER", "UNDO"}
    target: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        if not in_object_mode(context):
            cls.poll_message_set("Leave Edit Mode first")
            return False
        return True

    def pick(self, context):
        ob = bpy.data.objects.get(self.target) if self.target else context.active_object
        return meant(ob)

    def execute(self, context):
        main = self.pick(context)
        if main is None:
            self.report({"ERROR"}, "Select a jelly first")
            return {"CANCELLED"}
        stored = False
        for m in engine.line_up(main, context.scene):
            job = engine.Bake(context.scene, context.view_layer, m)
            try:
                for _ in job.steps():
                    pass
            except engine.Problem as e:
                self.report({"ERROR"}, str(e))
                return {"FINISHED"} if stored else {"CANCELLED"}    # what is stored needs its undo step
            m.jellify_fx.took = job.took
            stored = True
        context.view_layer.update()
        return {"FINISHED"}

    def invoke(self, context, event):
        if _now["name"]:
            self.report({"INFO"}, "A bake is running already")
            return {"CANCELLED"}
        main = self.pick(context)
        if main is None:
            self.report({"ERROR"}, "Select a jelly first")
            return {"CANCELLED"}
        if context.window is None:
            return self.execute(context)
        if context.screen and context.screen.is_animation_playing:
            bpy.ops.screen.animation_cancel(restore_frame=False)
        line = engine.line_up(main, context.scene)
        _jobs[:] = [m.name for m in line[1:]] + [n for n in _jobs if n not in {m.name for m in line}]
        self.begin(context, line[0])
        self.timer = context.window_manager.event_timer_add(0.01, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def begin(self, context, main):
        self.job = engine.Bake(context.scene, context.view_layer, main)
        self.work = self.job.steps()
        _now.update(name=main.name, part=0.0, text="Starting", stop=False, work=self.work)

    def next(self, context):
        while _jobs:
            ob = bpy.data.objects.get(_jobs.pop(0))
            if ob and ob.jellify_fx.role == "MAIN":
                self.begin(context, ob)
                return True
        return False

    def close(self, context):
        if self.work:
            self.work.close()                   # puts the frame and the modifiers back
        self.work = None
        _now.update(name="", work=None)
        if self.timer:
            context.window_manager.event_timer_remove(self.timer)
        self.timer = None
        if context.workspace:
            context.workspace.status_text_set(None)
        tag_redraw()

    def cancel(self, context):
        self.close(context)

    def modal(self, context, event):
        if event.type == "ESC" and event.value == "PRESS":
            _now["stop"] = True
        if _now["stop"]:
            if _now["work"]:                    # stopped by hand. After halt() only what was added since is waiting
                _jobs.clear()
            if self.next(context):
                return {"RUNNING_MODAL"}
            self.close(context)
            self.report({"INFO"}, "Bake stopped")
            return {"CANCELLED"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        until = time.time() + 0.06
        try:
            while time.time() < until:
                part, text = next(self.work)
                _now.update(part=part, text=text)
        except StopIteration:
            main = bpy.data.objects.get(self.job.name)
            if main:
                main.jellify_fx.took = self.job.took
            if _jobs:                           # what is stored always gets its own undo step, also if the next one is stopped
                bpy.ops.ed.undo_push(message="Bake")
            if self.next(context):
                return {"RUNNING_MODAL"}
            self.close(context)
            return {"FINISHED"}
        except (engine.Problem, ReferenceError) as e:
            _jobs.clear()
            self.close(context)
            self.report({"ERROR"}, str(e) if isinstance(e, engine.Problem) else "The scene changed while baking. Press Bake again")
            return {"CANCELLED"}
        except Exception:
            _jobs.clear()
            self.close(context)
            raise
        if context.workspace:
            context.workspace.status_text_set("Jellify FX: %s %d%%   Esc to stop" % (_now["text"], 100 * _now["part"]))
        tag_redraw()
        return {"RUNNING_MODAL"}


class JFX_OT_cancel(bpy.types.Operator):
    bl_idname = "jellify_fx.cancel"
    bl_label = "Stop"
    bl_description = "Stop the bake. The last finished bake stays"

    def execute(self, context):
        _now["stop"] = True
        return {"FINISHED"}


class JFX_OT_remove(bpy.types.Operator):
    bl_idname = "jellify_fx.remove"
    bl_label = "Remove"
    bl_description = "Take the jelly off the selected objects and put everything back as it was"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        if not in_object_mode(context):
            cls.poll_message_set("Leave Edit Mode first")
            return False
        return True

    def execute(self, context):
        obs = list(context.selected_objects)
        if context.active_object:
            obs.append(context.active_object)
        mains = {m for o in obs for m in jellies(o)}
        if not mains:
            self.report({"ERROR"}, "Select a jelly first")
            return {"CANCELLED"}
        halt()
        for m in mains:
            unwrap(m)
        return {"FINISHED"}


class JFX_OT_collide(bpy.types.Operator):
    bl_idname = "jellify_fx.collide"
    bl_label = "Add Selected"
    bl_description = "Let the active jelly bump into the other selected objects"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        sel = context.selected_objects

        def under(o):
            return [x for x in o.children_recursive if usable(x) and x.visible_get()]
        top = next((o for o in [context.active_object] + sorted(sel, key=lambda o: engine.owner(o) is None) if meant(o)), None)
        main = meant(top)                       # the active one, else a selected part, else a selected parent
        if main is None:
            self.report({"ERROR"}, "Select the objects to bump into, then the jelly last")
            return {"CANCELLED"}
        have = {c.ob for c in main.jellify_fx.colliders} | set(engine.members(main))
        new = [o for o in sel if o not in have and o.type in engine.TYPES]
        for t in sel:                           # and what hangs under them, but nothing that hangs with the jelly itself
            if t != top and engine.owner(t) != main:
                new += [o for o in under(t) if o not in have and o not in new]
        if not new:
            self.report({"ERROR"}, "Select the objects to bump into, then the jelly last")
            return {"CANCELLED"}
        for o in new:
            main.jellify_fx.colliders.add().ob = o
        changed(main.jellify_fx, context)
        return {"FINISHED"}


class JFX_OT_uncollide(bpy.types.Operator):
    bl_idname = "jellify_fx.uncollide"
    bl_label = "Remove from List"
    bl_description = "The jelly no longer bumps into this object"
    bl_options = {"REGISTER", "UNDO"}
    index: IntProperty(options={"HIDDEN"})

    def execute(self, context):
        main = meant(context.active_object)
        if main is None or not 0 <= self.index < len(main.jellify_fx.colliders):
            return {"CANCELLED"}
        main.jellify_fx.colliders.remove(self.index)
        changed(main.jellify_fx, context)
        return {"FINISHED"}


# ---------------------------------------------------------------- panel

class JFX_PT_main(bpy.types.Panel):
    bl_idname = "JFX_PT_main"
    bl_label = "Jellify FX"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Polyember"

    def draw(self, context):
        lay = self.layout
        main = meant(context.active_object)
        if main is None:
            opt = context.scene.jellify_fx_new
            lay.row().prop(opt, "mode", expand=True)
            lay.prop(opt, "feel")
            if len(context.selected_objects) > 1:
                lay.prop(opt, "group", text="Selected")
            row = lay.row()
            row.scale_y = 1.5
            row.operator("jellify_fx.apply", icon="MOD_SOFT")
            if not context.selected_objects:
                lay.label(text="Select an object first", icon="INFO")
            self.foot(lay)
            return
        p = main.jellify_fx
        self.status(context, lay, main, p)
        lay.row().prop(p, "mode", expand=True)
        lay.prop(p, "feel")
        col = lay.column(align=True)
        col.prop(p, "softness", slider=True)
        col.prop(p, "wobble", slider=True)
        col.prop(p, "settle", slider=True)
        col.prop(p, "stretch", slider=True)
        if p.mode == "WOBBLE":
            lay.prop(p, "keep", text="Hold")
            if p.keep == "GROUP":
                act = context.active_object
                ob = act if act.type == "MESH" and engine.owner(act) else main
                lay.prop_search(p, "group", ob, "vertex_groups", text="Group")
        if p.mode == "DROP":
            lay.prop(p, "drop_from")
            lay.prop(p, "stand")
        row = lay.row(align=True)
        row.prop(p, "floor_on")
        sub = row.row()
        sub.active = p.floor_on
        sub.prop(p, "floor", text="Height")
        box = lay.column(align=True)
        row = box.row()
        row.label(text="Bumps into")
        row.operator("jellify_fx.collide", icon="ADD", text="Add Selected")
        for i, c in enumerate(p.colliders):
            row = box.row(align=True)
            row.label(text=c.ob.name if c.ob else "Missing object", icon="OBJECT_DATA")
            row.operator("jellify_fx.uncollide", text="", icon="X", emboss=False).index = i
        lay.operator("jellify_fx.remove", icon="TRASH")
        self.foot(lay)

    @staticmethod
    def status(context, lay, main, p):
        if _now["name"]:
            row = lay.row(align=True)
            row.progress(factor=_now["part"], text="%s %d%%" % (_now["text"], 100 * _now["part"]))
            row.operator("jellify_fx.cancel", text="", icon="X")
            return
        st, text = engine.state(main, context.scene)
        row = lay.row()
        row.scale_y = 1.4
        row.alert = st == "OLD"
        row.operator("jellify_fx.bake", text="Bake" if st == "NONE" else "Bake Again", icon="PHYSICS").target = main.name
        lay.label(text=text, icon="CHECKMARK" if st == "READY" else "ERROR")
        if st == "READY" and p.mode == "WOBBLE" and engine.cache_of(main).get("still"):
            lay.label(text="It stands still. Animate or use Drop", icon="INFO")
        if p.mode == "DROP" and p.floor_on and p.drop_from == 0:
            lo = min(world_box(o)[0][2] for o in engine.members(main) if o.name in context.scene.objects) if main.name in context.scene.objects else 0
            if context.scene.frame_current <= engine.span(main, context.scene)[0] and abs(lo - p.floor) < 1e-3 * main.dimensions.length:
                lay.label(text="On the floor. Raise Drop From", icon="INFO")

    @staticmethod
    def foot(lay):
        row = lay.row()
        row.scale_y = 0.8
        row.operator("wm.url_open", text="More add-ons", icon="URL").url = "https://polyember.com/?s=addon-jellify_fx-site#addons"


class JFX_PT_more(bpy.types.Panel):
    bl_idname = "JFX_PT_more"
    bl_label = "More"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Polyember"
    bl_parent_id = "JFX_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return meant(context.active_object) is not None

    def draw(self, context):
        lay = self.layout
        lay.use_property_split = True
        lay.use_property_decorate = False
        p = meant(context.active_object).jellify_fx
        if p.mode == "DROP":
            lay.prop(p, "bounce", slider=True)
            lay.prop(p, "gravity", slider=True)
            lay.prop(p, "touch", text="Bump into Jellies")
        lay.prop(p, "detail")
        lay.prop(p, "accuracy")
        lay.prop(p, "add_detail")
        lay.prop(p, "auto")
        lay.prop(p, "scene_range")
        if not p.scene_range:
            col = lay.column(align=True)
            col.prop(p, "start")
            col.prop(p, "end")


CLASSES = (JFX_Collider, JFX_Settings, JFX_New, JFX_OT_apply, JFX_OT_bake, JFX_OT_cancel, JFX_OT_remove,
           JFX_OT_collide, JFX_OT_uncollide, JFX_PT_main, JFX_PT_more)


@bpy.app.handlers.persistent
def _before(*_):
    """Undo, redo or another file: nothing the running bake holds is valid afterwards, and nothing waits to be baked any more."""
    halt()
    _due.clear()


@bpy.app.handlers.persistent
def _loaded(*_):
    """A file saved in the middle of a bake opens with the jelly switched on."""
    _now.update(name="", stop=False, work=None)
    _due.clear()
    _jobs.clear()
    _show()
    for s in bpy.data.scenes:
        for o in s.objects:
            if o.jellify_fx.role == "MAIN":
                engine.adopt(o, s)
    _skin["left"] = ()


@bpy.app.handlers.persistent
def _show(*_):
    """Also an undo step can be from the middle of a bake."""
    for o in bpy.data.objects:
        if o.jellify_fx.paused:
            if engine.ours(o):
                engine.ours(o).show_viewport = True
            o.jellify_fx.paused = False
    _skin["left"] = skin.pending()              # an undo step is left as it is, or the next undo could never get past it


HANDLERS = [(getattr(bpy.app.handlers, n), h) for n, h in (("load_pre", _before), ("undo_pre", _before), ("redo_pre", _before),
                                                           ("load_post", _loaded), ("undo_post", _show), ("redo_post", _show))]
HANDLERS.append((bpy.app.handlers.depsgraph_update_post, _edited))


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Object.jellify_fx = PointerProperty(type=JFX_Settings)
    bpy.types.Scene.jellify_fx_new = PointerProperty(type=JFX_New)
    for hs, h in HANDLERS:
        hs.append(h)


def unregister():
    halt()
    _due.clear()
    if bpy.app.timers.is_registered(_later):
        bpy.app.timers.unregister(_later)
    if bpy.app.timers.is_registered(_follow):
        bpy.app.timers.unregister(_follow)
    for hs, h in HANDLERS:
        if h in hs:
            hs.remove(h)
    del bpy.types.Scene.jellify_fx_new
    del bpy.types.Object.jellify_fx
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
