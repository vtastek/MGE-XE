"""Renders the logo's height field as worn gold.   blender -b --factory-startup -P logo_render.py -- <in.npz> <out.png> [samples]"""
import bpy, sys, numpy as np
src, out, *rest = sys.argv[sys.argv.index('--') + 1:]
d = np.load(src); h, G = d['h'], float(d['grid']); gh, gw = h.shape
bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene
yy, xx = np.mgrid[0:gh, 0:gw]
co = np.stack([xx / G, (gh - 1 - yy) / G, h], -1).reshape(-1, 3).astype(np.float32)
i = np.arange(gh * gw).reshape(gh, gw)
q = np.stack([i[1:, :-1], i[1:, 1:], i[:-1, 1:], i[:-1, :-1]], -1).reshape(-1, 4)
near = (d['alpha'] > 0.001).reshape(-1); q = q[near[q].any(1)]
me = bpy.data.meshes.new('logo'); me.vertices.add(len(co)); me.vertices.foreach_set('co', co.ravel())
me.loops.add(q.size); me.loops.foreach_set('vertex_index', q.ravel().astype(np.int32)); me.polygons.add(len(q))
me.polygons.foreach_set('loop_start', np.arange(0, q.size, 4, dtype=np.int32)); me.update(); me.validate()
me.shade_smooth()
for n in ('dark', 'cut', 'small'):
    a = me.attributes.new(n, 'FLOAT', 'POINT'); a.data.foreach_set('value', d[n].ravel())
o = bpy.data.objects.new('logo', me); S.collection.objects.link(o)

m = bpy.data.materials.new('gold'); m.use_nodes = True; t = m.node_tree; N, L = t.nodes, t.links; b = N['Principled BSDF']
def node(kind, **kw):
    n = N.new(kind)
    for k, v in kw.items(): setattr(n, k, v)
    return n
def math(op, a, c, clamp=False):
    n = node('ShaderNodeMath', operation=op, use_clamp=clamp)
    for s, v in zip(n.inputs, (a, c)):
        if isinstance(v, (int, float)): s.default_value = v
        else: L.new(v, s)
    return n.outputs[0]
pos = node('ShaderNodeNewGeometry').outputs['Position']
def noise(scale, detail=6, rough=0.6, stretch=(1, 1, 1)):
    mp = node('ShaderNodeMapping'); mp.inputs['Scale'].default_value = [scale * s for s in stretch]; L.new(pos, mp.inputs[0])
    n = node('ShaderNodeTexNoise'); n.inputs['Scale'].default_value = 1; n.inputs['Detail'].default_value = detail; n.inputs['Roughness'].default_value = rough
    L.new(mp.outputs[0], n.inputs['Vector']); return n.outputs[0]
def attr(n): return node('ShaderNodeAttribute', attribute_name=n).outputs['Fac']
def ramp(f, stops):
    r = node('ShaderNodeValToRGB'); e = r.color_ramp.elements
    while len(e) < len(stops): e.new(0.5)
    for x, (p, c) in zip(e, stops): x.position = p; x.color = (*c, 1)
    L.new(f, r.inputs[0]); return r.outputs[0]
def mix(f, a, c):
    n = node('ShaderNodeMix', data_type='RGBA'); L.new(f, n.inputs[0])
    for s, v in ((n.inputs[6], a), (n.inputs[7], c)):
        if isinstance(v, tuple): s.default_value = (*v, 1)
        else: L.new(v, s)
    return n.outputs[2]
cloud, grain = noise(0.017, 5, 0.62), noise(0.55, 3, 0.7, (0.35, 1, 1))
metal = ramp(math('ADD', cloud, math('MULTIPLY', math('SUBTRACT', grain, 0.5), 0.16)),
             [(0.34, (0.17, 0.10, 0.025)), (0.42, (0.34, 0.27, 0.10)), (0.50, (0.55, 0.49, 0.27)), (0.57, (0.96, 0.78, 0.36)), (0.67, (1.0, 0.97, 0.80))])
plain = ramp(cloud, [(0.3, (0.92, 0.76, 0.44)), (0.7, (1.0, 0.90, 0.62))])
col = mix(attr('small'), metal, plain)
col = mix(math('MULTIPLY', attr('cut'), 0.85), col, (0.10, 0.045, 0.008))
col = mix(attr('dark'), col, (0.002, 0.002, 0.002))
L.new(col, b.inputs['Base Color'])
L.new(math('SUBTRACT', 1.0, attr('dark')), b.inputs['Metallic']); L.new(math('SUBTRACT', 0.5, math('MULTIPLY', attr('dark'), 0.5)), b.inputs['Specular IOR Level'])
L.new(math('ADD', math('MULTIPLY', noise(0.05, 4), 0.25), math('ADD', 0.20, math('MULTIPLY', attr('dark'), 0.5))), b.inputs['Roughness'])
bu = node('ShaderNodeBump'); bu.inputs['Strength'].default_value = 0.35; bu.inputs['Distance'].default_value = 1.2
L.new(math('ADD', grain, math('MULTIPLY', noise(0.12, 4), 1.5)), bu.inputs['Height']); L.new(bu.outputs[0], b.inputs['Normal'])
me.materials.append(m)

W = S.world = bpy.data.worlds.new('w'); W.use_nodes = True; W.node_tree.nodes['Background'].inputs[0].default_value = (0.55, 0.45, 0.33, 1)
W.node_tree.nodes['Background'].inputs[1].default_value = 0.16
cx, cy = gw / G / 2, gh / G / 2
from mathutils import Vector
def area(name, at, size, power, colour, to=None):
    l = bpy.data.lights.new(name, 'AREA'); l.shape = 'RECTANGLE'; l.size, l.size_y = size; l.energy = power; l.color = colour
    a = bpy.data.objects.new(name, l); a.location = (cx + at[0], cy + at[1], at[2]); S.collection.objects.link(a)
    a.rotation_euler = (Vector((cx, cy, 0) if to is None else to) - a.location).to_track_quat('-Z', 'Y').to_euler()
area('key', (-900, 1500, 1500), (3600, 700), 9.6e7, (1, 0.93, 0.80))
area('top', (0, 250, 3200), (4200, 1300), 6.2e7, (1, 0.97, 0.90))
area('rim', (1500, -1500, 500), (3000, 250), 0.7e7, (1, 0.62, 0.25))
c = bpy.data.cameras.new('c'); c.type = 'ORTHO'; c.ortho_scale = gw / G; c.clip_end = 5000
co = bpy.data.objects.new('c', c); co.location = (cx, cy, 2000); S.collection.objects.link(co); S.camera = co
S.render.engine = 'CYCLES'; S.cycles.samples = int(rest[0]) if rest else 96; S.cycles.use_denoising = True
p = bpy.context.preferences.addons['cycles'].preferences
for kind in ('OPTIX', 'CUDA'):
    try:
        p.compute_device_type = kind; p.get_devices()
        if any(x.type == kind for x in p.devices):
            for x in p.devices: x.use = x.type == kind
            S.cycles.device = 'GPU'; break
    except Exception as e: print(e)
S.render.resolution_x, S.render.resolution_y = int(gw / G), int(gh / G); S.render.film_transparent = True
S.view_settings.view_transform = 'Standard'; S.view_settings.look = 'Medium High Contrast' if 0 else 'None'
S.render.image_settings.file_format = 'PNG'; S.render.image_settings.color_mode = 'RGBA'; S.render.image_settings.color_depth = '16'
S.render.filepath = out; bpy.ops.render.render(write_still=True)
