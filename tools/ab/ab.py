#!/usr/bin/env python3
"""A/B slider page. ab.py <out dir> <title> "<label>=<picture>" ...   (all pictures the same size)
Writes <out dir>/index.html with the pictures beside it; the first two start left and right."""
import html, json, os, shutil, sys
from PIL import Image

out, title, pics = sys.argv[1], sys.argv[2], [a.split('=', 1) for a in sys.argv[3:]]
assert len(pics) >= 2, __doc__
os.makedirs(out, exist_ok=True)
sizes = {Image.open(p).size for _, p in pics}
assert len(sizes) == 1, f'different sizes: {sizes}'
items = []
for i, (label, p) in enumerate(pics):
    name = f'{i}{os.path.splitext(p)[1]}'
    shutil.copyfile(p, os.path.join(out, name))
    items.append({'label': label, 'src': f'{name}?{int(os.path.getmtime(p))}'})
t = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'template.html'), encoding='utf-8').read()
w, h = sizes.pop()
data = json.dumps({'w': w, 'h': h, 'items': items}).replace('<', '\\u003c')
open(os.path.join(out, 'index.html'), 'w', encoding='utf-8').write(t.replace('@@TITLE@@', html.escape(title)).replace('@@DATA@@', data))
print(os.path.join(out, 'index.html'))
