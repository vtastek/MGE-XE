import json
from PIL import Image,ImageDraw
S=json.load(open('page/steps.json')); last={}
for i,s in enumerate(S): last[s['s']]=i
W=Image.new('RGB',(8*240,6*165)); d=ImageDraw.Draw(W)
for n,(k,i) in enumerate(last.items()):
    im=Image.open(f'page/f/{i}.webp').convert('RGB'); im.thumbnail((236,148)); x,y=(n%8)*240,(n//8)*165; W.paste(im,(x,y+14)); d.text((x,y),k,fill=(255,255,0))
W.save('/tmp/mge-sweep/sheet.png')
print([(s['s'],s['bd'],s['bv'],s['bp'],round(s['bm']*1000)) for s in S if s['s'] in('water','land')])
