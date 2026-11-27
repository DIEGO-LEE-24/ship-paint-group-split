# 학습용으로 사진을 짧은 변 256으로 한 번 더 줄여 저장 (속도용)
import os, sys
from PIL import Image
src, dst = sys.argv[1], sys.argv[2]
n = 0
for g in sorted(os.listdir(src)):
    os.makedirs(os.path.join(dst, g), exist_ok=True)
    for f in os.listdir(os.path.join(src, g)):
        o = os.path.join(dst, g, f)
        if os.path.exists(o): continue
        im = Image.open(os.path.join(src, g, f)).convert('RGB'); w, h = im.size; s = 256 / min(w, h)
        im.resize((max(256, round(w * s)), max(256, round(h * s))), Image.BILINEAR).save(o, 'JPEG', quality=92); n += 1
print('cached', n)
