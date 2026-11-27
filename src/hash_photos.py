# 사진마다 지각 해시(64비트 dHash)와 축소 특징을 계산해 CSV로 저장. 사진은 보지 않고 수치만.
import os, sys, csv
sys.stdout.reconfigure(encoding='utf-8')
from PIL import Image
import numpy as np
src, out = sys.argv[1], sys.argv[2]
rows = []
for g in sorted(os.listdir(src)):
    for f in sorted(os.listdir(os.path.join(src, g))):
        p = os.path.join(src, g, f)
        try:
            im = Image.open(p).convert('L')
            a = np.asarray(im.resize((9, 8), Image.LANCZOS), dtype=np.int16)
            h = (a[:, 1:] > a[:, :-1]).flatten()
            hv = int(''.join('1' if x else '0' for x in h), 2)
            s = np.asarray(im.resize((16, 16), Image.BILINEAR), dtype=np.float32).flatten()
            s = (s - s.mean()) / (s.std() + 1e-6)
            rows.append([g, os.path.splitext(f)[0], f'{hv:016x}', im.size[0], im.size[1]] + [round(float(x), 3) for x in s])
        except Exception as e:
            rows.append([g, os.path.splitext(f)[0], 'ERR', '', ''])
    print(g, len(rows), flush=True)
with open(out, 'w', newline='', encoding='utf-8') as w:
    c = csv.writer(w); c.writerow(['group', 'stem', 'dhash', 'w', 'h'] + [f'f{i}' for i in range(256)]); c.writerows(rows)
print('done', len(rows))
