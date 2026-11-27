# E6 사후 원인 탐색: 지우는 방식(모양·질감)을 바꿔도 결과가 유지되는지, 결함만 남겨도 맞히는지. 모델은 E6_full_s1 하나만 사용(새 학습 없음)
# 방식: poly_blur(기존), poly_mean(다각형을 사진 평균색으로), box_blur(다각형 외접 직사각형을 흐림), box_mean(직사각형을 평균색)
#       각 방식마다 대조군 = 같은 모양을 결함 밖으로 옮겨 적용
#       keep_poly / keep_box = 결함 구역만 남기고 나머지를 평균색으로
# 한계: 평균색 칠·직사각형·남긴 모양 자체가 새 단서가 될 수 있음. 사진은 사람이 보지 않음
import os, sys, json, zipfile, glob, ast, random
import numpy as np, pandas as pd, torch, torch.nn as nn, torchvision
from PIL import Image, ImageDraw, ImageFilter
import torchvision.transforms as T
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e6_exp import load_split, Land, NORM, CLS, NAME, NORMAL, OUT, B
sys.stdout.reconfigure(encoding='utf-8'); pd.set_option('display.width', 250)
tr, te = load_split(); want = set(te[te.y != NORMAL].stem); polys = {}
for z in sorted(glob.glob(B + r"\71447_labels\**\VL_*.zip", recursive=True)):
    with zipfile.ZipFile(z) as f:
        for n in f.namelist():
            st = os.path.basename(n)[:-5]
            if not n.endswith('.json') or st not in want: continue
            d = json.loads(f.read(n).decode('utf-8-sig')); im = d['images'][0]; ps = []
            for a in d.get('annotations', []):
                v = a.get('segmentation'); v = ast.literal_eval(v) if isinstance(v, str) else v
                if not v: continue
                for p in (v if isinstance(v[0], (list, tuple)) else [v]):
                    p = list(map(float, p))
                    if len(p) >= 6: ps.append(p)
            if ps: polys[st] = (int(im['width']), ps)
def masks(st, size):
    W, ps = polys[st]; k = size[0] / W; m = Image.new('L', size, 0); dr = ImageDraw.Draw(m)
    for p in ps: dr.polygon([(p[i] * k, p[i + 1] * k) for i in range(0, len(p) - 1, 2)], fill=255)
    a = np.array(m) > 0; ys, xs = np.where(a); b = np.zeros_like(a)
    if len(xs): b[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
    return a, b
def shift(a, rng, avoid):
    best = None
    for _ in range(40):
        dx, dy = rng.randint(-a.shape[1], a.shape[1]), rng.randint(-a.shape[0], a.shape[0])
        b = np.roll(np.roll(a, dy, 0), dx, 1); ov = (b & avoid).sum()
        if best is None or ov < best[0]: best = (ov, b)
    return best[1], best[0] / max(1, a.sum())
def L(a): return Image.fromarray((a * 255).astype(np.uint8))
tf = T.Compose([Land(), T.ToTensor(), NORM]); rng = random.Random(11)
m = torchvision.models.resnet18(); m.fc = nn.Linear(512, len(CLS)); m.load_state_dict(torch.load(OUT + r"\models\E6_full_s1.pt", weights_only=True)); m = m.cuda().eval()
KEYS = ['orig', 'poly_blur', 'poly_blur_ctl', 'poly_mean', 'poly_mean_ctl', 'box_blur', 'box_blur_ctl', 'box_mean', 'box_mean_ctl', 'keep_poly', 'keep_box']
sub = te[te.stem.isin(polys)]; meta = []; PRED = {k: [] for k in KEYS}
def flush(buf):
    with torch.no_grad():
        for k in KEYS:
            with torch.autocast('cuda', dtype=torch.float16): PRED[k] += m(torch.stack(buf[k]).cuda()).float().argmax(1).cpu().tolist()
buf = {k: [] for k in KEYS}
for g, st, y in zip(sub.group, sub.stem, sub.y):   # 32장씩 처리(메모리 보호)
    im = Image.open(os.path.join(B, '71447_val_448', g, st + '.jpg')).convert('RGB')
    blur = im.filter(ImageFilter.GaussianBlur(radius=max(im.size) / 12)); mean = Image.new('RGB', im.size, tuple(int(v) for v in np.array(im).reshape(-1, 3).mean(0)))
    pa, ba = masks(st, im.size); pc, po = shift(pa, rng, ba); bc, bo = shift(ba, rng, ba)
    buf['orig'].append(tf(im))
    for nm, a_, c in (('poly', pa, pc), ('box', ba, bc)):
        for kind, fill in (('blur', blur), ('mean', mean)):
            buf[f'{nm}_{kind}'].append(tf(Image.composite(fill, im, L(a_)))); buf[f'{nm}_{kind}_ctl'].append(tf(Image.composite(fill, im, L(c))))
    buf['keep_poly'].append(tf(Image.composite(im, mean, L(pa)))); buf['keep_box'].append(tf(Image.composite(im, mean, L(ba))))
    meta.append(dict(stem=st, y=y, poly_area=round(pa.mean(), 4), box_area=round(ba.mean(), 4), poly_ctl_overlap=round(po, 3), box_ctl_overlap=round(bo, 3)))
    if len(buf['orig']) == 32: flush(buf); buf = {k: [] for k in KEYS}
if buf['orig']: flush(buf)
res = pd.DataFrame(meta)
for k in KEYS: res[k] = PRED[k]
res['name'] = res.y.map(lambda i: NAME[CLS[i]]); res.to_csv(OUT + r"\E6_mask2_full_s1.csv", index=False)
print('대상', len(res), '직사각형 평균 넓이', round(res.box_area.mean(), 3), '다각형', round(res.poly_area.mean(), 3), '직사각형 대조군 겹침', round(res.box_ctl_overlap.mean(), 3))
t = res.groupby('name').apply(lambda d: pd.Series({'n': len(d), **{k: round((d[k] == d.y).mean(), 3) for k in KEYS}}), include_groups=False)
t.loc['전체'] = [len(res)] + [round((res[k] == res.y).mean(), 3) for k in KEYS]
print('유형 정답 비율'); print(t.to_string())
