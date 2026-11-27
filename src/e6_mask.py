# E6 진단: 결함 구역을 지워도 맞히는가(배경으로 맞히는지 확인). 대조군 = 같은 넓이의 결함 밖 영역을 지움
# 지우는 방법: 해당 영역을 강하게 흐린 사진으로 바꿈. 사진은 사람이 보지 않음
import os, sys, json, zipfile, glob, ast, random
import numpy as np, pandas as pd, torch, torch.nn as nn, torchvision
from PIL import Image, ImageDraw, ImageFilter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e6_exp import load_split, Land, NORM, CLS, CI, NAME, NORMAL, OUT, B
import torchvision.transforms as T
sys.stdout.reconfigure(encoding='utf-8')
cond = sys.argv[1] if len(sys.argv) > 1 else 'full'; seed = 1
tr, te = load_split(); want = set(te[te.y != NORMAL].stem)
polys = {}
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
            polys[st] = (int(im['width']), int(im['height']), ps)
def mask_of(st, size):
    W, H, ps = polys[st]; k = size[0] / W; m = Image.new('L', size, 0); dr = ImageDraw.Draw(m)
    for p in ps: dr.polygon([(p[i] * k, p[i + 1] * k) for i in range(0, len(p) - 1, 2)], fill=255)
    return m
def control_of(m, rng):   # 같은 넓이를 결함 밖에서: 결함 마스크를 옮겨서 겹침이 가장 적은 위치
    a = np.array(m) > 0; best = None
    for _ in range(30):
        dx, dy = rng.randint(-a.shape[1], a.shape[1]), rng.randint(-a.shape[0], a.shape[0])
        b = np.roll(np.roll(a, dy, 0), dx, 1); ov = (b & a).sum()
        if best is None or ov < best[0]: best = (ov, b)
    return Image.fromarray((best[1] * 255).astype(np.uint8)), best[0] / max(1, a.sum())
rows = []; rng = random.Random(7)
tf = T.Compose([Land(), T.ToTensor(), NORM])
m = torchvision.models.resnet18(); m.fc = nn.Linear(512, len(CLS)); m.load_state_dict(torch.load(OUT + rf"\models\E6_{cond}_s{seed}.pt", weights_only=True)); m = m.cuda().eval()
sub = te[te.stem.isin([s for s in polys if polys[s][2]])]
X = {'orig': [], 'defect_masked': [], 'control_masked': []}; meta = []
for g, st, y in zip(sub.group, sub.stem, sub.y):
    im = Image.open(os.path.join(B, '71447_val_448', g, st + '.jpg')).convert('RGB')
    blur = im.filter(ImageFilter.GaussianBlur(radius=max(im.size) / 12))
    dm = mask_of(st, im.size); cm, ov = control_of(dm, rng); frac = (np.array(dm) > 0).mean()
    X['orig'].append(tf(im)); X['defect_masked'].append(tf(Image.composite(blur, im, dm))); X['control_masked'].append(tf(Image.composite(blur, im, cm)))
    meta.append(dict(stem=st, y=y, area=round(frac, 4), control_overlap=round(ov, 3)))
res = pd.DataFrame(meta)
with torch.no_grad():
    for k, xs in X.items():
        P = []
        for i in range(0, len(xs), 64):
            with torch.autocast('cuda', dtype=torch.float16): P.append(m(torch.stack(xs[i:i + 64]).cuda()).float().softmax(1).cpu())
        P = torch.cat(P).numpy(); res[k + '_pred'] = P.argmax(1); res[k + '_ptrue'] = P[np.arange(len(P)), res.y.values]
res['name'] = res.y.map(lambda i: NAME[CLS[i]]); res.to_csv(OUT + rf"\E6_mask_{cond}_s{seed}.csv", index=False)
def summ(d):
    return pd.Series({'장수': len(d), **{f'{k} 유형정답': round((d[k + '_pred'] == d.y).mean(), 3) for k in X}, **{f'{k} 불량판정': round((d[k + '_pred'] != NORMAL).mean(), 3) for k in X}})
print('조건', cond, '대상 불량 사진', len(res), '대조군 평균 겹침', round(res.control_overlap.mean(), 3))
print(summ(res).to_string())
print(res.groupby('name').apply(summ).to_string())
res['면적'] = pd.cut(res.area, [0, .03, .1, .3, 1], labels=['3%미만', '3~10%', '10~30%', '30%이상'])
print(res.groupby('면적', observed=False).apply(summ)[['장수', 'orig 유형정답', 'defect_masked 유형정답', 'control_masked 유형정답']].to_string())
