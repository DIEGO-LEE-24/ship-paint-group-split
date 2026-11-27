# 실험 E6: 입력 조건 비교. 시험 세트를 먼저 잠그고(촬영 묶음 단위), 같은 학습 세트로 두 조건을 학습
#   old  = E2~E5와 같은 입력: 짧은 변 256 축소 → 학습 RandomResizedCrop 224 / 시험 가운데 224 자르기
#   full = 사진 전체(자르지 않음), 긴 변 448 · 가로로 돌려 448×336, 학습은 뒤집기·밝기만
# 사용법: python e6_exp.py split | cache | train <old|full> <seed> | degrade <seed>
import os, sys, json, time, random, hashlib
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T, torchvision
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, recall_score
sys.stdout.reconfigure(encoding='utf-8')
B = os.environ.get("SHIP_PAINT_DATA", "data"); OUT = B + r"\exp\E6"; os.makedirs(OUT + r"\models", exist_ok=True)
NAME = {101: '정상', 201: '워터스포팅', 202: '흐름', 203: '도막분리', 204: '핀홀', 205: '균열', 206: '부풀음', 207: '이물질', 301: '용접손상', 302: '스크래치', 303: '도막떨어짐'}
CLS = sorted(NAME); CI = {c: i for i, c in enumerate(CLS)}; NORMAL = CI[101]
SPLIT = OUT + r"\E6_split.csv"; W448, H448 = 448, 336
NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

def make_split():
    assert not os.path.exists(SPLIT), '이미 잠긴 분할이 있음. 덮어쓰지 않음'
    v = pd.read_csv(B + r"\index\val_burst.csv", encoding='utf-8')
    idx = pd.read_csv(B + r"\index\index_71447.csv", encoding='utf-8-sig', low_memory=False)[['stem', 'prefix']]
    v = v.merge(idx, on='stem'); v['y'] = v.prefix.map(CI)
    gs = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=2026); a, b = next(gs.split(v, groups=v.burst))
    v['part'] = 'train'; v.loc[v.index[b], 'part'] = 'test'
    assert not set(v[v.part == 'test'].burst) & set(v[v.part == 'train'].burst)
    v[['stem', 'group', 'burst', 'y', 'part']].to_csv(SPLIT, index=False)
    h = hashlib.sha256(open(SPLIT, 'rb').read()).hexdigest()
    open(OUT + r"\E6_split.sha256", 'w').write(h + '\n')
    print('잠금', v.part.value_counts().to_dict(), 'sha256', h[:16]); print(v.groupby(['part', 'y']).size().unstack(0).to_string())

def load_split():
    h = hashlib.sha256(open(SPLIT, 'rb').read()).hexdigest(); assert h == open(OUT + r"\E6_split.sha256").read().strip(), '분할 파일이 바뀜'
    v = pd.read_csv(SPLIT); return v[v.part == 'train'].copy(), v[v.part == 'test'].copy()

def cache448():
    src = B + r"\71447_val_1280"; dst = B + r"\71447_val_448"; n = 0
    for g in os.listdir(src):
        os.makedirs(os.path.join(dst, g), exist_ok=True)
        for f in os.listdir(os.path.join(src, g)):
            o = os.path.join(dst, g, f)
            if os.path.exists(o): continue
            im = Image.open(os.path.join(src, g, f)).convert('RGB'); w, h = im.size; s = 448 / max(w, h)
            im.resize((round(w * s), round(h * s)), Image.BILINEAR).save(o, 'JPEG', quality=92); n += 1
    print('cache448 새로 만든 수', n)

class Land:   # 세로 사진은 가로로 돌리고 448×336으로 맞춤(자르지 않음). rand=True면 학습 때 절반 확률로 해상도를 0.18~1배로 낮췄다 되돌림
    def __init__(s, scale=1.0, rand=False): s.scale = scale; s.rand = rand
    def __call__(s, im):
        if im.height > im.width: im = im.transpose(Image.ROTATE_90)
        im = im.resize((W448, H448), Image.BILINEAR)
        sc = s.scale
        if s.rand and random.random() < 0.5: sc = random.uniform(0.18, 1.0)
        if sc < 1: im = im.resize((max(8, round(W448 * sc)), max(6, round(H448 * sc))), Image.BILINEAR).resize((W448, H448), Image.BILINEAR); return im
        if False: im = im.resize((max(8, round(W448 * s.scale)), max(6, round(H448 * s.scale))), Image.BILINEAR).resize((W448, H448), Image.BILINEAR)
        return im

def tfs(cond, scale=1.0):
    if cond == 'old':
        return (T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1)), T.RandomHorizontalFlip(), T.ToTensor(), NORM]),
                T.Compose([T.CenterCrop(224), T.ToTensor(), NORM]), B + r"\71447_val_256")
    return (T.Compose([Land(rand=(cond == 'aug')), T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.ColorJitter(0.15, 0.15), T.ToTensor(), NORM]),
            T.Compose([Land(scale), T.ToTensor(), NORM]), B + r"\71447_val_448")

class DS(Dataset):
    def __init__(s, df, tf, root): s.p = [os.path.join(root, g, st + '.jpg') for g, st in zip(df.group, df.stem)]; s.y = df.y.tolist(); s.tf = tf
    def __len__(s): return len(s.p)
    def __getitem__(s, i): return s.tf(Image.open(s.p[i]).convert('RGB')), s.y[i]

def evaluate(m, te, tf, root, bs):
    dv = DataLoader(DS(te, tf, root), batch_size=bs, num_workers=2); PR = []
    m.eval()
    with torch.no_grad():
        for x, _ in dv:
            with torch.autocast('cuda', dtype=torch.float16): PR.append(m(x.cuda()).float().softmax(1).cpu())
    PR = torch.cat(PR).numpy(); P = PR.argmax(1); Y = te.y.values
    yd = Y != NORMAL; pdd = P != NORMAL
    res = dict(n_test=len(te), acc=round(accuracy_score(Y, P), 4), macro_f1=round(f1_score(Y, P, average='macro'), 4),
               defect_recall=round(float(pdd[yd].mean()), 4), missed_defects=int((~pdd[yd]).sum()), false_alarm=round(float(pdd[~yd].mean()), 4),
               per_class_recall={NAME[c]: round(float(r), 4) for c, r in zip(CLS, recall_score(Y, P, labels=list(range(len(CLS))), average=None, zero_division=0))})
    return res, PR, P

def train(cond, seed, epochs=4):
    tr, te = load_split(); ttr, tte, root = tfs(cond)
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    bs = 64 if cond == 'old' else 32
    dl = DataLoader(DS(tr, ttr, root), batch_size=bs, shuffle=True, num_workers=2, persistent_workers=True)
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1); m.fc = nn.Linear(512, len(CLS)); m = m.cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4); sc = torch.amp.GradScaler()
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs * len(dl)); t0 = time.time()
    for ep in range(epochs):
        m.train()
        for x, y in dl:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast('cuda', dtype=torch.float16): loss = nn.functional.cross_entropy(m(x), y)
            opt.zero_grad(); sc.scale(loss).backward(); sc.step(opt); sc.update(); sch.step()
        print(f'  {cond} s{seed} epoch {ep+1}/{epochs} {time.time()-t0:.0f}s', flush=True)
    name = f'E6_{cond}_s{seed}'; torch.save(m.state_dict(), OUT + rf"\models\{name}.pt")
    res, PR, P = evaluate(m, te, tte, root, 128 if cond == 'old' else 64)
    res.update(name=name, cond=cond, seed=seed, n_train=len(tr), epochs=epochs, minutes=round((time.time() - t0) / 60, 1))
    np.save(OUT + rf"\probs_{name}.npy", PR); pd.DataFrame({'stem': te.stem.values, 'y': te.y.values, 'p': P}).to_csv(OUT + rf"\pred_{name}.csv", index=False)
    json.dump(res, open(OUT + rf"\{name}.json", 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print(json.dumps(res, ensure_ascii=False))

def degrade(seed, cond='full'):
    tr, te = load_split(); out = []
    m = torchvision.models.resnet18(); m.fc = nn.Linear(512, len(CLS)); m.load_state_dict(torch.load(OUT + rf"\models\E6_{cond}_s{seed}.pt")); m = m.cuda()
    for sc in [1.0, 0.71, 0.5, 0.35, 0.25, 0.18]:
        _, tte, root = tfs('full', sc); res, PR, P = evaluate(m, te, tte, root, 64)
        res.update(scale=sc, input_w=round(W448 * sc)); out.append(res)
        pd.DataFrame({'stem': te.stem.values, 'y': te.y.values, 'p': P}).to_csv(OUT + rf"\pred_E6_{cond}_s{seed}_scale{sc}.csv", index=False)
        print(sc, res['acc'], res['defect_recall'], res['missed_defects'], flush=True)
    json.dump(out, open(OUT + rf"\E6_degrade_{cond}_s{seed}.json", 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'split': make_split()
    elif a == 'cache': cache448()
    elif a == 'train': train(sys.argv[2], int(sys.argv[3]))
    elif a == 'degrade': degrade(int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else 'full')
