# 실험 E2: 같은 사진·같은 모델로 분할 방식만 바꿔 성능 비교 (랜덤 / 촬영 묶음 / 기종)
import os, sys, json, time, random
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T, torchvision
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import f1_score, accuracy_score, recall_score
sys.stdout.reconfigure(encoding='utf-8')
B = os.environ.get("SHIP_PAINT_DATA", "data"); IMG = B + r"\71447_val_256"; OUT = B + r"\exp"
NAME = {101: '정상', 201: '워터스포팅', 202: '흐름', 203: '도막분리', 204: '핀홀', 205: '균열', 206: '부풀음', 207: '이물질', 301: '용접손상', 302: '스크래치', 303: '도막떨어짐'}
CLS = sorted(NAME); CI = {c: i for i, c in enumerate(CLS)}

class DS(Dataset):
    def __init__(s, df, tf): s.p = df.path.tolist(); s.y = df.y.tolist(); s.tf = tf
    def __len__(s): return len(s.p)
    def __getitem__(s, i): return s.tf(Image.open(s.p[i]).convert('RGB')), s.y[i]

def run(name, tr, te, seed=0, epochs=4):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ttr = T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1)), T.RandomHorizontalFlip(), T.ToTensor(), norm])
    tte = T.Compose([T.CenterCrop(224), T.ToTensor(), norm])
    dl = DataLoader(DS(tr, ttr), batch_size=64, shuffle=True, num_workers=2, persistent_workers=True)
    dv = DataLoader(DS(te, tte), batch_size=128, num_workers=2)
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1); m.fc = nn.Linear(512, len(CLS)); m = m.cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4); sc = torch.amp.GradScaler()
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs * len(dl))
    t0 = time.time()
    for ep in range(epochs):
        m.train()
        for x, y in dl:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast('cuda', dtype=torch.float16): loss = nn.functional.cross_entropy(m(x), y)
            opt.zero_grad(); sc.scale(loss).backward(); sc.step(opt); sc.update(); sch.step()
        print(f'  {name} epoch {ep+1}/{epochs} {time.time()-t0:.0f}s', flush=True)
    m.eval(); P, Y, PR = [], [], []
    with torch.no_grad():
        for x, y in dv:
            with torch.autocast('cuda', dtype=torch.float16): o = m(x.cuda()).float().softmax(1)
            PR.append(o.cpu()); Y += y.tolist()
    PR = torch.cat(PR).numpy(); P = PR.argmax(1); Y = np.array(Y)
    normal = CI[101]; yd = Y != normal; pd_ = P != normal
    res = {'name': name, 'n_train': len(tr), 'n_test': len(te), 'acc': round(accuracy_score(Y, P), 4), 'macro_f1': round(f1_score(Y, P, average='macro'), 4),
           'defect_recall': round(float((pd_[yd]).mean()), 4), 'false_alarm': round(float((pd_[~yd]).mean()), 4),
           'per_class_recall': {NAME[c]: round(float(r), 4) for c, r in zip(CLS, recall_score(Y, P, labels=list(range(len(CLS))), average=None, zero_division=0))},
           'minutes': round((time.time() - t0) / 60, 1)}
    np.save(OUT + rf"\probs_{name}.npy", PR); pd.DataFrame({'stem': te.stem.values, 'y': Y, 'p': P}).to_csv(OUT + rf"\pred_{name}.csv", index=False)
    print(json.dumps(res, ensure_ascii=False), flush=True); return res

if __name__ == '__main__':
    v = pd.read_csv(B + r"\index\val_burst.csv", encoding='utf-8')
    idx = pd.read_csv(B + r"\index\index_71447.csv", encoding='utf-8-sig', low_memory=False)[['stem', 'prefix']]
    v = v.merge(idx, on='stem'); v['y'] = v.prefix.map(CI); v['path'] = [os.path.join(IMG, g, s + '.jpg') for g, s in zip(v.group, v.stem)]
    v = v[[os.path.exists(p) for p in v.path]].reset_index(drop=True)
    out = []
    tr, te = train_test_split(v, test_size=0.2, random_state=0, stratify=v.y); out.append(run('A_random', tr, te))
    gs = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0); a, b = next(gs.split(v, groups=v.burst)); out.append(run('B_burst', v.iloc[a], v.iloc[b]))
    json.dump(out, open(OUT + r"\split_results.json", 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('done')
