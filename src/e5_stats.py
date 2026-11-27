# E5 집계: 같은 시험 사진에서 두 조건의 차이, 촬영 묶음 단위 부트스트랩 95% 구간
import pandas as pd, numpy as np, json, sys, os
sys.stdout.reconfigure(encoding='utf-8')
D = os.environ.get("SHIP_PAINT_DATA", "data"); E = os.path.join(D, "exp"); vb = pd.read_csv(os.path.join(D, "index", "val_burst.csv"), encoding='utf-8').set_index('stem').burst
rng = np.random.default_rng(0); rows = []
for s in [1, 2, 3]:
    a = pd.read_csv(os.path.join(E, f'pred_E5_sibling_s{s}.csv')); b = pd.read_csv(os.path.join(E, f'pred_E5_nosibling_s{s}.csv')); assert (a.stem == b.stem).all() and (a.y == b.y).all()
    g = a.stem.map(vb).to_numpy(); y = a.y.to_numpy(); oa = a.p.to_numpy() == y; ob = b.p.to_numpy() == y; d = y != 0
    ma = (a.p.to_numpy() == 0) & d; mb = (b.p.to_numpy() == 0) & d
    u, inv = np.unique(g, return_inverse=True); ea = np.bincount(inv, ~oa, len(u)); eb = np.bincount(inv, ~ob, len(u)); n = np.bincount(inv, minlength=len(u))
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(u), len(u)); bs.append((eb[i].sum() - ea[i].sum()) / n[i].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    rows.append(dict(seed=s, n=len(y), bursts=len(u), n_defect=int(d.sum()), err_with=int((~oa).sum()), err_without=int((~ob).sum()), acc_with=round(oa.mean(), 4), acc_without=round(ob.mean(), 4), miss_with=int(ma.sum()), miss_without=int(mb.sum()), only_without_wrong=int((oa & ~ob).sum()), only_with_wrong=int((~oa & ob).sum()), diff_lo=round(lo * 100, 2), diff_hi=round(hi * 100, 2)))
df = pd.DataFrame(rows); print(df.to_string(index=False)); print(df[['acc_with', 'acc_without']].mean().round(4).to_dict(), df[['err_with', 'err_without', 'miss_with', 'miss_without', 'n_defect']].sum().to_dict())
for s in [1, 2, 3]:
    j = json.load(open(os.path.join(E, f'e5_s{s}.json'), encoding='utf-8')); print(s, j['n_sib'], j['with']['macro_f1'], j['without']['macro_f1'])
