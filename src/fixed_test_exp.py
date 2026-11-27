# 실험 E5: 같은 시험 사진으로 비교. 학습에 시험 사진과 같은 촬영 묶음 사진을 넣었을 때(형제 허용) vs 뺐을 때(형제 제외)
# 두 학습 세트의 크기와 클래스별 장수를 똑같이 맞춤
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from split_exp import run, CI, B, IMG, OUT
if __name__ == '__main__':
    seed = int(sys.argv[1]); rng = np.random.default_rng(100 + seed)
    v = pd.read_csv(B + r"\index\val_burst.csv", encoding='utf-8')
    idx = pd.read_csv(B + r"\index\index_71447.csv", encoding='utf-8-sig', low_memory=False)[['stem', 'prefix']]
    v = v.merge(idx, on='stem'); v['y'] = v.prefix.map(CI); v['path'] = [os.path.join(IMG, g, s + '.jpg') for g, s in zip(v.group, v.stem)]
    multi = v.groupby('burst').stem.transform('count') >= 2
    bs = v[multi].burst.unique(); rng.shuffle(bs); tb = set(bs[: int(len(bs) * 0.35)])
    inb = v.burst.isin(tb); pool = v[inb].copy(); base = v[~inb].copy()
    pool['r'] = rng.random(len(pool)); pool['k'] = pool.groupby('burst').r.rank(method='first'); pool['n'] = pool.groupby('burst').stem.transform('count')
    test = pool[pool.k <= (pool.n + 1) // 2]; sib = pool[pool.k > (pool.n + 1) // 2]
    tr1 = []; tr2 = []
    for c, gb in base.groupby('y'):
        s = sib[sib.y == c]; n = len(gb); s = s.sample(min(len(s), n // 2), random_state=seed)
        tr2.append(gb); tr1.append(pd.concat([s, gb.sample(n - len(s), random_state=seed)]))
    tr1 = pd.concat(tr1); tr2 = pd.concat(tr2)
    print('train', len(tr1), len(tr2), 'sib in tr1', tr1.stem.isin(sib.stem).sum(), 'test', len(test), 'test bursts', test.burst.nunique(), flush=True)
    assert (tr1.y.value_counts().sort_index() == tr2.y.value_counts().sort_index()).all() and not set(test.burst) & set(tr2.burst)
    r1 = run(f'E5_sibling_s{seed}', tr1, test, seed=seed); r2 = run(f'E5_nosibling_s{seed}', tr2, test, seed=seed)
    json.dump({'with': r1, 'without': r2, 'n_sib': int(tr1.stem.isin(sib.stem).sum())}, open(OUT + rf"\e5_s{seed}.json", 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
