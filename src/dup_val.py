import pandas as pd, numpy as np, sys, os
sys.stdout.reconfigure(encoding='utf-8')
B = os.path.join(os.environ.get("SHIP_PAINT_DATA", "data"), "index")
d = pd.read_csv(B + r"\index_71447.csv", encoding='utf-8-sig', low_memory=False)
h = pd.read_csv(B + r"\hash_val.csv", encoding='utf-8')
d['t'] = pd.to_datetime(d.date_captured, errors='coerce')
s = d.sort_values(['model', 't']).copy(); gap = s.groupby('model').t.diff().dt.total_seconds()
s['burst'] = ((gap > 60) | gap.isna()).cumsum(); s['gap'] = gap
v = s[s.split == 'V'].merge(h.drop(columns=['group']), on='stem')
F = v[[f'f{i}' for i in range(256)]].to_numpy(np.float32); F /= np.linalg.norm(F, axis=1, keepdims=True) + 1e-6
H = np.array([int(x, 16) for x in v.dhash], dtype=np.uint64)
def ham(a, b): return np.array([bin(int(x) ^ int(y)).count('1') for x, y in zip(a, b)])
v = v.reset_index(drop=True); vs = v.sort_values(['model', 't']); idx = vs.index.to_numpy()
i0, i1 = idx[:-1], idx[1:]
same = (vs.burst.to_numpy()[:-1] == vs.burst.to_numpy()[1:])
dt = (vs.t.to_numpy()[1:] - vs.t.to_numpy()[:-1]).astype('timedelta64[s]').astype(float)
hm = ham(H[i0], H[i1]); cs = (F[i0] * F[i1]).sum(1)
r = pd.DataFrame({'same': same, 'dt': dt, 'ham': hm, 'cos': cs, 'g': v.group.to_numpy()[i0], 'g2': v.group.to_numpy()[i1]})
r = r[r.g == r.g2]
rng = np.random.default_rng(0); a = rng.integers(0, len(v), 20000); b = rng.integers(0, len(v), 20000)
m = (v.group.to_numpy()[a] == v.group.to_numpy()[b]) & (v.burst.to_numpy()[a] != v.burst.to_numpy()[b])
rnd = pd.DataFrame({'ham': ham(H[a[m]], H[b[m]]), 'cos': (F[a[m]] * F[b[m]]).sum(1)})
def summ(x, name): print(f"{name:28s} n={len(x):6d} 해밍 중앙값={x.ham.median():5.1f} ≤10 비율={(x.ham<=10).mean():.3f} 코사인 중앙값={x.cos.median():.3f} ≥0.9 비율={(x.cos>=0.9).mean():.3f}")
summ(r[r.same & (r.dt <= 10)], '같은 묶음, 10초 이내 이웃')
summ(r[r.same & (r.dt > 10)], '같은 묶음, 10~60초 이웃')
summ(rnd, '같은 유형, 다른 묶음 무작위')
print('검증 안 중복(해밍≤5) 이웃 쌍', int(((r.ham <= 5)).sum()))
v[['stem', 'group', 'model', 't', 'burst', 'dhash']].to_csv(B + r"\val_burst.csv", index=False, encoding='utf-8')
