# 71447 라벨·메타 zip → 사진 단위 색인 CSV (사진 없이 전수)
import zipfile, glob, json, sys, os, re, csv, ast, collections
sys.stdout.reconfigure(encoding='utf-8')
B = os.environ.get("SHIP_PAINT_DATA", "data")
R = B + r"\71447_labels"
OUT = B + r"\index\index_71447.csv"
zs = sorted(glob.glob(R + r"\**\*.zip", recursive=True))
def dms(s):
    try:
        a = ast.literal_eval(s) if isinstance(s, str) else s
        return round(float(a[0]) + float(a[1])/60 + float(a[2])/3600, 5)
    except Exception: return ''
meta = {}
for z in [x for x in zs if '_Other_' in x]:
    with zipfile.ZipFile(z) as f:
        for n in f.namelist():
            if not n.endswith('.json'): continue
            try: d = json.loads(f.read(n).decode('utf-8-sig'))
            except Exception: continue
            k = os.path.basename(n).replace('_meta.json', '')
            meta[k] = (d.get('카메라제조사',''), d.get('카메라모델',''), d.get('원본날짜시간',''), dms(d.get('GPS위도')), dms(d.get('GPS경도')), d.get('기상',''), d.get('플래시',''))
print('meta', len(meta), flush=True)
cols = ['split','group','stem','uuid','prefix','site_code','ext','width','height','date_captured','n_ann','cats','part','quality','area_sum','area_min','iscrowd','maker','model','meta_dt','lat','lon','weather','flash','has_meta']
n_ok = bad = 0
with open(OUT, 'w', newline='', encoding='utf-8-sig') as w:
    c = csv.writer(w); c.writerow(cols)
    for z in [x for x in zs if '_Other_' not in x]:
        b = os.path.basename(z); split = 'T' if b.startswith('TL') else 'V'; group = b[3:-4]
        with zipfile.ZipFile(z) as f:
            for n in f.namelist():
                if not n.endswith('.json'): continue
                try: d = json.loads(f.read(n).decode('utf-8-sig'))
                except Exception: bad += 1; continue
                stem = os.path.basename(n)[:-5]; p = stem.split('_')
                im = d['images'][0]; an = d.get('annotations', [])
                cats = sorted({a['category_id'] for a in an})
                parts = sorted({a.get('attributes',{}).get('part','') for a in an}); qs = sorted({a.get('attributes',{}).get('quality','') for a in an})
                ar = [a.get('area') for a in an if a.get('area')]
                m = meta.get(stem, ('','','','','','',''))
                c.writerow([split, group, stem, p[-1], p[0], p[1] if len(p)>2 else '', os.path.splitext(im['file_name'])[1], im.get('width'), im.get('height'), im.get('date_captured'), len(an), '|'.join(map(str,cats)), '|'.join(parts), '|'.join(qs), round(sum(ar),1) if ar else '', round(min(ar),1) if ar else '', max([a.get('iscrowd',0) for a in an] or [0])] + list(m) + [int(stem in meta)])
                n_ok += 1
        print(b, n_ok, flush=True)
print('done', n_ok, 'bad', bad)
