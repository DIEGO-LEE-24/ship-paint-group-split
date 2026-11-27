"""공개 저장소용 요약: 원자료(사진 · 사진별 예측)를 싣지 않는 대신 집계 숫자만 results/에 저장한다.

1) 촬영 묶음 요약: dup_val.py와 같은 규칙(같은 기종 · 직전 사진과 60초 넘게 떨어지면 새 묶음)으로 전체 색인을 묶은 수
2) E6 결함 구역 지우기 진단 요약: e6_mask.py가 남긴 사진별 결과(E6_mask_full_s1.csv)를 유형별로 집계

사용: SHIP_PAINT_DATA=<데이터 폴더> python src/summarize_public.py
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd

D = os.environ.get("SHIP_PAINT_DATA", "data")
OUT = Path(__file__).resolve().parent.parent / "results"


def burst_summary():
    d = pd.read_csv(os.path.join(D, "index", "index_71447.csv"), encoding="utf-8-sig", low_memory=False)
    d["t"] = pd.to_datetime(d.date_captured, errors="coerce")
    s = d.sort_values(["model", "t"]).copy()
    gap = s.groupby("model").t.diff().dt.total_seconds()
    s["burst"] = ((gap > 60) | gap.isna()).cumsum()
    sz = s.groupby("burst").size()
    mix = s.groupby("burst").split.nunique()
    v = s[s.split == "V"]
    res = {
        "photos_in_index": int(len(s)),
        "photos_by_split": {k: int(n) for k, n in s.split.value_counts().sort_index().items()},
        "bursts_60s_same_model": int(len(sz)),
        "mean_burst_size": round(float(sz.mean()), 1),
        "max_burst_size": int(sz.max()),
        "share_bursts_size2plus_mixing_train_and_val": round(float((mix[sz[sz >= 2].index] == 2).mean()), 3),
        "share_val_photos_in_burst_with_train_photo": round(float(v.burst.isin(s[s.split == "T"].burst).mean()), 3),
        "val_burst_csv_rows": int(len(pd.read_csv(os.path.join(D, "index", "val_burst.csv")))),
    }
    (OUT / "burst_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(res)


def mask_summary():
    r = pd.read_csv(os.path.join(D, "exp", "E6", "E6_mask_full_s1.csv"))
    normal = 0  # e6_exp.CLS = sorted(NAME) 에서 101(정상)이 0번

    def summ(x):
        out = {"n": len(x)}
        for k in ["orig", "defect_masked", "control_masked"]:
            out[f"{k}_type_acc"] = round(float((x[k + "_pred"] == x.y).mean()), 3)
        for k in ["orig", "defect_masked", "control_masked"]:
            out[f"{k}_defect_call"] = round(float((x[k + "_pred"] != normal).mean()), 3)
        return out

    rows = [{"type": "전체", **summ(r)}] + [{"type": n, **summ(g)} for n, g in r.groupby("name")]
    t = pd.DataFrame(rows)
    t.insert(len(t.columns), "mean_control_overlap", [round(float(r.control_overlap.mean()), 3)] + [round(float(g.control_overlap.mean()), 3) for _, g in r.groupby("name")])
    t.to_csv(OUT / "e6_mask_summary.csv", index=False, encoding="utf-8")
    print(t.to_string(index=False))


def mask2_summary():
    """e6_mask2.py: 지우는 방식 4가지(다각형/직사각형 × 흐림/평균색)와 각 대조군, 결함만 남기기의 유형 정답률."""
    r = pd.read_csv(os.path.join(D, "exp", "E6", "E6_mask2_full_s1.csv"))
    cols = ["orig", "poly_blur", "poly_blur_ctl", "poly_mean", "poly_mean_ctl", "box_blur", "box_blur_ctl",
            "box_mean", "box_mean_ctl", "keep_poly", "keep_box"]

    def summ(x):
        return {"n": len(x), **{c: round(float((x[c] == x.y).mean()), 3) for c in cols}}

    t = pd.DataFrame([{"type": "전체", **summ(r)}] + [{"type": n, **summ(g)} for n, g in r.groupby("name")])
    t.to_csv(OUT / "e6_mask2_summary.csv", index=False, encoding="utf-8")
    print(t.to_string(index=False))


def e5_test_photos():
    """E5 세 회차 시험 사진의 합계와 서로 다른 사진 수(회차마다 같은 2만 장에서 뽑아 겹칠 수 있음)."""
    stems = [pd.read_csv(os.path.join(D, "exp", f"pred_E5_sibling_s{s}.csv")).stem for s in [1, 2, 3]]
    res = {"test_photos_total": int(sum(len(x) for x in stems)), "test_photos_distinct": int(pd.concat(stems).nunique())}
    (OUT / "e5_test_photos.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(res)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(exist_ok=True)
    burst_summary()
    mask_summary()
    mask2_summary()
    e5_test_photos()
