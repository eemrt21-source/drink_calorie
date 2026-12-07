"""模型比較與評估:python train.py"""
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error as mae
from sklearn.model_selection import GroupKFold, cross_val_predict

import common

MODELS = {
    "Baseline(平均值)": lambda: DummyRegressor(),
    "Ridge 線性迴歸": lambda: Ridge(alpha=1.0),
    "隨機森林": lambda: RandomForestRegressor(n_estimators=300, random_state=42),
}


def cv_predict(model, X, y, groups):
    return cross_val_predict(model, X, y, cv=GroupKFold(n_splits=5), groups=groups)


def run_experiments() -> dict:
    df = common.load_long().reset_index(drop=True)
    X, y_k, y_s = common.make_xy(df)
    groups = df["品牌"] + df["品項"]  # 同一品項的中/大杯放同一折,避免資料洩漏
    res = {"counts": {}, "A": {}, "B": {}, "C": {}}

    for b in common.BRANDS:
        sub = df[df["品牌"] == b]
        res["counts"][b] = {"items": int(sub["品項"].nunique()), "samples": int(len(sub))}
    res["counts"]["total"] = {"items": int((df["品牌"] + df["品項"]).nunique()), "samples": int(len(df))}

    # 實驗 A:只用五十嵐(單一品牌)
    ia = (df["品牌"] == "五十嵐").to_numpy()
    for name, mk in MODELS.items():
        pk = cv_predict(mk(), X[ia], y_k[ia], groups[ia])
        ps = cv_predict(mk(), X[ia], y_s[ia], groups[ia])
        res["A"][name] = {"kcal": mae(y_k[ia], pk), "sugar": mae(y_s[ia], ps)}

    # 實驗 B:兩品牌合併(含品牌特徵),分品牌計算誤差
    oof = {}
    for name, mk in MODELS.items():
        pk = cv_predict(mk(), X, y_k, groups)
        ps = cv_predict(mk(), X, y_s, groups)
        oof[name] = (pk, ps)
        res["B"][name] = {"all_kcal": mae(y_k, pk), "all_sugar": mae(y_s, ps)}
        for b in common.BRANDS:
            m = (df["品牌"] == b).to_numpy()
            res["B"][name][f"{b}_kcal"] = mae(y_k[m], pk[m])
            res["B"][name][f"{b}_sugar"] = mae(y_s[m], ps[m])

    # 實驗 C:只用五十嵐訓練,直接預測清心福全(不看清心資料,測跨品牌泛化)
    iq = ~ia
    mk_, ms_ = Ridge(alpha=1.0).fit(X[ia], y_k[ia]), Ridge(alpha=1.0).fit(X[ia], y_s[ia])
    # 清心福全樣本在這裡不使用品牌特徵(視為同一基準)
    Xq = X[iq].copy()
    Xq[:, -2:] = 0
    seen = {t for tg in df[ia]["tags"] for t in tg}
    sub_q = df[iq].reset_index(drop=True)
    ok = np.array([set(t) <= seen for t in sub_q["tags"]])
    pk, ps = mk_.predict(Xq), ms_.predict(Xq)
    res["C"] = {
        "kcal_all": mae(y_k[iq], pk), "sugar_all": mae(y_s[iq], ps),
        "kcal_seen": mae(y_k[iq][ok], pk[ok]), "sugar_seen": mae(y_s[iq][ok], ps[ok]),
        "n_all": int(len(sub_q)), "n_seen": int(ok.sum()),
    }

    # 最終 Ridge 係數(中杯)與品牌偏移
    ridge = Ridge(alpha=1.0).fit(X, y_k)
    K = len(common.TAGS)
    res["coefs"] = sorted(zip(common.TAGS, ridge.coef_[:K].tolist()), key=lambda t: -t[1])
    res["brand_offset"] = {"mid": float(ridge.coef_[-2]), "large_extra": float(ridge.coef_[-1])}

    # 清心福全最大誤差案例(Ridge,交叉驗證預測)
    pk_r = oof["Ridge 線性迴歸"][0]
    err = df.assign(預測=pk_r, 誤差=np.abs(pk_r - y_k))
    top = err[err["品牌"] == "清心福全"].sort_values("誤差", ascending=False).head(5)
    res["worst"] = [dict(品項=r["品項"], 杯型=r["杯型"], 實際=float(r["熱量"]), 預測=float(r["預測"]))
                    for _, r in top.iterrows()]
    return res


if __name__ == "__main__":
    r = run_experiments()
    c = r["counts"]
    print(f"資料:五十嵐 {c['五十嵐']['items']} 品項/{c['五十嵐']['samples']} 筆;"
          f"清心福全 {c['清心福全']['items']} 品項/{c['清心福全']['samples']} 筆;合計 {c['total']['samples']} 筆\n")
    print("【實驗 A】只用五十嵐(5 折 CV)")
    print(f"{'模型':<18}{'熱量 MAE':>10}{'糖量 MAE':>10}")
    for n, v in r["A"].items():
        print(f"{n:<18}{v['kcal']:>10.1f}{v['sugar']:>10.1f}")
    print("\n【實驗 B】兩品牌合併(5 折 CV,含品牌特徵)")
    print(f"{'模型':<18}{'整體熱量':>9}{'五十嵐':>8}{'清心':>8}{'整體糖量':>9}{'五十嵐':>8}{'清心':>8}")
    for n, v in r["B"].items():
        print(f"{n:<18}{v['all_kcal']:>9.1f}{v['五十嵐_kcal']:>8.1f}{v['清心福全_kcal']:>8.1f}"
              f"{v['all_sugar']:>9.1f}{v['五十嵐_sugar']:>8.1f}{v['清心福全_sugar']:>8.1f}")
    k = r["C"]
    print(f"\n【實驗 C】只用五十嵐訓練 → 直接預測清心福全({k['n_all']} 筆)")
    print(f"  全部:熱量 MAE {k['kcal_all']:.1f}、糖量 MAE {k['sugar_all']:.1f}")
    print(f"  僅含訓練中出現過的成分({k['n_seen']} 筆):熱量 MAE {k['kcal_seen']:.1f}、糖量 MAE {k['sugar_seen']:.1f}")
    print("\n中杯各成分熱量加成(Ridge):")
    for t, v in r["coefs"]:
        print(f"  {t:<14}{v:+7.1f}")
    print(f"清心福全品牌偏移:中杯 {r['brand_offset']['mid']:+.1f}、大杯再 {r['brand_offset']['large_extra']:+.1f}")
    print("\n清心福全誤差最大的案例(Ridge):")
    for w in r["worst"]:
        print(f"  {w['品項']}({w['杯型']}):實際 {w['實際']:.0f}、預測 {w['預測']:.0f}")
