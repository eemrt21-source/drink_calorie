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
N_BRAND_COLS = 2 * (len(common.BRANDS) - 1)


def cv_predict(model, X, y, groups):
    return cross_val_predict(model, X, y, cv=GroupKFold(n_splits=5), groups=groups)


def run_experiments() -> dict:
    df = common.load_long().reset_index(drop=True)
    X, y_k, y_s = common.make_xy(df)
    groups = df["品牌"] + df["品項"]  # 同一品項的中/大杯放同一折,避免資料洩漏
    brand = df["品牌"].to_numpy()
    res = {"counts": {}, "A": {}, "B": {}, "C": {}}

    for b in common.BRANDS:
        sub = df[df["品牌"] == b]
        res["counts"][b] = {"items": int(sub["品項"].nunique()), "samples": int(len(sub))}
    res["counts"]["total"] = {"items": int(groups.nunique()), "samples": int(len(df))}

    # 實驗 A:只用五十嵐(單一品牌)
    ia = brand == "五十嵐"
    for name, mk in MODELS.items():
        pk = cv_predict(mk(), X[ia], y_k[ia], groups[ia])
        ps = cv_predict(mk(), X[ia], y_s[ia], groups[ia])
        res["A"][name] = {"kcal": mae(y_k[ia], pk), "sugar": mae(y_s[ia], ps)}

    # 實驗 B:三品牌合併(含品牌特徵),分品牌計算誤差
    oof = {}
    for name, mk in MODELS.items():
        pk = cv_predict(mk(), X, y_k, groups)
        ps = cv_predict(mk(), X, y_s, groups)
        oof[name] = (pk, ps)
        res["B"][name] = {"all_kcal": mae(y_k, pk), "all_sugar": mae(y_s, ps)}
        for b in common.BRANDS:
            m = brand == b
            res["B"][name][f"{b}_kcal"] = mae(y_k[m], pk[m])
            res["B"][name][f"{b}_sugar"] = mae(y_s[m], ps[m])

    # 實驗 C:留一品牌(Leave-One-Brand-Out)
    # 用其餘品牌訓練,直接預測被留下的品牌;預測時品牌特徵全設為 0(不告知品牌)
    for b in common.BRANDS:
        tr, te = brand != b, brand == b
        Xte = X[te].copy()
        Xte[:, -N_BRAND_COLS:] = 0
        r = {"n": int(te.sum())}
        for tag, y in (("kcal", y_k), ("sugar", y_s)):
            r[f"ridge_{tag}"] = mae(y[te], Ridge(alpha=1.0).fit(X[tr], y[tr]).predict(Xte))
            r[f"base_{tag}"] = mae(y[te], DummyRegressor().fit(X[tr], y[tr]).predict(Xte))
        res["C"][b] = r

    # 實驗 D:以「成分組合」分組的交叉驗證(同樣的成分組合不會同時出現在訓練與測試,
    #        更貼近「預測菜單上沒有的新組合」的實際用途)
    combo = df["tags"].map(lambda t: "|".join(sorted(t)))
    res["D"] = {"n_combos": int(combo.nunique())}
    for name, mk in MODELS.items():
        pk = cv_predict(mk(), X, y_k, combo)
        ps = cv_predict(mk(), X, y_s, combo)
        res["D"][name] = {"all_kcal": mae(y_k, pk), "all_sugar": mae(y_s, ps)}
        for b in common.BRANDS:
            m = brand == b
            res["D"][name][f"{b}_kcal"] = mae(y_k[m], pk[m])

    # 最終 Ridge 係數(中杯)與品牌偏移
    ridge = Ridge(alpha=1.0).fit(X, y_k)
    K = len(common.TAGS)
    res["coefs"] = sorted(zip(common.TAGS, ridge.coef_[:K].tolist()), key=lambda t: -t[1])
    tail = ridge.coef_[-N_BRAND_COLS:]
    res["brand_offset"] = {b: {"mid": float(tail[2 * i]), "large_extra": float(tail[2 * i + 1])}
                           for i, b in enumerate(common.BRANDS[1:])}

    # 非五十嵐品牌誤差最大的案例(Ridge,交叉驗證預測)
    pk_r = oof["Ridge 線性迴歸"][0]
    err = df.assign(預測=pk_r, 誤差=np.abs(pk_r - y_k))
    top = err[err["品牌"] != "五十嵐"].sort_values("誤差", ascending=False).head(6)
    res["worst"] = [dict(品牌=r["品牌"], 品項=r["品項"], 杯型=r["杯型"], 實際=float(r["熱量"]), 預測=float(r["預測"]))
                    for _, r in top.iterrows()]
    return res


if __name__ == "__main__":
    r = run_experiments()
    c = r["counts"]
    print("資料:" + ";".join(f"{b} {c[b]['items']} 品項/{c[b]['samples']} 筆" for b in common.BRANDS)
          + f";合計 {c['total']['items']} 品項/{c['total']['samples']} 筆\n")
    print("【實驗 A】只用五十嵐(5 折 CV)")
    print(f"{'模型':<18}{'熱量 MAE':>10}{'糖量 MAE':>10}")
    for n, v in r["A"].items():
        print(f"{n:<18}{v['kcal']:>10.1f}{v['sugar']:>10.1f}")
    print("\n【實驗 B】三品牌合併(5 折 CV,含品牌特徵)")
    head = f"{'模型':<18}{'整體':>7}" + "".join(f"{b:>8}" for b in common.BRANDS)
    print("熱量 MAE\n" + head)
    for n, v in r["B"].items():
        print(f"{n:<18}{v['all_kcal']:>7.1f}" + "".join(f"{v[b + '_kcal']:>8.1f}" for b in common.BRANDS))
    print("糖量 MAE\n" + head)
    for n, v in r["B"].items():
        print(f"{n:<18}{v['all_sugar']:>7.1f}" + "".join(f"{v[b + '_sugar']:>8.1f}" for b in common.BRANDS))
    print("\n【實驗 C】留一品牌:用其餘品牌訓練,預測被留下的品牌")
    print(f"{'被預測品牌':<10}{'筆數':>5}{'Ridge熱量':>10}{'Base熱量':>10}{'Ridge糖量':>10}{'Base糖量':>10}")
    for b, v in r["C"].items():
        print(f"{b:<10}{v['n']:>5}{v['ridge_kcal']:>10.1f}{v['base_kcal']:>10.1f}{v['ridge_sugar']:>10.1f}{v['base_sugar']:>10.1f}")
    print(f"\n【實驗 D】以成分組合分組的 CV(共 {r['D']['n_combos']} 種組合)")
    print(f"{'模型':<18}{'熱量整體':>9}{'糖量整體':>9}" + "".join(f"{b:>8}" for b in common.BRANDS))
    for n in MODELS:
        v = r["D"][n]
        print(f"{n:<18}{v['all_kcal']:>9.1f}{v['all_sugar']:>9.1f}" + "".join(f"{v[b + '_kcal']:>8.1f}" for b in common.BRANDS))
    print("\n中杯各成分熱量加成(Ridge,前 12 與後 5):")
    for t, v in r["coefs"][:12] + r["coefs"][-5:]:
        print(f"  {t:<14}{v:+7.1f}")
    for b, v in r["brand_offset"].items():
        print(f"品牌偏移 {b}:中杯 {v['mid']:+.1f}、大杯再 {v['large_extra']:+.1f}")
    print("\n誤差最大的非五十嵐案例(Ridge):")
    for w in r["worst"]:
        print(f"  {w['品牌']} {w['品項']}({w['杯型']}):實際 {w['實際']:.0f}、預測 {w['預測']:.0f}")
