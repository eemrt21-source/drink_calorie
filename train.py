"""模型比較與評估:python train.py"""
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, cross_val_predict

import common

df = common.load_long()
X, y_kcal, y_sugar = common.make_xy(df)
groups = df["品項"]  # 同一品項的中/大杯放同一折,避免資料洩漏
cv = GroupKFold(n_splits=5)

models = {
    "Baseline(平均值)": DummyRegressor(),
    "Ridge 線性迴歸": Ridge(alpha=1.0),
    "隨機森林": RandomForestRegressor(n_estimators=300, random_state=42),
}

print(f"資料筆數:{df['品項'].nunique()} 個品項 × 2 杯型 = {len(df)} 筆\n")
print(f"{'模型':<18}{'熱量 MAE(大卡)':>16}{'糖量 MAE(公克)':>16}")
for name, model in models.items():
    p_k = cross_val_predict(model, X, y_kcal, cv=cv, groups=groups)
    p_s = cross_val_predict(model, X, y_sugar, cv=cv, groups=groups)
    print(f"{name:<18}{mean_absolute_error(y_kcal, p_k):>16.1f}{mean_absolute_error(y_sugar, p_s):>16.1f}")

# 中杯各成分的熱量加成(Ridge 係數)
ridge = Ridge(alpha=1.0).fit(X, y_kcal)
coefs = sorted(zip(common.TAGS, ridge.coef_[: len(common.TAGS)]), key=lambda t: -t[1])
print(f"\n基底(純茶,中杯)約 {ridge.intercept_:.0f} 大卡;各成分對中杯熱量的加成:")
for tag, c in coefs:
    print(f"  {tag:<14}{c:+7.1f}")
