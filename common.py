"""共用模組:讀資料、品名 -> 特徵、訓練模型"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

DATA = Path(__file__).parent / "drinks.csv"

# 特徵名稱 -> 品名中會出現的關鍵字(任一出現即視為含此成分)
# 注意:情人茶的數值與檸檬梅相同,所以視為含檸檬與梅
INGREDIENTS = {
    "奶(奶茶/烏龍奶/鮮奶)": ["奶"],
    "鮮奶": ["鮮奶"],
    "拿鐵": ["拿鐵"],
    "阿華田": ["阿華田"],
    "冰淇淋": ["冰淇淋"],
    "瑪奇朵": ["瑪奇朵"],
    "珍珠": ["珍珠", "珍波椰"],
    "波霸": ["波霸", "珍波椰"],
    "椰果": ["椰果", "珍波椰"],
    "燕麥": ["燕麥"],
    "布丁": ["布丁"],
    "蜂蜜": ["蜜"],
    "檸檬": ["檸檬", "情人"],
    "微檸檬": ["微檸檬"],
    "梅": ["梅"],
    "多多": ["多多"],
    "鳳梨(旺來)": ["旺來", "鳳梨"],
    "柚子/葡萄柚": ["柚"],
    "桔子/金桔": ["桔"],
    "麴茶": ["麴茶"],
    "芒果": ["芒果"],
    "荔枝": ["荔枝"],
    "8冰": ["8冰"],
}
TAGS = list(INGREDIENTS)


def tags_from_name(name: str) -> frozenset:
    return frozenset(t for t, kws in INGREDIENTS.items() if any(k in name for k in kws))


def features(tags, size: str) -> np.ndarray:
    """成分 multi-hot + 杯型 + 成分×大杯 交互項(大杯的加成與中杯不同)"""
    base = np.array([1.0 if t in tags else 0.0 for t in TAGS])
    big = 1.0 if size == "大杯" else 0.0
    return np.concatenate([base, [big], base * big])


def load_menu() -> pd.DataFrame:
    return pd.read_csv(DATA, encoding="utf-8-sig")


def load_long() -> pd.DataFrame:
    """寬表 -> 長表:每個 (品項, 杯型) 一筆"""
    rows = []
    for _, r in load_menu().iterrows():
        tags = tags_from_name(r["品項"])
        for size in ["中杯", "大杯"]:
            rows.append({
                "品項": r["品項"], "類別": r["類別"], "杯型": size, "tags": tags,
                "熱量": r[f"{size}熱量"], "糖量": r[f"{size}糖量"],
            })
    return pd.DataFrame(rows)


def make_xy(df: pd.DataFrame):
    X = np.vstack([features(t, s) for t, s in zip(df["tags"], df["杯型"])])
    return X, df["熱量"].to_numpy(), df["糖量"].to_numpy()


def fit_final():
    """用全部資料訓練最終模型(Ridge,熱量與糖量各一個)"""
    X, y_kcal, y_sugar = make_xy(load_long())
    m_kcal = Ridge(alpha=1.0).fit(X, y_kcal)
    m_sugar = Ridge(alpha=1.0).fit(X, y_sugar)
    return m_kcal, m_sugar


def predict(models, tags, size: str):
    x = features(tags, size).reshape(1, -1)
    return max(0.0, float(models[0].predict(x)[0])), max(0.0, float(models[1].predict(x)[0]))
