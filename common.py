"""共用模組:讀資料、品名 -> 特徵、訓練模型(支援多品牌)"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

DATA = Path(__file__).parent / "drinks.csv"

BRANDS = ["五十嵐", "清心福全"]
# 資料說明:
#  五十嵐:全糖全冰
#  清心福全:大杯650ml、中杯420ml,少糖或微糖之標準化最高糖劑量(誤差約 ±20%)
# 紅茶三兄弟只有大杯、且品項成分不明,不納入訓練(仍保留在 CSV 供查詢)
EXCLUDE_FROM_TRAINING = {"紅茶三兄弟"}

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
    "粉圓": ["粉圓"],
    "椰果": ["椰果", "珍波椰"],
    "燕麥": ["燕麥"],
    "布丁": ["布丁"],
    "仙草": ["仙草"],
    "水晶": ["水晶"],
    "蜂蜜": ["蜜"],
    "普洱": ["普洱"],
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


def features(tags, size: str, brand: str = "五十嵐") -> np.ndarray:
    """成分 multi-hot + 杯型 + 成分×大杯 + 品牌(清心)與品牌×大杯"""
    base = np.array([1.0 if t in tags else 0.0 for t in TAGS])
    big = 1.0 if size == "大杯" else 0.0
    qx = 1.0 if brand == "清心福全" else 0.0
    return np.concatenate([base, [big], base * big, [qx, qx * big]])


def load_menu() -> pd.DataFrame:
    return pd.read_csv(DATA, encoding="utf-8-sig")


def load_long(for_training: bool = True) -> pd.DataFrame:
    """寬表 -> 長表:每個 (品牌, 品項, 杯型) 一筆;缺值的杯型略過"""
    rows = []
    for _, r in load_menu().iterrows():
        if for_training and r["品項"] in EXCLUDE_FROM_TRAINING:
            continue
        tags = tags_from_name(r["品項"])
        for size in ["中杯", "大杯"]:
            kcal, sugar = r[f"{size}熱量"], r[f"{size}糖量"]
            if pd.isna(kcal) or pd.isna(sugar):
                continue
            rows.append({"品牌": r["品牌"], "品項": r["品項"], "類別": r["類別"], "杯型": size,
                         "tags": tags, "熱量": kcal, "糖量": sugar})
    return pd.DataFrame(rows)


def make_xy(df: pd.DataFrame):
    X = np.vstack([features(t, s, b) for t, s, b in zip(df["tags"], df["杯型"], df["品牌"])])
    return X, df["熱量"].to_numpy(), df["糖量"].to_numpy()


def fit_final():
    """用全部資料訓練最終模型(Ridge,熱量與糖量各一個)"""
    X, y_kcal, y_sugar = make_xy(load_long())
    return Ridge(alpha=1.0).fit(X, y_kcal), Ridge(alpha=1.0).fit(X, y_sugar)


def predict(models, tags, size: str, brand: str = "五十嵐"):
    x = features(tags, size, brand).reshape(1, -1)
    return max(0.0, float(models[0].predict(x)[0])), max(0.0, float(models[1].predict(x)[0]))
