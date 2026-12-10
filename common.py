"""共用模組:讀資料、品名 -> 特徵、訓練模型(支援多品牌)"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

DATA = Path(__file__).parent / "drinks.csv"

BRANDS = ["五十嵐", "清心福全", "茶之魔手"]  # 第一個為基準品牌(品牌特徵全為 0)
# 資料說明:
#  五十嵐:全糖全冰
#  清心福全:官網建議糖冰量(日日營養整理,2026-10-22 更新)
#  茶之魔手:以「最高值」計算的總熱量與總糖量,僅供參考;瓶裝品項不收錄
# 莓麗貴人成分不明、紅牛系列含能量飲料,不納入訓練(仍保留在 CSV 供查詢)
EXCLUDE_FROM_TRAINING = {"莓麗貴人", "紅牛無糖能量綠茶", "紅牛巨峰葡萄能量優多", "紅牛巨峰葡萄能量果醋",
                         "紅牛能量藍莓蜜", "紅牛能量多多", "紅牛能量紅茶"}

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
    "芒果": ["芒果", "香芒"],
    "荔枝": ["荔枝"],
    "8冰": ["8冰"],
    "QQ": ["QQ", "雙Q"],
    "多酚": ["多酚"],
    "冬瓜": ["冬瓜"],
    "百香": ["百香"],
    "石榴": ["石榴"],
    "玫瑰": ["玫瑰"],
    "薄荷": ["薄荷"],
    "豆漿": ["豆漿"],
    "藍莓": ["藍莓"],
    "咖啡": ["咖啡"],
    "紅豆": ["紅豆"],
    "桂花釀": ["桂花"],
    "金鑽": ["金鑽"],
    "蘆薈": ["蘆薈"],
    "蕃茄": ["蕃茄"],
    "可可/巧克力": ["可可", "巧克力"],
    "生乳": ["生乳"],
    "麥麥": ["麥麥"],
    "芋頭": ["芋頭"],
    "薰衣草": ["薰衣草"],
    "黑糖": ["黑糖"],
    "歐蕾": ["歐蕾"],
    "寒天": ["寒天"],
    "啵啵": ["啵啵"],
    "柳橙": ["柳橙"],
    "草莓": ["草莓"],
    "青蘋果": ["青蘋果"],
    "香檳葡萄": ["香檳葡萄"],
    "蘋果醋": ["蘋果醋"],
    "優多": ["優多"],
    "桂圓紅棗": ["桂圓"],
    "山楂": ["山楂"],
    "粉條": ["粉條"],
    "芝麻": ["芝麻"],
    "莓莓": ["莓莓"],
    "茶凍": ["茶凍", "雙凍", "桃凍"],
    "蜜桃": ["蜜桃"],
    "甘蔗": ["甘蔗"],
    "橙": ["橙"],
    "薑": ["薑"],
    "益生菌纖維": ["益生菌"],
    "芭樂": ["芭樂"],
    "港式": ["港式"],
    "果醋": ["醋"],
}
TAGS = list(INGREDIENTS)


def tags_from_name(name: str) -> frozenset:
    clean = name.replace("蜜桃", "")  # 「蜜桃」不是蜂蜜
    return frozenset(
        t for t, kws in INGREDIENTS.items()
        if any(k in (name if t == "蜜桃" else clean) for k in kws)
    )


def features(tags, size: str, brand: str = "五十嵐") -> np.ndarray:
    """成分 multi-hot + 杯型 + 成分×大杯 + 各非基準品牌的旗標與旗標×大杯"""
    base = np.array([1.0 if t in tags else 0.0 for t in TAGS])
    big = 1.0 if size == "大杯" else 0.0
    brand_part = []
    for b in BRANDS[1:]:
        flag = 1.0 if brand == b else 0.0
        brand_part += [flag, flag * big]
    return np.concatenate([base, [big], base * big, brand_part])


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
