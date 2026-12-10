"""手搖飲熱量估算器(五十嵐、清心福全):streamlit run app.py"""
import streamlit as st
import common

st.set_page_config(page_title="手搖飲熱量估算", page_icon="🧋")
st.title("🧋 手搖飲熱量估算")
st.caption("資料來源:五十嵐、清心福全、茶之魔手的公開熱量表(清心福全為官網建議糖冰量)。模型為 Ridge 迴歸。")

BASIS = {
    "五十嵐": "五十嵐數值為全糖全冰。",
    "清心福全": "清心福全數值為官網建議糖冰量(日日營養整理,2026 年 10 月更新)。",
    "茶之魔手": "茶之魔手數值以各品項的「最高值」計算,僅供參考。",
}


@st.cache_resource
def get_models():
    return common.fit_final()


@st.cache_data
def get_menu():
    menu = common.load_menu()
    menu["tags"] = menu["品項"].map(common.tags_from_name)
    return menu


models, menu = get_models(), get_menu()

brand = st.radio("品牌", common.BRANDS, horizontal=True)
size = st.radio("杯型", ["中杯", "大杯"], horizontal=True)
tags = st.multiselect("選擇成分(不選 = 純茶)", common.TAGS)

kcal, sugar = common.predict(models, frozenset(tags), size, brand)
c1, c2 = st.columns(2)
c1.metric("預估熱量", f"{kcal:.0f} 大卡")
c2.metric("預估糖量", f"{sugar:.0f} 公克")

hit = menu[(menu["tags"] == frozenset(tags)) & (menu["品牌"] == brand)]
hit = hit[hit[size + "熱量"].notna()]
if len(hit):
    r = hit.iloc[0]
    st.success(f"{brand}菜單上有相同組合「{r['品項']}」:"
               f"{r[size + '熱量']:.0f} 大卡 / {r[size + '糖量']:.0f} 公克糖(表列值)")
else:
    st.info(f"{brand}菜單上沒有這個組合,以上為模型推估值。")
st.caption(BASIS[brand])
