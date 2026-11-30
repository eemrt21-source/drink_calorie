"""手搖飲熱量估算器:streamlit run app.py"""
import streamlit as st
import common

st.set_page_config(page_title="手搖飲熱量估算", page_icon="🧋")
st.title("🧋 手搖飲熱量估算")
st.caption("資料來源:五十嵐冷飲糖量熱量表(全糖全冰)。模型為 Ridge 迴歸。")


@st.cache_resource
def get_models():
    return common.fit_final()


@st.cache_data
def get_menu():
    menu = common.load_menu()
    menu["tags"] = menu["品項"].map(common.tags_from_name)
    return menu


models, menu = get_models(), get_menu()

size = st.radio("杯型", ["中杯", "大杯"], horizontal=True)
tags = st.multiselect("選擇成分(不選 = 純茶)", common.TAGS)

kcal, sugar = common.predict(models, frozenset(tags), size)
c1, c2 = st.columns(2)
c1.metric("預估熱量", f"{kcal:.0f} 大卡")
c2.metric("預估糖量", f"{sugar:.0f} 公克")

hit = menu[menu["tags"] == frozenset(tags)]
if len(hit):
    r = hit.iloc[0]
    st.success(f"菜單上有相同組合「{r['品項']}」:"
               f"{r[size + '熱量']:.0f} 大卡 / {r[size + '糖量']:.0f} 公克糖(實際值)")
else:
    st.info("菜單上沒有這個組合,以上為模型推估值。")
st.caption("以上為全糖全冰數值;少糖、去冰會再降低,僅供參考。")
