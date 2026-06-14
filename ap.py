# ===================== 大学生创新大赛｜智能手环健康监测系统 V3.1 =====================
# ✅ 运动建模 + XGBoost + SHAP可解释性 + 中文自动解读
import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import xgboost as xgb
import shap
import matplotlib.pyplot as plt

# ===================== 页面配置 =====================
st.set_page_config(
    page_title="智能手环健康时序监测系统 V3.1",
    page_icon="⌚",
    layout="wide"
)

st.markdown("""
<style>
*{font-family:"Microsoft YaHei";}
.block-container{padding-top:20px;}
[data-testid="stMetric"]{background:#f8f9fa;padding:15px;border-radius:10px;}
</style>
""", unsafe_allow_html=True)

# ===================== 会话状态 =====================
for k, v in {
    "run": False,
    "df": None,
    "sleep_h": 7.5,
    "sleep_s": 8,
    "deep": 0.35
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ===================== 医学常量 =====================
HR_LOW, HR_HIGH = 60, 100
OXY_BASE = 96

# ===================== 运动影响建模 =====================
def apply_motion(hr, oxy, level):
    effect = {
        0: (0, 0),
        1: (np.random.uniform(8, 14), 0.5),
        2: (np.random.uniform(18, 30), 1.0),
        3: (np.random.uniform(30, 45), 1.8)
    }
    inc_hr, inc_oxy = effect[level]
    hr += inc_hr
    oxy += inc_oxy
    hr -= np.linspace(inc_hr, 0, len(hr))
    return hr.clip(50, 150), oxy.clip(92, 100)

# ===================== XGBoost 模型 =====================
@st.cache_resource
def train_xgb():
    np.random.seed(42)
    X, y = [], []
    for _ in range(600):
        hr = np.random.uniform(58, 115)
        oxy = np.random.uniform(92, 99)
        sl = np.random.uniform(4, 12)
        sc = np.random.uniform(3, 10)
        dp = np.random.uniform(0.2, 0.45)
        hrstd = np.random.uniform(1, 12)
        oxystd = np.random.uniform(0.2, 2.5)
        mt = np.random.randint(0, 4)

        label = int(oxy < 95 or hr > 96 or sl < 6 or sc < 5)
        X.append([hr, oxy, sl, sc, dp, hrstd, oxystd, mt])
        y.append(label)

    model = xgb.XGBClassifier(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=42
    )
    model.fit(X, y)
    return model

xgb_model = train_xgb()

# ===================== SHAP Explainer =====================
@st.cache_resource
def get_shap_explainer(_model):          # ← 这里加了下划线
    np.random.seed(42)
    background = []
    for _ in range(200):
        background.append([
            np.random.uniform(58, 115),
            np.random.uniform(92, 99),
            np.random.uniform(4, 12),
            np.random.uniform(3, 10),
            np.random.uniform(0.2, 0.45),
            np.random.uniform(1, 12),
            np.random.uniform(0.2, 2.5),
            np.random.randint(0, 4)
        ])
    return shap.TreeExplainer(_model, np.array(background))   # ← 内部变量名也要改

shap_explainer = get_shap_explainer(xgb_model)

# ===================== 侧边栏 =====================
with st.sidebar:
    st.header("⌚ 智能手环设置")
    motion = st.selectbox(
        "🏃 今日运动强度",
        [0, 1, 2, 3],
        format_func=lambda x: ["静坐", "轻度运动", "中度运动", "高强度"][x]
    )

    if st.button("🩺 开始采集 & AI分析", type="primary"):
        st.session_state.run = True
        t = np.arange(72)

        hr = 75 + np.cumsum(np.random.randn(72) * 0.5)
        oxy = 97 + np.cumsum(np.random.randn(72) * 0.1)

        hr, oxy = apply_motion(hr, oxy, motion)

        st.session_state.df = pd.DataFrame({
            "time": t,
            "心率": hr.round(1),
            "血氧": oxy.round(1)
        })

        st.session_state.sleep_h = round(np.random.uniform(5, 9.5), 1)
        st.session_state.sleep_s = int(np.random.randint(4, 10))
        st.session_state.deep = round(np.random.uniform(0.2, 0.45), 2)

# ===================== 主界面 =====================
st.title("⌚ 智能手环健康时序监测系统 V3.1")
st.caption("运动建模 · XGBoost感冒风险预测 · SHAP可解释性分析")

if not st.session_state.run:
    st.info("👈 请在左侧设置运动强度并启动手环采集")
    st.stop()

df = st.session_state.df
hr_mean = df["心率"].mean()
oxy_mean = df["血氧"].mean()
hr_std = df["心率"].std()
oxy_std = df["血氧"].std()

# ===================== 风险规则（1D-CNN思想） =====================
if oxy_mean >= 96 and 60 <= hr_mean <= 100:
    cnn_risk, cnn_lvl = "低风险", "✅"
elif oxy_mean >= 95:
    cnn_risk, cnn_lvl = "中风险", "⚠️"
else:
    cnn_risk, cnn_lvl = "高风险", "🚨"

# ===================== XGBoost =====================
xgb_feat = [
    hr_mean, oxy_mean,
    st.session_state.sleep_h,
    st.session_state.sleep_s,
    st.session_state.deep,
    hr_std, oxy_std, motion
]
xgb_feat_array = np.array(xgb_feat).reshape(1, -1)
xgb_prob = round(xgb_model.predict_proba(xgb_feat_array)[0][1] * 100, 1)

# ===================== SHAP =====================
shap_values = shap_explainer.shap_values(xgb_feat_array)

feature_names = [
    "心率均值", "血氧均值", "睡眠时长",
    "睡眠评分", "深睡占比",
    "心率波动", "血氧波动", "运动强度"
]

# 处理 shap_values 的不同返回格式
if isinstance(shap_values, list):
    shap_vals = shap_values[1][0]   # 二分类：取正类（索引1）的第一个样本
else:
    shap_vals = shap_values[0]       # 直接取第一个样本的 SHAP 值

shap_df = pd.DataFrame({
    "特征": feature_names,
    "SHAP值": shap_vals
}).sort_values(by="SHAP值")

# ===================== 中文自动解读 =====================
top_risk = shap_df[shap_df["SHAP值"] > 0].head(2)
risk_reason = "、".join(top_risk["特征"].tolist()) if not top_risk.empty else "无明显异常因素"

# ===================== Tabs =====================
tab1, tab2, tab3, tab4 = st.tabs([
    "🩺 风险总览",
    "🤖 双模型分析",
    "🏃 运动与健康",
    "🧠 模型可解释（SHAP）"
])

with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("平均心率", f"{hr_mean:.1f} bpm")
    c2.metric("平均血氧", f"{oxy_mean:.1f} %")
    c3.metric("XGBoost 感冒风险", f"{xgb_prob} %")
    st.progress(int(xgb_prob))

with tab2:
    st.markdown(f"**1D‑CNN 判定**：{cnn_lvl} {cnn_risk}")
    st.markdown(
        f"**XGBoost 判定**：{'高风险' if xgb_prob>70 else '中风险' if xgb_prob>40 else '低风险'}"
    )

with tab3:
    st.success(f"今日运动强度：{['静坐','轻度运动','中度运动','高强度'][motion]}")
    st.write("运动可提升心率、改善血氧，但过度运动会增加感冒风险。")

with tab4:
    st.markdown("#### 为什么模型给出这个感冒风险？")
    st.info(f"🧠 本次高风险主要受 **{risk_reason}** 影响")

    chart = alt.Chart(shap_df).mark_bar().encode(
        x=alt.X("SHAP值", title="对感冒风险的贡献度"),
        y=alt.Y("特征", sort="-x"),
        color=alt.condition(
            alt.datum.SHAP值 > 0,
            alt.value("#de350b"),
            alt.value("#00875a")
        )
    ).properties(height=340)

    st.altair_chart(chart, use_container_width=True)
    st.caption("🔴 正向推动风险 ｜ 🟢 降低风险")

# ===================== 曲线 =====================
st.subheader("📈 12小时生命体征趋势")
hr_chart = alt.Chart(df).mark_line(color="red").encode(
    x=alt.X("time", title="时间（每10分钟）"),
    y=alt.Y("心率", scale=alt.Scale(domain=[50, 150]))
)
oxy_chart = alt.Chart(df).mark_line(color="blue").encode(
    x="time",
    y=alt.Y("血氧", scale=alt.Scale(domain=[90, 100]))
)
st.altair_chart(hr_chart & oxy_chart, use_container_width=True)

# ===================== 建议 =====================
st.subheader("📌 健康建议")
if xgb_prob > 70:
    st.error("高风险：建议静养、减少运动、密切监测体温与血氧。")
elif xgb_prob > 40:
    st.warning("中风险：适度休息，避免高强度运动。")
else:
    st.success("低风险：维持规律作息与适度运动。")

# ===================== 免责声明 =====================
st.markdown("""
---
⚠️ **免责声明**：本系统为大学生创新竞赛演示项目，所有数据均为模拟，不具备临床诊断效力。
""")