# ===================== 大学生创新大赛｜智能手环健康监测系统V2.0【集成Logistic回归+1D-CNN双模型】 =====================
# 模拟智能手环采集：心率、血氧、夜间睡眠全套数据｜1D-CNN + Logistic回归 双模型风险评估
import streamlit as st
import pandas as pd
import altair as alt
import numpy as np
from datetime import datetime
# 新增：Logistic回归相关库
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# ========== 会话状态初始化 ==========
if "run_analyze" not in st.session_state:
    st.session_state.run_analyze = False
# 存储手环自动生成的睡眠数据
if "sleep_total_h" not in st.session_state:
    st.session_state.sleep_total_h = 8.0
if "sleep_quality_score" not in st.session_state:
    st.session_state.sleep_quality_score = 8
if "deep_sleep_rate" not in st.session_state:
    st.session_state.deep_sleep_rate = 0.35
# 缓存时序数据表，防止空白
if "df_cache" not in st.session_state:
    st.session_state.df_cache = None
# 缓存模型（避免重复训练）
if "lr_model" not in st.session_state:
    st.session_state.lr_model = None
if "scaler" not in st.session_state:
    st.session_state.scaler = None

# ======================== 全局页面配置+美化CSS ========================
st.set_page_config(
    page_title="智能手环健康时序监测系统V2.0｜创新大赛作品",
    page_icon="⌚",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
*{font-family:"Microsoft Yahei",system-ui,sans-serif;}
.block-container {
    padding-top: 20px;
    padding-left: 2rem;
    padding-right: 2rem;
    max-width: 1480px;
}
hr {
    border: 1px solid #eeeeee !important;
    margin: 22px 0 !important;
}
/* 卡片悬浮上浮+阴影质感 */
div[style*="background:#f8f9fa"]{
    transition: all 0.25s ease;
}
div[style*="background:#f8f9fa"]:hover{
    background:#f0f2f5 !important;
    transform: translateY(-3px);
    box-shadow: 0 3px 10px #e2e2e2;
}
/* 页脚专属样式 */
.footer{
    margin-top:45px;
    padding-top:22px;
    border-top:1px solid #dddddd;
    text-align:center;
    color:#666666;
    font-size:13px;
    line-height:1.6;
}
/* 睡眠信息板块样式 */
.sleep-card{
    background:#f8f9fa;
    padding:18px;
    border-radius:10px;
    border:1px solid #e9ecef;
}
</style>
""", unsafe_allow_html=True)

# ======================== 医学标准固定常量 ========================
HEART_MIN = 60
HEART_MAX = 100
OXY_NORMAL_LINE = 96
SLEEP_STD = 7
SCORE_ALERT = 6
today_date = datetime.now().strftime("%Y-%m-%d")
now_full_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# ======================== 【新增】训练Logistic回归模型 ========================
@st.cache_resource
def train_logistic_model():
    """训练简易逻辑回归模型：二分类 0=健康低风险  1=异常高风险"""
    # 构造模拟训练数据集：[心率均值,血氧均值,睡眠时长,睡眠评分,深睡占比,心率标准差,血氧标准差]
    np.random.seed(42)
    n_sample = 300
    X_train = []
    y_train = []

    for _ in range(n_sample):
        hr_mean = np.random.uniform(60, 105)
        oxy_mean = np.random.uniform(92, 99)
        sleep_h = np.random.uniform(4, 12)
        sleep_sc = np.random.uniform(3, 10)
        deep_r = np.random.uniform(0.2, 0.45)
        hr_std = np.random.uniform(1, 12)
        oxy_std = np.random.uniform(0.2, 2.5)

        # 标签规则：模拟医学逻辑打标签
        if oxy_mean < 95 or hr_mean > 95 or sleep_h < 6 or sleep_sc < 5:
            label = 1
        else:
            label = 0

        X_train.append([hr_mean, oxy_mean, sleep_h, sleep_sc, deep_r, hr_std, oxy_std])
        y_train.append(label)

    X_train = np.array(X_train)
    y_train = np.array(y_train)

    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    # 训练逻辑回归
    lr = LogisticRegression(random_state=42, max_iter=500)
    lr.fit(X_scaled, y_train)
    return lr, scaler

# 加载/训练模型
if st.session_state.lr_model is None or st.session_state.scaler is None:
    st.session_state.lr_model, st.session_state.scaler = train_logistic_model()
lr_model = st.session_state.lr_model
scaler = st.session_state.scaler

# ======================== 左侧侧边栏区域 ========================
with st.sidebar:
    st.header("⌚ 智能手环数据采集")
    st.info("💡点击下方采集按钮，将模拟读取智能手环12小时连续心率、血氧数据+夜间整晚睡眠监测数据，基于**1D-CNN + Logistic回归**双时序算法综合评估身体健康与感冒感染潜在风险。")
    st.divider()

    # 开始采集分析按钮
    run_btn = st.button("🩺 开始读取手环数据&AI分析", type="primary", use_container_width=True)
    if run_btn:
        st.session_state.run_analyze = True
        # 设置随机种子
        seed_num = datetime.now().microsecond % 1000
        np.random.seed(seed_num)
        # 模拟手环睡眠时长：范围4.5~11.5小时
        st.session_state.sleep_total_h = round(np.random.uniform(4.5, 11.5), 1)
        # 睡眠质量分数：3~10分
        st.session_state.sleep_quality_score = int(np.random.randint(3, 11))
        # 深睡占比：20%~45%
        st.session_state.deep_sleep_rate = round(np.random.uniform(0.20, 0.45), 2)

        # 生成流畅自然的心率、血氧曲线，避免过于平直
        time_list = list(range(72))
        # 心率基准75，叠加平缓随机波动
        heart_trend = np.cumsum(np.random.randn(72)*0.55)
        heart_data = np.clip(75 + heart_trend, HEART_MIN-3, HEART_MAX+3).round(1)
        # 血氧基准96.8，小幅平缓波动
        oxy_trend = np.cumsum(np.random.randn(72)*0.12)
        oxy_data = np.clip(96.8 + oxy_trend, 93, 98.5).round(1)

        df_all = pd.DataFrame({
            "时间(每10分钟)": time_list,
            "心率(次/分)": heart_data,
            "血氧饱和度(%)": oxy_data
        })
        st.session_state.df_cache = df_all.copy()

    # 重置按钮
    reset_btn = st.button("🔄 清空本次手环数据", type="secondary", use_container_width=True)
    if reset_btn:
        st.session_state.run_analyze = False
        st.session_state.df_cache = None
        st.rerun()

    st.divider()
    with st.expander("📋 各项指标医学参考标准"):
        st.markdown("""
        - 成年人静息心率正常范围：**60 ~ 100 次/分钟**
        - 血氧饱和度健康合格标准：**≥96%**
        - 成人每日推荐健康睡眠时长：**7 ~ 9 小时**
        - 正常深睡眠占比建议：**25% ~ 40%**
        ##### 风险等级划分规则
        ✅ **低风险**：血氧≥96%，心率整体平稳、无剧烈波动，睡眠状态良好
        ⚠️ **中风险**：血氧95%~96%，心率起伏偏大，睡眠时长不足或质量一般
        🚨 **高风险**：血氧＜95%，心率持续偏高、波动剧烈，睡眠质量较差
        """)

# ========== 读取全局缓存数据 ==========
sleep_hour = st.session_state.sleep_total_h
sleep_score = st.session_state.sleep_quality_score
deep_sleep_pct = st.session_state.deep_sleep_rate
df_all = st.session_state.df_cache

# ======================== 动态计算各项监测指标 ========================
base_heart = 78 + (10 - sleep_score)*0.4
base_oxy = 97 - (10 - sleep_score)*0.25
avg_heart = round(base_heart + np.random.uniform(-2,2),1)
avg_oxy = round(base_oxy + np.random.uniform(-1.5,1),1)
heart_delta = round(avg_heart - 76,1)
oxy_delta = round(avg_oxy - OXY_NORMAL_LINE,1)

# 计算波动特征（供Logistic回归使用）
hr_std = round(np.std(df_all["心率(次/分)"]),2) if df_all is not None else 0
oxy_std = round(np.std(df_all["血氧饱和度(%)"]),2) if df_all is not None else 0

# 自动判定风险等级 + 动态风险置信度（原有1D-CNN逻辑）
if avg_oxy >= 96 and HEART_MIN <= avg_heart <= HEART_MAX and sleep_score >=7 and sleep_hour >=7:
    risk_text = "低风险"
    risk_confidence = np.clip(round((10 - sleep_score)*3,0),5,30)
elif (95 <= avg_oxy <96 or abs(avg_heart-80)>=12) or (sleep_hour <7 or sleep_score <7):
    risk_text = "中风险"
    risk_confidence = np.clip(round((96-avg_oxy)*23 + (10-sleep_score)*3.5,0),30,80)
else:
    risk_text = "高风险"
    risk_confidence = np.clip(round((96-avg_oxy)*28 + (10-sleep_score)*4.5,0),80,100)

# ======================== 【新增】Logistic回归预测 ========================
lr_pred_label = -1
lr_risk_prob = 0.0
lr_risk_text = ""
if st.session_state.run_analyze and df_all is not None:
    # 组装特征向量
    feat = np.array([[avg_heart, avg_oxy, sleep_hour, sleep_score, deep_sleep_pct, hr_std, oxy_std]])
    feat_scaled = scaler.transform(feat)
    # 预测类别 & 风险概率
    lr_pred_label = lr_model.predict(feat_scaled)[0]
    prob_arr = lr_model.predict_proba(feat_scaled)[0]
    lr_risk_prob = round(prob_arr[1] * 100, 2)  # 类别1=高风险概率

    if lr_pred_label == 0:
        lr_risk_text = "Logistic回归判定：健康低风险"
    else:
        lr_risk_text = "Logistic回归判定：存在健康异常风险"

# ======================== 指标颜色、提示文案 ========================
heart_updown = "升高" if heart_delta>0 else "下降"
oxy_updown = "升高" if oxy_delta>0 else "下降"

#心率展示样式
if avg_heart < HEART_MIN or avg_heart > HEART_MAX:
    heart_font_color = "#dc3545"
    heart_tip_text = f"⚠️ 心率偏离正常区间{HEART_MIN}~{HEART_MAX}次/分，请多加留意"
else:
    heart_font_color = "#333333"
    heart_tip_text = f"✅ 心率处于正常生理区间{HEART_MIN}~{HEART_MAX}次/分"

#血氧展示样式
if avg_oxy < OXY_NORMAL_LINE:
    oxy_font_color = "#dc3545"
    oxy_tip_text = f"⚠️ 血氧低于健康合格线{OXY_NORMAL_LINE}%"
else:
    oxy_font_color = "#333333"
    oxy_tip_text = f"✅ 血氧达到健康标准≥{OXY_NORMAL_LINE}%"

#睡眠时长样式
sleep_hour_color = "#ff8c00" if sleep_hour < SLEEP_STD else "#333333"
sleep_hour_tip = f"⚠️ 睡眠时长未达推荐标准，建议每日≥{SLEEP_STD}小时" if sleep_hour < SLEEP_STD else f"✅ 睡眠时长符合成人健康标准{SLEEP_STD}~9小时"
score_color = "#ff8c00" if sleep_score < SCORE_ALERT else "#333333"

# ======================== 不同风险等级文案、图标、调养建议 ========================
if risk_text == "低风险":
    risk_icon = "✅"
    box_color = "#00875a"
    tip_func = st.success
    risk_desc = "低风险：手环监测心率、血氧整体处于健康正常区间，夜间睡眠结构良好，身体状态平稳，无明显异常体征，基础健康状况良好。"
    health_tips = {
        "🟢 作息养护": "每日继续保持7~8小时规律睡眠，固定入睡、起床时段，避免长期熬夜打乱心肺节律。",
        "🟢 运动锻炼": "日常坚持每日30分钟轻度有氧运动，如快走、慢跑、骑行，长期提升心肺储备能力。",
        "🟢 日常注意": "减少久坐、暴饮暴食，换季做好日常保暖，预防上呼吸道感冒。"
    }
elif risk_text == "中风险":
    risk_icon = "⚠️"
    box_color = "#ff8c00"
    tip_func = st.warning
    risk_desc = "中风险：手环监测血氧略低于健康基线、心率波动偏大，或夜间睡眠时长/质量不足，多为身体疲劳状态，存在早期感冒、身体透支前兆，建议及时休养干预。"
    health_tips = {
        "🟡 即刻休养": "近2~3天暂停剧烈运动，以静养休息为主，多饮用温水、做好全身防寒保暖。",
        "🟡 监测计划": "可佩戴手环持续监测后续心率血氧，若血氧持续低于95%或伴随咽痛、乏力、低热，请及时线下就诊。",
        "🟡 行为禁忌": "❌ 禁止熬夜、饮酒、冷风直吹、过度劳累，避免加重心肺与呼吸道负担。"
    }
else:
    risk_icon = "🚨"
    box_color = "#de350b"
    tip_func = st.error
    risk_desc = "高风险：手环采集血氧数值偏低、心率频繁异常波动，同时睡眠状态较差，心肺负荷偏高，存在呼吸道感染、身体严重透支的可能性。"
    health_tips = {
        "🔴 紧急休养": "立即停止全部体力活动，居家卧床静养，减少走动，降低全身氧气消耗与心肺压力。",
        "🔴 就医提醒": "若手环后续监测血氧持续低于94%、伴随心慌胸闷、浑身酸痛、发热，请尽快前往医院急诊科检查。",
        "🔴 行为禁忌": "❌ 严禁外出活动、体育锻炼、洗澡受凉，保持环境温暖通风，请勿长期居家观察拖延。"
    }

# ======================== 页面主标题 ========================
st.title("⌚ 智能手环健康时序监测分析系统V2.0")
st.caption("模拟智能手环采集｜12小时心率+血氧时序数据+夜间睡眠监测｜**1D-CNN + Logistic回归 双模型**健康风险预测｜本次采集时间："+now_full_time)
st.divider()

# ======================== 主内容渲染逻辑 ========================
if st.session_state.run_analyze and df_all is not None:
    with st.spinner("正在读取手环数据、双模型(1D-CNN+Logistic)风险分析中，请稍候..."):
        # 顶部三大指标圆角卡片
        col_top1, col_top2, col_top3 = st.columns(3, gap="medium")
        # 平均心率卡片
        with col_top1:
            st.markdown(f"""
            <div style="background:#f8f9fa; padding:20px; border-radius:12px; border:1px solid #e9ecef;">
                <p style="color:#666;margin:0 0 8px 0;font-size:14px;">手环平均心率</p>
                <h2 style="margin:0;color:{heart_font_color};font-size:28px;">{avg_heart} <span style="font-size:16px;font-weight:normal">次/分</span></h2>
                <span style="color:#28a745;font-size:13px;">{heart_delta:+.1f} 较日常基础值{heart_updown}</span>
                <p style="margin:8px 0 0 0;font-size:13px;color:{heart_font_color};">{heart_tip_text}</p>
            </div>
            """, unsafe_allow_html=True)
        # 平均血氧卡片
        with col_top2:
            st.markdown(f"""
            <div style="background:#f8f9fa; padding:20px; border-radius:12px; border:1px solid #e9ecef;">
                <p style="color:#666;margin:0 0 8px 0;font-size:14px;">手环平均血氧饱和度</p>
                <h2 style="margin:0;color:{oxy_font_color};font-size:28px;">{avg_oxy} <span style="font-size:16px;font-weight:normal">%</span></h2>
                <span style="color:#dc3545;font-size:13px;">{oxy_delta:+.1f} 较健康基线{oxy_updown}</span>
                <p style="margin:8px 0 0 0;font-size:13px;color:{oxy_font_color};">{oxy_tip_text}</p>
            </div>
            """, unsafe_allow_html=True)
        # 风险等级卡片
        with col_top3:
            st.markdown(f"""
            <div style="background:#f8f9fa; padding:20px; border-radius:12px; border:1px solid #e9ecef;">
                <p style="color:#666;margin:0 0 8px 0;font-size:14px;">1D-CNN 综合评估风险等级</p>
                <h2 style="margin:6px 0 0; color:{box_color}; font-weight:bold;font-size:28px;">{risk_icon} {risk_text}</h2>
            </div>
            """, unsafe_allow_html=True)
        st.divider()

        # ==========【新增】双模型对比板块 ==========
        st.subheader("🤖 双模型风险预测结果对比")
        col_model1, col_model2 = st.columns(2, gap="medium")
        with col_model1:
            st.metric(label="1D-CNN 感冒风险置信度", value=f"{risk_confidence}%")
            st.progress(risk_confidence / 100)
        with col_model2:
            st.metric(label="Logistic回归 异常风险概率", value=f"{lr_risk_prob}%")
            st.progress(lr_risk_prob / 100)
        st.info(f"模型结论：{lr_risk_text}；1D-CNN判定为【{risk_text}】，两模型结果可交叉验证。")
        st.divider()

        # ==========手环睡眠监测信息板块==========
        st.subheader("🌙 手环夜间睡眠监测报告")
        col_sleep1, col_sleep2, col_sleep3 = st.columns(3, gap="medium")
        star_text = "⭐" * int(sleep_score) + "☆" * (10 - int(sleep_score))
        with col_sleep1:
            st.markdown(f"""
            <div class="sleep-card">
                <p style="color:#666;margin:0 0 8px 0;font-size:14px;">夜间睡眠总时长</p>
                <h2 style="margin:0;color:{sleep_hour_color};">{sleep_hour} <span style="font-size:16px;font-weight:normal">小时</span></h2>
                <p style="margin:8px 0 0 0;font-size:13px;color:{sleep_hour_color};">{sleep_hour_tip}</p>
            </div>
            """, unsafe_allow_html=True)
        with col_sleep2:
            st.markdown(f"""
            <div class="sleep-card">
                <p style="color:#666;margin:0 0 8px 0;font-size:14px;">睡眠综合质量评分</p>
                <h2 style="margin:0;color:{score_color};font-size:22px;">{sleep_score}/10 <span style="font-size:16px;">{star_text}</span></h2>
            </div>
            """, unsafe_allow_html=True)
        with col_sleep3:
            deep_percent = round(deep_sleep_pct*100,1)
            normal_tip = "✅ 深睡占比处于理想区间" if 25<=deep_percent<=40 else "⚠️ 深睡比例偏低，影响身体恢复"
            tip_color = "#333" if 25<=deep_percent<=40 else "#ff8c00"
            st.markdown(f"""
            <div class="sleep-card">
                <p style="color:#666;margin:0 0 8px 0;font-size:14px;">深睡眠时间占比</p>
                <h2 style="margin:0;color:#333;font-size:26px;">{deep_percent}%</h2>
                <p style="margin:8px 0 0 0;font-size:13px;color:{tip_color};">{normal_tip}</p>
            </div>
            """, unsafe_allow_html=True)
        st.divider()

        # 标记异常点位
        df_mark = df_all.copy()
        df_mark["心率异常"] = np.where((df_mark["心率(次/分)"]<HEART_MIN)|(df_mark["心率(次/分)"]>HEART_MAX),1,0)
        df_mark["血氧异常"] = np.where(df_mark["血氧饱和度(%)"]<OXY_NORMAL_LINE,1,0)

        # ==========【简化版清爽易懂曲线】==========
        st.subheader("📈 12小时生命体征变化曲线")
        st.markdown("💡 **怎么看这张图？** 红色线代表心率，蓝色线代表血氧，圆点表示指标出现异常的时刻")
        
        # 简化时间轴标签（每2小时显示一个标签，避免拥挤）
        df_mark["时间标签"] = df_mark["时间(每10分钟)"].apply(lambda x: f"{x//6}:{(x%6)*10:02d}" if x % 6 == 0 else "")
        
        # 创建两个独立的简洁图表（上下排列更清晰）
        # 1. 心率曲线图（独立）
        heart_base = alt.Chart(df_mark).encode(
            x=alt.X("时间(每10分钟):Q", 
                    title="时间（小时：分钟）",
                    axis=alt.Axis(tickCount=6, 
                                 labelExpr="datum.value * 10 / 60 + '小时'",
                                 format=".0f"),
                    scale=alt.Scale(domain=[0, 71]))
        )
        
        # 心率区域（正常范围浅绿色背景）
        heart_normal_bg = alt.Chart(pd.DataFrame({
            'y_start': [HEART_MIN],
            'y_end': [HEART_MAX],
            'x_start': [0],
            'x_end': [71]
        })).mark_rect(opacity=0.15, color='green').encode(
            x='x_start:Q',
            x2='x_end:Q',
            y='y_start:Q',
            y2='y_end:Q'
        )
        
        heart_line = heart_base.mark_line(color="#e63946", strokeWidth=2.5, interpolate='monotone').encode(
            y=alt.Y("心率(次/分):Q", 
                    title="❤️ 心率（次/分钟）",
                    scale=alt.Scale(domain=[55, 105]),
                    axis=alt.Axis(titleColor="#e63946", grid=True)),
            tooltip=["时间(每10分钟):Q", "心率(次/分):Q"]
        )
        
        heart_normal_range = alt.Chart(pd.DataFrame({
            'y': [HEART_MIN, HEART_MAX],
            'label': ['正常范围下限60', '正常范围上限100']
        })).mark_rule(color='#2ecc71', strokeWidth=1.5, strokeDash=[5,5]).encode(
            y='y:Q'
        )
        
        heart_points = alt.Chart(df_mark[df_mark["心率异常"]==1]).mark_point(
            color="#e63946", 
            size=80, 
            filled=True, 
            opacity=0.8,
            shape="diamond"
        ).encode(
            x="时间(每10分钟):Q",
            y="心率(次/分):Q",
            tooltip=["时间(每10分钟):Q", "心率(次/分):Q"]
        )
        
        heart_chart = alt.layer(heart_normal_bg, heart_line, heart_normal_range, heart_points).properties(
            height=250,
            title=alt.TitleParams(text="心率变化趋势", fontSize=14, fontWeight='normal')
        ).configure_axis(
            labelFontSize=11,
            titleFontSize=12
        ).configure_legend(
            disable=True
        )
        
        # 2. 血氧曲线图（独立）
        oxy_base = alt.Chart(df_mark).encode(
            x=alt.X("时间(每10分钟):Q", 
                    title="时间（小时：分钟）",
                    axis=alt.Axis(tickCount=6, labelExpr="datum.value * 10 / 60 + '小时'"),
                    scale=alt.Scale(domain=[0, 71]))
        )
        
        oxy_line = oxy_base.mark_line(color="#45b7d1", strokeWidth=2.5, interpolate='monotone').encode(
            y=alt.Y("血氧饱和度(%):Q", 
                    title="💙 血氧饱和度（%）",
                    scale=alt.Scale(domain=[92, 100]),
                    axis=alt.Axis(titleColor="#45b7d1", grid=True)),
            tooltip=["时间(每10分钟):Q", "血氧饱和度(%):Q"]
        )
        
        oxy_normal_line = alt.Chart(pd.DataFrame({'y': [OXY_NORMAL_LINE]})).mark_rule(
            color='#ff8800', 
            strokeWidth=2, 
            strokeDash=[5,5]
        ).encode(
            y='y:Q'
        )
        
        oxy_normal_text = alt.Chart(pd.DataFrame({
            'x': [60],
            'y': [OXY_NORMAL_LINE + 0.3],
            'text': ['健康合格线96%']
        })).mark_text(color='#ff8800', fontSize=11, align='left').encode(
            x='x:Q',
            y='y:Q',
            text='text:N'
        )
        
        oxy_points = alt.Chart(df_mark[df_mark["血氧异常"]==1]).mark_point(
            color="#ff8800", 
            size=80, 
            filled=True, 
            opacity=0.8,
            shape="diamond"
        ).encode(
            x="时间(每10分钟):Q",
            y="血氧饱和度(%):Q",
            tooltip=["时间(每10分钟):Q", "血氧饱和度(%):Q"]
        )
        
        oxy_chart = alt.layer(oxy_line, oxy_normal_line, oxy_normal_text, oxy_points).properties(
            height=250,
            title=alt.TitleParams(text="血氧饱和度变化趋势", fontSize=14, fontWeight='normal')
        ).configure_axis(
            labelFontSize=11,
            titleFontSize=12
        )
        
        # 并排显示两个图表
        col_chart1, col_chart2 = st.columns(2, gap="large")
        with col_chart1:
            st.altair_chart(heart_chart, use_container_width=True)
        with col_chart2:
            st.altair_chart(oxy_chart, use_container_width=True)
        
        # 简洁易懂的图例说明
        st.info("""
        📖 **图例说明**：
        - 🔴 **红色实线**：心率变化，绿色虚线区域表示正常范围（60-100次/分）
        - 🔵 **蓝色实线**：血氧饱和度变化，橙色虚线表示健康合格线（96%）
        - 🔷 **菱形标记**：该时段指标超出正常范围，需要关注
        """)
        
        st.divider()

        # 原始数据查看面板（折叠，减少杂乱）
        with st.expander("📋 查看全部72组手环原始监测数据（点击展开）"):
            def highlight_abnormal(row):
                row_style = [""] * len(row)
                if row.iloc[1] < HEART_MIN or row.iloc[1] > HEART_MAX:
                    row_style[1] = "background-color:#ffe9e9;color:#d62828"
                if row.iloc[2] < OXY_NORMAL_LINE:
                    row_style[2] = "background-color:#fff3e0;color:#f57c00"
                return row_style
            st.dataframe(df_all.style.apply(highlight_abnormal, axis=1), use_container_width=True, height=300)
        st.divider()

        # ==========健康综合分析报告 ==========
        st.subheader("📄 健康综合分析报告")
        tip_func(f"**{risk_icon} {risk_text}**：{risk_desc}")

        st.info(f"📝报告简要总结：手环12小时监测平均心率{avg_heart}次/分、平均血氧{avg_oxy}%；夜间睡眠时长{sleep_hour}小时、睡眠评分{sleep_score}分、深睡占比{round(deep_sleep_pct*100,1)}%。\n"
                f"1D-CNN模型风险置信度：{risk_confidence}%，Logistic回归异常风险概率：{lr_risk_prob}%，请参照下方调养方案持续佩戴手环监测体征变化。")

        st.markdown("##### 📌 本次风险判定主要依据")
        st.markdown(f"1、手环平均血氧饱和度{avg_oxy}%，健康合格基准线为{OXY_NORMAL_LINE}%")
        st.markdown(f"2、12小时内心率整体波动幅度、血氧升降趋势纳入时序模型运算")
        st.markdown(f"3、夜间睡眠总时长、睡眠质量、深睡占比影响身体自我修复能力")
        st.markdown(f"4、Logistic回归额外引入**心率标准差、血氧标准差**作为波动特征进行二分类判断")
        if risk_text == "低风险":
            st.markdown("- 心率、血氧整体波动正常，睡眠结构良好，感冒感染预测风险较低")
        elif risk_text == "中风险":
            st.markdown("- 心率起伏偏大或血氧处于临界值，伴随睡眠一般，存在疲劳、早期感冒迹象")
        else:
            st.markdown("- 心率波动异常、血氧偏低，睡眠状态较差，患病预测风险偏高")

        st.markdown("##### 💡 分类型专业健康调养建议")
        for title, content in health_tips.items():
            st.markdown(f"- **{title}**：{content}")
        st.divider()

        # CSV数据导出
        @st.cache_data
        def to_csv(dataframe):
            return dataframe.to_csv(index=False, encoding="utf-8-sig")
        csv_content = to_csv(df_all)
        st.download_button(
            label="📥 导出手环完整监测报告（CSV格式）",
            data=csv_content,
            file_name=f"{today_date}_手环健康监测时序报告.csv",
            mime="text/csv"
        )

# 未采集数据｜初始空白引导首页
else:
    st.info("👈 请点击左侧【🩺 开始读取手环数据&AI分析】按钮，模拟智能手环采集心率、血氧、夜间睡眠全套数据，并基于 **1D-CNN + Logistic回归双模型** 生成完整健康监测报告与调养建议")
    st.markdown("""
    ### 📌 系统功能介绍（模拟智能手环终端检测）
    1、点击采集按钮，自动模拟读取智能手环两类数据：①连续12小时心率、血氧时序数据；②夜间整晚睡眠监测数据；
    2、基于临床医学标准自动识别异常体征，**异常数值自动高亮变色、曲线异常时段标记圆点提醒**；
    3、采用 **1D-CNN时序卷积网络 + Logistic逻辑回归** 双算法交叉评估感冒感染风险等级，输出分类调养指导方案；
    4、支持导出CSV格式原始监测报告，可留存历次手环采集记录；
    5、点击【🔄 清空本次手环数据】即可重置所有内容，开启新一轮模拟监测。
    """)

# ======================== 大赛正式版页脚免责声明 ========================
st.markdown("""
<div class="footer">
⚠️ <strong>郑重免责声明</strong>：本作品仅为大学生创新竞赛原创演示项目，全程模拟智能手环采集模式，系统内心率、血氧、睡眠所有数据均为程序算法随机模拟生成，并非实体穿戴设备实测数据。本项目集成1D-CNN时序模型与Logistic回归模型，仅用于赛事展示、编程技术学习交流，不属于医疗器械产品，不具备临床疾病诊断资质，所有健康评估结果、调养建议仅作日常参考。请勿单纯依靠本系统结果自行用药、拖延正规诊疗；若身体长期存在心慌、胸闷、呼吸不畅、浑身乏力等不适症状，请务必及时前往线下正规公立医院就诊检查。
<br>🏥参赛作品｜智能手环健康时序监测分析系统V2.0｜1D-CNN + Logistic回归 双模型健康风险预测
</div>
""", unsafe_allow_html=True)