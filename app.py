"""
서울시 자치구별 상권 분석 대시보드
- 컨셉 1. 자치구별 상권 변화 비교 (지도 클릭 선택 + 시계열)
- 컨셉 2. 유동인구와 추정매출의 관계 (횡단면 회귀 + 잔차 + 개별 구 지수 추이)
- 컨셉 3. 시간대·요일별 상권 활동 패턴 비교

실행:  streamlit run app.py
데이터: data.csv (process_csv.py 산출) / 경계: seoul_gu.geojson (process_spatial.py 산출, WGS84)
      → 없으면 shp/seoul_gu.shp 를 GeoPandas로 읽음
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import t as t_dist
import streamlit as st

# ─────────────────────────────────────────────────────────────
# 경로 · 상수
# ─────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data.csv"
GEOJSON_PATH = BASE_DIR / "seoul_gu.geojson"          # 처리된 서울 경계 (WGS84, 경량화) — 기본
SHP_PATH = BASE_DIR / "shp" / "seoul_gu.shp"          # 원본 좌표계(EPSG:5179) SHP — GeoJSON 없을 때

# 색상 (밝은 미색 배경 + 따뜻한 톤)
BG = "#FBF6EC"
PANEL = "#FFFDF8"
GRID = "#EBE0CC"
TEXT = "#3B2F2A"
MUTED = "#8C7B6B"
BASE_FILL = "#EFE4D0"       # 지도 미선택 자치구
POS_COLOR = "#D1603D"       # 회귀선 위 / 양의 잔차
NEG_COLOR = "#5B8E7D"       # 회귀선 아래 / 음의 잔차
AVG_COLOR = "#7A6A5C"       # 전체 자치구 평균 (항상 표시)
AVG_NAME = "전체 자치구 평균"
FOOT_COLOR = "#E3A33B"      # 지수 그래프: 유동인구
SALES_COLOR = "#B8432F"     # 지수 그래프: 추정매출액
FONT = "Pretendard, 'Noto Sans KR', 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif"

GU_ORDER = [
    "종로구", "중구", "용산구", "성동구", "광진구", "동대문구", "중랑구", "성북구", "강북구",
    "도봉구", "노원구", "은평구", "서대문구", "마포구", "양천구", "강서구", "구로구", "금천구",
    "영등포구", "동작구", "관악구", "서초구", "강남구", "송파구", "강동구",
]
# 25개 자치구 고유색: 다채롭지만 따뜻한 쪽으로 기운 팔레트 (모든 차트에서 동일하게 사용)
WARM_PALETTE = [
    "#C8553D", "#E9A23B", "#6A994E", "#B56576", "#2F7F7A", "#E07A5F", "#8E4162", "#BC6C25",
    "#5B8E7D", "#D1495B", "#A68A2C", "#6D597A", "#F08A4B", "#7F5539", "#3E7CB1", "#C9A227",
    "#9C2F3E", "#81A35A", "#D98C8C", "#4F6D7A", "#DDA15E", "#606C38", "#E36588", "#9C6644",
    "#355070",
]
GU_COLOR = dict(zip(GU_ORDER, WARM_PALETTE))

TIME_SLOTS = [("00_06", "00–06시"), ("06_11", "06–11시"), ("11_14", "11–14시"),
              ("14_17", "14–17시"), ("17_21", "17–21시"), ("21_24", "21–24시")]
TIME_HOURS = np.array([6, 5, 3, 3, 4, 3])  # 시간대 구간 길이(시간) — 구간마다 달라 1시간당 환산에 사용
DAYS = ["월", "화", "수", "목", "금", "토", "일"]
TIME_UNIT_OPTS = ["1시간당", "구간 합계"]  # 첫 항목이 기본값

MAX_GU_C1 = 5  # 컨셉 1 최대 선택 자치구 수

MAP_H = 390  # 지도 높이 (너무 크면 위아래 빈 공간이 생김)

EOK = 1e8   # 억 원
MAN = 1e4   # 만 명


# ─────────────────────────────────────────────────────────────
# 페이지 설정 · 스타일
# ─────────────────────────────────────────────────────────────
st.set_page_config(page_title="서울시 자치구별 상권 분석 대시보드", page_icon="🏙️", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown(
    f"""
    <style>
    @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css');
    html, body, [class*="css"], .stApp {{ font-family: {FONT}; }}
    .stApp {{ background-color: {BG}; color: {TEXT}; }}
    /* 사이드바 제거 */
    [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"] {{ display: none; }}
    .stApp {{ overflow-x: hidden; }}
    .block-container, [data-testid="stMainBlockContainer"] {{
        padding-top: 0 !important; padding-left: 3rem !important; padding-right: 3rem !important;
        max-width: 1200px !important; margin: 0 auto;
    }}

    /* ── 히어로: 제목 + 반투명 둥근 호 + 개요 + 큰 질문 ── */
    .hero-wrap {{ min-height: 94vh; display: flex; flex-direction: column; }}
    .hero-band {{
        position: relative; overflow: hidden;
        width: 100vw; margin-left: calc(50% - 50vw);
        padding: 92px 24px 120px; text-align: center;
    }}
    .hero-arcs {{ position: absolute; inset: 0; width: 100%; height: 100%; z-index: 0; }}
    .hero-title {{ position: relative; z-index: 1; }}
    .hero-title {{
        margin: 0; font-size: clamp(2rem, 4.2vw, 3.1rem); font-weight: 800;
        letter-spacing: -0.035em; color: {TEXT}; line-height: 1.2;
    }}
    .hero-body {{
        flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: flex-start;
        padding: 40px 16px 24px; gap: 64px;   /* 호의 가장 낮은 지점 기준 위 여백 ≈ 개요↔질문 간격 */
    }}
    .hero-info {{
        display: flex; flex-wrap: wrap; justify-content: center; gap: 22px 64px; text-align: center;
    }}
    .info-item {{ min-width: 150px; }}
    .info-label {{
        font-size: 0.82rem; font-weight: 700; color: {POS_COLOR}; letter-spacing: 0.08em; margin-bottom: 6px;
    }}
    .info-value {{ font-size: 1.05rem; font-weight: 500; color: {TEXT}; line-height: 1.55; }}
    .hero-question {{ max-width: 860px; text-align: center; }}
    .hero-q-mark {{
        display: inline-flex; align-items: center; justify-content: center;
        width: 34px; height: 34px; border-radius: 50%; margin-bottom: 14px;
        border: 1.5px solid {POS_COLOR}; color: {POS_COLOR}; font-weight: 800; font-size: 0.95rem;
    }}
    .hero-q-text {{
        font-size: clamp(1.15rem, 1.8vw, 1.35rem); font-weight: 500; line-height: 1.8; color: {TEXT};
    }}
    .hero-q-text mark {{
        background: linear-gradient(transparent 58%, rgba(233, 162, 59, 0.35) 58%);
        color: inherit; font-weight: 700; padding: 0 2px;
    }}
    /* 작은 질문: 큰 질문(Q 원 + 형광펜)과 같은 양식, 한 단계 작게 */
    .sub-q {{ display: flex; align-items: center; justify-content: center; gap: 14px;
              max-width: 900px; margin: 1.4rem auto 1.8rem; }}
    .sub-q .hero-q-mark {{ flex: none; width: 36px; height: 36px; font-size: 0.85rem; margin: 0; }}
    .sub-q .hero-q-mark.filled {{ background: {POS_COLOR}; color: #FFFFFF; }}
    .sub-q-text {{ font-size: clamp(1.15rem, 1.8vw, 1.35rem); font-weight: 500; line-height: 1.6; color: {TEXT}; text-align: left; }}
    .sub-q-text mark {{
        background: linear-gradient(transparent 58%, rgba(233, 162, 59, 0.35) 58%);
        color: inherit; font-weight: 700; padding: 0 2px;
    }}
    .scroll-cue {{
        text-align: center; color: {MUTED}; font-size: 0.82rem; padding-bottom: 8px;
        animation: cue 1.8s ease-in-out infinite;
    }}
    @keyframes cue {{ 0%, 100% {{ transform: translateY(0); opacity: .55; }}
                      50% {{ transform: translateY(6px); opacity: 1; }} }}

    /* 그래프 도구 막대(확대·저장 아이콘) 숨김: 제목을 가리지 않도록 */
    .modebar-container, .modebar {{ display: none !important; }}
    .watch-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 2px 18px; margin-top: 6px; }}
    .watch-grid div {{ font-size: 0.88rem; color: {TEXT}; line-height: 1.7; }}
    .watch-grid span {{ color: {MUTED}; font-size: 0.82rem; }}
    .rx-sig {{ font-size: 0.84rem; color: {MUTED}; margin: 4px 0 8px; }}

    /* 밑줄 탭: 탭 줄 전체 아래 얇은 바탕선 */
    [data-testid="stHorizontalBlock"]:has(.st-key-nav_c1) {{ border-bottom: 1px solid {GRID}; gap: 0 !important; }}

    /* ── 구역 연결 화살표 (넓은 쉐브론 띠) ── */
    .sec-arrow {{ position: relative; height: 110px; margin: 88px 0 52px; }}   /* 위아래 여백 넉넉히 */
    .sec-arrow svg {{ position: absolute; inset: 0; width: 100%; height: 100%; }}
    .sec-arrow-label {{
        position: absolute; left: 0; right: 0; top: 30px; text-align: center;
        font-size: 1.02rem; font-weight: 700; color: #8E3A26; letter-spacing: -0.01em;
    }}
    .sec-arrow-sub {{ display: block; font-size: 0.82rem; font-weight: 500; color: #A0614C; margin-top: 2px; }}

    /* ── 컨셉 선택 안내 ── */
    .nav-prompt {{ text-align: center; margin: 56px 0 16px; }}
    .nav-prompt-title {{ font-size: 1.25rem; font-weight: 750; color: {TEXT}; }}
    .nav-prompt-sub {{ font-size: 0.9rem; color: {MUTED}; }}

    /* ── 컨셉 소제목 ── */
    .section-title {{
        text-align: center; font-size: 1.75rem; font-weight: 750; color: {TEXT};
        letter-spacing: -0.02em; margin: 4.5rem 0 1.5rem;
    }}
    .tab-title {{
        text-align: center; font-size: 1.2rem; font-weight: 700; color: {TEXT};
        letter-spacing: -0.01em; margin: 0.3rem 0 0.6rem;
    }}
    .section-title::after {{
        content: ""; display: block; width: 44px; height: 3px; border-radius: 3px;
        background: {POS_COLOR}; margin: 12px auto 0; opacity: .7;
    }}
    [data-testid="stHeader"] {{ background: transparent; }}
    h1, h2, h3, h4 {{ color: {TEXT}; letter-spacing: -0.02em; }}
    .question {{
        background: {PANEL}; border-left: 5px solid {POS_COLOR}; border-radius: 8px;
        padding: 12px 22px; color: {TEXT}; font-size: 1.02rem;
        width: fit-content; max-width: 100%; margin: 4px auto 22px; text-align: center;
    }}
    .card-title {{ font-weight: 700; font-size: 1.05rem; margin: 6px 0 2px 0; color: {TEXT}; }}
    .card-sub {{ color: {MUTED}; font-size: 0.86rem; margin-bottom: 4px; }}
    .note {{ color: {MUTED}; font-size: 0.82rem; margin: -6px 0 10px 2px; }}
    .ov-sub {{ text-align: center; color: {MUTED}; font-size: 0.9rem; margin: -12px 0 18px; }}
    .summary {{ background: {PANEL}; border: 1px solid {GRID}; border-radius: 12px; padding: 12px 18px; margin: 10px 0 14px; }}
    .summary-title {{ font-weight: 700; color: {TEXT}; margin-bottom: 4px; }}
    .summary-title span {{ font-weight: 400; color: {MUTED}; font-size: 0.85rem; }}
    .summary ul {{ margin: 0; padding-left: 18px; }}
    .summary li {{ font-size: 0.92rem; line-height: 1.7; color: {TEXT}; }}
    .type-card {{ background: {PANEL}; border: 1px solid {GRID}; border-radius: 12px; padding: 14px 16px; height: 100%; }}
    .type-name {{ font-weight: 800; font-size: 1.05rem; }}
    .type-name span {{ font-weight: 500; font-size: 0.82rem; color: {MUTED}; margin-left: 6px; }}
    .type-gus {{ font-size: 0.9rem; color: {TEXT}; margin: 6px 0 8px; line-height: 1.5; }}
    .type-hint {{ font-size: 0.85rem; color: {MUTED}; line-height: 1.5; }}
    .rx-list {{ margin: 4px 0 0; padding-left: 16px; }}
    .rx-list li {{ font-size: 0.86rem; color: {TEXT}; line-height: 1.55; margin-bottom: 4px; }}
    .guide {{
        background: #F6EEDF; border-radius: 8px; padding: 10px 14px; font-size: 0.9rem; color: {TEXT};
    }}
    [data-testid="stMetric"] {{
        background: {PANEL}; border: 1px solid {GRID}; border-radius: 10px; padding: 10px 14px;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────
# 데이터 로드
# ─────────────────────────────────────────────────────────────
def yq_label(yq: int) -> str:
    y, q = divmod(int(yq), 10)
    return f"{y} {q}Q"


@st.cache_data
def load_geo():
    """경계 로드: 처리된 GeoJSON 우선, 없으면 SHP(GeoPandas). (geojson, 라벨 위치, 출처) 반환"""
    if GEOJSON_PATH.exists():
        with open(GEOJSON_PATH, encoding="utf-8") as f:
            geojson = json.load(f)
        source = "seoul_gu.geojson (원본 SHP → WGS84)"
    else:
        import geopandas as gpd
        gdf = gpd.read_file(SHP_PATH)
        if "SIG_KOR_NM" in gdf and not set(gdf["SIG_KOR_NM"]) & set(GU_ORDER):
            gdf = gpd.read_file(SHP_PATH, encoding="cp949")
        if "SIG_CD" in gdf:
            gdf = gdf[gdf["SIG_CD"].astype(str).str.startswith("11")]
        if gdf.crs is None:
            gdf = gdf.set_crs(5179)
        gdf = gdf.to_crs(4326)
        gdf["geometry"] = gdf.geometry.simplify(0.00005)
        geojson = json.loads(gdf[["SIG_CD", "SIG_KOR_NM", "geometry"]].to_json())
        source = "shp/seoul_gu.shp"

    # 라벨 위치: 가장 큰 외곽 링의 면적 중심
    centroids = {}
    for feat in geojson["features"]:
        g = feat["geometry"]
        rings = [g["coordinates"][0]] if g["type"] == "Polygon" else [p[0] for p in g["coordinates"]]
        best = None
        for ring in rings:
            r = np.asarray(ring)
            x, y = r[:, 0], r[:, 1]
            cross = x[:-1] * y[1:] - x[1:] * y[:-1]
            a = cross.sum() / 2
            if best is None or abs(a) > abs(best[0]):
                cx = ((x[:-1] + x[1:]) * cross).sum() / (6 * a)
                cy = ((y[:-1] + y[1:]) * cross).sum() / (6 * a)
                best = (a, cx, cy)
        centroids[feat["properties"]["SIG_KOR_NM"]] = (best[1], best[2])
    return geojson, centroids, source


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df = df.drop_duplicates(["년분기", "자치구명"])
    df["분기"] = df["년분기"].map(yq_label)
    df["순개업률"] = df["개업률"] - df["폐업률"]   # 개업률 − 폐업률 (%p)
    return df.sort_values(["년분기", "자치구명"]).reset_index(drop=True)


GEOJSON, CENTROIDS, GEO_SOURCE = load_geo()
DF = load_data()
QUARTERS = [int(q) for q in sorted(DF["년분기"].unique())]
QUARTER_LABELS = [yq_label(q) for q in QUARTERS]


# ─────────────────────────────────────────────────────────────
# 공통 헬퍼
# ─────────────────────────────────────────────────────────────
def style_fig(fig, title=None, height=360, xtitle=None, ytitle=None, legend=True):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=BG, plot_bgcolor=PANEL, height=height,
        font=dict(family=FONT, color=TEXT, size=13),
        title=dict(text=title, font=dict(size=16), x=0, xanchor="left") if title else None,
        margin=dict(l=10, r=10, t=70 if title else 30, b=10),
        legend=dict(orientation="h", yanchor="top", y=-0.24 if xtitle else -0.1, x=0,
                    bgcolor="rgba(0,0,0,0)", font=dict(size=12)),
        showlegend=legend,
        hoverlabel=dict(bgcolor=PANEL, bordercolor=GRID, font=dict(family=FONT, color=TEXT)),
    )
    fig.update_xaxes(title=xtitle, gridcolor=GRID, linecolor=GRID, zeroline=False, tickfont=dict(color=MUTED))
    fig.update_yaxes(title=ytitle, gridcolor=GRID, linecolor=GRID, zeroline=False, tickfont=dict(color=MUTED))
    return fig


def clicked_gu(event):
    """st.plotly_chart 선택 이벤트에서 자치구명을 꺼냄 (customdata → location → text → index 순)"""
    try:
        points = event["selection"]["points"]
    except (KeyError, TypeError):
        return None
    for p in points:
        for k in ("customdata", "location", "hovertext", "text"):
            v = p.get(k)
            if isinstance(v, (list, tuple)) and v:
                v = v[0]
            if isinstance(v, str):
                v = v.replace("<b>", "").replace("</b>", "")
                if v in GU_ORDER:
                    return v
        idx = p.get("point_index", p.get("point_number"))
        if p.get("curve_number", 0) == 0 and isinstance(idx, int) and idx < len(GU_ORDER):
            return GU_ORDER[idx]
    return None


LABEL_NUDGE = {  # 붙어 있는 구의 이름표 위치 미세 조정 (경도, 위도)
    "영등포구": (0.006, -0.006), "양천구": (-0.010, 0.004), "성동구": (-0.006, 0.004),
    "광진구": (0.010, -0.004), "중구": (0.002, 0.004), "동대문구": (0.004, 0.004),
    "서대문구": (-0.004, 0.006), "금천구": (-0.006, -0.004), "동작구": (-0.004, 0.004),
}


def map_label(g):
    """지도 이름표: 세 글자 이상이면 '구' 생략해 겹침을 줄임"""
    return g[:-1] if len(g) > 2 else g


def map_label_pos(g):
    lon, lat = CENTROIDS[g]
    dx, dy = LABEL_NUDGE.get(g, (0, 0))
    return lon + dx, lat + dy


def year_ticks(fig):
    """분기 축 눈금을 연도로 단순화 (세로로 선 글자 방지)"""
    years = sorted({q // 10 for q in QUARTERS})
    fig.update_xaxes(tickmode="array", tickvals=[f"{y} 1Q" for y in years],
                     ticktext=[str(y) for y in years], tickangle=0)


def sparse_labels(x, y, names, always=(), min_gap=0.075):
    """산점도 이름표: 다른 점과 충분히 떨어진 점과 지정한 구만 표시 (나머지는 마우스로 확인)"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    nx = (x - x.min()) / ((x.max() - x.min()) or 1)
    ny = (y - y.min()) / ((y.max() - y.min()) or 1)
    out = []
    for i, g in enumerate(names):
        d = np.hypot(nx - nx[i], ny - ny[i])
        d[i] = np.inf
        out.append(g if (g in always or d.min() > min_gap) else "")
    return out


def section_arrow(label, sub="", key="a"):
    """구역 사이를 잇는 넓은 쉐브론 띠 (위는 옅고 아래로 갈수록 진한 코랄 그라데이션)"""
    gid = f"secgrad_{key}"
    st.markdown(
        f'''<div class="sec-arrow">
          <svg viewBox="0 0 1000 104" preserveAspectRatio="none" aria-hidden="true">
            <defs><linearGradient id="{gid}" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0" stop-color="#E07A5F" stop-opacity="0.04"/>
              <stop offset="1" stop-color="#C8553D" stop-opacity="0.38"/>
            </linearGradient></defs>
            <path d="M0 0 H1000 V58 L500 104 L0 58 Z" fill="url(#{gid})"/>
          </svg>
          <div class="sec-arrow-label">{label}<span class="sec-arrow-sub">{sub}</span></div>
        </div>''',
        unsafe_allow_html=True,
    )


def sub_question(mark, html, filled=False):
    """작은 질문: Q 원을 문장 왼쪽에 두고 핵심 구절은 형광펜 (종합 질문은 채운 원)"""
    st.markdown(f'<div class="sub-q"><div class="hero-q-mark{" filled" if filled else ""}">{mark}</div>'
                f'<div class="sub-q-text">{html}</div></div>', unsafe_allow_html=True)


def section_title(text, top=None):
    style = f' style="margin-top:{top}"' if top else ""
    st.markdown(f'<div class="section-title"{style}>{text}</div>', unsafe_allow_html=True)


def tab_title(text):
    """선택한 탭의 제목 (구역 제목보다 작고 덜 강조)"""
    st.markdown(f'<div class="tab-title">{text}</div>', unsafe_allow_html=True)


def card(title, sub=None):
    st.markdown(f'<div class="card-title">{title}</div>' +
                (f'<div class="card-sub">{sub}</div>' if sub else ""), unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# 컨셉 1. 자치구별 상권 변화 비교
# ─────────────────────────────────────────────────────────────
def seoul_map(selected):
    n = len(GU_ORDER)
    scale = []
    for i, g in enumerate(GU_ORDER):  # 자치구마다 계단식 색 구간 → 선택 시 고유색, 미선택 시 미색
        c = GU_COLOR[g] if g in selected else BASE_FILL
        scale += [[i / n, c], [(i + 1) / n, c]]

    fig = go.Figure(go.Choropleth(
        geojson=GEOJSON, featureidkey="properties.SIG_KOR_NM",
        locations=GU_ORDER, z=[i + 0.5 for i in range(n)], zmin=0, zmax=n,
        colorscale=scale, showscale=False, customdata=GU_ORDER,
        marker_line_color=PANEL, marker_line_width=1.6,
        hovertemplate="<b>%{location}</b><br>클릭해서 선택 / 해제<extra></extra>",
    ))
    names = [g for g in GU_ORDER if g in CENTROIDS]
    fig.add_trace(go.Scattergeo(
        lon=[map_label_pos(g)[0] for g in names], lat=[map_label_pos(g)[1] for g in names],
        text=[f"<b>{map_label(g)}</b>" if g in selected else map_label(g) for g in names],
        mode="text", hoverinfo="skip", showlegend=False,
        textfont=dict(family=FONT, size=11, color=[("#FFFFFF" if g in selected else MUTED) for g in names]),
    ))
    fig.update_geos(fitbounds="locations", visible=False, bgcolor=BG, projection_type="mercator")
    fig.update_layout(height=MAP_H, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor=BG,
                      dragmode=False, font=dict(family=FONT))
    return fig


# ─────────────────────────────────────────────────────────────
# 컨셉 2. 유동인구와 매출의 관계
# ─────────────────────────────────────────────────────────────
@st.cache_data
def pooled_regression():
    """전체 기간 관측치(자치구 × 분기)를 하나로 묶은 단순 선형회귀 + 자치구별 잔차 요약"""
    d = DF[["년분기", "분기", "자치구명", "총유동인구", "총추정매출액"]].copy()
    d["x"] = d["총유동인구"] / MAN
    d["y"] = d["총추정매출액"] / EOK
    slope, intercept = np.polyfit(d["x"], d["y"], 1)
    d["pred"] = intercept + slope * d["x"]
    d["resid"] = d["y"] - d["pred"]
    r = float(np.corrcoef(d["x"], d["y"])[0, 1])
    r2 = float(1 - (d["resid"] ** 2).sum() / ((d["y"] - d["y"].mean()) ** 2).sum())
    by = (d.groupby("자치구명")["resid"].agg(mean="mean", min="min", max="max")
          .reset_index().sort_values("mean", ascending=False))

    # 기울기 유의확률
    # 같은 자치구가 여러 분기 반복 관측되므로 자치구별 군집 표준오차(CR1, 자유도 = 자치구 수 − 1)를 기본으로 사용
    X = np.column_stack([np.ones(len(d)), d["x"].to_numpy()])
    e = d["resid"].to_numpy()
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    groups = d["자치구명"].to_numpy()
    meat = np.zeros((k, k))
    for g in np.unique(groups):
        sg = X[groups == g].T @ e[groups == g]
        meat += np.outer(sg, sg)
    n_cl = len(np.unique(groups))
    v_cl = xtx_inv @ meat @ xtx_inv * (n_cl / (n_cl - 1)) * ((n - 1) / (n - k))
    se_cl = float(np.sqrt(v_cl[1, 1]))
    p_cl = float(2 * t_dist.sf(abs(slope / se_cl), n_cl - 1))
    # 참고: 관측치 독립을 가정한 일반 OLS
    se_ols = float(np.sqrt((e @ e) / (n - k) * xtx_inv[1, 1]))
    p_ols = float(2 * t_dist.sf(abs(slope / se_ols), n - k))
    test = dict(se_cl=se_cl, p_cl=p_cl, df_cl=n_cl - 1, se_ols=se_ols, p_ols=p_ols)
    return d, by, float(slope), float(intercept), r, r2, test


# ─────────────────────────────────────────────────────────────
# 컨셉 3. 시간대·요일 패턴
# ─────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────
# 정책 지표 (공통 계산)
# ─────────────────────────────────────────────────────────────
LATEST, PREV_Y = QUARTERS[-1], QUARTERS[-5]          # 최신 분기, 전년 동기
DIV_NEG, DIV_MID, DIV_POS = "#B8432F", "#F6EEE3", "#2F7F7A"
DIVERGING = [[0, DIV_NEG], [0.5, DIV_MID], [1, DIV_POS]]     # 악화(−) ↔ 개선(+)
HEAT = [[0, "#3E7C8C"], [0.5, "#FBF6EC"], [1, "#C8553D"]]   # 평균보다 낮음 ↔ 높음
TYPE_TH = 1.0  # 시간 유형 판정 기준 (%p/시간)
TYPE_COLOR = {"낮 집중형": "#E3A33B", "균형형": "#8C7B6B", "저녁·야간형": "#355070"}
TYPE_HINT = {
    "낮 집중형": "점심·업무시간 수요 중심 → 직장인 대상 상권 지원, 저녁·주말 공백 보완",
    "균형형": "특정 시간 쏠림이 적음 → 생활밀착 업종 유지·지원",
    "저녁·야간형": "저녁·야간 소비 중심 → 야간 보행 안전, 야간경제 프로그램",
}
QUAD_COLOR = {"핵심 상권형": "#E3A33B", "소비 전환 부족형": "#B8432F",
              "목적 소비형": "#2F7F7A", "생활 상권형": "#8C7B6B"}
VAR_C1 = ["순개업률", "점포 수", "추정매출액"]
C1_MODES = ["지수 (기준 분기 = 100)", "절대값", "면적 대비 (㎢당)"]
C2_PERIODS = [f"최근 1년 ({yq_label(PREV_Y)} → {yq_label(LATEST)})",
              f"전체 기간 ({yq_label(QUARTERS[0])} → {yq_label(LATEST)})"]
OV_IND = {  # 라벨: (컬럼, 단위, 표시형식, 설명)
    "순개업률 (최근 4분기 평균)": ("순개업률", "%p", "+.2f", "개업률 − 폐업률, 0보다 낮으면 폐업이 더 많음"),
    "추정매출액 전년 동기 대비": ("매출증감률", "%", "+.1f", f"{yq_label(LATEST)} ÷ {yq_label(PREV_Y)} − 1"),
    "점포 수 전년 동기 대비": ("점포증감률", "%", "+.1f", f"{yq_label(LATEST)} ÷ {yq_label(PREV_Y)} − 1"),
}


def fmt_eok(v):
    """억 원 단위 값을 읽기 쉬운 문자열로"""
    return f"{v / 1e4:+.2f}조 원" if abs(v) >= 1e4 else f"{v:+,.0f}억 원"


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def per_hour_share(q, measure):
    """해당 분기 자치구별 1시간당 구성비(%/시간)와 서울(25개 구 평균) 대비 편차"""
    d = DF[DF["년분기"] == q].set_index("자치구명").reindex(GU_ORDER)
    v = d[[f"시간대_{s}_{measure}" for s, _ in TIME_SLOTS]].to_numpy(float)
    ph = v / v.sum(axis=1, keepdims=True) * 100 / TIME_HOURS
    cols = [lab for _, lab in TIME_SLOTS]
    return (pd.DataFrame(ph, index=GU_ORDER, columns=cols),
            pd.DataFrame(ph - ph.mean(axis=0), index=GU_ORDER, columns=cols))


def day_share(q, measure):
    d = DF[DF["년분기"] == q].set_index("자치구명").reindex(GU_ORDER)
    v = d[[f"{x}요일_{measure}" for x in DAYS]].to_numpy(float)
    sh = v / v.sum(axis=1, keepdims=True) * 100
    return pd.DataFrame(sh - sh.mean(axis=0), index=GU_ORDER, columns=DAYS)


@st.cache_data
def time_types(q):
    """추정매출 1시간당 구성비의 서울 평균 대비 편차로 시간 유형 판정
    점수 = (11–14 + 14–17) − (17–21 + 21–24), +1%p 초과 낮 집중형 / −1%p 미만 저녁·야간형"""
    _, dev = per_hour_share(q, "추정매출액")
    score = dev.iloc[:, 2] + dev.iloc[:, 3] - dev.iloc[:, 4] - dev.iloc[:, 5]
    types = pd.Series(np.where(score > TYPE_TH, "낮 집중형",
                               np.where(score < -TYPE_TH, "저녁·야간형", "균형형")), index=GU_ORDER)
    return types, score


@st.cache_data
def seoul_kpi():
    t = DF.groupby("년분기")[["개업점포수", "폐업점포수", "점포수", "총추정매출액"]].sum()
    net = (t["개업점포수"] - t["폐업점포수"]) / t["점포수"] * 100
    return dict(net=float(net[LATEST]), net_prev=float(net[QUARTERS[-2]]),
                sales_yoy=float((t.loc[LATEST, "총추정매출액"] / t.loc[PREV_Y, "총추정매출액"] - 1) * 100),
                store_yoy=float((t.loc[LATEST, "점포수"] / t.loc[PREV_Y, "점포수"] - 1) * 100))


@st.cache_data
def gu_indicators():
    d = DF
    cur = d[d["년분기"] == LATEST].set_index("자치구명")
    prev = d[d["년분기"] == PREV_Y].set_index("자치구명")
    out = pd.DataFrame({
        "순개업률": d[d["년분기"].isin(QUARTERS[-4:])].groupby("자치구명")["순개업률"].mean(),
        "매출증감률": (cur["총추정매출액"] / prev["총추정매출액"] - 1) * 100,
        "점포증감률": (cur["점포수"] / prev["점포수"] - 1) * 100,
        "유동인구증감률": (cur["총유동인구"] / prev["총유동인구"] - 1) * 100,
    }).reindex(GU_ORDER)
    _, by, *_ = pooled_regression()
    out["매출격차"] = by.set_index("자치구명")["mean"].reindex(GU_ORDER)   # 억 원
    out["시간유형"] = time_types(LATEST)[0].reindex(GU_ORDER)
    out["사분면유형"] = quadrant()[0]["유형"].reindex(GU_ORDER)
    return out


@st.cache_data
def quadrant():
    """전체 기간 평균 유동인구·매출의 중앙값으로 4개 유형 분류"""
    m = DF.groupby("자치구명")[["총유동인구", "총추정매출액"]].mean().reindex(GU_ORDER)
    m["x"], m["y"] = m["총유동인구"] / MAN, m["총추정매출액"] / EOK
    mx, my = float(m["x"].median()), float(m["y"].median())
    m["유형"] = np.select([(m["x"] >= mx) & (m["y"] >= my), (m["x"] >= mx) & (m["y"] < my),
                         (m["x"] < mx) & (m["y"] >= my)],
                        ["핵심 상권형", "소비 전환 부족형", "목적 소비형"], "생활 상권형")
    return m, mx, my


def gu_summary(gus):
    """선택 자치구 요약 문장 (정책 판단용)"""
    ind = gu_indicators()
    avg = ind["순개업률"].mean()
    items = []
    for g in gus:
        r = ind.loc[g]
        comp = "평균보다 양호" if r["순개업률"] > avg else "평균보다 나쁨"
        items.append(
            f'<li><b style="color:{GU_COLOR[g]}">{g}</b> &nbsp;최근 4분기 순개업률 <b>{r["순개업률"]:+.2f}%p</b>'
            f' ({comp}) · 매출 전년 대비 <b>{r["매출증감률"]:+.1f}%</b> · 점포 <b>{r["점포증감률"]:+.1f}%</b>'
            f' · 유동인구 대비 매출 격차 <b>{fmt_eok(r["매출격차"])}</b>'
            f' · {r["사분면유형"]} · {r["시간유형"]}</li>')
    st.markdown(f'<div class="summary"><div class="summary-title">선택 자치구 요약 '
                f'<span>(25개 구 평균 순개업률 {avg:+.2f}%p · 기준 {yq_label(LATEST)})</span></div>'
                f'<ul>{"".join(items)}</ul></div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# 한눈에 보기 (요약 화면)
# ─────────────────────────────────────────────────────────────
def value_map(values, unit, fmt, center=0.0, cb_title=None):
    """center를 가운데 색으로 두는 발산형 지도 (0 기준 또는 25개 구 평균 기준)"""
    dev = values - center
    zmax = float(np.nanmax(np.abs(dev))) or 1.0
    fig = go.Figure(go.Choropleth(
        geojson=GEOJSON, featureidkey="properties.SIG_KOR_NM", locations=GU_ORDER, z=dev,
        zmin=-zmax, zmax=zmax, colorscale=DIVERGING, marker_line_color=PANEL, marker_line_width=1.4,
        customdata=values,
        colorbar=dict(title=dict(text=cb_title or unit, font=dict(color=MUTED), side="top"), orientation="h",
                      thickness=9, len=0.5, x=0.5, xanchor="center", y=-0.02, yanchor="top",
                      tickfont=dict(color=MUTED, size=10), outlinewidth=0),
        hovertemplate=f"<b>%{{location}}</b><br>%{{customdata:{fmt}}}{unit}<extra></extra>",
    ))
    names = [g for g in GU_ORDER if g in CENTROIDS]
    fig.add_trace(go.Scattergeo(
        lon=[map_label_pos(g)[0] for g in names], lat=[map_label_pos(g)[1] for g in names],
        text=[map_label(g) for g in names],
        mode="text", hoverinfo="skip", showlegend=False, textfont=dict(family=FONT, size=10, color=TEXT),
    ))
    fig.update_geos(fitbounds="locations", visible=False, bgcolor=BG, projection_type="mercator")
    fig.update_layout(height=MAP_H, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor=BG,
                      dragmode=False, font=dict(family=FONT))
    return fig


def ranking_bar(series, unit, fmt, title=None, height=470, center=0.0):
    s = series.sort_values()
    fig = go.Figure(go.Bar(
        x=s.values, y=s.index, orientation="h",
        marker=dict(color=[DIV_NEG if v < center else DIV_POS for v in s.values]),
        text=[format(v, fmt) for v in s.values], textposition="inside", insidetextanchor="start",
        textfont=dict(size=10, color="#FFFFFF"),
        hovertemplate=f"<b>%{{y}}</b>  %{{x:{fmt}}}{unit}<extra></extra>",
    ))
    fig.update_layout(uniformtext=dict(minsize=9, mode="hide"))
    fig.add_vline(x=0, line_color=MUTED, line_width=1)
    avg = float(series.mean())
    fig.add_vline(x=avg, line_color=AVG_COLOR, line_dash="dash", line_width=1.5,
                  annotation_text=f"25개 구 평균 {format(avg, fmt)}", annotation_font_color=AVG_COLOR,
                  annotation_position="top")
    style_fig(fig, title, height=height, legend=False, xtitle=unit)
    fig.update_yaxes(tickfont=dict(size=11, color=TEXT))
    fig.update_xaxes(zeroline=False)
    return fig


def overview():
    section_title("한눈에 보기")
    st.markdown(f'<div class="ov-sub">기준 시점 {yq_label(LATEST)} · 전년 동기({yq_label(PREV_Y)}) 대비</div>',
                unsafe_allow_html=True)
    k = seoul_kpi()
    _, c1, c2, c3, _ = st.columns([0.4, 3, 3, 3, 0.4])
    c1.metric("서울 전체 순개업률", f"{k['net']:+.2f}%p", delta=f"{k['net'] - k['net_prev']:+.2f}%p 직전 분기 대비",
              help="서울 전체 (개업 점포 − 폐업 점포) ÷ 전체 점포 × 100. 0보다 낮으면 폐업이 개업보다 많음")
    c2.metric("서울 전체 추정매출액", f"{k['sales_yoy']:+.1f}%", help="전년 동기 대비 증감률 (서울 합계)")
    c3.metric("서울 전체 점포 수", f"{k['store_yoy']:+.1f}%", help="전년 동기 대비 증감률 (서울 합계)")

    ind = gu_indicators()
    r1, r2 = st.columns([2.2, 1])
    label = r1.radio("지도·순위 지표", list(OV_IND), horizontal=True, key="ov_ind")
    basis = r2.radio("색 기준", ["0 기준", "25개 구 평균 기준"], horizontal=True, key="ov_basis",
                     help="0 기준: 증가/감소 그 자체 · 25개 구 평균 기준: 구끼리 상대적으로 나은지/못한지")
    col, unit, fmt, desc = OV_IND[label]
    vals = ind[col]
    center = float(vals.mean()) if basis.startswith("25") else 0.0
    color_note = ("붉을수록 25개 구 평균보다 나쁨, 푸를수록 좋음" if center
                  else "붉을수록 악화(0 미만), 푸를수록 개선")
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        card(f"자치구별 {label}", f"{desc} · {color_note}")
        st.plotly_chart(value_map(vals.to_numpy(), unit, fmt, center=center,
                                  cb_title=f"평균 대비 ({unit})" if center else unit), key="ov_map")
    with right:
        card("25개 자치구 순위", "아래로 갈수록 값이 낮음 · 점선은 25개 구 평균")
        st.plotly_chart(ranking_bar(vals, unit, fmt, center=center), key="ov_rank")
    out = ind.rename(columns={"순개업률": "순개업률_최근4분기평균(%p)", "매출증감률": "추정매출액_전년동기대비(%)",
                              "점포증감률": "점포수_전년동기대비(%)", "유동인구증감률": "유동인구_전년동기대비(%)",
                              "매출격차": "유동인구대비_매출격차(억원)", "시간유형": "시간유형", "사분면유형": "사분면유형"})
    a, b = st.columns([3, 1])
    with a:
        note(f"기준 {yq_label(LATEST)} · 지도·순위는 자치구별 값, 위 카드는 서울 합계 기준 · 추정매출은 실측이 아닌 추정치")
    with b:
        st.download_button("지표 표 내려받기 (CSV)", out.round(3).to_csv(index_label="자치구명").encode("utf-8-sig"),
                           file_name=f"seoul_gu_indicators_{LATEST}.csv", mime="text/csv", key="ov_dl")


# ─────────────────────────────────────────────────────────────
# ① 상권 위축 진단
# ─────────────────────────────────────────────────────────────
def line_chart(df, gus, col, title, ytitle, unit, div=1.0, per_area=False, fmt=",.0f", height=360,
               tozero=True, ref=None):
    fig = go.Figure()
    # 전체 자치구 평균: 분기마다 25개 자치구 값의 단순 평균 (선택과 무관하게 항상 표시)
    v = df[col] / div
    if per_area:
        v = v / df["면적_km2"]
    avg = df.assign(_v=v).groupby("년분기").agg(분기=("분기", "first"), v=("_v", "mean"))
    fig.add_trace(go.Scatter(
        x=avg["분기"], y=avg["v"], name=AVG_NAME, mode="lines",
        line=dict(color=AVG_COLOR, width=3, dash="dash"),
        hovertemplate=f"{AVG_NAME}  <b>%{{y:{fmt}}}</b> {unit}<extra></extra>",
    ))
    for g in gus:
        sub = df[df["자치구명"] == g]
        y = sub[col] / div
        if per_area:
            y = y / sub["면적_km2"]
        fig.add_trace(go.Scatter(
            x=sub["분기"], y=y, name=g, mode="lines+markers",
            line=dict(color=GU_COLOR[g], width=2.6), marker=dict(size=5),
            hovertemplate=f"{g}  <b>%{{y:{fmt}}}</b> {unit}<extra></extra>",
        ))
    style_fig(fig, title, height=height, xtitle="연도·분기", ytitle=f"{ytitle} ({unit})" if unit else ytitle)
    # 마우스 위치의 시점에 세로선 + 그 시점의 선택 자치구 수치를 한 상자에 표시
    fig.update_layout(hovermode="x unified")
    if tozero:
        fig.update_yaxes(rangemode="tozero")
    if ref is not None:  # 기준선 (순개업률 0, 지수 100)
        fig.add_hline(y=ref, line_color=TEXT, line_width=1.2, opacity=0.6)
    fig.update_xaxes(showspikes=True, spikemode="across", spikesnap="cursor",
                     spikecolor=MUTED, spikethickness=1, spikedash="dot")
    year_ticks(fig)
    return fig


def index_df(col, base):
    b = DF[DF["년분기"] == base].set_index("자치구명")[col]
    return DF.assign(_idx=DF[col] / DF["자치구명"].map(b) * 100)


def page_concept1():
    sub_question("Q1", "어느 자치구의 상권이 <mark>위축되고 있는가</mark>?")

    ss = st.session_state
    if "c1_toggle" in ss:  # 직전 지도 클릭 반영
        g = ss.pop("c1_toggle")
        sel = list(ss["c1_gus"])
        if g in sel:
            sel.remove(g)
        elif len(sel) >= MAX_GU_C1:
            ss["c1_msg"] = f"최대 {MAX_GU_C1}개까지 선택할 수 있어요. 다른 자치구를 먼저 해제한 뒤 {g}를 선택하세요."
        else:
            sel.append(g)
        ss["c1_gus"] = sel

    left, right = st.columns([1, 1.45], gap="large")
    with left:
        card("자치구 선택", f"지도에서 자치구를 클릭해 추가·해제하세요 (최대 {MAX_GU_C1}개)")
        event = st.plotly_chart(seoul_map(ss["c1_gus"]), key=f"c1_map_{ss['c1_map_v']}",
                                on_select="rerun", selection_mode="points")
        g = clicked_gu(event)
        if g:
            ss["c1_toggle"] = g
            ss["c1_map_v"] += 1
            st.rerun()
        if msg := ss.pop("c1_msg", None):
            st.warning(msg)
        if ss["c1_gus"]:
            st.button("선택 초기화", key="c1_reset", on_click=lambda: ss.update(c1_gus=[]))

    gus = ss["c1_gus"]
    with right:
        card("지표 선택", f"점선은 {AVG_NAME}(분기마다 25개 구 값의 단순 평균)으로 항상 표시됩니다")
        var = st.radio("지표", VAR_C1, horizontal=True, key="c1_var", label_visibility="collapsed")
        if not gus:
            st.caption(f"지금은 {AVG_NAME}만 표시 중입니다. 왼쪽 지도에서 자치구를 클릭해 비교해 보세요.")

        if var == "순개업률":
            fig = line_chart(DF, gus, "순개업률", "1-1. 순개업률 (개업률 − 폐업률)", "순개업률", "%p",
                             fmt="+.2f", height=430, tozero=False, ref=0)
            st.plotly_chart(fig, key="c1_net")
            note("0보다 아래면 그 분기에 폐업이 개업보다 많았다는 뜻입니다.")
        else:
            col = "점포수" if var == "점포 수" else "총추정매출액"
            num = "1-2" if var == "점포 수" else "1-3"
            m1, m2 = st.columns([2.2, 1])
            mode = m1.radio("표시 기준", C1_MODES, horizontal=True, key="c1_mode")
            if mode.startswith("지수"):
                base = m2.selectbox("기준 분기", QUARTERS, format_func=yq_label, key="c1_base")
                fig = line_chart(index_df(col, base), gus, "_idx", f"{num}. {var} 지수",
                                 f"지수 (기준 {yq_label(base)} = 100)", "", fmt=".1f", height=430,
                                 tozero=False, ref=100)
                st.plotly_chart(fig, key=f"c1_{col}_idx")
                note("지수는 기준 분기 대비 변화율입니다. 구 크기와 무관하게 늘었는지 줄었는지를 비교합니다. "
                     "2021년은 코로나 영향 시기라 기준으로 쓰면 이후 증가가 커 보일 수 있습니다.")
            else:
                per_area = mode.startswith("면적")
                if col == "점포수":
                    unit, div, f = ("개/㎢", 1, ",.1f") if per_area else ("개", 1, ",.0f")
                else:
                    unit, div, f = ("억 원/㎢", EOK, ",.1f") if per_area else ("억 원", EOK, ",.0f")
                title = f"{num}. {'면적당 ' if per_area else ''}{var}"
                fig = line_chart(DF, gus, col, title, f"{'면적당 ' if per_area else ''}{var}", unit,
                                 div=div, per_area=per_area, fmt=f, height=430)
                st.plotly_chart(fig, key=f"c1_{col}_{'area' if per_area else 'abs'}")

    if gus:
        gu_summary(gus)
    sel_df = DF[DF["자치구명"].isin(gus)] if gus else DF
    cols = ["년분기", "자치구명", "점포수", "개업률", "폐업률", "순개업률", "총유동인구", "총추정매출액", "면적_km2"]
    note(f"기준 {period_text()} · 추정매출은 실측이 아닌 추정치")
    st.download_button(f"{'선택 자치구' if gus else '전체 자치구'} 데이터 내려받기 (CSV)",
                       sel_df[cols].to_csv(index=False).encode("utf-8-sig"),
                       file_name="seoul_gu_selected.csv", mime="text/csv", key="c1_dl")


# ─────────────────────────────────────────────────────────────
# ② 소비 전환 신호
# ─────────────────────────────────────────────────────────────
def growth(base):
    cur = DF[DF["년분기"] == LATEST].set_index("자치구명")
    b = DF[DF["년분기"] == base].set_index("자치구명")
    return pd.DataFrame({"x": (cur["총유동인구"] / b["총유동인구"] - 1) * 100,
                         "y": (cur["총추정매출액"] / b["총추정매출액"] - 1) * 100}).reindex(GU_ORDER)


def page_concept2():
    sub_question("Q2", "사람은 오는데 <mark>소비로 이어지지 않는</mark> 자치구는 어디인가?")

    ss = st.session_state
    if "c2_click" in ss:  # 클릭 → 강조 토글 + 상세 그래프 자치구 동기화
        g = ss.pop("c2_click")
        ss["c2_focus"] = None if ss["c2_focus"] == g else g
        if ss["c2_focus"]:
            ss["c2_gu"] = g

    def handle(ev):
        if (g := clicked_gu(ev)) is not None:
            ss["c2_click"], ss["c2_v"] = g, ss["c2_v"] + 1
            st.rerun()

    focus = ss["c2_focus"]
    d, by, slope, intercept, r, r2, test = pooled_regression()
    m, mx, my = quadrant()
    n_q = d["년분기"].nunique()

    # 2-1 사분면
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        fig = go.Figure()
        xr = [m["x"].min() * 0.9, m["x"].max() * 1.05]
        yr = [0, m["y"].max() * 1.08]
        fig.add_shape(type="rect", x0=mx, x1=xr[1], y0=yr[0], y1=my, fillcolor="rgba(184,67,47,0.07)",
                      line_width=0, layer="below")
        fig.add_vline(x=mx, line_color=MUTED, line_dash="dot", line_width=1)
        fig.add_hline(y=my, line_color=MUTED, line_dash="dot", line_width=1)
        qlab = dict(zip(m.index, sparse_labels(m["x"], m["y"], m.index, always=(focus,) if focus else ())))
        for name, color in QUAD_COLOR.items():
            sub = m[m["유형"] == name]
            fig.add_trace(go.Scatter(
                x=sub["x"], y=sub["y"], mode="markers+text", name=name, text=[qlab[g] for g in sub.index],
                textposition="top center", textfont=dict(size=10, color=MUTED),
                marker=dict(size=[16 if g == focus else 11 for g in sub.index], color=color,
                            opacity=[1 if focus is None or g == focus else 0.35 for g in sub.index],
                            line=dict(color=[TEXT if g == focus else PANEL for g in sub.index],
                                      width=[2.5 if g == focus else 1 for g in sub.index])),
                customdata=np.column_stack([sub.index, sub["유형"]]),
                hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>평균 유동인구 %{x:,.0f}만 명"
                              "<br>평균 매출 %{y:,.0f}억 원<extra></extra>",
            ))
        for txt, xa, ya, xan, yan in [("핵심 상권형", 1, 1, "right", "top"), ("소비 전환 부족형", 1, 0, "right", "bottom"),
                                      ("목적 소비형", 0, 1, "left", "top"), ("생활 상권형", 0, 0, "left", "bottom")]:
            fig.add_annotation(x=xa, y=ya, xref="paper", yref="paper", text=f"<b>{txt}</b>", showarrow=False,
                               xanchor=xan, yanchor=yan, font=dict(size=11, color=QUAD_COLOR[txt]))
        style_fig(fig, "2-1. 유동인구 × 매출 사분면", height=470,
                  xtitle="분기 평균 유동인구 (만 명)", ytitle="분기 평균 추정매출액 (억 원)")
        fig.update_xaxes(range=xr)
        fig.update_yaxes(range=yr)
        handle(st.plotly_chart(fig, key=f"c2_quad_{ss['c2_v']}", on_select="rerun", selection_mode="points"))
        note(f"점선 = 25개 구 중앙값 · {period_text()} 평균 · 이름 없는 점은 마우스를 올리면 보임 · 붉은 영역이 <b>소비 전환 부족형</b>"
             f"({', '.join(m.index[m['유형'] == '소비 전환 부족형'])})")

    # 2-2 유동인구 대비 매출 격차
    with right:
        colors = [DIV_POS if v >= 0 else DIV_NEG for v in by["mean"]]   # 예측보다 높음 = 청록, 낮음 = 붉은색
        opac = [1.0 if (focus is None or g == focus) else 0.35 for g in by["자치구명"]]
        lines = [2.5 if g == focus else 0 for g in by["자치구명"]]
        fig = go.Figure(go.Bar(
            x=by["자치구명"], y=by["mean"],
            marker=dict(color=colors, opacity=opac, line=dict(color=TEXT, width=lines)),
            error_y=dict(type="data", symmetric=False, array=by["max"] - by["mean"],
                         arrayminus=by["mean"] - by["min"], color=MUTED, thickness=1.1, width=2.5),
            customdata=by[["자치구명", "mean", "min", "max"]].to_numpy(),
            hovertemplate="<b>%{customdata[0]}</b><br>평균 격차: %{customdata[1]:+,.0f}억 원"
                          "<br>분기별 범위: %{customdata[2]:+,.0f} ~ %{customdata[3]:+,.0f}억 원<extra></extra>",
        ))
        fig.add_hline(y=0, line_color=MUTED, line_width=1)
        style_fig(fig, "2-2. 유동인구 대비 매출 격차", height=470, legend=False,
                  ytitle="실제 매출 − 유동인구로 예측한 매출 (억 원)")
        fig.update_xaxes(tickangle=-50, tickfont=dict(size=11))
        handle(st.plotly_chart(fig, key=f"c2_resid_{ss['c2_v']}", on_select="rerun", selection_mode="points"))
        note(f"평균 회귀 잔차 · 청록 = 예측보다 높음, 붉은색 = 낮음 · 막대 = {n_q}개 분기 평균, 가는 선 = 분기별 최소~최대 · "
             "<b>우열이 아니라</b> 유동인구 외 요인(업무지구, 업종 구성 등)의 크기")

    st.divider()

    # 2-3 증감률 산점도 + 2-4 선택 구 지수
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        period = st.radio("비교 기간", C2_PERIODS, horizontal=True, key="c2_period")
        base = PREV_Y if period == C2_PERIODS[0] else QUARTERS[0]
        gr = growth(base)
        lo = float(min(gr["x"].min(), gr["y"].min())) - 2
        hi = float(max(gr["x"].max(), gr["y"].max())) + 2
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="유동인구와 같은 비율로 변한 선",
                                 line=dict(color=MUTED, dash="dash", width=1.2), hoverinfo="skip"))
        glab = sparse_labels(gr["x"], gr["y"], gr.index, always=(focus,) if focus else ())
        fig.add_trace(go.Scatter(
            x=gr["x"], y=gr["y"], mode="markers+text", text=glab, textposition="top center",
            textfont=dict(size=10, color=MUTED), showlegend=False,
            marker=dict(size=[16 if g == focus else 10 for g in gr.index],
                        color=[DIV_NEG if yy < xx else DIV_POS for xx, yy in zip(gr["x"], gr["y"])],
                        line=dict(color=[TEXT if g == focus else PANEL for g in gr.index],
                                  width=[2.5 if g == focus else 1 for g in gr.index])),
            customdata=gr.index.to_numpy(),
            hovertemplate="<b>%{customdata}</b><br>유동인구 %{x:+.1f}%<br>매출 %{y:+.1f}%<extra></extra>",
        ))
        fig.add_hline(y=0, line_color=GRID, line_width=1)
        fig.add_vline(x=0, line_color=GRID, line_width=1)
        fig.add_annotation(x=0.98, y=0.04, xref="paper", yref="paper", showarrow=False, xanchor="right",
                           text="붉은 점(대각선 아래) = 유동인구 변화에 비해 매출이 덜 늘거나 더 줄어듦",
                           font=dict(size=11, color=DIV_NEG))
        style_fig(fig, "2-3. 유동인구 증감률 × 매출 증감률", height=430,
                  xtitle="유동인구 증감률 (%)", ytitle="추정매출액 증감률 (%)")
        handle(st.plotly_chart(fig, key=f"c2_growth_{ss['c2_v']}", on_select="rerun", selection_mode="points"))

    with right:
        c1, c2 = st.columns(2)
        gu = c1.selectbox("자치구", GU_ORDER, key="c2_gu")
        base_q = c2.selectbox("기준 분기", QUARTERS, format_func=yq_label, key="c2_base")
        sub = DF[DF["자치구명"] == gu].set_index("년분기")
        fig = go.Figure()
        for col, name, color in [("총유동인구", "유동인구", FOOT_COLOR), ("총추정매출액", "추정매출액", SALES_COLOR)]:
            fig.add_trace(go.Scatter(
                x=sub["분기"], y=sub[col] / sub.loc[base_q, col] * 100, name=name, mode="lines+markers",
                line=dict(color=color, width=3), marker=dict(size=6),
                hovertemplate=f"{name}  <b>%{{y:.1f}}</b><extra></extra>",
            ))
        fig.add_hline(y=100, line_color=MUTED, line_dash="dot", line_width=1,
                      annotation_text=f"기준 {yq_label(base_q)} = 100", annotation_font_color=MUTED)
        style_fig(fig, f"2-4. {gu} 유동인구·매출 지수", height=376, xtitle="연도·분기",
                  ytitle="지수 (기준 분기 = 100)")
        year_ticks(fig)
        fig.update_layout(hovermode="x unified")
        st.plotly_chart(fig, key="c2_index")
    st.markdown('<div class="guide">점이나 막대를 클릭하면 세 그래프에서 해당 자치구가 강조되고 2-4 상세 그래프의 '
                '자치구로 설정됩니다. 다시 클릭하면 강조가 해제됩니다.</div>', unsafe_allow_html=True)
    if focus:
        gu_summary([focus])

    p = test["p_cl"]
    note(f"회귀분석({len(d):,}개 관측치 = 25개 구 × {n_q}개 분기): 상관계수 r {r:.3f} · 결정계수 R² {r2:.3f} · "
         f"기울기 {slope:.2f} · 자치구 군집 표준오차 기준 p = {p:.3f}"
         f"({'5% 수준 유의' if p < 0.05 else '5% 수준 유의하지 않음'}). 같은 구가 반복 관측되어 일반 OLS(p = {test['p_ols']:.1e})는 "
         "유의확률을 과소 추정합니다. 연관성일 뿐 인과관계가 아닙니다.")


# ─────────────────────────────────────────────────────────────
# ③ 상권 시간 유형
# ─────────────────────────────────────────────────────────────
def heatmap(z, row_labels, title, unit, height):
    zmax = float(np.abs(z.to_numpy()).max()) or 1.0
    fig = go.Figure(go.Heatmap(
        z=z.to_numpy(), x=list(z.columns), y=row_labels, colorscale=HEAT, zmin=-zmax, zmax=zmax,
        text=z.to_numpy(), texttemplate="%{text:+.1f}", textfont=dict(size=10),
        xgap=2, ygap=2, colorbar=dict(title=dict(text=unit, font=dict(color=MUTED)), thickness=10, len=0.5,
                                      tickfont=dict(color=MUTED, size=10), outlinewidth=0),
        hovertemplate="<b>%{y}</b> · %{x}<br>서울 평균 대비 %{z:+.2f}" + unit + "<extra></extra>",
    ))
    style_fig(fig, title, height=height, legend=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(size=11, color=TEXT))
    fig.update_xaxes(side="bottom", showgrid=False, tickfont=dict(size=11, color=TEXT))
    return fig


def page_concept3():
    sub_question("Q3", "자치구마다 상권이 <mark>활발한 시간과 요일</mark>은 어떻게 다른가?")

    c1, c2 = st.columns([1.4, 1])
    q = c1.select_slider("연도·분기", options=QUARTERS, format_func=yq_label, key="c3_q")
    measure = c2.radio("히트맵 지표", ["추정매출액", "유동인구"], horizontal=True, key="c3_measure")

    types, score = time_types(q)
    order = score.sort_values(ascending=False).index.tolist()          # 낮 집중 → 야간 순
    rows = [f"{g} · {types[g]}" for g in order]
    _, tdev = per_hour_share(q, measure)
    ddev = day_share(q, measure)
    h = 25 * 24 + 110

    a, b = st.columns([1.15, 1], gap="large")
    with a:
        st.plotly_chart(heatmap(tdev.loc[order], rows, f"3-1. 시간대별 1시간당 {measure} (서울 평균 대비)",
                                "%p/시간", h), key="c3_heat_t")
    with b:
        st.plotly_chart(heatmap(ddev.loc[order], rows, f"3-2. 요일별 {measure} 구성비 (서울 평균 대비)",
                                "%p", h), key="c3_heat_d")
    note(f"기준 {yq_label(q)} · 붉을수록 서울 평균보다 그 시간·요일에 더 몰림, 푸를수록 덜 몰림 · "
         "시간대는 구간 길이(6·5·3·3·4·3시간)로 나눈 1시간당 구성비 · 행 순서와 유형은 추정매출 기준")

    # 유형별 카드
    cols = st.columns(3, gap="medium")
    for col, t in zip(cols, ["낮 집중형", "균형형", "저녁·야간형"]):
        gl = [g for g in order if types[g] == t]
        col.markdown(
            f'<div class="type-card"><div class="type-name" style="color:{TYPE_COLOR[t]}">{t} '
            f'<span>{len(gl)}개 구</span></div><div class="type-gus">{", ".join(gl) or "-"}</div>'
            f'<div class="type-hint">{TYPE_HINT[t]}</div></div>', unsafe_allow_html=True)
    note(f"유형 기준: 추정매출 1시간당 구성비의 서울 평균 대비 편차로 (11–17시 합) − (17–24시 합)이 "
         f"+{TYPE_TH:.0f}%p 초과면 낮 집중형, −{TYPE_TH:.0f}%p 미만이면 저녁·야간형 · 정책 제안은 참고용 예시")



# ─────────────────────────────────────────────────────────────
# 종합 처방 (세 탭의 신호 결합 · 항상 표시)
# ─────────────────────────────────────────────────────────────
SIGNALS = [  # (컬럼, 이름, 판정 기준, 지원 방향 예시)
    ("위축", "상권 위축", "최근 4분기 순개업률이 25개 구 평균보다 낮음 (①)",
     "폐업 방지·경영 안정 지원 (경영 컨설팅, 임대료·금융 부담 완화)"),
    ("매출감소", "매출 감소", "추정매출액이 전년 동기보다 줄어듦 (①)",
     "소비 촉진 (지역 상품권, 상권 행사)"),
    ("전환부족", "소비 전환 부족", "유동인구 ≥ 중앙값, 매출 < 중앙값인 소비 전환 부족형 (②)",
     "유동인구를 소비로 잇는 환경 개선 (점포 구성, 보행 동선, 홍보)"),
]
SIGNAL_SHORT = {"위축": "폐업 방지·경영 안정 지원", "매출감소": "소비 촉진 (상품권·상권 행사)",
                "전환부족": "소비 전환 환경 개선 (점포 구성·동선·홍보)"}
TYPE_SHORT = {"낮 집중형": "점심·업무시간 상권 지원", "균형형": "생활밀착 업종 유지",
              "저녁·야간형": "야간경제·야간 보행 안전"}
SCORE_SCALE = [[0, "#F6EEE3"], [0.34, "#EDB89A"], [0.67, "#D1603D"], [1, "#8E2F22"]]


@st.cache_data
def prescription_table():
    ind = gu_indicators().copy()
    ind["위축"] = ind["순개업률"] < ind["순개업률"].mean()
    ind["매출감소"] = ind["매출증감률"] < 0
    ind["전환부족"] = ind["사분면유형"] == "소비 전환 부족형"
    ind["신호수"] = ind[["위축", "매출감소", "전환부족"]].sum(axis=1)
    ind["구분"] = np.select([ind["신호수"] >= 2, ind["신호수"] == 1], ["우선 검토", "관찰"], "유지")
    return ind.sort_values(["신호수", "순개업률"], ascending=[False, True])


def score_map(t):
    z = t.reindex(GU_ORDER)["신호수"].to_numpy()
    fig = go.Figure(go.Choropleth(
        geojson=GEOJSON, featureidkey="properties.SIG_KOR_NM", locations=GU_ORDER, z=z, zmin=0, zmax=3,
        colorscale=SCORE_SCALE, marker_line_color=PANEL, marker_line_width=1.4,
        colorbar=dict(title=dict(text="신호 수", font=dict(color=MUTED), side="top"), tickvals=[0, 1, 2, 3],
                      orientation="h", thickness=9, len=0.45, x=0.5, xanchor="center", y=-0.02, yanchor="top",
                      tickfont=dict(color=MUTED, size=10), outlinewidth=0),
        hovertemplate="<b>%{location}</b><br>신호 %{z}개<extra></extra>",
    ))
    names = [g for g in GU_ORDER if g in CENTROIDS]
    fig.add_trace(go.Scattergeo(
        lon=[map_label_pos(g)[0] for g in names], lat=[map_label_pos(g)[1] for g in names],
        text=[map_label(g) for g in names], mode="text", hoverinfo="skip", showlegend=False,
        textfont=dict(family=FONT, size=10, color=["#FFFFFF" if t.loc[g, "신호수"] >= 2 else TEXT for g in names]),
    ))
    fig.update_geos(fitbounds="locations", visible=False, bgcolor=BG, projection_type="mercator")
    fig.update_layout(height=MAP_H, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor=BG, dragmode=False,
                      font=dict(family=FONT))
    return fig


def signal_matrix(t):
    sub = t[t["신호수"] >= 1]
    cols = [name for _, name, _, _ in SIGNALS]
    fig = go.Figure()
    for (c, name, _, _) in SIGNALS:
        on = sub[c].to_numpy()
        fig.add_trace(go.Scatter(
            x=[name] * len(sub), y=sub.index, mode="markers", showlegend=False,
            marker=dict(size=[15 if v else 7 for v in on], color=[DIV_NEG if v else GRID for v in on],
                        line=dict(width=0)),
            hovertemplate="<b>%{y}</b> · " + name + "<extra></extra>",
        ))
    short = {"낮 집중형": "낮 집중", "균형형": "균형", "저녁·야간형": "저녁·야간"}
    fig.add_trace(go.Scatter(
        x=["시간 유형"] * len(sub), y=sub.index, mode="text", text=[short[v] for v in sub["시간유형"]],
        showlegend=False,
        textfont=dict(size=11, color=[TYPE_COLOR[v] for v in sub["시간유형"]]), hoverinfo="skip",
    ))
    style_fig(fig, None, height=max(300, 30 * len(sub) + 70), legend=False)
    fig.update_xaxes(side="top", showgrid=False, categoryorder="array", categoryarray=cols + ["시간 유형"],
                     tickfont=dict(size=12, color=TEXT))
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(size=12, color=TEXT))
    fig.update_xaxes(range=[-0.5, 3.75])
    fig.update_layout(margin=dict(l=10, r=30, t=40, b=10))
    return fig


def prescription():
    section_arrow("세 신호를 합친 종합 처방", "어느 탭을 보든 결론은 여기에서", key="rx")
    section_title("종합 처방", top="0.5rem")
    sub_question("Q", "세 가지 신호를 합치면, <mark>어느 구에 무엇을 먼저</mark> 해야 하는가?", filled=True)
    t = prescription_table()
    n = t["구분"].value_counts()
    _, c1, c2, c3, _ = st.columns([0.4, 3, 3, 3, 0.4])
    c1.metric("우선 검토", f"{n.get('우선 검토', 0)}개 구", help="신호 2개 이상")
    c2.metric("관찰", f"{n.get('관찰', 0)}개 구", help="신호 1개")
    c3.metric("유지", f"{n.get('유지', 0)}개 구", help="신호 없음")

    left, right = st.columns([1, 1.1], gap="large")
    with left:
        card("자치구별 신호 수", "진할수록 겹친 신호가 많음")
        st.plotly_chart(score_map(t), key="rx_map")
    with right:
        card("신호가 있는 자치구", "● 해당 신호 있음 · 신호 수 많은 순")
        st.plotly_chart(signal_matrix(t), key="rx_matrix")
    st.markdown('<div class="guide"><b>신호 기준</b><br>' + "<br>".join(
        f"· <b>{name}</b>: {rule}" for _, name, rule, _ in SIGNALS) + "</div>", unsafe_allow_html=True)

    card("우선 검토 자치구와 지원 방향", "신호와 시간 유형을 합친 지원 방향 예시")
    top = t[t["구분"] == "우선 검토"]
    cols = st.columns(max(len(top), 1), gap="medium")
    for col, (g, r) in zip(cols, top.iterrows()):
        sig_names = [name for c, name, _, _ in SIGNALS if r[c]]
        items = "".join(f"<li>{SIGNAL_SHORT[c]}</li>" for c, _, _, _ in SIGNALS if r[c])
        items += f"<li>{TYPE_SHORT[r['시간유형']]}</li>"
        col.markdown(
            f'<div class="type-card"><div class="type-name" style="color:{TEXT}">{g}'
            f'<span>신호 {int(r["신호수"])}개 · {r["시간유형"]}</span></div>'
            f'<div class="rx-sig">{" · ".join(sig_names)}</div>'
            f'<ul class="rx-list">{items}</ul></div>', unsafe_allow_html=True)

    watch = t[t["구분"] == "관찰"]
    if len(watch):
        cells = "".join(
            f'<div><b>{g}</b> <span>{", ".join(name for c, name, _, _ in SIGNALS if r[c])} · {r["시간유형"]}</span></div>'
            for g, r in watch.iterrows())
        st.markdown(f'<div class="summary"><div class="summary-title">관찰 대상 <span>(신호 1개)</span></div>'
                    f'<div class="watch-grid">{cells}</div></div>', unsafe_allow_html=True)

    a, b = st.columns([3, 1])
    with a:
        note(f"기준 {yq_label(LATEST)} · 신호 기준과 지원 방향은 정책 검토를 위한 참고용 예시이며, "
             "실제 지원 대상은 골목상권 단위 분석과 현장 확인이 필요합니다.")
    with b:
        out = t[["구분", "신호수", "위축", "매출감소", "전환부족", "시간유형", "순개업률", "매출증감률", "사분면유형"]]
        st.download_button("종합 처방 표 내려받기 (CSV)", out.round(3).to_csv(index_label="자치구명").encode("utf-8-sig"),
                           file_name=f"seoul_gu_prescription_{LATEST}.csv", mime="text/csv", key="rx_dl")


# ─────────────────────────────────────────────────────────────
# 사이드바 · 라우팅
# ─────────────────────────────────────────────────────────────
# 위젯 기본값 + 페이지 전환 시에도 선택값 유지 (Streamlit은 화면에 없는 위젯 상태를 지우므로 재할당)
DEFAULTS = {
    "ov_ind": list(OV_IND)[0], "ov_basis": "0 기준",
    "c1_gus": [], "c1_var": VAR_C1[0], "c1_mode": C1_MODES[0], "c1_base": QUARTERS[0], "c1_map_v": 0,
    "c2_gu": "강남구", "c2_base": QUARTERS[0], "c2_focus": None, "c2_v": 0, "c2_period": C2_PERIODS[0],
    "c3_q": QUARTERS[-1], "c3_measure": "추정매출액",
}
for _k, _v in DEFAULTS.items():
    st.session_state[_k] = st.session_state.get(_k, _v)

# 컨셉 전환 버튼: (key, 제목, 부제, 아이콘 SVG, 페이지 함수)
ICON_TREND = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>"
    "<rect x='2' y='2' width='60' height='60' rx='16' fill='#FBE1D3'/>"
    "<path d='M13 49H51' stroke='#C9A994' stroke-width='2.5' stroke-linecap='round'/>"
    "<polyline points='13,43 23,39 32,41 41,30 51,25' fill='none' stroke='#E9A23B' stroke-width='4'"
    " stroke-linecap='round' stroke-linejoin='round'/>"
    "<polyline points='13,37 23,30 32,33 41,20 51,14' fill='none' stroke='#C8553D' stroke-width='4'"
    " stroke-linecap='round' stroke-linejoin='round'/>"
    "<circle cx='51' cy='14' r='4.2' fill='#C8553D'/><circle cx='51' cy='25' r='4.2' fill='#E9A23B'/>"
    "</svg>"
)
ICON_RELATION = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>"
    "<rect x='2' y='2' width='60' height='60' rx='16' fill='#FDEBCB'/>"
    "<line x1='12' y1='49' x2='52' y2='15' stroke='#8C7B6B' stroke-width='3' stroke-dasharray='5 4'"
    " stroke-linecap='round'/>"
    "<circle cx='17' cy='38' r='4.6' fill='#D1603D'/><circle cx='24' cy='46' r='4.6' fill='#5B8E7D'/>"
    "<circle cx='30' cy='28' r='4.6' fill='#D1603D'/><circle cx='37' cy='38' r='4.6' fill='#5B8E7D'/>"
    "<circle cx='44' cy='19' r='4.6' fill='#D1603D'/><circle cx='49' cy='30' r='4.6' fill='#5B8E7D'/>"
    "</svg>"
)
ICON_PATTERN = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>"
    "<rect x='2' y='2' width='60' height='60' rx='16' fill='#E5EEDB'/>"
    "<rect x='12' y='40' width='7' height='10' rx='2' fill='#E9A23B'/>"
    "<rect x='21' y='35' width='7' height='15' rx='2' fill='#6A994E'/>"
    "<rect x='30' y='25' width='7' height='25' rx='2' fill='#C8553D'/>"
    "<rect x='39' y='31' width='7' height='19' rx='2' fill='#E9A23B'/>"
    "<rect x='48' y='21' width='7' height='29' rx='2' fill='#C8553D'/>"
    "<circle cx='20' cy='20' r='9' fill='#FFFDF8' stroke='#5B8E7D' stroke-width='3'/>"
    "<path d='M20 15V20L24 22' stroke='#5B8E7D' stroke-width='2.6' fill='none' stroke-linecap='round'"
    " stroke-linejoin='round'/>"
    "</svg>"
)
NAV = [
    ("c1", "① 상권 위축 진단", "순개업률 · 점포 수 · 매출 추이", ICON_TREND, page_concept1),
    ("c2", "② 소비 전환 신호", "사분면 · 매출 격차 · 증감률 비교", ICON_RELATION, page_concept2),
    ("c3", "③ 상권 시간 유형", "시간대·요일 히트맵 · 유형별 자치구", ICON_PATTERN, page_concept3),
]


def nav_css():
    from urllib.parse import quote
    css = []
    for key, _, sub, _icon, _ in NAV:
        sel = f".st-key-nav_{key}"
        css.append(f"""
        {sel}, {sel} .stButton {{ width: 100%; }}
        {sel} button {{
            width: 100%; min-height: 56px; padding: 6px 10px 10px; border-radius: 0;
            justify-content: center; text-align: center;
            background: transparent !important; color: {MUTED}; box-shadow: none;
            border: none; border-bottom: 3px solid transparent; margin-bottom: -1px;
            transition: color .15s ease, border-color .15s ease;
        }}
        {sel} button:hover {{ color: {TEXT}; border-bottom-color: #E8C4B4; }}
        {sel} button:focus:not(:active) {{ color: {TEXT}; box-shadow: none; }}
        {sel} button[kind="primary"], {sel} button[data-testid="stBaseButton-primary"] {{
            color: {TEXT}; border: none; border-bottom: 3px solid {POS_COLOR}; box-shadow: none;
        }}
        {sel} button p {{ font-size: 1rem; font-weight: 600; line-height: 1.3; margin: 0; color: inherit; }}
        {sel} button[kind="primary"] p, {sel} button[data-testid="stBaseButton-primary"] p {{ font-weight: 800; }}
        {sel} button p::after {{
            content: "{sub}"; display: block; margin-top: 3px;
            font-size: 0.74rem; font-weight: 400; color: {MUTED}; opacity: .85;
        }}""")
    # 스크롤로 화면에 들어올 때 아래에서 떠오르듯 등장 (지원하지 않는 브라우저는 그냥 표시)
    keys = ", ".join(f".st-key-nav_{k}" for k, *_ in NAV)
    css.append(f"""
        @keyframes rise {{ from {{ opacity: 0; transform: translateY(32px); }}
                          to {{ opacity: 1; transform: none; }} }}
        @supports (animation-timeline: view()) {{
            {keys}, .nav-prompt {{
                animation: rise linear both; animation-timeline: view(); animation-range: entry 0% cover 28%;
            }}
        }}""")
    st.markdown("<style>" + "".join(css) + "</style>", unsafe_allow_html=True)


def go_page(key):
    st.session_state["page"] = key


def period_text():
    (y0, q0), (y1, q1) = divmod(QUARTERS[0], 10), divmod(QUARTERS[-1], 10)
    return f"{y0}년 {q0}분기 ~ {y1}년 {q1}분기"


# 반투명 호 여러 겹: 붉은 계열(POS_COLOR 주변)을 옅게 겹쳐 연한 코랄 톤을 만듦
HERO_ARCS = (
    '<svg class="hero-arcs" viewBox="0 0 1440 300" preserveAspectRatio="none" aria-hidden="true">'
    '<path d="M0 0H1440V205Q720 335 0 205Z" fill="#C8553D" fill-opacity="0.10"/>'
    '<path d="M0 0H1440V140Q1010 330 0 245Z" fill="#E07A5F" fill-opacity="0.12"/>'
    '<path d="M0 0H1440V250Q430 300 0 135Z" fill="#D1603D" fill-opacity="0.08"/>'
    '<path d="M0 0H1440V110Q720 230 0 110Z" fill="#F2A58E" fill-opacity="0.20"/>'
    '<path d="M0 232Q720 352 1440 232" fill="none" stroke="#C8553D" stroke-opacity="0.22"'
    ' stroke-width="1.2" vector-effect="non-scaling-stroke"/>'
    '<path d="M0 168Q760 318 1440 182" fill="none" stroke="#C8553D" stroke-opacity="0.14"'
    ' stroke-width="1" vector-effect="non-scaling-stroke"/>'
    '</svg>'
)


def hero():
    st.markdown(
        f"""
        <div class="hero-wrap">
          <div class="hero-band">
            {HERO_ARCS}
            <h1 class="hero-title">서울시 자치구별 상권 분석 대시보드</h1>
          </div>
          <div class="hero-body">
            <div class="hero-info">
              <div class="info-item">
                <div class="info-label">분석 대상</div>
                <div class="info-value">서울시 {DF['자치구명'].nunique()}개 자치구</div>
              </div>
              <div class="info-item">
                <div class="info-label">분석 기간</div>
                <div class="info-value">{period_text()}<br>({len(QUARTERS)}개 분기)</div>
              </div>
              <div class="info-item">
                <div class="info-label">기반 데이터</div>
                <div class="info-value">서울시 상권분석서비스<br>+ 자치구 경계 데이터</div>
              </div>
            </div>
            <div class="hero-question">
              <div class="hero-q-mark">Q</div>
              <div class="hero-q-text">
                상권 지원이 <mark>우선 필요한 자치구</mark>는 어디이고,<br>
                각 구에는 <mark>어떤 유형의 지원</mark>이 맞는가?
              </div>
            </div>
          </div>
          <div class="scroll-cue">아래로 스크롤 ⌄</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.session_state["page"] = st.session_state.get("page", "c1")
nav_css()
hero()
overview()
section_arrow("탭을 골라 세부 분석 보기", "위축 진단 · 소비 전환 신호 · 시간 유형 중 하나를 선택하세요", key="tabs")
section_title("세부 분석", top="0.5rem")
_, *nav_cols, _ = st.columns([0.8, 3, 3, 3, 0.8], gap="small")
for col, (key, label, _, _, _) in zip(nav_cols, NAV):
    with col:
        st.button(label, key=f"nav_{key}", on_click=go_page, args=(key,),
                  type="primary" if st.session_state["page"] == key else "secondary")

{k: fn for k, _, _, _, fn in NAV}[st.session_state["page"]]()
prescription()
