"""UnBnB 웹 데모 (Streamlit).

로컬:      pip install -r app/requirements.txt && streamlit run app/streamlit_app.py
           (models/dyn_v2_e8 가 있으면 그걸 쓰고, 없으면 GitHub Release 에서 받는다)
배포:      Streamlit Community Cloud, Main file path = app/streamlit_app.py
"""

import html
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import streamlit as st  # noqa: E402

import unbnb_web as core  # noqa: E402

st.set_page_config(page_title="UnBnB 복원기", page_icon="🔤", layout="centered")

EXAMPLES = [
    "어체 볺 영화늕 생각보따 재미업썼다",
    "사찐니랑 너무 탈라서 다시는 안 깔 것 같아요",
    "꾀 체밌깨 뽄 영화였다!",
    "으마기 주강 된, 최고의 으막영황",
    "숙소까 깨끗하고 위치갸 청말 조아요",
    "호슫트깜 너무 친절하고 방또 넓어욘",
    "화장씰이 넘무 작앙요 ㅠㅠ",
    "잉영황 쩡말 대빡입닏다 레알",
]

st.markdown(
    """
<style>
  .block-container { padding-top: 4.5rem; max-width: 900px; }
  .ub-head { display:flex; align-items:baseline; gap:14px; flex-wrap:wrap; margin-bottom: .4rem; }
  .ub-head h1 { margin:0; padding:0; font-size: 2.6rem; line-height:1.2; letter-spacing:-.02em; }
  .ub-head h1 { color:#1b1b1f; }
  .ub-head h1 .bnb { color:#e0484f; }
  .ub-head p { margin:0; color:#6b6b74; font-size:1.15rem; }
  .stTextInput input { font-size: 1.7rem !important; padding: .55rem .8rem !important; }
  .ub-card { border:2px solid #1b1b1f; border-radius:16px; padding:16px 20px; margin: 8px 0 12px; background:#fff; color:#1b1b1f; }
  .ub-card.base { border:1px solid #e3e1db; background:#fbfaf7; }
  .ub-label { display:flex; justify-content:space-between; font-size:.95rem; font-weight:700; color:#6b6b74; margin-bottom:6px; }
  .ub-label span { font-weight:500; }
  .ub-result { font-size: 2.1rem; font-weight:700; line-height:1.45; white-space:pre-wrap; word-break:keep-all; overflow-wrap:anywhere; }
  .ub-card.base .ub-result { font-size:1.45rem; font-weight:500; }
  .ub-result mark { background:#ffe27a; color:inherit; border-radius:6px; padding:0 2px; }
  .ub-orig { margin-top:12px; padding-top:10px; border-top:1px dashed #e3e1db; font-size:1.1rem; color:#6b6b74; word-break:keep-all; }
  .ub-orig b { color:#1b1b1f; }
  .ub-badge { display:inline-block; margin-left:8px; font-size:.9rem; font-weight:700; padding:2px 10px; border-radius:999px; }
  .ub-badge.ok { background:#e3f4ea; color:#1f8a4c; }
  .ub-badge.bad { background:#fbe7e5; color:#c0392b; }
  @media (max-width: 640px) {
    .ub-head h1 { font-size: 2rem; }
    .stTextInput input { font-size: 1.3rem !important; }
    .ub-result { font-size: 1.6rem; }
  }
</style>
<div class="ub-head"><h1>Un<b class="bnb">BnB</b></h1><p>에어비앤비체를 원래 한국어로 되돌려요</p></div>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="모델 준비 중… (잠들어 있던 앱이면 1~2분 걸려요)")
def final_engine():
    return core.Engine(core.ensure_model(), core.GEN_FINAL)


@st.cache_resource(show_spinner="비교용 gec_kr 불러오는 중…")
def base_engine():
    return core.Engine(core.BASE_NAME, core.GEN_BASE)


ss = st.session_state
ss.setdefault("src", "")
ss.setdefault("orig", None)  # '에어비앤비체로 바꿔 보기' 를 누르기 전 원문
ss.setdefault("obf", None)  # 그때 만든 에어비앤비체 (입력이 이것과 같을 때만 원문 비교를 보여 준다)


def set_example(ex):
    ss.src, ss.orig, ss.obf = ex, None, None


def do_obfuscate():
    # 바꾼 문장을 그대로 두고 다시 누르면, 같은 원문으로 다른 변형을 만든다
    base = ss.orig if (ss.orig and ss.src == ss.obf) else ss.src.strip()
    if not base:
        return
    obf, _ = core.obfuscate_text(base)
    ss.orig, ss.obf, ss.src = base, obf, obf


def do_clear():
    ss.src, ss.orig, ss.obf = "", None, None


try:
    final = final_engine()
except Exception as e:  # 모델을 못 받으면 이유를 그대로 보여 주고 멈춘다
    st.error(f"모델을 준비하지 못했어요.\n\n{e}")
    st.stop()

st.text_input(
    "에어비앤비체 입력 (Enter 로 복원)",
    key="src",
    max_chars=core.MAX_CHARS,
    placeholder="예) 꾀 체밌깨 뽄 영화였다!",
)
c1, c2, c3, _ = st.columns([1.1, 1.9, 0.9, 1.2])
c1.button("복원하기", type="primary", use_container_width=True)
c2.button("에어비앤비체로 바꿔 보기", on_click=do_obfuscate, use_container_width=True,
          help="입력한 보통 문장을 에어비앤비체로 바꾼 뒤 다시 복원해요. 다시 누르면 다른 변형이 나와요")
c3.button("지우기", on_click=do_clear, use_container_width=True)

st.caption("예시")
cols = st.columns(3)
for i, ex in enumerate(EXAMPLES):
    cols[i % 3].button(ex, key=f"ex{i}", on_click=set_example, args=(ex,), use_container_width=True)

compare = st.toggle("기존 교정 모델(gec_kr)과 비교해서 보기")


def render(spans):
    return "".join(f"<mark>{html.escape(t)}</mark>" if changed else html.escape(t) for t, changed in spans)


text = ss.src
if text.strip():
    out, spans, sec = core.restore(text, final)
    orig_html = ""
    if ss.orig and text == ss.obf:
        same = out.strip() == ss.orig.strip()
        badge = '<span class="ub-badge ok">✓ 원문과 같아요</span>' if same else '<span class="ub-badge bad">원문과 달라요</span>'
        orig_html = f'<div class="ub-orig">원문 <b>{html.escape(ss.orig)}</b>{badge}</div>'
    took = "0.01초 미만" if sec < 0.01 else f"{sec:.2f}초"
    st.markdown(
        f'<div class="ub-card"><div class="ub-label">복원 결과 <span>{took}</span></div>'
        f'<div class="ub-result">{render(spans)}</div>{orig_html}</div>',
        unsafe_allow_html=True,
    )
    if compare:
        _, b_spans, _ = core.restore(text, base_engine())
        st.markdown(
            f'<div class="ub-card base"><div class="ub-label">비교 · 기존 교정 모델 (gec_kr)</div>'
            f'<div class="ub-result">{render(b_spans)}</div></div>',
            unsafe_allow_html=True,
        )
else:
    st.markdown(
        '<div class="ub-card"><div class="ub-label">복원 결과</div>'
        '<div class="ub-result" style="color:#c4c1b8;font-weight:500">여기에 복원 결과가 나와요</div></div>',
        unsafe_allow_html=True,
    )

st.caption(
    "모델 dyn_v2_e8 (gec_kr 미세조정, KoBART 기반) · 평가 10,819문장 완전 일치 78.5% (기존 1.7%) · "
    "글자 오류율 1.6% (기존 28.8%) · 노란 칸 = 고친 글자 · "
    "[GitHub](https://github.com/hangul-decoders/UnBnB)"
)
