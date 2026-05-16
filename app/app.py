import streamlit as st
import joblib
import sys
import os
import time

# ─────────────────────────────────────────────
# PAGE CONFIGURATION
# ─────────────────────────────────────────────
st.set_page_config(
    page_title = "SentiScan — Sentiment Analyser",
    page_icon  = "🎯",
    layout     = "centered"
)

# ─────────────────────────────────────────────
# FULL UI REDESIGN — CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=DM+Sans:wght@400;500;600&display=swap');

/* ── Reset & Base ── */
*, *::before, *::after { box-sizing: border-box; }

.stApp {
    background: #0F1117 !important;
    font-family: 'DM Sans', sans-serif;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2rem !important; max-width: 780px !important; }

/* ── Hero Header ── */
.hero-wrap {
    text-align: center;
    padding: 2.5rem 0 1.5rem;
    position: relative;
}
.hero-badge {
    display: inline-block;
    background: rgba(99,179,237,0.12);
    border: 1px solid rgba(99,179,237,0.3);
    color: #63B3ED;
    font-family: 'DM Sans', sans-serif;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: .12em;
    text-transform: uppercase;
    padding: 5px 16px;
    border-radius: 20px;
    margin-bottom: 16px;
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.1;
    margin-bottom: 12px;
    letter-spacing: -1px;
}
.hero-title span {
    background: linear-gradient(135deg, #63B3ED, #9F7AEA);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.hero-sub {
    font-size: 1rem;
    color: #718096;
    max-width: 480px;
    margin: 0 auto;
    line-height: 1.6;
}

/* ── Divider ── */
.fancy-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #2D3748, transparent);
    margin: 1.5rem 0;
}

/* ── Section label ── */
.section-label {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: .1em;
    text-transform: uppercase;
    color: #4A5568;
    margin-bottom: 10px;
}

/* ── Example buttons ── */
.stButton > button {
    background: #1A202C !important;
    color: #CBD5E0 !important;
    border: 1px solid #2D3748 !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    padding: 0.45rem 1rem !important;
    width: 100% !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: #2D3748 !important;
    border-color: #4A5568 !important;
    color: #FFFFFF !important;
}

/* ── Primary analyse button ── */
div[data-testid="stButton"]:has(button[kind="primary"]) button,
.analyse-btn > button {
    background: linear-gradient(135deg, #3B82F6, #6366F1) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    padding: 0.65rem 2rem !important;
    letter-spacing: .02em !important;
    box-shadow: 0 4px 20px rgba(99,102,241,0.35) !important;
}
.analyse-btn > button:hover {
    box-shadow: 0 6px 28px rgba(99,102,241,0.5) !important;
    transform: translateY(-1px) !important;
}

/* ── Text area ── */
.stTextArea textarea {
    background: #1A202C !important;
    color: #E2E8F0 !important;
    border: 1.5px solid #2D3748 !important;
    border-radius: 12px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 14px !important;
    line-height: 1.7 !important;
    caret-color: #63B3ED !important;
}
.stTextArea textarea:focus {
    border-color: #3B82F6 !important;
    box-shadow: 0 0 0 3px rgba(59,130,246,0.15) !important;
}
.stTextArea textarea::placeholder { color: #4A5568 !important; }
.stTextArea label {
    color: #A0AEC0 !important;
    font-size: 13px !important;
    font-weight: 500 !important;
}

/* ── Caption ── */
.stCaption, [data-testid="stCaptionContainer"] p {
    color: #4A5568 !important;
    font-size: 12px !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: #1A202C !important;
    border-radius: 10px !important;
    padding: 4px !important;
    gap: 2px !important;
    border: 1px solid #2D3748 !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: #718096 !important;
    border-radius: 7px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    padding: 6px 16px !important;
}
.stTabs [aria-selected="true"] {
    background: #2D3748 !important;
    color: #E2E8F0 !important;
}
.stTabs [data-baseweb="tab-panel"] {
    padding-top: 20px !important;
}

/* ── Result Cards ── */
.result-card {
    border-radius: 16px;
    padding: 26px 28px;
    margin-top: 1.2rem;
    position: relative;
    overflow: hidden;
}
.result-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    border-radius: 16px 16px 0 0;
}
.card-positive {
    background: linear-gradient(135deg, rgba(16,185,129,0.1), rgba(16,185,129,0.04));
    border: 1px solid rgba(16,185,129,0.25);
}
.card-positive::before { background: linear-gradient(90deg, #10B981, #34D399); }

.card-negative {
    background: linear-gradient(135deg, rgba(239,68,68,0.1), rgba(239,68,68,0.04));
    border: 1px solid rgba(239,68,68,0.25);
}
.card-negative::before { background: linear-gradient(90deg, #EF4444, #F87171); }

.card-neutral {
    background: linear-gradient(135deg, rgba(148,163,184,0.1), rgba(148,163,184,0.04));
    border: 1px solid rgba(148,163,184,0.2);
}
.card-neutral::before { background: linear-gradient(90deg, #94A3B8, #CBD5E1); }

.result-emoji { font-size: 2.5rem; margin-bottom: 8px; }
.result-label {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -0.5px;
    margin-bottom: 6px;
}
.label-positive { color: #34D399; }
.label-negative { color: #F87171; }
.label-neutral  { color: #94A3B8; }

.result-meta {
    font-size: 13px;
    color: #718096;
    margin-top: 4px;
    display: flex;
    gap: 16px;
    flex-wrap: wrap;
}
.result-meta span {
    display: inline-flex;
    align-items: center;
    gap: 5px;
}
.result-preview {
    margin-top: 14px;
    padding-top: 14px;
    border-top: 1px solid rgba(255,255,255,0.06);
    font-size: 13px;
    color: #718096;
    font-style: italic;
    line-height: 1.6;
}

/* ── Score cards ── */
.score-grid {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 10px;
    margin-top: 16px;
}
.score-card {
    background: #1A202C;
    border: 1px solid #2D3748;
    border-radius: 12px;
    padding: 16px 12px;
    text-align: center;
}
.score-val {
    font-family: 'Syne', sans-serif;
    font-size: 1.6rem;
    font-weight: 800;
    line-height: 1;
    margin-bottom: 6px;
}
.score-lbl {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: .06em;
    text-transform: uppercase;
    color: #4A5568;
}
.sv-pos { color: #34D399; }
.sv-neg { color: #F87171; }
.sv-neu { color: #94A3B8; }

/* ── Progress bars ── */
.stProgress > div > div {
    background: #2D3748 !important;
    border-radius: 6px !important;
    height: 6px !important;
}
.stProgress > div > div > div {
    border-radius: 6px !important;
}

/* ── History card ── */
.hist-card {
    background: #1A202C;
    border: 1px solid #2D3748;
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 8px;
    display: flex;
    align-items: flex-start;
    gap: 14px;
}
.hist-emoji { font-size: 1.4rem; flex-shrink: 0; margin-top: 2px; }
.hist-review { font-size: 13px; color: #A0AEC0; line-height: 1.5; }
.hist-meta { font-size: 12px; margin-top: 4px; }

/* ── Metric ── */
[data-testid="stMetric"] {
    background: #1A202C !important;
    border: 1px solid #2D3748 !important;
    border-radius: 10px !important;
    padding: 14px 16px !important;
}
[data-testid="stMetricLabel"] p { color: #718096 !important; font-size: 12px !important; }
[data-testid="stMetricValue"] { color: #E2E8F0 !important; font-family: 'Syne', sans-serif !important; }

/* ── Dataframe ── */
[data-testid="stDataFrame"] {
    border: 1px solid #2D3748 !important;
    border-radius: 10px !important;
    overflow: hidden !important;
}

/* ── Alerts ── */
.stAlert {
    background: #1A202C !important;
    border-radius: 10px !important;
    color: #A0AEC0 !important;
}
[data-baseweb="notification"] { background: #1A202C !important; }

/* ── Spinner ── */
.stSpinner > div { border-top-color: #3B82F6 !important; }

/* ── Markdown text ── */
.stMarkdown p, .stMarkdown li { color: #A0AEC0 !important; }
.stMarkdown h3, .stMarkdown h4 {
    color: #E2E8F0 !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: -0.3px !important;
}

/* ── Download button ── */
[data-testid="stDownloadButton"] button {
    background: #1A202C !important;
    color: #63B3ED !important;
    border: 1px solid #2D3748 !important;
    border-radius: 8px !important;
}

/* ── Footer ── */
.app-footer {
    text-align: center;
    color: #2D3748;
    font-size: 12px;
    padding: 2rem 0 1rem;
    letter-spacing: .04em;
}

/* ── Info box ── */
[data-testid="stInfo"] {
    background: rgba(59,130,246,0.08) !important;
    border: 1px solid rgba(59,130,246,0.2) !important;
    border-radius: 10px !important;
    color: #63B3ED !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    base          = os.path.dirname(os.path.abspath(__file__))
    model         = joblib.load(os.path.join(base, '../model/sentiment_model.pkl'))
    vectorizer    = joblib.load(os.path.join(base, '../model/tfidf_vectorizer.pkl'))
    label_encoder = joblib.load(os.path.join(base, '../model/label_encoder.pkl'))
    return model, vectorizer, label_encoder

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
if 'history' not in st.session_state:
    st.session_state.history = []

# ─────────────────────────────────────────────
# HERO HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero-wrap">
    <div class="hero-badge">AI · NLP · Machine Learning</div>
    <div class="hero-title">Senti<span>Scan</span></div>
    <div class="hero-sub">
        Paste any customer review and instantly classify it
        as Positive, Negative, or Neutral using trained ML models.
    </div>
</div>
<div class="fancy-divider"></div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LOAD MODEL WITH ERROR HANDLING
# ─────────────────────────────────────────────
try:
    model, vectorizer, label_encoder = load_model()
except FileNotFoundError:
    st.error("❌ Model files not found. Run the Phase 3 notebooks first to generate: `model/sentiment_model.pkl`, `model/tfidf_vectorizer.pkl`, `model/label_encoder.pkl`")
    st.stop()
except Exception as e:
    st.error(f"❌ Unexpected error loading model: {e}")
    st.stop()

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍  Analyser", "📋  Batch Mode", "🕓  History"])

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import predict_sentiment

# ══════════════════════════════════════════════
# TAB 1 — SINGLE REVIEW
# ══════════════════════════════════════════════
with tab1:

    # Quick example buttons
    st.markdown('<div class="section-label">Quick examples</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    example_text = ""
    with col1:
        if st.button("🟢  Positive"):
            example_text = "Absolutely fantastic experience! Food was delicious, staff incredibly warm and attentive. Best restaurant I've visited in years — will definitely return!"
    with col2:
        if st.button("🔴  Negative"):
            example_text = "Terrible. Waited over two hours for cold, tasteless food. Staff were dismissive and rude. Complete waste of money — never coming back."
    with col3:
        if st.button("🟡  Neutral"):
            example_text = "It was okay. Food was average, nothing memorable. Service was fine but not remarkable. Might return if nearby but wouldn't go out of my way."

    st.markdown("<br>", unsafe_allow_html=True)

    # Text input
    user_input = st.text_area(
        label       = "Paste or type a customer review",
        value       = example_text,
        placeholder = "e.g. The food was absolutely amazing and the staff were incredibly friendly...",
        height      = 150,
        max_chars   = 1000
    )
    st.caption(f"{len(user_input)} / 1000 characters")

    # Analyse button
    st.markdown('<div class="analyse-btn">', unsafe_allow_html=True)
    predict_clicked = st.button("🔍  Analyse Sentiment", key="single_predict")
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Results ──
    if predict_clicked:
        if not user_input.strip():
            st.warning("⚠️ Please enter a review before analysing.")
        elif len(user_input.strip()) < 10:
            st.warning("⚠️ Review too short — enter at least 10 characters.")
        else:
            with st.spinner("Analysing sentiment..."):
                start  = time.time()
                result = predict_sentiment(user_input, model, vectorizer, label_encoder)
                elapsed = (time.time() - start) * 1000

            # Check errors
            if result.get('error'):
                st.error(f"❌ {result['error']}")
            else:
                sentiment  = result['sentiment']
                confidence = result['confidence']
                scores     = result['scores']

                # Card config
                cfg = {
                    'positive': ('🟢', 'card-positive', 'label-positive', 'POSITIVE'),
                    'negative': ('🔴', 'card-negative', 'label-negative', 'NEGATIVE'),
                    'neutral' : ('🟡', 'card-neutral',  'label-neutral',  'NEUTRAL'),
                }
                emoji, card_cls, label_cls, label_txt = cfg.get(
                    sentiment, ('⚪', 'card-neutral', 'label-neutral', 'UNKNOWN')
                )
                preview = f'"{user_input[:130]}{"..." if len(user_input)>130 else ""}"'

                # Main result card
                st.markdown(f"""
                <div class="result-card {card_cls}">
                    <div class="result-emoji">{emoji}</div>
                    <div class="result-label {label_cls}">{label_txt}</div>
                    <div class="result-meta">
                        <span>🎯 Confidence: <strong style="color:#E2E8F0">{confidence:.1f}%</strong></span>
                        <span>⚡ {elapsed:.1f} ms</span>
                    </div>
                    <div class="result-preview">{preview}</div>
                </div>
                """, unsafe_allow_html=True)

                # Score breakdown
                if scores:
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown('<div class="section-label">Confidence breakdown</div>', unsafe_allow_html=True)

                    pos_score = scores.get('positive', 0.0)
                    neu_score = scores.get('neutral',  0.0)
                    neg_score = scores.get('negative', 0.0)

                    st.markdown(f"""
                    <div class="score-grid">
                        <div class="score-card">
                            <div class="score-val sv-pos">{pos_score:.1f}%</div>
                            <div class="score-lbl">🟢 Positive</div>
                        </div>
                        <div class="score-card">
                            <div class="score-val sv-neu">{neu_score:.1f}%</div>
                            <div class="score-lbl">🟡 Neutral</div>
                        </div>
                        <div class="score-card">
                            <div class="score-val sv-neg">{neg_score:.1f}%</div>
                            <div class="score-lbl">🔴 Negative</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown('<div class="section-label">Score distribution</div>', unsafe_allow_html=True)

                    for label, icon, score in [
                        ('Positive', '🟢', pos_score),
                        ('Neutral',  '🟡', neu_score),
                        ('Negative', '🔴', neg_score),
                    ]:
                        st.markdown(f"<span style='color:#A0AEC0;font-size:13px;'>{icon} <strong style='color:#E2E8F0'>{label}</strong> — {score:.2f}%</span>", unsafe_allow_html=True)
                        st.progress(score / 100)

                # Save to history
                st.session_state.history.insert(0, {
                    'review'    : user_input[:80] + '...' if len(user_input) > 80 else user_input,
                    'sentiment' : sentiment,
                    'confidence': confidence,
                    'emoji'     : emoji
                })
                st.session_state.history = st.session_state.history[:10]

# ══════════════════════════════════════════════
# TAB 2 — BATCH MODE
# ══════════════════════════════════════════════
with tab2:
    st.markdown("### Batch Review Analysis")
    st.markdown("<span style='color:#718096;font-size:13px;'>Enter one review per line — analyse up to 20 reviews at once.</span>", unsafe_allow_html=True)

    batch_input = st.text_area(
        label       = "Enter reviews (one per line)",
        height      = 200,
        placeholder = "The food was amazing!\nTerrible service, never coming back.\nIt was okay, nothing special."
    )

    st.markdown('<div class="analyse-btn">', unsafe_allow_html=True)
    batch_clicked = st.button("🔍  Analyse All Reviews", key="batch_predict")
    st.markdown('</div>', unsafe_allow_html=True)

    if batch_clicked:
        if not batch_input.strip():
            st.warning("⚠️ Please enter at least one review.")
        else:
            reviews = [r.strip() for r in batch_input.strip().split('\n') if r.strip()][:20]
            st.markdown(f"<span style='color:#718096;font-size:13px;'>Analysing {len(reviews)} review(s)...</span>", unsafe_allow_html=True)

            results_list = []
            progress_bar = st.progress(0)

            for i, review in enumerate(reviews):
                res = predict_sentiment(review, model, vectorizer, label_encoder)
                emoji_map = {'positive':'🟢','negative':'🔴','neutral':'🟡'}
                results_list.append({
                    'Review'    : review[:65] + '...' if len(review) > 65 else review,
                    'Sentiment' : res['sentiment'].upper(),
                    'Confidence': f"{res['confidence']:.1f}%",
                    'Result'    : emoji_map.get(res['sentiment'], '⚪') + ' ' + res['sentiment'].capitalize()
                })
                progress_bar.progress((i + 1) / len(reviews))

            # Summary
            sentiments = [r['Sentiment'] for r in results_list]
            pos = sentiments.count('POSITIVE')
            neg = sentiments.count('NEGATIVE')
            neu = sentiments.count('NEUTRAL')

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-label">Batch summary</div>', unsafe_allow_html=True)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total",       len(reviews))
            m2.metric("🟢 Positive", pos)
            m3.metric("🔴 Negative", neg)
            m4.metric("🟡 Neutral",  neu)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-label">Results</div>', unsafe_allow_html=True)

            import pandas as pd
            df_res = pd.DataFrame(results_list)
            df_res.index = df_res.index + 1
            st.dataframe(df_res, use_container_width=True)

            csv = df_res.to_csv(index=False)
            st.download_button(
                label     = "⬇️ Download Results as CSV",
                data      = csv,
                file_name = "sentiment_results.csv",
                mime      = "text/csv"
            )

# ══════════════════════════════════════════════
# TAB 3 — HISTORY
# ══════════════════════════════════════════════
with tab3:
    st.markdown("### Recent Predictions")

    if not st.session_state.history:
        st.info("No predictions yet — analyse a review to see history here.")
    else:
        color_map = {
            'positive': '#34D399',
            'negative': '#F87171',
            'neutral' : '#94A3B8'
        }
        for item in st.session_state.history:
            clr = color_map.get(item['sentiment'], '#94A3B8')
            st.markdown(f"""
            <div class="hist-card">
                <div class="hist-emoji">{item['emoji']}</div>
                <div style="flex:1;">
                    <div class="hist-review">{item['review']}</div>
                    <div class="hist-meta">
                        <strong style="color:{clr};">{item['sentiment'].upper()}</strong>
                        <span style="color:#4A5568;"> · {item['confidence']:.1f}% confidence</span>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🗑️  Clear History"):
            st.session_state.history = []
            st.rerun()

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("""
<div class="fancy-divider" style="margin-top:2rem;"></div>
<div class="app-footer">
    Built with Python · scikit-learn · NLTK · Streamlit &nbsp;·&nbsp; Vels University AIML Project
</div>
""", unsafe_allow_html=True)