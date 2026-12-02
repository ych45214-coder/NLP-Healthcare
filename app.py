"""Streamlit UI: three input workflows (typing, voice, disease-based symptom discovery), age + gender, Top-3 prediction
with a reliability gate, and disease information.

All NLP preprocessing lives in nlp_utils.py, training/evaluation in Healthcare_NLP.ipynb, and the disease-information
mapping in disease_info.py. EVERY prediction (typed, spoken or from the disease-selection workflow) goes through the same
function: nlp_utils.predict_with_rejection(). A disease chosen in workflow 3 is general information only; it is never
passed to the model."""
import hashlib
from html import escape
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import nlp_utils
from disease_info import DISEASE_INFO

try:  # optional: browser speech recognition button (pip install streamlit-mic-recorder)
    from streamlit_mic_recorder import speech_to_text
    VOICE_AVAILABLE = True
except ImportError:
    VOICE_AVAILABLE = False

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "healthcare_pipeline.joblib"
EVAL_PATH = BASE_DIR / "models" / "evaluation.json"      # written by the notebook (section 10)
PLACEHOLDER = "— Select a disease —"
HAS_AUDIO_INPUT = hasattr(st, "audio_input")

st.set_page_config(page_title="Healthcare NLP – Disease Prediction", page_icon="🩺", layout="centered")

st.markdown(
    """
    <style>
      html, body, [class*="css"] {font-family: "Segoe UI", system-ui, -apple-system, Roboto, Arial, sans-serif;}
      #MainMenu, footer, header {visibility: hidden;}
      .stApp {background: linear-gradient(180deg,#eff6ff 0%,#ffffff 40%);}
      .block-container {max-width: 820px; padding: 2rem 1rem 3rem;}
      .hero {text-align:center; margin-bottom:1.4rem;}
      .hero .logo {font-size:2.4rem;}
      .hero h1 {margin:.2rem 0 .3rem; font-size:clamp(1.5rem,4vw,2rem); color:#0f172a;}
      .hero p {margin:0; color:#475569; font-size:1rem;}
      div[data-testid="stTextArea"] textarea {font-size:1.1rem; border-radius:14px; border:2px solid #bfdbfe; padding:1rem; min-height:130px;}
      div[data-testid="stTextArea"] textarea:focus {border-color:#2563eb; box-shadow:0 0 0 3px rgba(37,99,235,.15);}
      div.stButton > button {border-radius:12px; font-weight:600; min-height:3rem;}
      div.stButton > button[kind="primary"] {background:#2563eb; border-color:#2563eb;}
      .status {font-size:.9rem; color:#475569; margin:.3rem 0 0;}
      .card {border-radius:16px; padding:1.3rem 1.5rem; margin-top:1.2rem; border:1px solid; box-shadow:0 4px 14px rgba(15,23,42,.06);}
      .card h3 {margin:0 0 .4rem; color:#0f172a; font-size:1.25rem;}
      .card p {margin:.25rem 0; color:#334155;}
      .card .big {font-size:1.9rem; font-weight:700; color:#1d4ed8; margin:.2rem 0 .5rem;}
      .card .conf {font-size:1.05rem; color:#1e3a8a;}
      .card.top {background:#eff6ff; border:2px solid #2563eb;}
      .card.second {background:#ffffff; border-color:#bfdbfe; margin-top:.6rem;}
      .card.second .name {font-size:1.1rem; font-weight:600; color:#1e293b;}
      .card.warn {background:#fffbeb; border-color:#fbbf24;}
      .card.err {background:#fef2f2; border-color:#f87171;}
      .card.info {background:#eff6ff; border-color:#93c5fd;}
      .card.plain {background:#ffffff; border-color:#cbd5e1;}
      .chip {display:inline-block; background:#dbeafe; color:#1e3a8a; border-radius:999px; padding:.15rem .7rem; margin:.15rem .25rem .15rem 0; font-size:.9rem;}
      .safety {background:#fff7ed; border:1px solid #fdba74; border-radius:12px; padding:.7rem 1rem; color:#7c2d12; font-size:.9rem; margin-bottom:1rem;}
      .urgent {background:#fef2f2; border:1px solid #f87171; border-radius:12px; padding:.7rem 1rem; color:#7f1d1d; margin-top:.5rem;}
      .note {text-align:center; font-size:.82rem; color:#64748b; margin-top:2rem;}
      @media (max-width:600px){ .card {padding:1rem;} .card .big {font-size:1.5rem;} }
    </style>
    <div class="hero"><div class="logo">🩺</div>
    <h1>Healthcare NLP – Symptom-Based Disease Prediction</h1>
    <p>Type or speak your symptoms, add age and gender, and get an AI-based Top-3 estimate when the model is reliable enough.</p></div>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model…")
def load_bundle(path: str, mtime: float):  # mtime in the key: a re-trained model is picked up automatically
    return joblib.load(path)


if not MODEL_PATH.exists():
    st.error("Model file not found: `models/healthcare_pipeline.joblib`. Run all cells of `Healthcare_NLP.ipynb` first, then reload this page.")
    st.stop()
try:
    bundle = load_bundle(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
    _ = bundle["pipeline"], bundle["reliability"], bundle["classes"]
except Exception as exc:
    st.error(f"The model file could not be loaded ({type(exc).__name__}). Re-run `Healthcare_NLP.ipynb` in this environment.")
    st.stop()

DISEASES = sorted(bundle["classes"])
GENDERS = nlp_utils.GENDER_OPTIONS

for k, v in {"symptoms": "", "voice_status": "idle", "voice_error": "", "age": nlp_utils.AGE_DEFAULT, "gender": GENDERS[0],
             "disease_sel": PLACEHOLDER, "extra_sym": "", "confirmed": None, "age3": nlp_utils.AGE_DEFAULT, "gender3": GENDERS[0]}.items():
    st.session_state.setdefault(k, v)


def reset_main() -> None:
    for k, v in {"symptoms": "", "voice_status": "idle", "voice_error": "", "age": nlp_utils.AGE_DEFAULT, "gender": GENDERS[0]}.items():
        st.session_state[k] = v
    st.session_state.pop("result", None)


def usable_for(disease):
    return nlp_utils.disease_symptom_options(DISEASE_INFO, disease)[0] if disease in DISEASE_INFO else []


def clear_checks() -> None:
    for i, _ in enumerate(usable_for(st.session_state["disease_sel"])):
        st.session_state[f"chk_{st.session_state['disease_sel']}_{i}"] = False
    st.session_state["confirmed"] = None


def reset_disease() -> None:
    clear_checks()
    for k, v in {"disease_sel": PLACEHOLDER, "extra_sym": "", "confirmed": None, "age3": nlp_utils.AGE_DEFAULT, "gender3": GENDERS[0]}.items():
        st.session_state[k] = v
    st.session_state.pop("result3", None)


def confirm_symptoms() -> None:
    d = st.session_state["disease_sel"]
    picked = [canon for i, (_, canon) in enumerate(usable_for(d)) if st.session_state.get(f"chk_{d}_{i}")]
    extra = nlp_utils.extract_symptoms(st.session_state["extra_sym"])
    st.session_state["confirmed"] = {"from_list": picked, "extra": extra["present"], "extra_unrecognised": extra["unrecognised"],
                                     "all": list(dict.fromkeys(picked + extra["present"])), "disease_browsed": d}
    st.session_state.pop("result3", None)


def append_symptoms(spoken: str) -> None:
    """Put transcribed speech into the editable text box (called before the box is drawn)."""
    spoken = spoken.strip()
    current = st.session_state["symptoms"].strip()
    st.session_state["symptoms"] = (f"{current}, {spoken}" if current else spoken)[:nlp_utils.MAX_CHARS]
    st.session_state["voice_status"] = "captured"
    st.session_state["voice_error"] = ""


def run_prediction(text, age, gender, structured=None):
    """Single entry point for ALL workflows. Returns a snapshot dict for display."""
    age_i, gender_s, err = nlp_utils.validate_patient(age, gender)
    snap = {"age": age_i, "gender": gender_s, "text": text or "", "error": err, "result": None}
    if err is None:
        try:
            with st.spinner("Analysing symptoms…"):
                snap["result"] = nlp_utils.predict_with_rejection(bundle, text, age_i, gender_s, structured)
        except Exception as exc:
            snap["result"] = {"status": "invalid", "message": f"Prediction failed ({type(exc).__name__}). Please try different wording."}
    return snap


# ----------------------------------------------------------------------------------------------
# Result rendering (shared by all workflows)
# ----------------------------------------------------------------------------------------------
def render_disease_info(disease: str, expanded: bool = True):
    info = DISEASE_INFO.get(disease)
    if not info:
        st.info("No curated information is available for this disease.")
        return
    with st.container(border=True):
        st.markdown(f"### 📘 About {disease}")
        st.markdown(f"**Disease information.** {info['overview']}")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Common symptoms**\n" + "\n".join(f"- {s}" for s in info["symptoms"]))
            st.markdown("**General care tips**\n" + "\n".join(f"- {s}" for s in info["care_tips"]))
        with c2:
            st.markdown("**Precautions**\n" + "\n".join(f"- {s}" for s in info["precautions"]))
            st.markdown("**When to consult a doctor**\n" + "\n".join(f"- {s}" for s in info["see_doctor"]))
        st.markdown('<div class="urgent"><b>🚨 Warning signs that need urgent medical attention</b><br>' +
                    "<br>".join("• " + escape(s) for s in info["urgent"]) + "</div>", unsafe_allow_html=True)


def render_result(snap):
    res = snap["result"] or {}
    if snap["error"]:
        st.markdown(f'<div class="card err"><h3>❌ Patient details not valid</h3><p>{escape(snap["error"])}</p></div>', unsafe_allow_html=True)
        return
    chips = "".join(f'<span class="chip">{escape(s)}</span>' for s in res.get("recognised", [])) or "—"
    st.markdown(f'<div class="card plain"><h3>Your submission</h3><p><b>Age:</b> {snap["age"]} &nbsp; <b>Gender:</b> {escape(snap["gender"])}</p>'
                f'<p><b>Symptoms used by the model:</b> {chips}</p></div>', unsafe_allow_html=True)
    if res.get("negated"):
        st.caption("Negated symptoms (not counted as present): " + ", ".join(res["negated"]))
    if res.get("unrecognised"):
        st.caption("Not recognised as symptoms the model knows (ignored): " + "; ".join(res["unrecognised"]))
    rel = bundle["reliability"]
    if res.get("status") == "invalid":
        st.markdown(f'<div class="card err"><h3>❌ Input not usable</h3><p>{escape(res["message"])}</p></div>', unsafe_allow_html=True)
    elif res.get("status") == "uncertain":
        top3 = res.get("top3") or []
        if top3:
            st.markdown("**Model-ranked disease classes (exploratory, not a diagnosis)**")
            cols = st.columns(len(top3))
            for col, (rank, (name, p)) in zip(cols, enumerate(top3, start=1)):
                col.markdown(f'<div class="card second"><span style="color:#64748b">#{rank}</span> '
                             f'<span class="name">{escape(name)}</span><br><span class="conf">Model score: {p:.1%}</span></div>',
                             unsafe_allow_html=True)
            for rank, (name, _) in enumerate(top3, start=1):
                with st.expander(f"General educational information about {name} (#{rank} model-ranked class)", expanded=False):
                    render_disease_info(name)
    elif res.get("status") == "ok":
        (n1, p1), rest = res["top3"][0], res["top3"][1:]
        st.markdown(f'<div class="card top"><h3>🏆 Top prediction</h3><div class="big">{escape(n1)}</div>'
                    f'<p class="conf"><b>Model confidence:</b> {p1:.1%}</p>'
                    f'<p style="color:#64748b;font-size:.85rem">Model confidence is a calibrated model score, not the actual probability that you have this disease. '
                    f'This is an AI estimate, not a confirmed diagnosis.</p></div>', unsafe_allow_html=True)
        cols = st.columns(len(rest))
        for col, (rank, (name, p)) in zip(cols, enumerate(rest, start=2)):
            col.markdown(f'<div class="card second"><span style="color:#64748b">#{rank}</span> <span class="name">{escape(name)}</span><br>'
                         f'<span class="conf">Confidence: {p:.1%}</span></div>', unsafe_allow_html=True)
        render_disease_info(n1)
        for name, _ in rest:
            with st.expander(f"Information about {name} (#{[n for n, _ in res['top3']].index(name) + 1} prediction)"):
                render_disease_info(name)


tab_check = st.container()

# ==============================================================================================
# symptom check
# ==============================================================================================
with tab_check:
    # ---------------------------- WORKFLOWS 1 + 2: type or speak ----------------------------
    st.subheader("1 · Type or speak your symptoms")
    input_area = st.container()
    button_row = st.container()
    status_area = st.container()
    fallback_area = st.container()
    patient_area = st.container()
    predict_row = st.container()
    results_area = st.container()

    with button_row:   # voice is processed BEFORE the text box is drawn so recognised text lands inside it
        c_mic, c_info = st.columns([1, 2])
        with c_mic:
            if VOICE_AVAILABLE:
                try:
                    spoken = speech_to_text(language="en", start_prompt="🎤 Speak symptoms", stop_prompt="⏹ Stop listening",
                                            just_once=True, use_container_width=True, key="voice")
                    if spoken:
                        append_symptoms(spoken)
                except Exception as exc:
                    st.session_state["voice_status"] = "error"
                    st.session_state["voice_error"] = f"The microphone component failed ({type(exc).__name__}). You can type instead."
            else:
                st.button("🎤 Voice unavailable", disabled=True, use_container_width=True)
                st.session_state["voice_status"] = "missing"
        c_info.caption("Example: “I have fever, headache, cough and body pain.”")

    with fallback_area:
        if HAS_AUDIO_INPUT:
            with st.expander("Microphone button not working? Record here instead"):
                audio = st.audio_input("Record your symptoms", key="audio_rec")
                if audio is not None:
                    data = audio.getvalue()
                    digest = hashlib.md5(data).hexdigest()
                    if st.session_state.get("last_audio") != digest:   # transcribe each recording only once
                        st.session_state["last_audio"] = digest
                        try:
                            with st.spinner("Converting speech to text…"):
                                append_symptoms(nlp_utils.transcribe_audio(data))
                        except nlp_utils.VoiceError as exc:
                            st.session_state["voice_status"], st.session_state["voice_error"] = "error", str(exc)
                        except Exception as exc:
                            st.session_state["voice_status"], st.session_state["voice_error"] = "error", f"Voice input failed ({type(exc).__name__}). Please type your symptoms."
                        else:
                            st.rerun()   # redraw so the recognised text appears in the box

    with input_area:
        st.text_area("Your symptoms", key="symptoms", height=140, max_chars=nlp_utils.MAX_CHARS,
                     placeholder="e.g. Fever, headache, cough, sore throat   —   or press the microphone and say it",
                     label_visibility="collapsed")
        found_now = nlp_utils.extract_symptoms(st.session_state["symptoms"])["present"]
        if found_now:
            st.markdown("**Recognised symptoms:** " + escape(nlp_utils.format_symptom_list(found_now)))

    with status_area:
        messages = {
            "captured": "✅ Voice captured — review or edit the text, enter age and gender, then press Predict Disease.",
            "missing": "⚠️ Voice input needs one extra package: `pip install streamlit-mic-recorder` (typing still works).",
            "error": "⚠️ " + escape(st.session_state["voice_error"]),
        }
        st.markdown(f'<p class="status">{messages.get(st.session_state["voice_status"], "")}</p>', unsafe_allow_html=True)
    with patient_area:
        st.markdown("**Patient details**")
        c_age, c_gender = st.columns(2)
        c_age.number_input("Age (years)", min_value=nlp_utils.AGE_MIN, max_value=nlp_utils.AGE_MAX, step=1, key="age")
        c_gender.radio("Gender", GENDERS, key="gender", horizontal=True)
        st.caption("Age and gender are inputs of the prediction model, together with the symptoms.")

    with predict_row:
        c_p, c_r = st.columns([2, 1])
        predict_clicked = c_p.button("Predict Disease", type="primary", use_container_width=True, key="predict_main")
        c_r.button("Reset", on_click=reset_main, use_container_width=True, key="reset_main")
        if predict_clicked:
            st.session_state["result"] = run_prediction(st.session_state["symptoms"], st.session_state["age"], st.session_state["gender"])
            st.session_state.pop("result3", None)

    with results_area:
        if st.session_state.get("result"):
            render_result(st.session_state["result"])

    # ---------------------------- WORKFLOW 3: disease -> associated symptoms ----------------------------
    st.divider()
    st.subheader("Don't Know Your Symptoms? Select a Disease")
    choice = st.selectbox("Disease (type to search)", [PLACEHOLDER] + DISEASES, key="disease_sel")
    if choice != PLACEHOLDER:
        info = DISEASE_INFO.get(choice)
        usable, other = usable_for(choice), (nlp_utils.disease_symptom_options(DISEASE_INFO, choice)[1] if info else [])
        if info:
            st.markdown(f"**Overview.** {info['overview']}")
        st.markdown("**Commonly associated symptoms – tick the ones you actually experience:**")
        if not usable:
            st.info("None of this disease's typical symptoms can be used as model input. You can add your own symptoms below.")
        for i, (label, canon) in enumerate(usable):
            st.checkbox(label if label.lower() == canon else f"{label}  →  counted as “{canon}”", key=f"chk_{choice}_{i}")
        if other:
            st.caption("Also commonly reported (general information only – the prediction model has no input for these): " + "; ".join(other) + ".")
        st.text_input("Add other symptoms manually (optional)", key="extra_sym", placeholder="e.g. dizziness, nausea")
        b1, b2, b3 = st.columns(3)
        b1.button("Confirm selected symptoms", type="primary", on_click=confirm_symptoms, use_container_width=True, key="confirm3")
        b2.button("Clear selection", on_click=clear_checks, use_container_width=True, key="clear3")
        b3.button("Reset", on_click=reset_disease, use_container_width=True, key="reset3")

        conf = st.session_state.get("confirmed")
        if conf and conf["disease_browsed"] == choice:
            if not conf["all"]:
                st.warning("No symptoms are selected yet. Tick at least one symptom you actually have, or add your own.")
            else:
                st.markdown("**Your confirmed symptoms:** " + "".join(f'<span class="chip">{escape(s)}</span>' for s in conf["all"]), unsafe_allow_html=True)
                if conf["extra_unrecognised"]:
                    st.caption("Not recognised (ignored): " + "; ".join(conf["extra_unrecognised"]))
                st.markdown("**Now add your age and gender:**")
                a3, g3 = st.columns(2)
                a3.number_input("Age (years)", min_value=nlp_utils.AGE_MIN, max_value=nlp_utils.AGE_MAX, step=1, key="age3")
                g3.radio("Gender", GENDERS, key="gender3", horizontal=True)
                if st.button("Predict from confirmed symptoms", type="primary", use_container_width=True, key="predict3"):
                    # The selected disease is NOT an argument: only symptoms + age + gender reach the model.
                    st.session_state["result3"] = run_prediction("", st.session_state["age3"], st.session_state["gender3"], structured=conf["all"])
                    st.session_state.pop("result", None)
                if st.session_state.get("result3"):
                    render_result(st.session_state["result3"])

