"""End-to-end tests: NLP utilities, saved model, reliability gate and all three Streamlit workflows.
Run from the project folder:  python -m pytest -q tests"""
import hashlib, json, sys
from pathlib import Path
from unittest import mock

import joblib, numpy as np, pandas as pd, pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import nlp_utils as nu
from disease_info import DISEASE_INFO
from streamlit.testing.v1 import AppTest
import streamlit as st

MODEL = ROOT / "models" / "healthcare_pipeline.joblib"
APP = str(ROOT / "app.py")
UNRELIABLE = "Unable to make a reliable disease prediction. Please provide more accurate symptom details or consult a healthcare professional."


@pytest.fixture(scope="module")
def bundle():
    return joblib.load(MODEL)


def permissive(bundle):
    """TEST-ONLY copy of the bundle with the gate wide open, to check that the Top-3 UI renders. Never saved."""
    b = dict(bundle); b["reliability"] = {**bundle["reliability"], "enabled": True, "min_confidence": 0.0, "min_margin": 0.0}
    return b


def md5(p): return hashlib.md5(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ NLP
@pytest.mark.parametrize("text,expected", [
    ("I have fever, headache, cough and body pain.", {"fever", "headache", "cough", "muscle pain"}),
    ("my head hurts and I keep throwing up", {"headache", "vomiting"}),
    ("feverr, hedache, couhg", {"fever", "headache", "cough"}),
    ("no fever but sore throat and runny nose", {"sore throat", "runny nose"}),
    ("can't breathe properly, chest tightness, feeling very tired", {"shortness of breath", "chest pain", "fatigue"}),
    ("loose motions, tummy ache, feeling sick", {"diarrhea", "abdominal pain", "nausea"}),
    ("can't sleep, anxious, lost weight", {"insomnia", "anxiety", "weight loss"}),
    ("FEVER, COUGH!!! Body-ache??", {"fever", "cough", "muscle pain"}),
    ("I paint my house and count the mouth", set()),
    ("my phone is broken", set()),
])
def test_symptom_recognition(text, expected):
    assert set(nu.extract_symptoms(text)["present"]) == expected


def test_negation_and_unrecognised():
    r = nu.extract_symptoms("without cough or fever, only headache and wheezing")
    assert r["present"] == ["headache"] and set(r["negated"]) == {"cough", "fever"} and "wheezing" in " ".join(r["unrecognised"])


def test_training_and_app_preprocessing_identical():
    df = pd.read_csv(ROOT / "Healthcare.csv")
    sample = df.Symptoms.sample(2000, random_state=0)
    assert all(set(nu.extract_symptoms(s)["present"]) == {x.strip() for x in s.split(",")} for s in sample)
    assert list(nu.symptom_texts(sample)) == [", ".join(dict.fromkeys(x.strip() for x in s.split(","))) for s in sample]


def test_validation():
    assert nu.validate_symptom_text("") and nu.validate_symptom_text("12345 !!") and nu.validate_symptom_text("x" * 2000)
    assert nu.validate_symptom_text("fever, cough") is None
    assert nu.validate_patient(30, "Male")[2] is None
    assert nu.validate_patient(-1, "Male")[2] and nu.validate_patient(30, "Robot")[2] and nu.validate_patient("abc", "Male")[2]


# ------------------------------------------------------------------ dataset / model
def test_dataset_unchanged_and_all_diseases_covered(bundle):
    assert md5(ROOT / "Healthcare.csv") == bundle["meta"]["csv_md5"], "Healthcare.csv differs from the file the model was trained on"
    df = pd.read_csv(ROOT / "Healthcare.csv")
    assert len(df) == 25000 and bundle["meta"]["dataset_rows"] == 25000
    assert sorted(df.Disease.unique()) == sorted(bundle["classes"]) == sorted(DISEASE_INFO) and len(bundle["classes"]) == 30


def test_pipeline_takes_symptoms_age_gender(bundle):
    pipe = bundle["pipeline"]
    X = pd.DataFrame({"Symptoms": ["fever, cough", "fever, cough"], "Age": [5, 80], "Gender": ["Male", "Female"]})
    P = pipe.predict_proba(X)
    assert P.shape == (2, 30) and np.allclose(P.sum(1), 1) and (P >= 0).all()
    assert list(pipe.classes_) == sorted(bundle["classes"])


def test_age_gender_are_actual_model_inputs(bundle):
    pipe = bundle["pipeline"]
    X = pd.DataFrame({"Symptoms": ["fever, cough, headache"] * 3, "Age": [3, 45, 88], "Gender": ["Male", "Female", "Other"]})
    P = pipe.predict_proba(X)
    assert not np.allclose(P[0], P[1]) or not np.allclose(P[1], P[2])


def test_top3_and_gate_logic():
    classes = ["a", "b", "c", "d"]
    g = nu.apply_reliability_gate([0.1, 0.6, 0.25, 0.05], classes, {"enabled": True, "min_confidence": 0.5, "min_margin": 0.2})
    assert g["reliable"] and [d for d, _ in g["top3"]] == ["b", "c", "a"]
    assert not nu.apply_reliability_gate([0.1, 0.6, 0.25, 0.05], classes, {"enabled": True, "min_confidence": 0.7, "min_margin": 0.0})["reliable"]      # low confidence
    assert not nu.apply_reliability_gate([0.1, 0.45, 0.44, 0.01], classes, {"enabled": True, "min_confidence": 0.4, "min_margin": 0.1})["reliable"]     # tiny margin
    assert not nu.apply_reliability_gate([1, 0, 0, 0], classes, {"enabled": False})["reliable"]                                                          # closed gate


def test_reliability_unfamiliar_incomplete_lowconf(bundle):
    for text in ["", "   ", "asdf qwer", "12345", "my phone is broken", "wheezing", "fever", "no fever, no cough"]:
        r = nu.predict_with_rejection(bundle, text, 30, "Male")
        assert r["status"] in ("invalid", "uncertain") and "disease" not in r, text
    r = nu.predict_with_rejection(bundle, "fever, headache, cough, sore throat", 30, "Male")
    assert r["status"] in ("uncertain", "ok") and len(r["top3"]) == 3
    if r["status"] == "uncertain":
        assert r["message"] == UNRELIABLE


def test_predictions_come_from_model_not_hardcoded(bundle):
    b = permissive(bundle)
    r1 = nu.predict_with_rejection(b, "fever, cough, headache", 30, "Male")
    r2 = nu.predict_with_rejection(b, "rash, swelling, tremors", 70, "Female")
    assert r1["status"] == r2["status"] == "ok" and r1["top3"] != r2["top3"]
    with mock.patch.object(b["pipeline"].__class__, "predict_proba", return_value=np.eye(30)[[3]] * 0.5 + 0.5 / 30) as pp:
        r = nu.predict_with_rejection(b, "fever, cough", 30, "Male")
        assert pp.called and r["top3"][0][0] == b["pipeline"].classes_[3]


# ------------------------------------------------------------------ evaluation artefacts
def test_evaluation_json_matches_model(bundle):
    ev = json.loads((ROOT / "models" / "evaluation.json").read_text())
    assert ev["selected_model"] == bundle["meta"]["model_name"] and ev["n_test"] > 3000
    cm = np.array(ev["confusion_matrix"]); assert cm.shape == (30, 30) and cm.sum() == ev["n_test"]
    assert abs(bundle["meta"]["test_accuracy"] - ev["test_metrics"]["accuracy"]) < 1e-9
    assert abs(np.trace(cm) / cm.sum() - ev["test_metrics"]["accuracy"]) < 1e-9


def test_reproduce_test_metrics_from_saved_pipeline(bundle):
    """Rebuild the identical grouped test split and re-score the SAVED pipeline: must equal the stored figures (no leakage, nothing fabricated)."""
    from sklearn.model_selection import StratifiedGroupKFold
    df = pd.read_csv(ROOT / "Healthcare.csv"); df["key"] = df.Symptoms.map(nu.symptom_key)
    dev_idx, test_idx = next(StratifiedGroupKFold(7, shuffle=True, random_state=nu.SEED).split(df[["Symptoms"]], df.Disease, df.key))
    assert not set(df.key.iloc[dev_idx]) & set(df.key.iloc[test_idx])
    te = df.iloc[test_idx]; pred = bundle["pipeline"].predict(te[["Symptoms", "Age", "Gender"]])
    assert abs((pred == te.Disease.values).mean() - bundle["meta"]["test_accuracy"]) < 1e-9


# ------------------------------------------------------------------ Streamlit app
def new_app(b=None):
    st.cache_resource.clear()
    patcher = mock.patch("joblib.load", return_value=b) if b is not None else mock.patch("builtins.id", side_effect=id)
    return patcher


def run_app(b=None, voice=None):
    st.cache_resource.clear()
    ctx = []
    if b is not None: ctx.append(mock.patch("joblib.load", return_value=b))
    if voice is not None:
        calls = {"n": 0}
        def fake_stt(**kw):
            calls["n"] += 1
            return voice if calls["n"] == 1 else None
        ctx.append(mock.patch("streamlit_mic_recorder.speech_to_text", fake_stt))
    for c in ctx: c.start()
    at = AppTest.from_file(APP, default_timeout=60).run()
    return at, ctx


def stop(ctx):
    for c in ctx: c.stop()


def md_text(at): return " ".join(m.value for m in at.markdown)


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_app_loads_without_error():
    at, ctx = run_app(); stop(ctx)
    assert not at.exception and len(at.tabs) == 0
    assert "Don't Know Your Symptoms? Select a Disease" in " ".join(s.value for s in at.subheader)
    assert len(at.selectbox[0].options) == 31 and at.selectbox[0].options[0].startswith("—")   # placeholder + 30 diseases


def test_workflow1_manual_input(bundle):
    at, ctx = run_app()
    at.text_area(key="symptoms").set_value("Fever, headache, cough, sore throat"); at.number_input(key="age").set_value(34); at.radio(key="gender").set_value("Female")
    button(at, "Predict Disease").click(); at.run(); stop(ctx)
    assert not at.exception
    t = md_text(at); assert "Your submission" in t and "fever" in t
    assert UNRELIABLE in t or "Top prediction" in t


def test_workflow1_top3_rendering_with_open_gate(bundle):
    at, ctx = run_app(permissive(bundle))
    at.text_area(key="symptoms").set_value("fever, cough, headache"); button(at, "Predict Disease").click(); at.run(); stop(ctx)
    assert not at.exception
    t = md_text(at)
    for needle in ("Top prediction", "Model confidence", "#2", "#3", "Disease information", "Precautions", "When to consult a doctor", "Warning signs that need urgent medical attention", "not a confirmed diagnosis"):
        assert needle in t, needle


def test_workflow2_voice_text_lands_in_editable_box_and_same_pipeline(bundle):
    at, ctx = run_app(permissive(bundle), voice="I have fever, headache, cough and body pain.")
    assert at.text_area(key="symptoms").value == "I have fever, headache, cough and body pain."          # recognised text shown, editable
    assert "Fever, headache, cough, muscle pain." in md_text(at)                                            # recognised symptom list
    at.text_area(key="symptoms").set_value("I have fever, headache, cough and body pain. and nausea")      # user edits
    button(at, "Predict Disease").click(); at.run(); stop(ctx)
    assert not at.exception and "nausea" in md_text(at) and "Top prediction" in md_text(at)


def test_voice_failure_does_not_crash():
    st.cache_resource.clear()
    with mock.patch("streamlit_mic_recorder.speech_to_text", side_effect=RuntimeError("no mic")):
        at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception and "microphone component failed" in md_text(at)


def test_workflow3_disease_selection_flow_and_safety(bundle):
    seen = {}
    real = nu.predict_with_rejection
    def spy(b, text, age, gender, structured_symptoms=None):
        seen.update(text=text, age=age, gender=gender, structured=structured_symptoms); return real(b, text, age, gender, structured_symptoms)
    st.cache_resource.clear()
    with mock.patch.object(nu, "predict_with_rejection", spy), mock.patch("joblib.load", return_value=permissive(bundle)):
        at = AppTest.from_file(APP, default_timeout=60).run()
        at.selectbox(key="disease_sel").select("Asthma").run()
        t = md_text(at)
        assert "NOT an AI prediction" in t and "not everyone with this condition has every symptom" in t.lower()
        assert "Wheezing" in t or any("Wheezing" in c.value for c in at.caption)                            # associated symptoms shown
        boxes = [c for c in at.checkbox if c.key.startswith("chk_Asthma_")]
        assert len(boxes) >= 2
        assert not any(b.value for b in boxes)                                                               # nothing pre-selected as "yours"
        boxes[0].check(); boxes[1].check(); at.text_input(key="extra_sym").set_value("dizziness")
        button(at, "Confirm selected symptoms").click(); at.run()
        assert at.session_state["confirmed"]["all"] and "dizziness" in at.session_state["confirmed"]["all"]
        at.number_input(key="age3").set_value(40); at.radio(key="gender3").set_value("Male")
        button(at, "Predict from confirmed symptoms").click(); at.run()
        assert not at.exception and "Top prediction" in md_text(at)
        # transparency: model received symptoms + age + gender, and NOT the disease
        assert seen["structured"] == at.session_state["confirmed"]["all"] and seen["age"] == 40 and seen["gender"] == "Male"
        assert "Asthma" not in str(seen) and seen["text"] == ""
        # clear / reset
        button(at, "Clear selection").click(); at.run()
        assert not any(c.value for c in at.checkbox if c.key.startswith("chk_Asthma_"))
        button(at, "Reset").click() if False else None
        at.button(key="reset3").click(); at.run()
        assert at.selectbox(key="disease_sel").value.startswith("—") and at.session_state["confirmed"] is None


def test_workflow3_every_disease_has_info_and_symptom_options():
    for d, info in DISEASE_INFO.items():
        assert all(info[k] for k in ("overview", "symptoms", "care_tips", "precautions", "see_doctor", "urgent")), d
        usable, other = nu.disease_symptom_options(DISEASE_INFO, d)
        assert len(usable) + len(other) == len(info["symptoms"])


def test_app_input_errors_are_friendly(bundle):
    at, ctx = run_app()
    button(at, "Predict Disease").click(); at.run()
    assert not at.exception and "Please enter your symptoms" in md_text(at)
    at.text_area(key="symptoms").set_value("fever"); button(at, "Predict Disease").click(); at.run()
    assert "at least 2 symptoms" in md_text(at)
    at.text_area(key="symptoms").set_value("my phone is broken"); button(at, "Predict Disease").click(); at.run()
    assert "No known symptoms" in md_text(at)
    at.text_area(key="symptoms").set_value("fever, cough"); at.number_input(key="age").set_value(30); button(at, "Predict Disease").click(); at.run(); stop(ctx)
    assert not at.exception
