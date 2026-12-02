# Healthcare NLP – Disease Prediction from Symptoms, Age and Gender

Educational prototype (not a diagnostic tool). Python · scikit-learn · Streamlit.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py                 # the app (loads models/healthcare_pipeline.joblib)
jupyter nbconvert --to notebook --execute --inplace Healthcare_NLP.ipynb   # optional: retrain (~20 min), rewrites models/
python -m pytest -q tests            # 30 tests: NLP, model, reliability gate, all three app workflows
```
Voice input uses the browser microphone (Chrome/Edge, microphone permission, internet for speech-to-text). Typing always works.

## Files
| File | Purpose |
|---|---|
| `Healthcare.csv` | Your original dataset, byte-identical (MD5 `8c2c26f1fb89405c724c713edcb69896`). Never modified. |
| `Healthcare_NLP.ipynb` | Data/label-conflict analysis, grouped leakage-free splits, 10 models × 4 feature combinations, calibration, validation thresholds, test evaluation, saving. |
| `nlp_utils.py` | Symptom recognition (synonyms, typos, negation, multi-symptom), validation, reliability gate, single prediction function, voice helper. |
| `disease_info.py` | Separate, transparent, hand-written disease information (overview, symptoms, care tips, precautions, when to see a doctor, urgent signs). Not learned from the CSV and not used by the classifier. Have a clinician review it before any real use. |
| `app.py` | Streamlit UI: type / voice / "Select a disease" workflows, Top-3 output, disease information. |
| `models/healthcare_pipeline.joblib` | Calibrated pipeline (raw Symptoms, Age, Gender in -> probabilities out) + reliability thresholds + metadata. |
| `models/evaluation.json`, `*.csv`, `confusion_matrix_test.png` | Real metrics produced by the notebook. |

## Important result
The labels in `Healthcare.csv` carry **no detectable relationship** with symptoms, age or gender (no symptom is significantly associated with Disease after
correction; 98% of repeated symptom sets have conflicting labels; every model scores at chance level and a model trained on shuffled labels scores the same).
The reliability gate was therefore validated on held-out data and **stays closed**: the app reports "Unable to make a reliable disease prediction…"
instead of guessing. If you later replace the data with labels that do contain signal, re-run the notebook; the gate opens automatically only if validation
data prove the reliability target (95% lower bound of selective accuracy ≥ 60%).
