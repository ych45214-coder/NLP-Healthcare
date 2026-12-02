"""Shared symptom preprocessing, input validation, reliability gate and voice helpers.

Used by BOTH the notebook (training / evaluation) and app.py (prediction / display), so training and the
application can never drift apart. Nothing here imports Streamlit and the only dependencies are numpy,
pandas, scikit-learn (and optionally SpeechRecognition for voice).

Sections
  1. Symptom recognition      extract_symptoms(), clean_text(), symptom_texts()
  2. Input validation         validate_symptom_text(), validate_patient()
  3. Prediction + reliability predict_with_rejection(), apply_reliability_gate()
  4. Disease information      disease_symptom_options()
  5. Voice                    transcribe_audio()
"""
import io
import re
from difflib import get_close_matches

import numpy as np

# --------------------------------------------------------------------------------------
# 1. Symptom recognition
#    The 28 canonical symptoms are exactly the phrases that occur in Healthcare.csv.
#    Synonyms / everyday phrasings are mapped onto them with word-boundary regexes (no substring accidents).
# --------------------------------------------------------------------------------------
CANONICAL_SYMPTOMS = (
    "abdominal pain", "anxiety", "appetite loss", "back pain", "blurred vision", "chest pain", "cough",
    "depression", "diarrhea", "dizziness", "fatigue", "fever", "headache", "insomnia", "joint pain",
    "muscle pain", "nausea", "rash", "runny nose", "shortness of breath", "sneezing", "sore throat",
    "sweating", "swelling", "tremors", "vomiting", "weight gain", "weight loss",
)

# canonical symptom -> list of regular expressions over normalised text (lower-case letters and spaces)
_PATTERNS = {
    "abdominal pain": [r"abdominal (?:pain|pains|cramps?|ache|discomfort)", r"(?:stomach|belly|tummy|abdomen) (?:pain|pains|ache|aches|cramps?|hurts?)",
                       r"stomach ?ache", r"belly ?ache", r"tummy ?ache", r"(?:pain|ache|cramps?|discomfort) (?:in|on|around) (?:my |the )?(?:stomach|belly|tummy|abdomen)"],
    "anxiety": [r"anxiety", r"anxious", r"nervousness", r"nervous", r"panic attacks?", r"panicky", r"feeling on edge"],
    "appetite loss": [r"(?:loss|lack) of appetite", r"appetite loss", r"(?:no|poor|low|reduced|decreased) appetite", r"not hungry",
                      r"(?:lost|losing) (?:my )?appetite", r"(?:dont|do not|didnt) feel like eating", r"off (?:my )?food"],
    "back pain": [r"back ?pains?", r"back ?aches?", r"(?:lower|upper) back (?:pain|ache)", r"(?:pain|ache) (?:in|on) (?:my |the )?(?:lower |upper )?back", r"(?:sore|stiff) back", r"back hurts?"],
    "blurred vision": [r"blurred vision", r"blurry vision", r"vision (?:is |gets |getting )?(?:blurred|blurry)", r"blurry eyes", r"blurred eyes", r"(?:cant|cannot|unable to) see clearly", r"dim vision"],
    "chest pain": [r"chest (?:pain|pains|ache|discomfort|tightness|pressure|hurts?)", r"(?:pain|ache|discomfort|tightness|pressure) (?:in|on|around) (?:my |the )?chest",
                   r"tight chest", r"heart pain"],
    "cough": [r"cough", r"coughing", r"coughs", r"hacking cough"],
    "depression": [r"depression", r"depressed", r"low mood", r"feeling (?:down|low|sad|hopeless)", r"sadness", r"hopeless(?:ness)?", r"persistent(?:ly)? sad"],
    "diarrhea": [r"diarrh?oea", r"diarrhea", r"loose (?:stools?|motions?|bowels?)", r"watery (?:stools?|motions?)", r"runny stools?"],
    "dizziness": [r"dizziness", r"dizzy", r"light ?headed(?:ness)?", r"vertigo", r"head (?:is )?spinning", r"giddy", r"giddiness"],
    "fatigue": [r"fatigue", r"fatigued", r"tired(?:ness)?", r"exhaust(?:ed|ion)", r"weakness", r"feeling weak", r"weak", r"lethargy", r"lethargic",
                r"worn out", r"(?:no|low|lack of) energy"],
    "fever": [r"fever(?:s|ish)?", r"high temperature", r"(?:running|have|having|got) a temperature", r"febrile", r"pyrexia"],
    "headache": [r"head ?aches?", r"migraines?", r"head (?:pain|hurts?|is pounding|is throbbing)", r"(?:pain|ache) in (?:my |the )?head", r"throbbing head"],
    "insomnia": [r"insomnia", r"(?:cant|cannot|unable to|trouble|difficulty|problems?) (?:to )?sleep(?:ing)?", r"sleepless(?:ness)?", r"poor sleep",
                 r"not sleeping(?: well)?", r"(?:sleep|sleeping) (?:problems?|difficulty|difficulties)"],
    "joint pain": [r"joint (?:pains?|ache|aches|stiffness)", r"(?:painful|aching|stiff|sore) joints?", r"arthralgia",
                   r"(?:knee|elbow|wrist|ankle|hip) (?:pain|pains|ache|aches)", r"(?:pain|ache) in (?:my |the )?(?:joints?|knees?|elbows?|wrists?|ankles?|hips?)"],
    "muscle pain": [r"muscle (?:pains?|aches?|soreness|cramps?)", r"(?:sore|aching|painful) muscles?", r"myalgia", r"body (?:pains?|aches?)", r"(?:whole )?body (?:is )?aching", r"aching body"],
    "nausea": [r"nausea", r"nauseous", r"nauseated", r"queasy", r"feel(?:ing)? sick", r"sick to my stomach", r"sick feeling"],
    "rash": [r"rash(?:es)?", r"skin rash", r"hives", r"itchy (?:skin|rash|spots)", r"skin itching", r"itching", r"itchy", r"red (?:spots|patches) on (?:my |the )?skin", r"skin irritation"],
    "runny nose": [r"runny nose", r"running nose", r"nose (?:is )?running", r"nasal discharge", r"sniffles", r"(?:stuffy|blocked|congested|stuffed up) nose", r"nasal congestion", r"nose (?:is )?(?:blocked|stuffy)"],
    "shortness of breath": [r"shortness of breath", r"short of breath", r"breathless(?:ness)?", r"(?:difficulty|trouble|problems?|hard) (?:in |to |with )?breathing",
                            r"(?:cant|cannot|unable to) breathe", r"breathing (?:difficulty|problems?|is difficult|is hard)", r"out of breath", r"gasping for (?:air|breath)", r"hard to breathe"],
    "sneezing": [r"sneez(?:e|es|ing)"],
    "sore throat": [r"sore throat", r"throat (?:pain|ache|hurts?|is sore|irritation)", r"(?:scratchy|painful|itchy) throat", r"(?:pain|soreness) (?:in|of) (?:my |the )?throat"],
    "sweating": [r"sweating", r"sweats", r"sweaty", r"night sweats", r"excessive sweating", r"perspiring", r"profuse sweating"],
    "swelling": [r"swelling", r"swollen", r"swells", r"puffiness", r"puffy", r"edema", r"oedema"],
    "tremors": [r"tremors?", r"trembling", r"shaking", r"shaky", r"shakiness", r"shivering"],
    "vomiting": [r"vomit(?:ing|ed|s)?", r"throwing up", r"threw up", r"throw up", r"puking", r"puke", r"being sick"],
    "weight gain": [r"weight gain", r"(?:gaining|gained|putting on) weight", r"put on weight"],
    "weight loss": [r"weight loss", r"(?:losing|lost) weight", r"unintentional weight loss", r"weight (?:is )?(?:dropping|falling)"],
}
_COMPILED = []
for _canon, _pats in _PATTERNS.items():
    # longest alternatives first so e.g. "lower back pain" wins over "back pain"
    for _p in sorted(_pats, key=len, reverse=True):
        _COMPILED.append((_canon, re.compile(r"(?<![a-z])(?:" + _p + r")(?![a-z])")))

NEGATION_WORDS = frozenset({"no", "not", "without", "never", "denies", "denied", "nor", "dont", "doesnt", "didnt", "isnt", "wasnt", "havent", "hasnt", "negative", "free"})
# words that are harmless filler around symptoms and must NOT be reported as "unrecognised"
FILLER = frozenset("""i im ive my me mine a an the of in on at to for with and or but also some very really quite bit little lot lots feel feeling
feels felt have has had having am is are was were be been being get getting got gets since from about around mostly mainly today yesterday
tonight morning evening night last past days day weeks week months month years year few couple several lately recently often sometimes always
constantly severe mild bad terrible slight slightly mildly extreme extremely heavy persistent frequent recurring current currently suffering
suffer suffered experience experiencing experienced it its this that these those there here and plus along together as well too then so
please symptoms symptom problem problems issue issues am my own like seem seems seeming can could cant cannot would should might may do does did
dont doesnt didnt not no without never nor free of off up down out over under more less much many most another other one two three
keep keeps properly only just hands hand feet foot legs leg arms arm face eyes eye ankles ankle knees knee patient person he she they we you your his her their our us hurts hurt hurting pain pains ache aches aching sore painful since all long time""".split())

_VOCAB_WORDS = sorted({w for _, rx in _COMPILED for w in re.findall(r"[a-z]{5,}", rx.pattern.replace("?:", " ")) if w not in {"cannot"}} |
                      {w for c in CANONICAL_SYMPTOMS for w in c.split() if len(w) >= 5})
# real English words that are close to symptom words - never "corrected" into a symptom
_NO_CORRECT = frozenset("paint paints count counts mouth mouths tough rough fewer severe sever never fever's shake shape sleep sleeps sleepy weigh weight weights "
                        "swell cough's couch touch badly barely backs bucks hard heart hearts heat heats breath breathe chess chestnut".split())


def normalize(text) -> str:
    """lower-case, drop apostrophes, squeeze repeated letters (feverrrr), remove digits/punctuation, keep clause separators."""
    text = str(text).lower().replace("’", "'").replace("'", "")
    text = text.replace("&", " and ")
    text = re.sub(r"(.)\1{2,}", r"\1", text)
    text = re.sub(r"[^a-z,;.\n/\s]", " ", text)
    return text


_CLAUSE_SPLIT = re.compile(r"[,;.\n/]+|\band\b|\bbut\b|\bwith\b|\balso\b|\bplus\b|\bas well as\b")


def _correct_tokens(tokens):
    """Fix typos by snapping unknown words to close symptom words (difflib). Conservative: length >= 5,
    same first letter, ratio >= 0.82, and never for ordinary English words."""
    out, fixes = [], []
    known = set(_VOCAB_WORDS) | FILLER | NEGATION_WORDS
    for t in tokens:
        if len(t) >= 5 and t not in known and t not in _NO_CORRECT:
            cand = [c for c in get_close_matches(t, _VOCAB_WORDS, n=1, cutoff=0.82) if c[0] == t[0] and abs(len(c) - len(t)) <= 2]
            if not cand:   # transposed letters ("couhg") - same letters, same first letter
                cand = [c for c in _VOCAB_WORDS if len(c) == len(t) and c[0] == t[0] and sorted(c) == sorted(t)]
            if cand:
                fixes.append((t, cand[0]))
                t = cand[0]
        out.append(t)
    return out, fixes


def extract_symptoms(text) -> dict:
    """Recognise symptoms in free text (typed or spoken).

    Returns dict(present=[canonical...] in order of appearance, negated=[...], unrecognised=[text pieces],
    corrected=[(typo, fix)...]). Handles lists ("fever, cough and headache"), synonyms ("throwing up" -> vomiting),
    typos ("hedache" -> headache) and simple negation ("no fever", "without cough", "not having headache")."""
    present, negated, unrecognised, corrected = [], [], [], []
    for clause in _CLAUSE_SPLIT.split(normalize(text)):
        tokens, fixes = _correct_tokens(clause.split())
        corrected += fixes
        clause_txt = " ".join(tokens)
        if not clause_txt:
            continue
        hits = []  # (start, end, canonical)
        for canon, rx in _COMPILED:
            for m in rx.finditer(clause_txt):
                if not any(s < m.end() and m.start() < e for s, e, _ in hits):   # no overlaps; longest pattern was tried first per symptom
                    hits.append((m.start(), m.end(), canon))
        hits.sort()
        covered = [False] * len(clause_txt)
        for s, e, canon in hits:
            for i in range(s, e):
                covered[i] = True
            before = clause_txt[:s].split()[-4:]
            if any(b in NEGATION_WORDS for b in before) or re.search(r"\b(?:free of|negative for)\s*$", clause_txt[:s]):
                if canon not in negated:
                    negated.append(canon)
            elif canon not in present:
                present.append(canon)
        left = [w for w, (a, b) in _word_spans(clause_txt) if not any(covered[a:b]) and w not in FILLER and w not in NEGATION_WORDS]
        if left:
            unrecognised.append(" ".join(left))
    negated = [n for n in negated if n not in present]
    return {"present": present, "negated": negated, "unrecognised": unrecognised, "corrected": corrected}


def _word_spans(txt):
    return [(m.group(0), (m.start(), m.end())) for m in re.finditer(r"[a-z]+", txt)]


def clean_text(text) -> str:
    """Model text: recognised canonical symptoms joined by ', ' (identical for training and prediction)."""
    return ", ".join(extract_symptoms(text)["present"])


_CANON_SET = frozenset(CANONICAL_SYMPTOMS)


def symptom_texts(values):
    """Vectorised clean_text used inside the sklearn pipeline (FunctionTransformer).
    Fast path: dataset rows already consist of canonical symptoms only, so they are passed through directly."""
    out = []
    for v in np.asarray(values, dtype=object).ravel():
        parts = [p.strip().lower() for p in str(v).split(",") if p.strip()]
        out.append(", ".join(dict.fromkeys(parts)) if parts and all(p in _CANON_SET for p in parts) else clean_text(v))
    return np.array(out, dtype=object)


def phrase_tokenizer(text):
    """Tokenizer for TF-IDF at symptom-phrase level: 'back pain, fever' -> ['back_pain', 'fever'] (top-level so it pickles)."""
    return [p.strip().replace(" ", "_") for p in str(text).split(",") if p.strip()]


def symptom_key(text) -> str:
    """Order-independent key of a symptom combination (used for grouped splitting / duplicate analysis)."""
    return "|".join(sorted(set(p.strip() for p in clean_text(text).split(",") if p.strip())))


def format_symptom_list(symptoms) -> str:
    s = ", ".join(symptoms)
    return s[:1].upper() + s[1:] + ("." if s else "")


# --------------------------------------------------------------------------------------
# 2. Input validation
# --------------------------------------------------------------------------------------
GENDER_OPTIONS = ("Male", "Female", "Other")     # exactly the values in Healthcare.csv
AGE_MIN, AGE_MAX, AGE_DEFAULT = 0, 120, 30
MAX_CHARS = 1000
MIN_SYMPTOMS = 2                                 # a single symptom is too little information for any classifier here
SEED = 42


def validate_symptom_text(text):
    """Friendly error message if the text cannot be used, otherwise None."""
    if text is None or not str(text).strip():
        return "Please enter your symptoms."
    text = str(text)
    if len(text) > MAX_CHARS:
        return f"Input is too long (max {MAX_CHARS} characters)."
    if not re.search(r"[A-Za-z]{3,}", text):
        return "Input contains no readable words. Describe symptoms in words, e.g. 'fever, cough'."
    return None


def validate_patient(age, gender):
    """Returns (age:int|None, gender:str|None, error:str|None)."""
    try:
        age_i = int(age)
        if isinstance(age, float) and age != age_i:
            raise ValueError
    except (TypeError, ValueError):
        return None, None, "Age must be a whole number."
    if not AGE_MIN <= age_i <= AGE_MAX:
        return None, None, f"Age must be between {AGE_MIN} and {AGE_MAX}."
    if gender not in GENDER_OPTIONS:
        return None, None, "Please choose one of: " + ", ".join(GENDER_OPTIONS) + "."
    return age_i, gender, None


# --------------------------------------------------------------------------------------
# 3. Prediction with a reliability gate
# --------------------------------------------------------------------------------------
UNRELIABLE_MESSAGE = ("Unable to make a reliable disease prediction. Please provide more accurate symptom details "
                      "or consult a healthcare professional.")


def apply_reliability_gate(proba, classes, rule: dict, k: int = 3) -> dict:
    """Pure function (also used on validation data in the notebook): Top-k + margin + threshold decision.
    A prediction is reliable only if the gate is enabled AND top-1 probability >= min_confidence AND
    (top-1 - top-2) >= min_margin. Thresholds were chosen on validation data (see notebook)."""
    proba = np.asarray(proba, dtype=float)
    order = np.argsort(proba)[::-1]
    top = [(str(classes[i]), float(proba[i])) for i in order[:k]]
    margin = top[0][1] - top[1][1] if len(top) > 1 else top[0][1]
    reliable = (bool(rule.get("enabled", False)) and top[0][1] >= rule.get("min_confidence", 2.0)
                and margin >= rule.get("min_margin", 2.0))
    return {"top3": top, "confidence": top[0][1], "margin": margin, "reliable": reliable}


def predict_with_rejection(bundle: dict, text: str, age, gender, structured_symptoms=None) -> dict:
    """The ONE prediction path used by manual typing, voice and the disease-selection workflow.

    status: 'invalid' (input unusable) | 'uncertain' (model abstains) | 'ok'.
    `structured_symptoms` (list of canonical symptoms from checkboxes) is merged with symptoms recognised in `text`.
    The selected disease of workflow 3 is never an argument here."""
    import pandas as pd
    found = extract_symptoms(text or "")
    present = list(dict.fromkeys(list(structured_symptoms or []) + found["present"]))
    base = {"recognised": present, "negated": found["negated"], "unrecognised": found["unrecognised"], "corrected": found["corrected"]}
    if not present:
        if not (structured_symptoms or str(text or "").strip()):
            return {**base, "status": "invalid", "message": "Please enter your symptoms."}
        error = validate_symptom_text(text) if not structured_symptoms else None
        msg = error or ("Only negated symptoms were found, so there is nothing to analyse." if found["negated"]
                        else "No known symptoms were recognised. Try phrases such as 'fever, cough, headache'.")
        return {**base, "status": "invalid", "message": msg}
    error = validate_symptom_text(text) if (text and str(text).strip()) else None
    if error:
        return {**base, "status": "invalid", "message": error}
    if len(present) < MIN_SYMPTOMS:
        return {**base, "status": "invalid", "message": f"Please describe at least {MIN_SYMPTOMS} symptoms, so the model has something to work with."}
    pipe = bundle["pipeline"]
    row = pd.DataFrame({"Symptoms": [", ".join(present)], "Age": [age], "Gender": [gender]})
    proba = pipe.predict_proba(row)[0]
    gate = apply_reliability_gate(proba, pipe.classes_, bundle.get("reliability", {}))
    out = {**base, "top3": gate["top3"], "confidence": gate["confidence"], "margin": gate["margin"]}
    if not gate["reliable"]:
        return {**out, "status": "uncertain", "message": UNRELIABLE_MESSAGE}
    return {**out, "status": "ok", "disease": gate["top3"][0][0], "message": ""}


# --------------------------------------------------------------------------------------
# 4. Disease information -> selectable symptoms (workflow 3)
# --------------------------------------------------------------------------------------
def disease_symptom_options(disease_info: dict, disease: str):
    """Split the curated 'commonly associated symptoms' of a disease into
    (usable, other): usable = [(display_text, canonical_symptom)] that the model understands,
    other = display texts the model has no input for (still shown as general information)."""
    usable, other = [], []
    for s in disease_info.get(disease, {}).get("symptoms", []):
        found = extract_symptoms(s)["present"]
        (usable if found else other).append((s, found[0]) if found else s)
    return usable, other


# --------------------------------------------------------------------------------------
# 5. Voice (speech -> text). Raises VoiceError with a friendly message on every failure.
# --------------------------------------------------------------------------------------
class VoiceError(Exception):
    """Friendly, user-displayable voice-input error."""


def transcribe_audio(wav_bytes: bytes, language: str = "en-US") -> str:
    """Convert a recorded WAV clip to text with SpeechRecognition (Google Web Speech API, needs internet).
    The text is only a draft: the app shows it in an editable box."""
    try:
        import speech_recognition as sr
    except ImportError:
        raise VoiceError("Speech recognition needs one extra package: pip install SpeechRecognition (typing still works).")
    if not wav_bytes:
        raise VoiceError("No audio was recorded. Please try again.")
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
            audio = recognizer.record(source)
    except Exception:
        raise VoiceError("The recording could not be read. Please record again (WAV audio).")
    try:
        text = recognizer.recognize_google(audio, language=language)
    except sr.UnknownValueError:
        raise VoiceError("Sorry, the speech could not be understood. Please speak clearly and try again, or type your symptoms.")
    except sr.RequestError:
        raise VoiceError("The speech-recognition service could not be reached. Check your internet connection or type your symptoms.")
    except Exception:
        raise VoiceError("Speech recognition failed unexpectedly. Please type your symptoms instead.")
    return text.strip()[:MAX_CHARS]
