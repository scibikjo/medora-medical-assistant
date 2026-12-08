import base64
import hashlib
import html
import math
import re
from io import BytesIO
from urllib.parse import urlparse

import requests
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError


st.set_page_config(
    page_title="Medora · Medizinischer Wegweiser",
    page_icon="✳",
    layout="wide",
    initial_sidebar_state="collapsed",
)

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MEDGEMMA_MODEL = "medgemma:4b"
STREAMLIT_VISION_MODEL = "Salesforce/blip-image-captioning-base"
STREAMLIT_TRANSLATION_MODEL = "Helsinki-NLP/opus-mt-en-de"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
HEADERS = {
    "User-Agent": "MedoraMedicalAssistant/1.0 (educational project)",
    "Referer": "http://localhost",
}
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000


def is_streamlit_cloud() -> bool:
    """Return whether the current browser is using a Streamlit Community Cloud URL."""
    try:
        hostname = urlparse(st.context.url).hostname or ""
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False
    return hostname == "streamlit.app" or hostname.endswith(".streamlit.app")


st.markdown(
    """
    <style>
    :root { --ink:#172a27; --muted:#71817c; --green:#23745e; --pale:#eaf4ef; --line:#e4ebe7; }
    html, body, [class*="css"] { font-family:ui-sans-serif,'Segoe UI',sans-serif; color:var(--ink); }
    .stApp { background:linear-gradient(180deg,#f7faf8 0%,#f3f7f5 100%); }
    [data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer { visibility:hidden; height:0; }
    .block-container { max-width:1180px; padding:2rem 2rem 4rem; }
    h1,h2,h3 { font-family:ui-sans-serif,'Segoe UI',sans-serif !important; letter-spacing:-.035em; color:var(--ink); }
    .brand { display:flex; align-items:center; gap:11px; color:#18332c; font-weight:800; letter-spacing:-.03em; font-family:ui-sans-serif,'Segoe UI',sans-serif; font-size:17px; margin-bottom:30px; }
    .brand-mark { width:34px; height:34px; display:grid; place-items:center; border-radius:12px; color:white; background:#23745e; font-size:18px; box-shadow:0 6px 16px #23745e2c; }
    .hero { border-radius:28px; padding:36px 40px; background:radial-gradient(circle at 88% 20%,#ddf0e5 0,transparent 30%),linear-gradient(120deg,#fff 0%,#f4faf6 100%); border:1px solid #e6eee9; box-shadow:0 12px 40px #17372b0a; margin-bottom:25px; }
    .eyebrow { text-transform:uppercase; letter-spacing:.14em; color:var(--green); font-size:11px; font-weight:700; margin-bottom:12px; }
    .hero h1 { font-size:clamp(34px,4vw,48px); line-height:1.08; margin:0 0 12px; }
    .hero p { color:#64756f; max-width:690px; font-size:16px; line-height:1.65; margin:0; }
    .section-label { color:#75857f; text-transform:uppercase; letter-spacing:.12em; font-size:11px; font-weight:700; margin:30px 0 11px; }
    [data-testid="stTabs"] [data-baseweb="tab-list"] { background:#e9efec; border-radius:15px; padding:5px; gap:4px; }
    [data-testid="stTabs"] button[role="tab"] { border-radius:11px; padding:10px 18px; color:#66766f; font-weight:600; }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] { background:white; color:#183d31; box-shadow:0 2px 8px #18372a14; }
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] { display:none; }
    [data-testid="stFileUploader"] section { background:#fff; border:1.5px dashed #b9cec3; border-radius:18px; padding:18px; }
    [data-testid="stFileUploader"] section:hover { border-color:#23745e; }
    [data-testid="stFileUploaderDropzoneInstructions"] small { color:#71817c; }
    .card { background:#fff; border:1px solid var(--line); border-radius:20px; padding:22px 24px; box-shadow:0 8px 26px #17372b08; }
    .notice { border-radius:16px; padding:17px 19px; background:#fff8e9; border:1px solid #f0dfb8; color:#725a2f; line-height:1.55; }
    .urgent { border-radius:18px; padding:19px 21px; background:#fff2ef; border:1px solid #f3d0c9; margin:14px 0 20px; color:#713c35; }
    .urgent strong { color:#9d392e; }
    .result-card { background:#fff; border:1px solid #e5ece8; border-radius:17px; padding:17px 19px; margin:10px 0; }
    .result-title { font-weight:700; font-size:16px; color:#1e3930; margin-bottom:5px; }
    .result-meta { color:#71817c; font-size:13px; line-height:1.55; }
    .stButton>button { border-radius:12px; border:0; background:#23745e; color:white; font-weight:700; padding:.7rem 1rem; transition:.18s ease; }
    .stButton>button:hover { background:#195d4a; color:white; box-shadow:0 7px 18px #23745e28; transform:translateY(-1px); }
    .stButton>button:focus-visible, .stTextInput input:focus-visible, .stTextArea textarea:focus-visible { outline:3px solid #76b49d; outline-offset:2px; }
    [data-testid="stCheckbox"] label { line-height:1.55; }
    .privacy-note { border-left:3px solid #4d8c73; background:#eef6f1; border-radius:0 12px 12px 0; padding:11px 14px; color:#425d50; font-size:13px; line-height:1.55; margin:9px 0 12px; }
    .privacy-note strong { color:#234f3d; }
    .stTextInput input { border-radius:12px; border-color:#dbe5df; background:white; }
    .stTextArea textarea { border-radius:12px; border-color:#dbe5df; }
    .footnote { color:#81908a; font-size:12px; line-height:1.6; margin-top:28px; }
    @media(max-width:700px) { .block-container{padding:1.1rem 1rem 3rem}.hero{padding:25px 22px;border-radius:22px}.card{padding:18px} }
    </style>
    <div class="brand"><div class="brand-mark">✳</div>medora<span style="font-weight:500;color:#81908a;margin-left:-7px">· Medizinischer Wegweiser</span></div>
    <div class="hero"><div class="eyebrow">Orientierung, wenn Fragen auftauchen</div><h1>Ein klarer nächster Schritt.</h1><p>Lade ein Bild für eine vorsichtige KI-Beschreibung hoch oder finde medizinische Anlaufstellen in deiner Nähe. Die App ersetzt keine ärztliche Untersuchung.</p></div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="urgent"><strong>Akuter Notfall?</strong> Bei Lebensgefahr oder sehr starken Beschwerden in Deutschland sofort <a href="tel:112">112 anrufen</a>. Für dringende, nicht lebensbedrohliche Beschwerden außerhalb der Sprechzeiten: <a href="tel:116117">116117</a>.</div>',
    unsafe_allow_html=True,
)


def analyse_image(image_bytes: bytes, question: str, duration: str, symptoms: list, other_context: str) -> str:
    prompt = (
        "Du bist ein vorsichtiger medizinischer Orientierungsassistent. Beschreibe nur sichtbare Merkmale dieses Bildes. "
        "Stelle keine Diagnose, nenne keine Wahrscheinlichkeit und erkläre niemals, es sei sicher oder alles in Ordnung. "
        "Ein Foto kann Beleuchtung, Maßstab, Verlauf und Beschwerden nicht zuverlässig abbilden. "
        "Begleitangaben im Nutzertext sind Selbstauskünfte; kennzeichne sie als berichtet und unterscheide sie klar von Bildbeobachtungen. "
        "Wenn etwas auffällig wirkt, rate zu einer ärztlichen Einschätzung; bei vom Nutzer genannten lebensbedrohlichen Symptomen "
        "empfiehl sofort den örtlichen Notruf. Formuliere ruhig, knapp und verständlich auf Deutsch. "
        "Sprich die Person mit du an. Beschreibe klar erkennbare sichtbare Eigenschaften konkret. "
        "Behaupte nicht, sichtbare Eigenschaften seien nicht erkennbar, wenn du sie gerade beschrieben hast. "
        "Die Grenzen des Bildes betreffen Ursachen, Verlauf und Schwere, nicht bereits genannte sichtbare Merkmale. "
        "Strukturiere ausschließlich mit den Überschriften 'Was auf dem Bild erkennbar ist' und 'Nächster sinnvoller Schritt'. "
        "Liste keine Eigenschaften als unbekannt auf, die im Bild sichtbar oder zuvor bereits beschrieben wurden. "
        "Erfinde keine Messungen, Orte oder Diagnosen. Frage bei fehlendem Kontext nach Beschwerden und Dauer."
    )
    context = []
    if duration.strip():
        context.append(f"Dauer/Verlauf: {duration.strip()}")
    if symptoms:
        context.append(f"Begleitbeschwerden: {', '.join(symptoms)}")
    if other_context.strip():
        context.append(f"Weitere Angaben: {other_context.strip()}")
    user_text = question.strip() or "Bitte beschreibe vorsichtig, was auf dem Bild zu sehen ist."
    if context:
        user_text += "\n\nAngaben der betroffenen Person (nicht direkt aus dem Bild ableiten):\n- " + "\n- ".join(context)

    body = {
        "model": MEDGEMMA_MODEL,
        "messages": [
            {
                "role": "system",
                "content": prompt,
            },
            {
                "role": "user",
                "content": user_text,
                "images": [base64.b64encode(image_bytes).decode("ascii")],
            },
        ],
        "stream": False,
        "keep_alive": "5m",
        "options": {"num_ctx": 2048, "num_predict": 650, "temperature": 0.2},
    }
    response = requests.post(
        OLLAMA_URL,
        headers={"Content-Type": "application/json"},
        json=body,
        timeout=(10, 300),
    )
    if response.status_code == 404:
        raise RuntimeError("MedGemma wurde lokal noch nicht geladen. Öffne PowerShell und führe `ollama pull medgemma:4b` aus.")
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict) or not isinstance(data.get("message"), dict):
        raise RuntimeError("Der KI-Dienst hat eine unerwartete Antwort zurückgegeben. Bitte versuche es erneut.")
    text = data["message"].get("content", "")
    if not isinstance(text, str):
        raise RuntimeError("Der KI-Dienst hat eine unerwartete Antwort zurückgegeben. Bitte versuche es erneut.")
    text = text.strip()
    if not text:
        raise RuntimeError("Die KI hat keine Beschreibung zurückgegeben. Bitte versuche es erneut oder wende dich direkt an eine Arztpraxis.")
    return text


@st.cache_resource(show_spinner=False)
def load_streamlit_vision_model():
    """Load a standard image-captioning model for the public Cloud app."""
    import torch
    from transformers import BlipForConditionalGeneration, BlipProcessor

    torch.set_num_threads(2)
    processor = BlipProcessor.from_pretrained(STREAMLIT_VISION_MODEL)
    model = BlipForConditionalGeneration.from_pretrained(STREAMLIT_VISION_MODEL)
    model.eval()
    return processor, model


@st.cache_resource(show_spinner=False)
def load_caption_translator():
    """Load a small English-to-German translator for BLIP captions."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(STREAMLIT_TRANSLATION_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(STREAMLIT_TRANSLATION_MODEL)
    model.eval()
    return tokenizer, model


def describe_image_with_streamlit_model(
    image_bytes: bytes,
    question: str = "",
    duration: str = "",
    symptoms: list[str] | None = None,
    other_context: str = "",
) -> str:
    """Caption a photo, translate the caption, and keep user notes distinct."""
    import torch

    processor, model = load_streamlit_vision_model()
    with Image.open(BytesIO(image_bytes)) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        image.thumbnail((512, 512))

    inputs = processor(image, "a close-up photo showing", return_tensors="pt")
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=48, num_beams=3)
    english_caption = processor.decode(generated[0], skip_special_tokens=True).strip()
    if not english_caption:
        description = "Das Bildmodell konnte dieses Foto nicht zuverlässig beschreiben. Bitte versuche es mit einem scharfen, gut beleuchteten Bild erneut."
    elif len(english_caption.split()) < 4:
        description = "Das Bildmodell konnte dieses Foto nicht zuverlässig beschreiben. Bitte versuche es mit einem scharfen, gut beleuchteten Bild erneut."
    else:
        translator_tokenizer, translator = load_caption_translator()
        translation_inputs = translator_tokenizer(english_caption, return_tensors="pt", truncation=True)
        with torch.inference_mode():
            translated = translator.generate(**translation_inputs, max_new_tokens=64, num_beams=2)
        description = translator_tokenizer.decode(translated[0], skip_special_tokens=True).strip()
        if len(description.split()) < 4:
            description = "Das Bildmodell konnte dieses Foto nicht zuverlässig beschreiben. Bitte versuche es mit einem scharfen, gut beleuchteten Bild erneut."

    user_details = []
    if question.strip():
        user_details.append(f"Deine Notiz: {question.strip()}")
    if duration.strip():
        user_details.append(f"Dauer: {duration.strip()}")
    if symptoms:
        user_details.append(f"Begleitbeschwerden: {', '.join(symptoms)}")
    if other_context.strip():
        user_details.append(f"Weitere Beobachtungen: {other_context.strip()}")
    notes = "\n".join(f"- {detail}" for detail in user_details)
    notes_section = f"\n\n### Deine zusätzlichen Angaben\n\n{notes}\n\nDiese Angaben stammen von dir und wurden vom Bildmodell nicht ausgewertet." if notes else ""
    return (
        "### Was auf dem Bild erkennbar ist\n\n"
        f"{description}\n\n"
        f"{notes_section}\n\n"
        "### Nächster sinnvoller Schritt\n\n"
        "Diese allgemeine automatische Bildbeschreibung kann sich irren. Sie stellt keine medizinische Einschätzung dar. "
        "Bei Beschwerden besprich sie mit einer erwachsenen Vertrauensperson und einer medizinischen Fachperson."
    )


def reports_severe_breathlessness(*values: str) -> bool:
    """Catch explicit severe breathing distress so a slow model cannot delay help."""
    text = " ".join(str(value or "") for value in values).lower()
    patterns = (
        r"\b(?:starke|schwere|akute|plötzliche) atemnot\b",
        r"\b(?:kaum|keine) luft\b",
        r"\b(?:bekomme|kriege) keine luft\b",
        r"\b(?:ich kann|kann) nicht atmen\b",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            if not re.search(r"\b(?:keine|nicht|ohne)\b.{0,30}$", text[max(0, match.start() - 34):match.start()]):
                return True
    return False


def prepare_image(image_bytes: bytes) -> tuple[Image.Image, bytes]:
    """Validate and normalize an uploaded image before preview or model use."""
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Das Bild darf höchstens 12 MB groß sein. Bitte wähle eine kleinere Datei.")
    try:
        with Image.open(BytesIO(image_bytes)) as candidate:
            if candidate.width * candidate.height > MAX_IMAGE_PIXELS:
                raise ValueError("Das Bild hat eine zu hohe Auflösung. Bitte wähle ein kleineres Bild.")
            candidate.verify()
        with Image.open(BytesIO(image_bytes)) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
    except (UnidentifiedImageError, OSError, EOFError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError("Die Datei konnte nicht als Bild geöffnet werden. Bitte wähle PNG, JPG oder WebP aus.") from error
    image.thumbnail((1400, 1400))
    buffered = BytesIO()
    image.save(buffered, format="JPEG", quality=88, optimize=True)
    return image, buffered.getvalue()


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def geocode(place: str) -> dict:
    response = requests.get(
        NOMINATIM_URL,
        params={"q": place, "format": "jsonv2", "limit": 1, "countrycodes": "de"},
        headers=HEADERS,
        timeout=20,
    )
    response.raise_for_status()
    results = response.json()
    if not isinstance(results, list) or not results or not isinstance(results[0], dict) or not {"lat", "lon"}.issubset(results[0]):
        raise ValueError("Diesen Ort konnten wir nicht finden. Bitte ergänze Stadt, Postleitzahl oder Adresse.")
    location = results[0]
    try:
        latitude, longitude = float(location["lat"]), float(location["lon"])
    except (TypeError, ValueError) as error:
        raise ValueError("Der Kartendienst hat keine gültigen Koordinaten geliefert. Bitte versuche einen anderen Ort.") from error
    if not math.isfinite(latitude) or not math.isfinite(longitude) or not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise ValueError("Der Kartendienst hat keine gültigen Koordinaten geliefert. Bitte versuche einen anderen Ort.")
    location["lat"], location["lon"] = latitude, longitude
    return location


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def find_care_places(latitude: float, longitude: float, radius_m: int = 8000) -> list:
    query = f"""[out:json][timeout:25];
    (node[amenity~\"^(doctors|clinic|hospital)$\"](around:{radius_m},{latitude},{longitude});
     way[amenity~\"^(doctors|clinic|hospital)$\"](around:{radius_m},{latitude},{longitude});
     relation[amenity~\"^(doctors|clinic|hospital)$\"](around:{radius_m},{latitude},{longitude}););
    out center tags;"""
    response = requests.post(OVERPASS_URL, data={"data": query}, headers=HEADERS, timeout=40)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict) or not isinstance(data.get("elements", []), list):
        raise ValueError("Die Kartendienste haben ein unerwartetes Ergebnis geliefert. Bitte versuche es erneut.")
    return data.get("elements", [])


def distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    if not all(math.isfinite(value) for value in (lat1, lon1, lat2, lon2)):
        raise ValueError("Koordinaten müssen gültige Zahlen sein.")
    if not -90 <= lat1 <= 90 or not -90 <= lat2 <= 90 or not -180 <= lon1 <= 180 or not -180 <= lon2 <= 180:
        raise ValueError("Koordinaten liegen außerhalb des gültigen Bereichs.")
    rad = math.pi / 180
    dlat = (lat2 - lat1) * rad
    dlon = (lon2 - lon1) * rad
    value = math.sin(dlat / 2) ** 2 + math.cos(lat1 * rad) * math.cos(lat2 * rad) * math.sin(dlon / 2) ** 2
    value = min(1.0, max(0.0, value))
    return 6371 * 2 * math.atan2(math.sqrt(value), math.sqrt(1 - value))


tab_image, tab_places = st.tabs(["Bild vorsichtig einordnen", "Versorgung in der Nähe"])

with tab_image:
    st.markdown('<div class="section-label">01 · Bildbeschreibung</div>', unsafe_allow_html=True)
    left, right = st.columns([1.05, 0.95], gap="large")
    cloud_mode = is_streamlit_cloud()
    with left:
        if cloud_mode:
            st.info("Diese öffentliche Version beschreibt Bilder mit BLIP und übersetzt die Bildbeschreibung anschließend ins Deutsche. Beide Modelle sind allgemeine Sprachmodelle, nicht medizinisch trainiert, und stellen keine Diagnose. Deine optionalen Angaben erscheinen getrennt von der Bildbeschreibung und werden vom Bildmodell nicht ausgewertet. Beim ersten Bild werden die Modelle geladen; das kann einige Minuten dauern.")
            consent = st.checkbox("Ich bin einverstanden, dass mein Bild und meine optionalen Angaben an den Streamlit-Cloud-Server übertragen und dort verarbeitet werden.")
            uploaded = st.file_uploader(
                "Bild auswählen",
                type=["png", "jpg", "jpeg", "webp"],
                help="PNG, JPG oder WebP · maximal 12 MB",
                disabled=not consent,
            )
            question = st.text_area("Was möchtest du als Notiz festhalten?", placeholder="Zum Beispiel: Welche Frage möchtest du später stellen?", height=90, max_chars=800, disabled=not consent)
            with st.expander("Verlauf und weitere Angaben ergänzen · optional"):
                duration = st.text_input("Seit wann besteht die Veränderung?", placeholder="z. B. seit gestern oder seit zwei Wochen", max_chars=160, disabled=not consent)
                symptoms = st.multiselect(
                    "Welche Beschwerden treten zusätzlich auf?",
                    ["Juckreiz", "Schmerz", "Brennen", "Schwellung", "Blutung", "Fieber", "Nässen", "Taubheit oder Kribbeln"],
                    disabled=not consent,
                )
                other_context = st.text_area("Weitere Beobachtungen", placeholder="z. B. verändert sich die Stelle?", height=75, max_chars=500, disabled=not consent)
            severe_breathlessness_reported = reports_severe_breathlessness(question, duration, " ".join(symptoms), other_context)
            if severe_breathlessness_reported:
                st.error("Du hast starke Atemnot angegeben. Bitte ruf sofort 112 an oder lass eine erwachsene Person den Notruf wählen. Warte nicht auf die KI.")
            st.caption("Deine Angaben werden separat neben der Bildbeschreibung angezeigt, aber nicht vom Bildmodell ausgewertet. Nutze keine Namen oder anderen persönlichen Daten. Besprich echte Beschwerden mit einer erwachsenen Vertrauensperson und einer medizinischen Fachperson.")
        else:
            consent = st.checkbox("Ich bin einverstanden, dass mein Bild lokal an Ollama auf diesem PC übertragen wird.")
            uploaded = st.file_uploader(
                "Bild auswählen",
                type=["png", "jpg", "jpeg", "webp"],
                help="PNG, JPG oder WebP · maximal 12 MB",
                disabled=not consent,
            )
            question = st.text_area("Was möchtest du wissen?", placeholder="Zum Beispiel: Was fällt dir an der sichtbaren Stelle auf?", height=90, max_chars=800)
            with st.expander("Beschwerden und Verlauf ergänzen · optional"):
                duration = st.text_input("Seit wann besteht die Veränderung?", placeholder="z. B. seit gestern oder seit zwei Wochen", max_chars=160)
                symptoms = st.multiselect(
                    "Welche Beschwerden treten zusätzlich auf?",
                    ["Juckreiz", "Schmerz", "Brennen", "Schwellung", "Blutung", "Fieber", "Nässen", "Taubheit oder Kribbeln"],
                )
                other_context = st.text_area("Weitere Beobachtungen", placeholder="z. B. verändert sich die Stelle?", height=75, max_chars=500)
            severe_breathlessness_reported = reports_severe_breathlessness(question, duration, " ".join(symptoms), other_context)
            if severe_breathlessness_reported:
                st.error("Du hast starke Atemnot angegeben. Bitte ruf sofort 112 an oder lass eine erwachsene Person den Notruf wählen. Warte nicht auf die KI.")
            if uploaded:
                st.markdown('<div class="privacy-note"><strong>Was beim Hochladen passiert:</strong> Das Bild bleibt auf diesem PC und wird mit dem lokalen MedGemma-Modell beschrieben.</div>', unsafe_allow_html=True)
        analyse = st.button("Bild beschreiben lassen", width="stretch", disabled=not uploaded or not consent)
    with right:
        if uploaded:
            try:
                original_bytes = uploaded.getvalue()
                image_id = hashlib.sha256(original_bytes).hexdigest()
                if image_id != st.session_state.get("last_image_id"):
                    st.session_state.pop("image_analysis", None)
                    st.session_state.pop("image_error", None)
                    st.session_state["last_image_id"] = image_id
                image, image_bytes = prepare_image(original_bytes)
                st.image(image, caption="Vorschau des ausgewählten Bildes", width="stretch")
            except ValueError as error:
                st.error(str(error))
                image_bytes = None
        else:
            image_bytes = None
            st.markdown('<div class="card"><div class="eyebrow">Gut zu wissen</div><h3>Ein Foto ist nur ein Ausschnitt.</h3><p style="color:#71817c;line-height:1.65">Licht, Kamerawinkel und fehlender Maßstab können die Einschätzung stark verändern. Symptome, Verlauf und eine Untersuchung sind oft entscheidend.</p></div>', unsafe_allow_html=True)
    analysis_signature = None
    if image_bytes:
        active_models = [STREAMLIT_VISION_MODEL, STREAMLIT_TRANSLATION_MODEL] if cloud_mode else [MEDGEMMA_MODEL]
        signature_text = "\0".join([image_id, question, duration, " ".join(symptoms), other_context, *active_models])
        analysis_signature = hashlib.sha256(signature_text.encode("utf-8")).hexdigest()
    if analyse and image_bytes and severe_breathlessness_reported:
        st.session_state.pop("image_analysis", None)
        st.session_state.pop("image_error", None)
        st.session_state.pop("image_analysis_signature", None)
        st.session_state.pop("image_error_signature", None)
    elif analyse and image_bytes:
        st.session_state.pop("image_analysis", None)
        st.session_state.pop("image_error", None)
        spinner_text = "Lade Bild- und Übersetzungsmodell …" if cloud_mode else "Die KI erstellt eine vorsichtige Bildbeschreibung …"
        with st.spinner(spinner_text):
            try:
                if cloud_mode:
                    st.session_state["image_analysis"] = describe_image_with_streamlit_model(
                        image_bytes, question, duration, symptoms, other_context
                    )
                else:
                    st.session_state["image_analysis"] = analyse_image(image_bytes, question, duration, symptoms, other_context)
                st.session_state["image_analysis_signature"] = analysis_signature
            except requests.Timeout:
                st.session_state["image_error"] = "Der KI-Dienst hat nicht rechtzeitig geantwortet. Bitte versuche es später erneut."
                st.session_state["image_error_signature"] = analysis_signature
            except requests.RequestException:
                if cloud_mode:
                    st.session_state["image_error"] = "Ein Cloud-Modell konnte nicht heruntergeladen werden. Bitte versuche es später erneut."
                else:
                    st.session_state["image_error"] = "Der lokale MedGemma-Dienst antwortet nicht. Prüfe, ob Ollama läuft; das Modell kann beim ersten Start einige Minuten zum Laden brauchen."
                st.session_state["image_error_signature"] = analysis_signature
            except RuntimeError as error:
                st.session_state["image_error"] = str(error)
                st.session_state["image_error_signature"] = analysis_signature
            except Exception:
                if cloud_mode:
                    st.session_state["image_error"] = "Das Bild- oder Übersetzungsmodell konnte nicht geladen oder ausgeführt werden. Bitte versuche es später erneut."
                else:
                    st.session_state["image_error"] = "Die Bildanalyse ist fehlgeschlagen. Bitte versuche es erneut."
                st.session_state["image_error_signature"] = analysis_signature
    if st.session_state.get("image_error") and st.session_state.get("image_error_signature") == analysis_signature:
        st.error(st.session_state["image_error"])
    if st.session_state.get("image_analysis") and st.session_state.get("image_analysis_signature") == analysis_signature:
        st.markdown('<div class="section-label">KI-Bildbeschreibung</div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(st.session_state["image_analysis"])
        st.caption("KI-generierte Orientierung, keine Diagnose. Ein Foto allein zeigt weder die Ursache noch den Verlauf sicher. Bitte besprich Beschwerden oder Veränderungen mit einer medizinischen Fachperson.")

with tab_places:
    st.markdown('<div class="section-label">02 · Medizinische Anlaufstellen</div>', unsafe_allow_html=True)
    st.markdown('<div class="card"><h3 style="margin-top:0">Finde eine Praxis oder Klinik.</h3><p style="color:#71817c;line-height:1.6">Suche mit Stadt, Postleitzahl oder Adresse. Die Treffer stammen aus OpenStreetMap und können unvollständig oder veraltet sein. Bitte Öffnungszeiten und Erreichbarkeit vor dem Besuch prüfen.</p></div>', unsafe_allow_html=True)
    place_col, button_col = st.columns([4, 1], vertical_alignment="bottom")
    with place_col:
        place = st.text_input("Ort für die Suche", placeholder="z. B. Lübeck oder 10115 Berlin", max_chars=120)
        st.caption("Dein Suchbegriff wird an OpenStreetMap gesendet. Eine Stadt oder Postleitzahl reicht meist.")
    with button_col:
        search = st.button("Anlaufstellen suchen", width="stretch")
    if search:
        if not place.strip():
            st.warning("Gib bitte einen Ort ein.")
        else:
            with st.spinner("Suche in OpenStreetMap …"):
                try:
                    location = geocode(place.strip())
                    hits = find_care_places(float(location["lat"]), float(location["lon"]))
                    results = []
                    for hit in hits:
                        if not isinstance(hit, dict):
                            continue
                        tags = hit.get("tags", {})
                        if not isinstance(tags, dict):
                            tags = {}
                        coords = hit.get("center", hit)
                        if not isinstance(coords, dict) or "lat" not in coords or "lon" not in coords:
                            continue
                        latitude, longitude = float(coords["lat"]), float(coords["lon"])
                        if not math.isfinite(latitude) or not math.isfinite(longitude) or not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
                            continue
                        coords = {"lat": latitude, "lon": longitude}
                        results.append((distance_km(float(location["lat"]), float(location["lon"]), latitude, longitude), tags or {}, coords))
                    st.session_state["care_results"] = sorted(results, key=lambda item: item[0])[:12]
                    st.session_state["care_origin"] = location.get("display_name", place.strip())
                    st.session_state.pop("care_error", None)
                except requests.Timeout:
                    st.session_state["care_error"] = "Die Kartendienste antworten gerade nicht rechtzeitig. Bitte versuche es später erneut."
                except requests.RequestException:
                    st.session_state["care_error"] = "Die Kartendienste sind gerade nicht erreichbar. Bitte versuche es später erneut."
                except (KeyError, ValueError) as error:
                    st.session_state["care_error"] = str(error)
    if st.session_state.get("care_error"):
        st.error(st.session_state["care_error"])
    if "care_results" in st.session_state:
        st.caption(f"Suchgebiet: {st.session_state.get('care_origin', '')} · Luftlinienentfernung ab Suchpunkt")
        results = st.session_state["care_results"]
        if not results:
            st.info("In den OpenStreetMap-Daten wurden im Suchradius keine passenden Einträge gefunden. Suche in einer größeren Stadt oder nutze 116117.de.")
        for km, tags, coords in results:
            name = html.escape(str(tags.get("name") or "Medizinische Anlaufstelle"))
            kind = {"doctors": "Arztpraxis", "clinic": "Klinik", "hospital": "Krankenhaus"}.get(str(tags.get("amenity")), "Medizinische Anlaufstelle")
            address_text = " ".join(filter(None, [str(tags[key]) for key in ("addr:street", "addr:housenumber", "addr:postcode", "addr:city") if tags.get(key)]))
            address = html.escape(address_text)
            details = [kind, f"ca. {km:.1f} km" + (f" · {address}" if address else ""), "Öffnungszeiten bitte direkt prüfen"]
            map_url = f"https://www.openstreetmap.org/?mlat={coords['lat']}&mlon={coords['lon']}#map=17/{coords['lat']}/{coords['lon']}"
            st.markdown(f'<div class="result-card"><div class="result-title">{name}</div><div class="result-meta">{" · ".join(details)}<br><a href="{map_url}" target="_blank" rel="noopener noreferrer">Auf OpenStreetMap ansehen ↗</a></div></div>', unsafe_allow_html=True)
        st.caption("Kartendaten © OpenStreetMap-Mitwirkende · Entfernungen sind Luftlinie und keine Fahrzeit.")

st.markdown('<div class="footnote">Medora unterstützt bei der Orientierung. Die KI kann sich irren und ersetzt keine Ärztin, keinen Arzt und keine Notfallversorgung. Bei Unsicherheit hilft eine erwachsene Vertrauensperson, Hausarztpraxis oder der ärztliche Bereitschaftsdienst weiter.</div>', unsafe_allow_html=True)
