import hashlib
import html
import math
import re
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError


st.set_page_config(
    page_title="Medora · Bildklassen-Demo",
    page_icon="✳",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "teachable_machine"
MODEL_PATH = MODEL_DIR / "model.savedmodel"
LABELS_PATH = MODEL_DIR / "labels.txt"
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
UNCERTAIN_BELOW = 0.65
REASSURING_CLASS = re.compile(r"\b(gesund|healthy|normal|unauffällig|alles\s+gut|kein\s+befund)\b", re.IGNORECASE)


st.markdown(
    """
    <style>
    :root { --ink:#172a27; --muted:#71817c; --green:#23745e; --pale:#eaf4ef; --line:#e4ebe7; }
    html, body, [class*="css"] { font-family:ui-sans-serif,'Segoe UI',sans-serif; color:var(--ink); }
    .stApp { background:linear-gradient(180deg,#f7faf8 0%,#f3f7f5 100%); }
    [data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer { visibility:hidden; height:0; }
    .block-container { max-width:1100px; padding:2rem 2rem 4rem; }
    h1,h2,h3 { font-family:ui-sans-serif,'Segoe UI',sans-serif !important; letter-spacing:-.035em; color:var(--ink); }
    .brand { display:flex; align-items:center; gap:11px; color:#18332c; font-weight:800; letter-spacing:-.03em; font-size:17px; margin-bottom:30px; }
    .brand-mark { width:34px; height:34px; display:grid; place-items:center; border-radius:12px; color:white; background:#23745e; font-size:18px; }
    .hero { border-radius:26px; padding:34px 38px; background:radial-gradient(circle at 88% 20%,#ddf0e5 0,transparent 30%),linear-gradient(120deg,#fff 0%,#f4faf6 100%); border:1px solid #e6eee9; box-shadow:0 12px 40px #17372b0a; margin-bottom:24px; }
    .eyebrow { text-transform:uppercase; letter-spacing:.14em; color:var(--green); font-size:11px; font-weight:700; margin-bottom:12px; }
    .hero h1 { font-size:clamp(32px,4vw,44px); line-height:1.08; margin:0 0 12px; }
    .hero p { color:#64756f; max-width:730px; font-size:16px; line-height:1.65; margin:0; }
    .card { background:#fff; border:1px solid var(--line); border-radius:20px; padding:22px 24px; box-shadow:0 8px 26px #17372b08; }
    .privacy-note { border-left:3px solid #4d8c73; background:#eef6f1; border-radius:0 12px 12px 0; padding:11px 14px; color:#425d50; font-size:13px; line-height:1.55; margin:9px 0 12px; }
    .stButton>button { border-radius:12px; border:0; background:#23745e; color:white; font-weight:700; padding:.7rem 1rem; }
    .stButton>button:hover { background:#195d4a; color:white; }
    .footnote { color:#71817c; font-size:13px; line-height:1.65; margin-top:26px; }
    @media(max-width:700px) { .block-container{padding:1.1rem 1rem 3rem}.hero{padding:24px 21px;border-radius:22px}.card{padding:18px} }
    </style>
    <div class="brand"><div class="brand-mark">✳</div>medora<span style="font-weight:500;color:#81908a;margin-left:-7px">· Bildklassen-Demo</span></div>
    <div class="hero"><div class="eyebrow">Zweite Variante · Teachable Machine</div><h1>Ein Bild, eine Modellklasse.</h1><p>Diese Demo zeigt, welcher Trainingsklasse das exportierte Bildmodell ein Foto zuordnet. Sie erstellt keine Diagnose und kann sichtbare Veränderungen übersehen oder falsch einordnen.</p></div>
    """,
    unsafe_allow_html=True,
)


def prepare_image(image_bytes: bytes) -> tuple[Image.Image, bytes]:
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Das Bild ist größer als 12 MB. Bitte wähle eine kleinere Datei.")
    try:
        with Image.open(BytesIO(image_bytes)) as candidate:
            if candidate.width * candidate.height > MAX_IMAGE_PIXELS:
                raise ValueError("Das Bild hat eine zu hohe Auflösung. Bitte wähle ein kleineres Bild.")
            image = ImageOps.exif_transpose(candidate).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("Die Datei konnte nicht als Bild gelesen werden.") from error
    image.thumbnail((1400, 1400))
    buffered = BytesIO()
    image.save(buffered, format="JPEG", quality=88, optimize=True)
    return image, buffered.getvalue()


def model_label(line: str) -> str:
    parts = line.strip().split(maxsplit=1)
    if len(parts) == 2 and parts[0].isdigit():
        return parts[1]
    return line.strip()


def explain_class(label: str) -> str:
    normalized = label.casefold()
    if "röt" in normalized:
        return "Das Modell ordnet das Bild wegen rötlicher Bildbereiche dieser Klasse zu; wodurch diese Farbe entstanden ist, kann es nicht erkennen."
    if "bläulich" in normalized or "dunkel" in normalized or "verfärbung" in normalized:
        return "Das Modell ordnet das Bild wegen dunkler oder bläulicher Bildbereiche dieser Klasse zu; die Ursache kann es nicht bestimmen."
    if "offene hautstelle" in normalized:
        return "Das Modell ordnet das Bild dieser Klasse zu; ob tatsächlich eine offene Stelle vorliegt oder wodurch sie entstanden ist, kann es nicht feststellen."
    return f"Das Modell ordnet das Bild der Klasse „{label}“ zu; das beschreibt ein gelerntes Bildmuster und bestimmt weder Ursache noch medizinische Bedeutung."


@st.cache_resource(show_spinner=False)
def load_model():
    if not (MODEL_PATH / "saved_model.pb").is_file() or not LABELS_PATH.is_file():
        raise FileNotFoundError("Lege den TensorFlow-Ordner model.savedmodel und labels.txt in models/teachable_machine ab.")
    labels = [model_label(line) for line in LABELS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not labels:
        raise ValueError("Die labels.txt enthält keine Bildklassen.")
    if any(REASSURING_CLASS.search(label) for label in labels):
        raise ValueError("Bitte benenne beruhigende Klassen wie „gesund“ oder „alles gut“ um. Das Modell darf keine Entwarnung geben.")
    import tensorflow as tf

    saved_model = tf.saved_model.load(str(MODEL_PATH))
    signature = saved_model.signatures.get("serving_default")
    if signature is None:
        raise ValueError("Das SavedModel enthält keine serving_default-Vorhersagefunktion.")
    input_specs = signature.structured_input_signature[1]
    if len(input_specs) != 1:
        raise ValueError("Das SavedModel erwartet ein unerwartetes Eingabeformat.")
    input_name = next(iter(input_specs))
    return signature, input_name, labels


def classify_image(model, image_bytes: bytes) -> tuple[str, float]:
    import numpy as np
    import tensorflow as tf

    signature, input_name, labels = model
    with Image.open(BytesIO(image_bytes)) as opened:
        image = ImageOps.fit(opened.convert("RGB"), (224, 224), method=Image.Resampling.LANCZOS)
    pixels = np.asarray(image, dtype=np.float32)
    pixels = (pixels / 127.5) - 1.0
    output = signature(**{input_name: tf.convert_to_tensor(pixels[None, ...])})
    if not output:
        raise ValueError("Das SavedModel hat keine Klassenwerte zurückgegeben.")
    scores = np.asarray(next(iter(output.values()))).reshape(-1)
    if scores.size != len(labels) or not np.isfinite(scores).all():
        raise ValueError("Die Ausgabe des Modells passt nicht zu labels.txt.")
    index = int(np.argmax(scores))
    return labels[index], float(scores[index])


left, right = st.columns([1.05, 0.95], gap="large")
with left:
    uploaded = st.file_uploader(
        "Bild auswählen",
        type=["png", "jpg", "jpeg", "webp"],
        help="PNG, JPG oder WebP · maximal 12 MB",
    )
    consent = st.checkbox("Ich bin einverstanden, dass das Bild zur Klassifikation an den Medora-App-Server übertragen wird.")
    st.markdown(
        '<div class="privacy-note"><strong>Demo-Hinweis:</strong> Für diese öffentliche Demo keine echten Gesundheitsbilder, Gesichter oder persönlichen Daten hochladen.</div>',
        unsafe_allow_html=True,
    )
with right:
    if uploaded:
        try:
            original_bytes = uploaded.getvalue()
            image, normalized_bytes = prepare_image(original_bytes)
            image_id = hashlib.sha256(normalized_bytes).hexdigest()
            if image_id != st.session_state.get("tm_last_image_id"):
                st.session_state.pop("tm_result", None)
                st.session_state["tm_last_image_id"] = image_id
            st.image(image, caption="Bildvorschau", width="stretch")
        except ValueError as error:
            st.error(str(error))
            normalized_bytes = None
            image_id = None
    else:
        normalized_bytes = None
        image_id = None
        st.markdown(
            '<div class="card"><div class="eyebrow">So funktioniert diese Variante</div><h3>Dein Modell bestimmt die Klassen.</h3><p style="color:#71817c;line-height:1.65">Das trainierte Teachable-Machine-Modell ordnet ein Bild einer seiner Trainingsklassen zu. Die App zeigt nur diese Modellzuordnung an.</p></div>',
            unsafe_allow_html=True,
        )

model_ready = (MODEL_PATH / "saved_model.pb").is_file() and LABELS_PATH.is_file()
if not model_ready:
    st.info("Das Modell fehlt noch. Die App ist vorbereitet; die Bildklassifikation wird aktiv, sobald du den Teachable-Machine-Export einfügst.")
    st.code("models/teachable_machine/model.savedmodel/saved_model.pb\nmodels/teachable_machine/labels.txt", language="text")

classify = st.button(
    "Bildklasse anzeigen",
    width="stretch",
    disabled=not (model_ready and normalized_bytes and consent),
)
if classify and normalized_bytes and image_id:
    try:
        model = load_model()
        raw_label, confidence = classify_image(model, normalized_bytes)
        raw_label = str(raw_label).strip()
        if not raw_label or not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("Das Modell hat kein gültiges Ergebnis geliefert.")
        label = model_label(raw_label)
        if REASSURING_CLASS.search(label):
            raise ValueError("Das Modell enthält eine beruhigende Klasse. Bitte benenne sie vor der Nutzung um.")
        st.session_state["tm_result"] = {"image_id": image_id, "label": label, "confidence": confidence}
    except FileNotFoundError as error:
        st.error(str(error))
    except ImportError:
        st.error("Die Zusatzpakete fehlen. Installiere die Abhängigkeiten aus teachable/requirements.txt.")
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        st.error(f"Das Modell konnte das Bild nicht klassifizieren: {error}")

result = st.session_state.get("tm_result")
if result and result.get("image_id") == image_id:
    st.markdown('<div class="eyebrow">Ergebnis des Bildmodells</div>', unsafe_allow_html=True)
    if result["confidence"] < UNCERTAIN_BELOW:
        st.warning("Das Modell kann dieses Bild keiner Trainingsklasse klar zuordnen. Das Ergebnis ist unklar.")
        st.caption("Die angezeigte Klasse ist nur ein unsicheres Bildmuster und keine medizinische Einschätzung.")
    else:
        st.markdown(
            f'<div class="card"><div style="color:#71817c;font-size:13px">Zuordnung des Modells</div><h3 style="margin-bottom:5px">{html.escape(result["label"])}</h3><p style="color:#52645d;line-height:1.55">{html.escape(explain_class(result["label"]))}</p><div style="color:#71817c">Modellwert: {result["confidence"]:.0%}</div></div>',
            unsafe_allow_html=True,
        )
    st.caption("Der Modellwert ist keine medizinische Wahrscheinlichkeit. Das Ergebnis sagt nicht, ob etwas harmlos oder gefährlich ist. Bei Beschwerden oder Unsicherheit sprich mit einer erwachsenen Vertrauensperson und einer medizinischen Fachperson.")

st.markdown(
    '<div class="footnote">Technik-Demo für Bildklassifikation. Das Modell kann sich irren, Trainingsbilder wiedererkennen oder auf neue Bilder schlecht reagieren. Diese App stellt keine Diagnose und darf nicht zur Entscheidung über Behandlung oder Notfälle verwendet werden. Bei Lebensgefahr in Deutschland: 112.</div>',
    unsafe_allow_html=True,
)
