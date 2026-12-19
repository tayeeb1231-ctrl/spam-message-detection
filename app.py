import html
import math

from logger import get_logger

import requests
import streamlit as st

import os

API_BASE = os.getenv("API_BASE", "http://127.0.0.1:8000")

logger = get_logger("frontend")

logger.info("Streamlit frontend initialized.")

SPAM_COLOR = "#FF7A66"
HAM_COLOR = "#3DD6A0"

st.set_page_config(
    page_title="Spam Message Detector",
    page_icon="🛡️",
    layout="wide"
)


# ---------- CUSTOM CSS ----------

st.markdown(
    """<style>
    .card {
    background:#171E2E;
    border:1px solid #2A3550;
    border-radius:16px;
    padding:24px;
    text-align:center
}
    .card .verdict {
        font-size:30px;
        font-weight:700;
        margin:4px 0 8px
    }
    .card .label {
        color:#9AA6BD;
        text-align:left;
        margin-top:16px;
        padding-bottom:6px
    }
    .card .row {
        display:flex;
        justify-content:space-between;
        padding:6px 0;
        border-top:1px solid #2A3550;
        text-align:left
    }
    .card .seen {
        color:#9AA6BD;
        text-align:left;
        margin-top:14px;
        font-size:14px
    }
    .empty {
        background:#171E2E;
        border:1px dashed #33405C;
        border-radius:16px;
        padding:32px;
        color:#9AA6BD
    }
    </style>""",
    unsafe_allow_html=True,
)


# ---------- API FUNCTIONS ----------

def api_post(path: str, message: str) -> dict:
    """Send a message to the FastAPI backend."""

    response = requests.post(
        f"{API_BASE}{path}",
        json={"message": message},
        timeout=10
    )

    if response.status_code == 422:
        msg = "The API did not accept this message."

        try:
            msg = response.json()["detail"][0]["msg"].replace(
                "Value error, ", ""
            )
        except (KeyError, IndexError, TypeError, ValueError):
            pass

        raise ValueError(msg)

    response.raise_for_status()

    return response.json()


def api_online() -> bool:
    """Check whether the backend is running."""

    try:
        response = requests.get(
            f"{API_BASE}/health",
            timeout=2
        )

        if response.ok:
            logger.debug("Backend health check successful.")
            return True

        logger.warning(
            "Backend health check returned status code: %d",
            response.status_code
        )

        return False

    except requests.exceptions.RequestException:
        logger.debug("Backend health check failed.")
        return False


# ---------- PROBABILITY GAUGE ----------

def gauge_svg(score: float, cutoff: float, color: str) -> str:
    """Generate a half-circle probability gauge."""

    cx, cy, r = 150, 150, 120

    def point(fraction: float, radius: float):
        angle = math.pi * (1 - fraction)

        return (
            cx + radius * math.cos(angle),
            cy - radius * math.sin(angle)
        )

    score = min(max(score, 0.0), 1.0)
    cutoff = min(max(cutoff, 0.0), 1.0)

    ex, ey = point(score, r)

    t1x, t1y = point(cutoff, r - 20)
    t2x, t2y = point(cutoff, r + 14)

    lx, ly = point(cutoff, r + 32)

    fill = ""

    if score > 0.005:
        fill = (
            f'<path d="M30 150 A120 120 0 0 1 {ex:.1f} {ey:.1f}" '
            f'fill="none" stroke="{color}" '
            'stroke-width="22" stroke-linecap="round"/>'
        )

    return (
        '<svg viewBox="0 -14 300 184" width="100%" '
        'style="max-width:360px" role="img" '
        f'aria-label="Spam score {score:.2f}, cut-off {cutoff:.2f}">'

        '<path d="M30 150 A120 120 0 0 1 270 150" '
        'fill="none" stroke="#2A3550" '
        'stroke-width="22" stroke-linecap="round"/>'

        f"{fill}"

        f'<line x1="{t1x:.1f}" y1="{t1y:.1f}" '
        f'x2="{t2x:.1f}" y2="{t2y:.1f}" '
        'stroke="#E6EBF5" stroke-width="3"/>'

        f'<text x="{lx:.1f}" y="{ly:.1f}" '
        'fill="#E6EBF5" font-size="12" '
        f'text-anchor="middle">cut-off {cutoff:.2f}</text>'

        '<text x="150" y="140" fill="#E6EBF5" '
        'font-size="44" font-weight="700" '
        f'text-anchor="middle">{score:.2f}</text>'

        '</svg>'
    )


# ---------- RESULT CARD ----------

def result_card(result: dict, explanation: dict | None) -> str:

    is_spam = result["label"] == "spam"

    color = SPAM_COLOR if is_spam else HAM_COLOR

    parts = [
        '<div class="card">',

        gauge_svg(
            result["spam_probability"],
            result["threshold"],
            color
        ),

        f'<div class="verdict" style="color:{color}">'
        f'{"Spam" if is_spam else "Not spam"}'
        '</div>',
    ]

    if explanation:

        parts.append(
            '<div class="label">Words pushing toward spam</div>'
        )

        words = explanation["spam_words"]

        if words:
            for item in words:
                parts.append(
                    f'<div class="row">'
                    f'<span>{html.escape(item["word"])}</span>'
                    f'<span>{item["strength"]:.2f}</span>'
                    '</div>'
                )

        else:
            parts.append(
                '<div class="row">'
                '<span>No strongly spam-leaning words</span>'
                '</div>'
            )

        seen = html.escape(
            explanation["cleaned_text"] or "(empty after cleaning)"
        )

        parts.append(
            f'<div class="seen">'
            f'Text the model saw: {seen}'
            '</div>'
        )

    parts.append("</div>")

    return "".join(parts)


# ---------- SESSION STATE ----------

st.session_state.setdefault("text", "")
st.session_state.setdefault("history", [])
st.session_state.setdefault("result", None)
st.session_state.setdefault("explanation", None)


# ---------- SIDEBAR ----------

with st.sidebar:

    st.header("About the model")

    if api_online():
        st.success("API connected")

    else:
        st.error("API not reachable")

        st.code(
            "python -m uvicorn api:app --reload",
            language="powershell"
        )

    st.write("**Algorithm:** Multinomial Naive Bayes")

    st.caption(
        "Pipeline: lowercase → remove punctuation → "
        "remove stop words → Porter stemming → "
        "TF-IDF → classifier. "
        "The spam cut-off is chosen during training "
        "and saved with the model."
    )


# ---------- MAIN PAGE ----------

st.title("🛡️ Spam Message Detector")

st.write(
    "Paste an SMS or message and the model will tell you "
    "whether it looks like spam."
)


# ---------- EXAMPLE MESSAGES ----------

EXAMPLES = {
    "Prize scam":
        "Congratulations! You have won a free iPhone. Click the link to claim now!",

    "Normal chat":
        "Hey, are we still meeting for lunch at 1 pm tomorrow?",

    "Phishing":
        "URGENT: Your account is suspended. Send your OTP to verify immediately."
}


left, right = st.columns(
    [1.15, 1],
    gap="large"
)


# ---------- LEFT COLUMN ----------

with left:

    st.caption("Try an example:")

    cols = st.columns(len(EXAMPLES))

    for col, (label, msg) in zip(cols, EXAMPLES.items()):

        if col.button(label, use_container_width=True):
            st.session_state.text = msg

    message = st.text_area(
        "Message",
        key="text",
        height=170,
        max_chars=5000,
        placeholder="Type or paste a message here..."
    )

      # ---------- CHECK MESSAGE ----------

    if st.button("Check message", type="primary"):

        logger.info("User requested a message prediction.")

        if not message.strip():

            logger.warning("Prediction requested with empty input.")

            st.warning("Please enter a message first.")

        else:

            # Clear previous results before a new prediction
            st.session_state.result = None
            st.session_state.explanation = None

            try:

                with st.spinner("Checking..."):

                    # Main prediction
                    result = api_post("/predict", message)

                    # Optional explanation
                    try:
                        explanation = api_post("/explain", message)

                    except (
                        requests.exceptions.RequestException,
                        ValueError
                    ):
                        logger.warning(
                            "Optional message explanation could not be generated."
                        )
                        explanation = None

                # Save successful prediction
                st.session_state.result = result
                st.session_state.explanation = explanation

                logger.info(
                    "Frontend received prediction successfully: %s.",
                    result["label"]
                )

                # Save prediction history
                st.session_state.history.insert(
                    0,
                    {
                        "message": message[:60] + (
                            "…" if len(message) > 60 else ""
                        ),

                        "result": (
                            "SPAM"
                            if result["label"] == "spam"
                            else "HAM"
                        ),

                        "spam score": (
                            f"{result['spam_probability']:.1%}"
                        )
                    }
                )

                # Keep only the latest 50 predictions
                st.session_state.history = (
                    st.session_state.history[:50]
                )

            except ValueError as err:

                logger.warning(
                    "Prediction input/API validation error."
                )

                st.warning(str(err))

            except requests.exceptions.Timeout:

                logger.error("Frontend API request timed out.")

                st.error(
                    "The API took too long to respond. Please try again."
                )

            except requests.exceptions.ConnectionError:

                logger.error(
                    "Frontend could not connect to the API."
                )

                st.error(
                    "Cannot reach the API. Please check whether "
                    "the backend is running."
                )

            except requests.exceptions.RequestException:

                logger.exception(
                    "Frontend API communication failed."
                )

                st.error(
                    "A communication error occurred while contacting the API."
                )

            except Exception:

                logger.exception(
                    "Unexpected frontend error."
                )

                st.error(
                    "Something unexpected happened. Please try again."
                )

# ---------- RIGHT COLUMN ----------

with right:

    if st.session_state.result:

        st.markdown(
            result_card(
                st.session_state.result,
                st.session_state.explanation
            ),
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            '<div class="empty">'
            'Your result will appear here after you check a message.'
            '</div>',
            unsafe_allow_html=True
        )


# ---------- RECENT PREDICTIONS ----------

if st.session_state.history:

    st.subheader("Recent checks")

    st.table(
        st.session_state.history[:10]
    )
