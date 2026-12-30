"""Streamlit chat UI for the Stride Sportswear assistant.

    streamlit run app.py

The logo is optional: drop ``logo.png`` (or .jpg/.jpeg/.webp/.svg) into the
``images/`` folder and it is shown at the top. Without it the app falls back to
a plain text header, so a missing image never breaks the page.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

import config
from rag import RagError, RagPipeline
from vectorstore import IndexNotFoundError

# Brand assets, all optional. Drop files with these names into images/ and they
# are picked up on the next run; if one is missing the app falls back cleanly.
LOGO_HEADER = "logo.png"        # horizontal lockup: mark + STRIDE + SPORTSWEAR
LOGO_AVATAR = "logo-square.png"  # square tile, used as the assistant's avatar
LOGO_SIDEBAR = "logo-white.png"  # white lockup, sits on a dark chip in the sidebar
LOGO_FAVICON = "logo-white.png"  # alternate browser-tab icon
LOGO_NAMES = ("logo.png", "logo.svg", "logo.jpg", "logo.jpeg", "logo.webp")


def find_asset(name: str) -> Path | None:
    """Return images/<name> if it exists, otherwise None."""
    path = config.IMAGES_DIR / name
    return path if path.is_file() else None


def find_header_logo() -> Path | None:
    """The horizontal lockup for the page header (any extension)."""
    for name in LOGO_NAMES:
        found = find_asset(name)
        if found:
            return found
    return None


def find_avatar() -> Path | None:
    """The square mark used next to every assistant message."""
    return find_asset(LOGO_AVATAR) or find_asset("avatar.png")


def find_favicon() -> str | None:
    """Browser-tab icon. The square tile reads best at 16 px, the white lockup
    is the alternate; with neither file the Streamlit default is used."""
    for name in (LOGO_AVATAR, LOGO_FAVICON):
        found = find_asset(name)
        if found:
            return str(found)
    return None

EXAMPLE_QUESTIONS = (
    "What time do you close on Friday?",
    "Where is the store and is there parking?",
    "How much is delivery to Alexandria?",
    "Can I return shoes I tried on at home?",
    "Do you accept Valu instalments?",
    "Do you sell bicycles?",
)

st.set_page_config(
    page_title="Stride Sportswear Assistant",
    page_icon=find_favicon(),
    layout="centered",
    initial_sidebar_state="auto",
)

st.markdown(
    """
    <style>
      #MainMenu, footer, header [data-testid="stAppDeployButton"] {visibility: hidden;}
      .block-container {padding-top: 2.6rem; max-width: 780px;}
      .stride-sub {color: #6b7280; font-size: 0.92rem; margin-top: -0.4rem;}
      /* Header lockup: capped so it never dominates the page.
         !important because Streamlit sets an inline width on the image. */
      img[alt="Stride Sportswear logo"] {max-width: 230px !important; height: auto !important;}
      /* Sidebar wordmark: white artwork, so it sits on its own dark chip. */
      img[alt="Stride Sportswear wordmark"] {
        max-width: 180px !important; height: auto !important; background: #0b1220;
        padding: 14px 16px 18px; border-radius: 12px; box-sizing: content-box;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the store guide...")
def load_pipeline() -> RagPipeline:
    return RagPipeline.from_disk()


def render_sources(sources) -> None:
    if not sources:
        return
    label = "Source" if len(sources) == 1 else f"Sources ({len(sources)})"
    with st.expander(label):
        for hit in sources:
            st.markdown(
                f"**{hit.chunk.section}** · page {hit.chunk.page} · "
                f"similarity {hit.score:.2f}"
            )
            snippet = hit.chunk.text.replace("\n", " ")
            if len(snippet) > 320:
                snippet = snippet[:320].rstrip() + "..."
            st.caption(snippet)


def ask(question: str, pipeline: RagPipeline, top_k: int) -> dict:
    """Run one question and return the message to store in the chat history."""
    try:
        result = pipeline.answer(question, top_k=top_k)
    except config.MissingAPIKeyError as exc:
        return {"role": "assistant", "content": str(exc), "sources": [], "is_error": True}
    except RagError as exc:
        return {"role": "assistant", "content": f"Could not get an answer: {exc}", "sources": [], "is_error": True}
    return {
        "role": "assistant",
        "content": result.answer,
        "sources": result.sources,
        "is_error": False,
        "refused": result.refused,
    }


# --- header ----------------------------------------------------------------
header_logo = find_header_logo()
avatar = find_avatar()
avatar_arg = str(avatar) if avatar else None

# The header stacks logo -> title -> subtitle. A stacked header is the one
# layout that stays readable from a 390 px phone up to a wide desktop without
# any CSS breakpoints, and it keeps the lockup at a modest size either way.
if header_logo:
    st.image(str(header_logo), width="stretch", alt="Stride Sportswear logo")
else:
    # Fallback mark: no image file, no emoji font, just a styled letter.
    st.markdown(
        "<div style='width:56px;height:56px;border-radius:14px;background:#111827;"
        "color:#f97316;display:flex;align-items:center;justify-content:center;"
        "font-size:28px;font-weight:700;margin-bottom:0.6rem;"
        "font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;'>S</div>",
        unsafe_allow_html=True,
    )

st.markdown("### Store Assistant")
st.markdown(
    '<div class="stride-sub">Ask about opening hours, delivery, returns, '
    "sizing, payment or anything else in the store guide.</div>",
    unsafe_allow_html=True,
)

try:
    pipeline = load_pipeline()
except IndexNotFoundError as exc:
    st.error(f"{exc}\n\nRun this in the project folder, then reload the page.")
    st.code("python build_index.py", language="bash")
    st.stop()

# --- sidebar ---------------------------------------------------------------
with st.sidebar:
    sidebar_logo = find_asset(LOGO_SIDEBAR)
    if sidebar_logo:
        st.image(
            str(sidebar_logo),
            width="stretch",
            alt="Stride Sportswear wordmark",
        )
    st.subheader("Settings")
    top_k = st.slider("Chunks to retrieve", min_value=1, max_value=6, value=config.TOP_K)
    st.caption(
        f"Model: `{config.GROQ_MODEL}`\n\n"
        f"Embeddings: `{config.EMBEDDING_MODEL.split('/')[-1]}`\n\n"
        f"Index: {len(pipeline.store)} chunks"
    )
    st.divider()
    st.subheader("Try a question")
    for example in EXAMPLE_QUESTIONS:
        if st.button(example, use_container_width=True):
            st.session_state["pending_question"] = example
    st.divider()
    if st.button("Clear chat", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()
    st.caption("Answers come only from the store guide PDF. If it is not in the guide, the assistant says so.")

# --- chat ------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state["messages"] = []

if not st.session_state["messages"]:
    st.info(
        "Ask about the store - opening hours, parking, sizing, delivery, returns or payment. "
        "Answers come only from the store guide, so if something is not in it, I will say so."
    )

for message in st.session_state["messages"]:
    with st.chat_message(
        message["role"],
        avatar=avatar_arg if message["role"] == "assistant" else None,
    ):
        st.markdown(message["content"])
        if message.get("sources"):
            render_sources(message["sources"])

question = st.chat_input("Ask about the store...")
if "pending_question" in st.session_state:
    question = st.session_state.pop("pending_question")

if question:
    st.session_state["messages"].append({"role": "user", "content": question, "sources": []})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant", avatar=avatar_arg):
        with st.spinner("Searching the store guide..."):
            reply = ask(question, pipeline, top_k)
        if reply["is_error"]:
            st.warning(reply["content"])
        else:
            st.markdown(reply["content"])
            render_sources(reply.get("sources", []))

    st.session_state["messages"].append(reply)
