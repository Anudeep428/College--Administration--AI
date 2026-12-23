"""
GIST College Administration AI Assistant — Streamlit Web UI.

A dark, glassy AI-assistant chat experience for students, parents, faculty,
and staff. Uses a cached CollegeAssistant so the knowledge base is loaded
once and every reply is near-instant.
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.assistant import CollegeAssistant
from config.settings import (
    COLLEGE_NAME,
    COLLEGE_SHORT,
    COLLEGE_LOCATION,
    COLLEGE_WEBSITE,
    COLLEGE_CODE,
    PAGE_TITLE,
)

APP_DIR = Path(__file__).resolve().parent
LOGO_PATH = APP_DIR / "assets" / "gist_mark.svg"
GLASS_CSS_PATH = APP_DIR / "glass.css"

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon=":material/school:",
    layout="centered",
    initial_sidebar_state="auto",
)

# Glass surfaces + ambient gradient (theme tokens live in .streamlit/config.toml).
st.html(GLASS_CSS_PATH)

ASSISTANT_AVATAR = ":material/smart_toy:"
USER_AVATAR = ":material/person:"

TOPICS = [
    ("school", "Courses & sanctioned intake"),
    ("payments", "Fee structure (2013–14 to 2025–26)"),
    ("edit_document", "Admissions & eligibility"),
    ("workspace_premium", "Placements & recruiters"),
    ("apartment", "Campus facilities & hostels"),
    ("schedule", "Timings & working hours"),
    ("groups", "Leadership, HODs & faculty"),
    ("call", "Contact details & location"),
    ("verified", "Accreditation & autonomy"),
]

SUGGESTION_ICONS = [
    ":material/school:",
    ":material/menu_book:",
    ":material/payments:",
    ":material/edit_document:",
    ":material/groups:",
    ":material/workspace_premium:",
    ":material/schedule:",
    ":material/directions_bus:",
]

INTRO = (
    f"Ask me anything about **{COLLEGE_NAME}** — admissions, courses, fees, "
    "placements, faculty, timings, or campus facilities. Answers come straight "
    "from the official college handbook."
)


# ---------------------------------------------------------------------------
# Cached assistant (built once, reused across reruns -> instant replies)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading GIST knowledge base…")
def get_assistant() -> CollegeAssistant:
    return CollegeAssistant()


try:
    assistant = get_assistant()
except Exception as exc:  # noqa: BLE001
    st.error(f"Failed to initialize the assistant: {exc}", icon=":material/error:")
    st.stop()


# ---------------------------------------------------------------------------
# Session state + callbacks
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []


def new_id() -> str:
    return uuid.uuid4().hex[:8]


def clear_chat() -> None:
    st.session_state.messages = []


def thank_for_feedback(message_id: str) -> None:
    if st.session_state.get(f"feedback_{message_id}") is not None:
        st.toast("Thanks for the feedback!", icon=":material/thumb_up:")


def suggestion_map(questions: list[str]) -> dict[str, str]:
    """Label each suggested question with a fitting Material icon."""
    return {
        f"{SUGGESTION_ICONS[i] if i < len(SUGGESTION_ICONS) else ':material/help:'} {q}": q
        for i, q in enumerate(questions)
    }


def render_sources(sources: list[dict]) -> None:
    with st.expander(f"Sources · {len(sources)}", icon=":material/menu_book:", expanded=False):
        for source in sources:
            st.markdown(
                f"**{source['title']}**  \n"
                f"[{source['url']}]({source['url']}) · relevance `{source['similarity']:.2f}`"
            )


def render_assistant_body(message: dict) -> None:
    st.markdown(message["content"])

    if st.session_state.get("show_sources", True) and message.get("sources"):
        render_sources(message["sources"])

    meta = []
    if message.get("latency_ms") is not None:
        meta.append(f"Answered in {message['latency_ms']} ms")
    if message.get("mode"):
        meta.append(message["mode"])
    if meta:
        st.caption(":material/bolt: " + " · ".join(meta))

    st.feedback(
        "thumbs",
        key=f"feedback_{message['id']}",
        persist_state="session",
        on_change=thank_for_feedback,
        args=(message["id"],),
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    with st.container(key="side_brand"):
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.image(str(LOGO_PATH), width=40, alt="")
            with st.container(gap="xxsmall"):
                st.markdown(f"**{COLLEGE_SHORT} AI Assistant**")
                st.caption("Admin helpdesk")
        st.caption(f":material/location_on: {COLLEGE_LOCATION}")
        st.caption(f":material/badge: Counselling code · **{COLLEGE_CODE}**")

    st.space("small")
    st.markdown("##### I can help with")
    with st.container(key="side_topics", gap="xsmall"):
        for icon, label in TOPICS:
            st.markdown(f":material/{icon}: &nbsp;{label}")

    st.space("small")
    show_sources = st.toggle("Show source citations", value=True, key="show_sources")
    st.button(
        "New chat",
        icon=":material/add_comment:",
        width="stretch",
        on_click=clear_chat,
        key="new_chat",
    )

    st.space("small")
    st.caption(f":material/language: [{COLLEGE_WEBSITE}]({COLLEGE_WEBSITE})")
    st.caption(":material/bolt: Fast local RAG · TF-IDF retrieval")
    st.caption("© 2026 GIST · RAG + Streamlit")


# ---------------------------------------------------------------------------
# Hero banner
# ---------------------------------------------------------------------------
with st.container(key="hero"):
    brand_col, status_col = st.columns([3.4, 1], vertical_alignment="center")
    with brand_col:
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.image(str(LOGO_PATH), width=54, alt="")
            with st.container(gap="xxsmall"):
                st.subheader(f"{COLLEGE_SHORT} AI Assistant", anchor=False)
                st.caption("Geethanjali Institute of Science and Technology")
    with status_col:
        with st.container(horizontal_alignment="right", gap="xxsmall"):
            st.badge("Online", icon=":material/bolt:", color="green")
            st.caption("Instant · Local RAG")


# ---------------------------------------------------------------------------
# Welcome screen (only before any user question)
# ---------------------------------------------------------------------------
suggestion_prompt: str | None = None
if not st.session_state.messages:
    with st.container(key="welcome_card"):
        with st.container(horizontal_alignment="center", gap="small"):
            with st.container(key="welcome_orb"):
                st.markdown(":material/auto_awesome:")
            st.subheader(
                f"Hi, I'm your {COLLEGE_SHORT} AI assistant",
                anchor=False,
                text_alignment="center",
            )
            st.markdown(INTRO, text_alignment="center")
            with st.container(horizontal=True, horizontal_alignment="center", gap="small"):
                st.badge("Official handbook", icon=":material/menu_book:", color="violet")
                st.badge("Instant answers", icon=":material/bolt:", color="blue")
                st.badge("Cited sources", icon=":material/verified:", color="green")
            st.space("small")
            st.caption("Try asking one of these", text_alignment="center")
            suggestions = suggestion_map(assistant.suggested_questions())
            picked = st.pills(
                "Try asking",
                list(suggestions),
                label_visibility="collapsed",
                wrap=True,
                key="suggestions",
            )
            if picked:
                suggestion_prompt = suggestions[picked]


# ---------------------------------------------------------------------------
# Chat history
# ---------------------------------------------------------------------------
for message in st.session_state.messages:
    kind = "user" if message["role"] == "user" else "ai"
    with st.container(key=f"msg_{kind}_{message['id']}"):
        with st.chat_message(
            message["role"],
            avatar=USER_AVATAR if kind == "user" else ASSISTANT_AVATAR,
        ):
            if kind == "user":
                st.markdown(message["content"])
            else:
                render_assistant_body(message)


# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------
user_input = st.chat_input("Ask your question about GIST College…", key="chat_input")
prompt = user_input or suggestion_prompt

if prompt:
    # Store + render the user message.
    user_id = new_id()
    st.session_state.messages.append({"id": user_id, "role": "user", "content": prompt})
    with st.container(key=f"msg_user_{user_id}"):
        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown(prompt)

    # Generate and render the answer (near-instant).
    assistant_id = new_id()
    result = assistant.ask(prompt)
    reply = {
        "id": assistant_id,
        "role": "assistant",
        "content": result["answer"],
        "sources": result.get("sources", []),
        "latency_ms": result.get("latency_ms"),
        "mode": result.get("mode"),
    }
    with st.container(key=f"msg_ai_{assistant_id}"):
        with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
            render_assistant_body(reply)

    st.session_state.messages.append(reply)
    st.rerun()
