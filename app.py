"""
app.py — Step 3: chat UI.

Run:  streamlit run app.py
(after running ingest.py at least once and setting ANTHROPIC_API_KEY)
"""

import os

import streamlit as st

from rag import answer

st.set_page_config(page_title="Legal RAG Chatbot", page_icon="⚖️")
st.title("⚖️ Legal RAG Chatbot")
st.caption(
    "Ask about crimes, sections, and punishments from your uploaded legal documents. "
    "Informational only — not legal advice."
)

# Sidebar: API key entry (alternative to env variable)
with st.sidebar:
    st.header("Settings")
    key = st.text_input("Anthropic API key", type="password",
                        value=os.environ.get("ANTHROPIC_API_KEY", ""))
    if key:
        os.environ["ANTHROPIC_API_KEY"] = key
    st.markdown(
        "1. Put PDFs/JSON in `./data`\n"
        "2. Run `python ingest.py`\n"
        "3. Chat below"
    )

if "messages" not in st.session_state:
    st.session_state.messages = []   # [{"role": "user"/"assistant", "content": str}]

# Replay chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("e.g. What is the punishment for theft?")

if question:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        st.error("Please enter your Anthropic API key in the sidebar.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching legal sections..."):
            try:
                # Pass short prior history (last 6 turns) for follow-up questions
                history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages[:-1][-6:]
                ]
                ans, hits = answer(question, history=history)
            except Exception as e:
                st.error(f"Error: {e}")
                st.stop()

        st.markdown(ans)
        with st.expander("Sources retrieved"):
            for h in hits:
                st.markdown(
                    f"**{h['meta']['source']} — Section {h['meta']['section']}**\n\n"
                    f"{h['text'][:500]}..."
                )

    st.session_state.messages.append({"role": "assistant", "content": ans}) 
