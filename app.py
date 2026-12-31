"""The chat window. Run with:  streamlit run app.py"""
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

import bot

st.set_page_config(page_title="AI Subject Chatbot", page_icon="🤖")
st.markdown("""<style>
.stApp { background:#EAF2FF; }
[data-testid="stHeader"], [data-testid="stBottom"] > div { background:#EAF2FF; }
[data-testid="stChatMessage"] { width:fit-content; max-width:85%; padding:14px 18px;
    border-radius:18px; background:#FFFFFF; border:1px solid #C9D9F2;
    box-shadow:0 2px 6px rgba(11,42,91,0.08); }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    margin-left:auto; flex-direction:row-reverse; background:#1D4ED8; border-color:#1D4ED8; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) * { color:#FFFFFF; }
[data-testid="stChatMessageAvatarUser"] { background:#0B2A5B; }
[data-testid="stChatMessageAvatarAssistant"] { background:#F59E0B; }
[data-testid="stChatInput"] > div { background:#FFFFFF; border-radius:24px; }
</style>""", unsafe_allow_html=True)
st.markdown("### 🤖 AI Subject Chatbot")
st.caption("Ask any doubt in short or simple words 😊")


@st.cache_resource(show_spinner="Getting ready...")
def get_tutor():
    return bot.Tutor(bot.default_llm(), bot.default_embedder())


messages = st.session_state.setdefault("messages", [])
if not messages:
    st.chat_message("assistant").write("Hi! Ask me any Artificial Intelligence doubt.")
for message in messages:
    st.chat_message(message["role"]).markdown(message["content"])

question = st.chat_input("Type your doubt, e.g. what is bfs")
if question:
    st.chat_message("user").markdown(question)
    try:
        with st.spinner("Thinking..."):
            reply = get_tutor().answer(question, messages)
    except Exception as error:
        st.error(f"Could not answer. Check your API key and internet. ({error})")
    else:
        st.chat_message("assistant").markdown(reply)
        messages += [{"role": "user", "content": question},
                     {"role": "assistant", "content": reply}]
