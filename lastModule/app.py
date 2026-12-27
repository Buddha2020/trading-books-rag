import json
import os
import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_retriever():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.load_local(
        str(BASE_DIR / "faiss_index"),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 5, "fetch_k": 20, "lambda_mult": 0.6},
    )
load_dotenv()

# ---------------- Page Setup ----------------
st.set_page_config(page_title="Trading Books RAG", page_icon="📚", layout="centered")

st.markdown(
    """
    <style>
        header[data-testid="stHeader"] {
            background: transparent;
            height: 2.5rem;
        }
        .block-container {
            max-width: 1150px !important;
            padding-top: 2.4rem !important;
            padding-bottom: 1.5rem !important;
        }
        h1 {
            margin: 0 0 0.15rem 0 !important;
            padding: 0 !important;
            font-size: 2rem !important;
            line-height: 1.2 !important;
        }
        div[data-testid="stHorizontalBlock"] {
            gap: 0.4rem !important;
            margin-bottom: 0.18rem !important;
        }
        div[data-testid="stHorizontalBlock"] .stButton > button {
            padding: 0.1rem 0.55rem !important;
            min-height: 1.6rem !important;
            font-size: 0.8rem !important;
            line-height: 1.1 !important;
        }
        .q-text {
            font-size: 0.92rem;
            line-height: 1.3;
            margin: 0;
            padding-top: 0.18rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

DEFAULT_STARTER_QUESTIONS = [
    "What are the top 3 trading psychology tips for a profitable trader?",
    "How do master traders manage fear, euphoria, and emotional drawdowns?",
    "How should I balance discretionary intuition with systematic rules?",
    "What is the role of position sizing and risk management during losing streaks?",
    "How do you build self-trust and consistency after a string of bad trades?",
]


def get_secret_or_env(key: str) -> str:
    try:
        val = st.secrets.get(key, "")
        if val:
            return str(val)
    except StreamlitSecretNotFoundError:
        pass
    return os.environ.get(key, "")


# ---------------- Load Resources (Cached) ----------------
@st.cache_resource
def load_retriever():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.load_local(
        str(Path(__file__).resolve().parent / "faiss_index"),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 5, "fetch_k": 20, "lambda_mult": 0.6},
    )


@st.cache_resource
def get_groq_llm(api_key: str, temperature: float) -> ChatGroq:
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from Streamlit Secrets, .env, or sidebar.")
    return ChatGroq(
        model="openai/gpt-oss-120b",
        api_key=api_key,
        temperature=temperature,
    )


def answer_question(question: str, retriever, chain) -> str:
    docs = retriever.invoke(question)
    context = "\n\n---\n\n".join(
        f"[{d.metadata.get('source', 'Book')}, p. {d.metadata.get('page', '?')}]\n{d.page_content}"
        for d in docs
    )
    return chain.invoke({"context": context, "question": question})


def generate_followup_questions(
    last_question: str, last_answer: str, llm: ChatGroq
) -> list[str]:
    followup_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Based on the user's last trading question and the answer provided, generate exactly "
            "5 concise, natural follow-up questions that extend the user's thought process into "
            "practical execution, edge cases, risk, or journaling. Return ONLY a JSON array of 5 strings.",
        ),
        (
            "human",
            "Question: {question}\n\nAnswer: {answer}",
        ),
    ])
    raw = (followup_prompt | llm | StrOutputParser()).invoke(
        {"question": last_question, "answer": last_answer}
    ).strip()

    cleaned = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        items = json.loads(cleaned)
        if isinstance(items, list):
            questions = [str(q).strip() for q in items if str(q).strip()][:5]
            if len(questions) == 5:
                return questions
    except json.JSONDecodeError:
        pass

    lines = [
        line.lstrip("0123456789.-•* ").strip()
        for line in cleaned.splitlines()
        if line.strip()
    ]
    return (lines + DEFAULT_STARTER_QUESTIONS)[:5]


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Settings")
    default_key = get_secret_or_env("GROQ_API_KEY")
    api_key = default_key or st.text_input(
        "Groq API Key", type="password", placeholder="gsk_..."
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    k = st.slider("Passages to retrieve (k)", 3, 10, 5)

    btn_reset, btn_clear = st.columns(2)
    with btn_reset:
        if st.button("Reset Questions", use_container_width=True):
            st.session_state.suggested_questions = list(DEFAULT_STARTER_QUESTIONS)
            st.rerun()
    with btn_clear:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.suggested_questions = list(DEFAULT_STARTER_QUESTIONS)
            st.rerun()

# ---------------- Header ----------------
st.title("📚 Trading Books Q&A")
st.caption("Powered by 384-dim FAISS + all-MiniLM-L6-v2 + Groq (openai/gpt-oss-120b)")

if not api_key:
    st.info("Add `GROQ_API_KEY` to `.env` or Streamlit Secrets, or paste it in the sidebar.")
    st.stop()

retriever = load_retriever()
retriever.search_kwargs["k"] = k
llm = get_groq_llm(api_key, temperature)

qa_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a precise trading research assistant. Answer the user's question using ONLY "
        "the provided book excerpts. Cite the book title and page number inline (e.g., "
        "`Trading_in_the_Zone.pdf, p. 122`). If the excerpts do not contain the answer, say so clearly.\n\n"
        "Context:\n{context}",
    ),
    ("human", "{question}"),
])
chain = qa_prompt | llm | StrOutputParser()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "suggested_questions" not in st.session_state:
    st.session_state.suggested_questions = list(DEFAULT_STARTER_QUESTIONS)

# ---------------- 1. 5 Proactive / Follow-Up Questions ----------------
section_label = "Follow-Up Questions" if st.session_state.messages else "Quick Questions"
st.markdown(f"**{section_label}**")
pending_question = None

for idx, q in enumerate(st.session_state.suggested_questions):
    col_q, col_btn = st.columns([0.92, 0.08], vertical_alignment="center")
    with col_q:
        st.markdown(f"<p class='q-text'>{idx + 1}. {q}</p>", unsafe_allow_html=True)
    with col_btn:
        if st.button(
            "Yes",
            key=f"starter_yes_{len(st.session_state.messages)}_{idx}",
            use_container_width=True,
        ):
            pending_question = q

# ---------------- 2. Question Bar (Inline Below 5 Questions) ----------------
with st.form("question_form", clear_on_submit=True):
    f_col_input, f_col_btn = st.columns([0.9, 0.1], vertical_alignment="center")
    with f_col_input:
        typed_question = st.text_input(
            "Ask a question",
            placeholder="Ask a question across your 15 trading books...",
            label_visibility="collapsed",
        )
    with f_col_btn:
        submitted = st.form_submit_button("Ask", use_container_width=True)

active_question = pending_question or (
    typed_question.strip() if submitted and typed_question else None
)

if active_question:
    st.session_state.messages.append({"role": "user", "content": active_question})
    with st.spinner("Searching books and generating answer..."):
        answer = answer_question(active_question, retriever, chain)
    st.session_state.messages.append({"role": "assistant", "content": answer})

    with st.spinner("Updating follow-up questions..."):
        st.session_state.suggested_questions = generate_followup_questions(
            active_question, answer, llm
        )
    st.rerun()

# ---------------- 3. Output / Answers Below ----------------
st.divider()
answer_box = st.container(height=580)
with answer_box:
    if not st.session_state.messages:
        st.caption("Click **Yes** on a question above or type your own to see answers here.")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
