"""Small Streamlit demo: ask a question, see the answer, citations and sources.

Run with ``streamlit run app/streamlit_app.py``.
"""

from __future__ import annotations

import streamlit as st

from support_rag.pipeline import RagPipeline
from support_rag.retrieval import MODES

EXAMPLES = [
    "How long does a domain transfer take?",
    "Ինչպե՞ս վերականգնել գաղտնաբառը",
    "Сколько дней хранятся резервные копии на тарифе Pro?",
    "Do you offer phone support on weekends?",
]


@st.cache_resource
def load_pipeline() -> RagPipeline:
    """Build the index once and keep it between reruns."""
    return RagPipeline.from_env()


st.set_page_config(page_title="Help center assistant", layout="centered")
st.title("Help center assistant")
st.caption(
    "Answers come only from a synthetic help center for a made-up website builder. "
    "Each sentence cites the article it came from."
)

pipe = load_pipeline()
with st.sidebar:
    mode = st.selectbox("Retrieval mode", MODES, index=MODES.index("hybrid_rerank"))
    top_k = st.slider("Chunks to retrieve", 1, 10, 5)
    st.write(f"Embedder: `{pipe.info.embedder}`")
    st.write(f"Answerer: `{pipe.info.answerer}`")
    st.caption(pipe.info.embedder_note)

example = st.selectbox("Try an example", ["", *EXAMPLES])
question = st.text_input("Your question", value=example)

if question:
    answer = pipe.ask(question, k=top_k, mode=mode)
    if answer.abstained:
        st.warning(answer.text)
    else:
        st.success(answer.text)
        st.write("Cited: " + ", ".join(answer.citations))
    st.subheader("Retrieved chunks")
    for hit in pipe.retrieve(question, k=top_k, mode=mode):
        with st.expander(f"{hit.chunk.article_id} {hit.chunk.title} (score {hit.score:.3f})"):
            st.write(hit.chunk.text)
