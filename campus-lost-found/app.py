"""Streamlit interface for the campus lost-and-found demo."""

import streamlit as st

from matcher import Matcher

st.set_page_config(page_title="Campus Lost & Found Matcher", page_icon="🔎")
st.title("Campus Lost & Found")
st.write("Describe a lost item to find similar reports from a fictional campus.")
st.caption("Try distinctive details such as a color, sticker, or where you last saw it.")

def fill_example():
    st.session_state.description = "Black folding umbrella with a red strap"


query = st.text_input(
    "Describe your item",
    key="description",
    placeholder="Black folding umbrella with a red strap",
)
st.button("Try an example", on_click=fill_example)

method = st.radio("Ranking method", ["TF-IDF", "Keyword overlap"], horizontal=True)

if query.strip():
    results = Matcher("tfidf" if method == "TF-IDF" else "keyword").search(query)
    if not results:
        st.info("No reports share words with your description. Try a color, item type, or campus location.")
    for report in results:
        with st.container(border=True):
            st.subheader(report["title"])
            st.caption(report["location"])
            st.write(report["description"])
            st.write("Matched words · " + ", ".join(report["terms"]))
            score_label = "Cosine similarity" if method == "TF-IDF" else "Shared words"
            st.caption(f"{score_label} · {report['score']:.2f}" if method == "TF-IDF"
                       else f"{score_label} · {int(report['score'])}")
