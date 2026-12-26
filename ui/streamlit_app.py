import os
import requests
import streamlit as st

st.set_page_config(page_title="RAG Research Assistant", page_icon="📚", layout="wide")
st.title("📚 RAG Research Assistant")
st.caption("Ask questions about your documents and inspect the passages behind each answer.")

api_url = st.sidebar.text_input("API URL", os.getenv("RAG_API_URL", "http://localhost:8000")).rstrip("/")
st.sidebar.markdown("Upload PDF or TXT files to build your private research library.")

uploaded = st.sidebar.file_uploader("Add a document", type=["pdf", "txt"])
if uploaded and st.sidebar.button("Index document"):
    with st.spinner("Extracting, chunking and embedding document..."):
        try:
            response = requests.post(
                f"{api_url}/documents",
                files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                timeout=180,
            )
            response.raise_for_status()
            st.sidebar.success(f"Indexed {response.json()['chunks_indexed']} chunks.")
        except requests.RequestException as exc:
            st.sidebar.error(f"Could not index document: {exc}")

question = st.text_area("Your research question", placeholder="What are the main findings in my uploaded papers?")
if st.button("Ask", type="primary", disabled=not question.strip()):
    with st.spinner("Retrieving evidence and generating a cited answer..."):
        try:
            response = requests.post(f"{api_url}/ask", json={"question": question}, timeout=120)
            response.raise_for_status()
            result = response.json()
            st.markdown("### Answer")
            st.write(result["answer"])
            st.markdown("### Retrieved evidence")
            for source in result.get("sources", []):
                meta = source["metadata"]
                with st.expander(f"[{source['source_id']}] {meta['document']} · page {meta['page']}"):
                    st.write(source["text"])
                    st.caption(f"Chroma distance: {source['distance']:.4f} (lower is closer)")
        except requests.RequestException as exc:
            st.error(f"Request failed: {exc}")
