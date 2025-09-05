# ui.py
import streamlit as st
import requests

st.title("RAG Chat System")

if 'messages' not in st.session_state:
    st.session_state.messages = []

if 'pdf_processed' not in st.session_state:
    st.session_state.pdf_processed = False

uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file is not None and not st.session_state.pdf_processed:
    with st.spinner("Processing PDF..."):
        response = requests.post(
            "http://localhost:8000/upload",
            files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
        )
        if response.status_code == 200 and response.json().get("status") == "ok":
            st.session_state.pdf_processed = True
            st.success("PDF processed successfully!")
        else:
            st.error("Failed to process PDF.")

if st.session_state.pdf_processed:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask a question about the document")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Generating answer..."):
                response = requests.post(
                    "http://localhost:8000/query",
                    json={"query": prompt}
                )
                if response.status_code == 200:
                    answer = response.json().get("answer", "Error generating answer.")
                else:
                    answer = "Error: Could not get response from API."
            st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
else:
    st.info("Please upload a PDF to start chatting.")