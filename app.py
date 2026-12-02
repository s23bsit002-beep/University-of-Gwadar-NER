import streamlit as st
from transformers import pipeline

MODEL_ID = "khadija123it/bert-ner-university-gwadar"

st.set_page_config(
    page_title="University of Gwadar NER",
    page_icon="🔍"
)

st.title("University of Gwadar - NER System")
st.write("Named Entity Recognition using Fine-Tuned BERT")

@st.cache_resource
def load_model():
    return pipeline(
        "token-classification",
        model=MODEL_ID,
        tokenizer=MODEL_ID,
        aggregation_strategy="simple"
    )

text = st.text_area(
    "Enter your sentence:",
    placeholder="Ali works at Google in Islamabad."
)

if st.button("Analyze Text"):
    if text.strip():
        with st.spinner("Analyzing text..."):
            ner_model = load_model()
            results = ner_model(text)

        st.subheader("Detected Entities")

        if results:
            for item in results:
                st.write(
                    item["word"],
                    "→",
                    item["entity_group"],
                    " | Score:",
                    round(item["score"], 3)
                )
        else:
            st.info("No named entities detected.")
    else:
        st.warning("Please enter some text.")
