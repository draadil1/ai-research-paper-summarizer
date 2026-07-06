import streamlit as st
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
from nltk.tokenize import sent_tokenize
import numpy as np
import re

nltk.download('punkt')

st.title("AI Research Paper Summarizer")

uploaded_file = st.file_uploader(
    "Upload a Research Paper PDF",
    type="pdf"
)

# Function to clean text


def clean_text(text):

    # Remove emails
    text = re.sub(r'\S+@\S+', '', text)

    # Remove URLs
    text = re.sub(r'http\S+', '', text)

    # Remove citations like [1], [23]
    text = re.sub(r'\[[0-9,\s]+\]', '', text)

    # Remove copyright/download notices
    text = re.sub(r'Downloaded from.*', '', text)

    # Remove multiple spaces
    text = re.sub(r'\s+', ' ', text)

    # Remove special unicode artifacts
    text = text.replace("ﬁ", "fi")
    text = text.replace("ﬂ", "fl")

    return text


if uploaded_file is not None:

    pdf_reader = PdfReader(uploaded_file)

    text = ""

    for page in pdf_reader.pages:

        extracted = page.extract_text()

        if extracted:
            text += extracted

    # Clean extracted text
    text = clean_text(text)

    st.subheader("Extracted Text Preview")
    st.write(text[:2000])

    if st.button("Generate Summary"):

        with st.spinner("Generating summary..."):

            # Convert text into sentences
            sentences = sent_tokenize(text)

            # Keep only meaningful sentences
            filtered_sentences = []

            bad_keywords = [
                "Figure",
                "Table",
                "Downloaded from",
                "Copyright",
                "Received",
                "Accepted",
                "Published",
                "Correspondence",
                "Conflict of Interest",
                "References",
                "International Journal",
                "Creative Commons"
            ]

        for sentence in sentences:

            sentence = sentence.strip()

            # Remove short sentences
            if len(sentence.split()) < 12:
                continue

            # Skip metadata/citation lines
            if any(keyword.lower() in sentence.lower() for keyword in bad_keywords):
                continue

            # Skip sentences with too many numbers
            digit_count = sum(char.isdigit() for char in sentence)

            if digit_count > 8:
                continue

            # Skip abbreviation-heavy lines
            uppercase_words = sum(
                1 for word in sentence.split()
                if word.isupper() and len(word) > 2
            )

            if uppercase_words > 8:
                continue

            # Skip weird table-like lines
            if sentence.count(",") > 15:
                continue

            filtered_sentences.append(sentence)

        sentences = filtered_sentences

        # TF-IDF Vectorization
        vectorizer = TfidfVectorizer()

        X = vectorizer.fit_transform(sentences)

        # Sentence scores
        scores = np.array(X.sum(axis=1)).flatten()

        # Select top ranked sentences
        top_n = 5

        top_sentence_indices = scores.argsort()[-top_n:]

        top_sentence_indices = sorted(top_sentence_indices)

        ranked_sentences = [
            sentences[i]
            for i in top_sentence_indices
        ]

        summary = " ".join(ranked_sentences)

        st.subheader("Summary")
        st.write(summary)
