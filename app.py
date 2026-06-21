import streamlit as st
import pickle

st.set_page_config(
    page_title="AI Language Detector",
    page_icon="🌍",
    layout="centered"
)

# Load files
model = pickle.load(open("model.pkl", "rb"))
cv = pickle.load(open("vectorizer.pkl", "rb"))

st.title("🌍 AI Language Detection")
st.write("Enter text and detect language instantly.")

text = st.text_area(
    "Enter Text",
    height=200,
    placeholder="Type here..."
)

if st.button("Detect Language"):

    if text.strip():

        vector = cv.transform([text])
        prediction = model.predict(vector)[0]

        st.success(f"Detected Language: {prediction}")

    else:
        st.warning("Please enter text")