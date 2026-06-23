import streamlit as st
import pickle

model = pickle.load(open("models/spam_model.pkl", "rb"))
vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))

st.title("Spam Email Classifier")

message = st.text_area("Enter message")

if st.button("Check"):
    transformed_message = vectorizer.transform([message])

    prediction = model.predict(transformed_message)

    if prediction[0] == 1:
        st.error("Spam Message")
    else:
        st.success("Not Spam")