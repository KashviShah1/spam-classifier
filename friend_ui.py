# ===============================
# STREAMLIT APP (MODIFIED VERSION)
# ===============================

import streamlit as st
import joblib
import re
import string
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download required resources
nltk.download('punkt')
nltk.download('stopwords')

# ===============================
# LOAD TRAINED MODEL
# ===============================
classifier = joblib.load("spam_model.pkl")


# ===============================
# TEXT CLEANING FUNCTION
# ===============================
def clean_input(text):

    raw_text = text

    # Lowercase
    text = text.lower()

    # Remove unwanted patterns
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)

    # Remove punctuation & digits
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)

    # Tokenize
    words = word_tokenize(text)

    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    words = [w for w in words if w not in stop_words]

    return raw_text, text, words


# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Spam Detector AI",
    page_icon="📩",
    layout="centered"
)

# ===============================
# HEADER SECTION
# ===============================
st.markdown("## 📩 AI Spam Detection System")
st.markdown("### _Built by Arya Kansara_")

st.write("---")

# ===============================
# INPUT SECTION
# ===============================
user_text = st.text_area(
    "✉️ Paste your email/message below:",
    height=180,
    placeholder="Type or paste email content here..."
)

col1, col2 = st.columns([1,1])

predict_btn = col1.button("🔍 Analyze Message")
clear_btn = col2.button("🧹 Clear")


# ===============================
# CLEAR BUTTON FUNCTIONALITY
# ===============================
if clear_btn:
    st.experimental_rerun()


# ===============================
# PREDICTION LOGIC
# ===============================
if predict_btn:

    if user_text.strip() == "":
        st.warning("⚠️ Please enter some text before analyzing.")
    
    else:
        original, cleaned, tokens = clean_input(user_text)

        # Prediction using pipeline
        result = classifier.predict([user_text])[0]

        # Probability (if available)
        try:
            probs = classifier.predict_proba([user_text])[0]
            conf_score = round(max(probs), 3)
        except:
            conf_score = "Not available"

        st.write("---")

        # ===============================
        # PREPROCESSING DISPLAY (EXPANDER)
        # ===============================
        with st.expander("🔎 View Text Processing Steps"):
            st.write("**Original Input:**")
            st.write(original)

            st.write("**Cleaned Text:**")
            st.write(cleaned)

            st.write("**Tokens:**")
            st.write(tokens)

        # ===============================
        # RESULT DISPLAY
        # ===============================
        st.subheader("📊 Detection Result")

        if result == 1:
            st.error(f"🚨 This message is SPAM\n\nConfidence: {conf_score}")
        else:
            st.success(f"✅ This message is NOT Spam (HAM)\n\nConfidence: {conf_score}")

        # ===============================
        # EXTRA UI TOUCH
        # ===============================
        st.progress(100 if result == 0 else 80)