import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt
# Load AI Model
model = joblib.load("spam_model.pkl")

# Page Setup
st.set_page_config(
    page_title="AI Spam Detector",
    page_icon="📩",
    layout="wide"
)

# Session History
if "history" not in st.session_state:
    st.session_state.history = []

# Custom CSS
st.markdown("""
<style>
.stApp {
    background-color: #101827;
}
h1, h2, h3 {
    color: #38BDF8;
}
</style>
""", unsafe_allow_html=True)

# Header
st.title("📩 AI Spam Detection System")
st.caption("Machine Learning Based Message Classification")
st.divider()

# Dashboard
st.header("📊 Dashboard")

total = len(st.session_state.history)
spam_count = sum(
    1 for item in st.session_state.history
    if item["Result"] == "Spam"
)
ham_count = total - spam_count

c1, c2, c3 = st.columns(3)

c1.metric("Total Messages", total)
c2.metric("Spam Messages", spam_count)
c3.metric("Normal Messages", ham_count)

st.divider()

# Message Input
st.header("🔍 Check Your Message")

message = st.text_area(
    "Enter Your Message",
    placeholder="Type your message here..."
)

if st.button("🚀 Check Message"):

    if not message.strip():
        st.warning("Please enter a message.")

    else:
        result = model.predict([message])[0]

        if result == "spam":
            status = "Spam"
            st.error("🚨 This is a Spam Message!")
        else:
            status = "Not Spam"
            st.success("✅ This is Not Spam!")

        st.session_state.history.append({
            "Message": message,
            "Result": status
        })
        
        st.rerun()
st.divider()

# Prediction History
st.header("📜 Prediction History")

if st.session_state.history:

    history_df = pd.DataFrame(st.session_state.history)
    st.dataframe(history_df, use_container_width=True)

    st.header("📈 Message Analysis")

    fig, ax = plt.subplots()

    ax.pie(
        [spam_count, ham_count],
        labels=["Spam", "Not Spam"],
        autopct="%1.1f%%",
        startangle=90
    )

    ax.set_title("Spam vs Normal Messages")

    st.pyplot(fig)
    plt.close(fig)

    if st.button("🗑️ Clear History"):
        st.session_state.history = []
        st.rerun()

else:
    st.info("No prediction history available yet.")

st.divider()

st.caption("AI Spam Detection System | FY B.Sc. AIML Project")