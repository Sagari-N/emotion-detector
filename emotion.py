#Import libraries
import streamlit as st
from transformers import pipeline
#dictionary of emojis
Emojis={
    "joy":"😃",
    "anger":"😡",
    "sadness":"😞",
    "fear":"😨",
    "surprise":"😱",
    "disgust":"🤢",
    "neutral":"😐"
}
#Load the model
model=pipeline("text-classification",model="j-hartmann/emotion-english-distilroberta-base",top_k=1)
#page-title
st.markdown("<h1 style='text-align:center; color:orange;'> Emotion Detector </h1>",unsafe_allow_html=True)
#input box
text=st.text_input("Type your Sentence here:")
#now if condition
if text:
    result=model(text)
    emotion=result[0][0]
    label=emotion["label"]
    score=round(emotion["score"]*100,2)
#get the emoji
    icon=Emojis[label]

#show the result
    st.markdown(f"<h2 style='text-align:center'> {icon} {label.upper()}</h2>",unsafe_allow_html=True)
#progress bar which shows score

    st.progress(score/100)

#show confidenece perfect percent

    st.markdown(f"<p style'text-align:center'> Confidence:{score}%</p>",unsafe_allow_html=True)
