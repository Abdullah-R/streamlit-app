import streamlit as st
from joblib import load
import numpy as np
import cv2

model = load("rf_model.joblib" )

st.title("Malaria Diagnosis Test App test")
st.subheader("Diagnose Blood Slide Images")

uploaded_file = st.file_uploader("Upload Image")

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)
    st.image(image, caption="Input Image", channels="BGR")

    small = cv2.resize(image, (50,50))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    gray_flat = np.reshape(gray,(1,2500))
    prediction = model.predict(gray_flat)[0]

    if prediction == 1:
      st.write(prediction)
      st.write('Malaria Detected')
    else:
      st.write(prediction)
      st.write('No Malaria Detected')
