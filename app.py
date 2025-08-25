import streamlit as st
from joblib import load
import numpy as np
import cv2

model = load("rf_model.joblib")

st.title('Hello, world!') # Change the title here!

# Later: add more Streamlit code here
