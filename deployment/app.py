import streamlit as st
import pandas as pd
import numpy as np
import json
import os
from prediction import predict_heart_disease
import plotly.graph_objects as go

# Load feature information
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
feature_info_path = os.path.join(current_dir, 'feature_info.json')

with open(feature_info_path, 'r') as f:
    feature_info = json.load(f)

# Set page title and configuration
st.set_page_config(
    page_title="Heart Disease Prediction App",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and description
st.title("❤️ Heart Disease Prediction App")
st.markdown("""
This application uses a machine learning model to predict the risk of heart disease based on patient data. 
Enter the patient's information in the form below to get a prediction.
""")

# Create a sidebar for information
st.sidebar.title("About")
st.sidebar.info("""
This app uses a machine learning model trained on the Heart Disease UCI dataset 
to predict the risk of heart disease based on various health indicators.

### Dataset Information
- Source: UCI Machine Learning Repository
- Features: Age, sex, chest pain type, resting blood pressure, cholesterol, and more
- Target: Presence of heart disease (0 = No, 1 = Yes)
""")

# Define input ranges and descriptions
feature_ranges = {
    'age': {'min': 20, 'max': 100, 'step': 1, 'default': 55, 'description': "Age in years"},
    'sex': {'options': {0: "Female", 1: "Male"}, 'default': 1, 'description': "Sex (0 = female, 1 = male)"},
    'cp': {'options': {0: "Typical angina", 1: "Atypical angina", 2: "Non-anginal pain", 3: "Asymptomatic"}, 'default': 0, 'description': "Chest pain type"},
    'trestbps': {'min': 80, 'max': 200, 'step': 1, 'default': 120, 'description': "Resting blood pressure (mm Hg)"},
    'chol': {'min': 100, 'max': 600, 'step': 1, 'default': 200, 'description': "Serum cholesterol (mg/dl)"},
    'fbs': {'options': {0: "No", 1: "Yes"}, 'default': 0, 'description': "Fasting blood sugar > 120 mg/dl"},
    'restecg': {'options': {0: "Normal", 1: "ST-T wave abnormality", 2: "Left ventricular hypertrophy"}, 'default': 0, 'description': "Resting electrocardiographic results"},
    'thalach': {'min': 60, 'max': 220, 'step': 1, 'default': 150, 'description': "Maximum heart rate achieved"},
    'exang': {'options': {0: "No", 1: "Yes"}, 'default': 0, 'description': "Exercise induced angina"},
    'oldpeak': {'min': 0.0, 'max': 6.0, 'step': 0.1, 'default': 0.0, 'description': "ST depression induced by exercise relative to rest"},
    'slope': {'options': {0: "Upsloping", 1: "Flat", 2: "Downsloping"}, 'default': 0, 'description': "Slope of the peak exercise ST segment"},
    'ca': {'options': {0: "0", 1: "1", 2: "2", 3: "3", 4: "4"}, 'default': 0, 'description': "Number of major vessels colored by fluoroscopy (0-3)"},
    'thal': {'options': {0: "Normal", 1: "Fixed defect", 2: "Reversible defect"}, 'default': 0, 'description': "Thalium stress test result"}
}

# Function to create input form
def create_input_form():
    # Create a dictionary to store the input values
    input_data = {}
    
    # Create three columns for the form
    col1, col2, col3 = st.columns(3)
    
    # Organize features across columns
    features = feature_info['names']
    col1_features = features[:5]  # First 5 features in column 1
    col2_features = features[5:9]  # Next 4 features in column 2
    col3_features = features[9:]   # Remaining features in column 3
    
    # Column 1 features
    with col1:
        for feature in col1_features:
            if feature in feature_ranges:
                range_info = feature_ranges[feature]
                st.subheader(feature)
                st.caption(range_info['description'])
                
                if 'options' in range_info:
                    input_data[feature] = st.selectbox(
                        f"",
                        options=list(range_info['options'].keys()),
                        format_func=lambda x: range_info['options'][x],
                        index=list(range_info['options'].keys()).index(range_info['default'])
                    )
                else:
                    input_data[feature] = st.slider(
                        f"",
                        min_value=range_info['min'],
                        max_value=range_info['max'],
                        value=range_info['default'],
                        step=range_info['step']
                    )
    
    # Column 2 features
    with col2:
        for feature in col2_features:
            if feature in feature_ranges:
                range_info = feature_ranges[feature]
                st.subheader(feature)
                st.caption(range_info['description'])
                
                if 'options' in range_info:
                    input_data[feature] = st.selectbox(
                        f"",
                        options=list(range_info['options'].keys()),
                        format_func=lambda x: range_info['options'][x],
                        index=list(range_info['options'].keys()).index(range_info['default'])
                    )
                else:
                    input_data[feature] = st.slider(
                        f"",
                        min_value=range_info['min'],
                        max_value=range_info['max'],
                        value=range_info['default'],
                        step=range_info['step']
                    )
    
    # Column 3 features
    with col3:
        for feature in col3_features:
            if feature in feature_ranges:
                range_info = feature_ranges[feature]
                st.subheader(feature)
                st.caption(range_info['description'])
                
                if 'options' in range_info:
                    input_data[feature] = st.selectbox(
                        f"",
                        options=list(range_info['options'].keys()),
                        format_func=lambda x: range_info['options'][x],
                        index=list(range_info['options'].keys()).index(range_info['default'])
                    )
                else:
                    input_data[feature] = st.slider(
                        f"",
                        min_value=range_info['min'],
                        max_value=range_info['max'],
                        value=range_info['default'],
                        step=range_info['step']
                    )
    
    return input_data

# Create the input form
with st.form(key='patient_data_form'):
    st.header("Patient Information")
    input_data = create_input_form()
    
    # Submit button
    submit_button = st.form_submit_button(label='Predict Heart Disease Risk')

# Make prediction when the form is submitted
if submit_button:
    # Show a spinner while making the prediction
    with st.spinner('Making prediction...'):
        # Make the prediction
        prediction = predict_heart_disease(input_data)
    
    # Display the prediction result
    st.header("Prediction Result")
    
    if 'error' in prediction:
        st.error(f"Error: {prediction['error']}")
    else:
        # Get prediction values
        pred_value = prediction['prediction'][0]
        pred_label = prediction['prediction_label'][0]
        probability = prediction['probability'][0] if prediction['probability'] else None
        
        # Create columns for displaying the result
        col1, col2 = st.columns(2)
        
        with col1:
            if pred_value == 1:
                st.error("### Heart Disease Detected")
                st.markdown("The model predicts a **high risk** of heart disease.")
            else:
                st.success("### No Heart Disease Detected")
                st.markdown("The model predicts a **low risk** of heart disease.")
                
            if probability is not None:
                st.metric("Probability of Heart Disease", f"{probability:.2%}")
        
        with col2:
            # Create a gauge chart to visualize the prediction probability
            if probability is not None:
                fig = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=probability * 100,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Heart Disease Risk", 'font': {'size': 24}},
                    gauge={
                        'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                        'bar': {'color': "darkblue" if probability > 0.5 else "gray"},
                        'bgcolor': "white",
                        'borderwidth': 2,
                        'bordercolor': "gray",
                        'steps': [
                            {'range': [0, 30], 'color': "green"},
                            {'range': [30, 70], 'color': "yellow"},
                            {'range': [70, 100], 'color': "red"},
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 50
                        }
                    }
                ))
                
                fig.update_layout(
                    height=300,
                    margin=dict(l=20, r=20, t=50, b=20),
                )
                
                st.plotly_chart(fig, use_container_width=True)
        
        # Add disclaimer
        st.caption("""⚠️ **Disclaimer**: This is a machine learning model and should not replace professional medical advice. 
        Please consult with a healthcare professional for proper diagnosis and treatment.""")

# Add information about the input features
with st.expander("Feature Information"):
    st.markdown("""
    ### Feature Descriptions
    
    - **age**: Age in years
    - **sex**: Sex (0 = female, 1 = male)
    - **cp**: Chest pain type
        - 0: Typical angina
        - 1: Atypical angina
        - 2: Non-anginal pain
        - 3: Asymptomatic
    - **trestbps**: Resting blood pressure in mm Hg
    - **chol**: Serum cholesterol in mg/dl
    - **fbs**: Fasting blood sugar > 120 mg/dl (1 = true; 0 = false)
    - **restecg**: Resting electrocardiographic results
        - 0: Normal
        - 1: ST-T wave abnormality
        - 2: Left ventricular hypertrophy
    - **thalach**: Maximum heart rate achieved
    - **exang**: Exercise induced angina (1 = yes; 0 = no)
    - **oldpeak**: ST depression induced by exercise relative to rest
    - **slope**: Slope of the peak exercise ST segment
        - 0: Upsloping
        - 1: Flat
        - 2: Downsloping
    - **ca**: Number of major vessels (0-3) colored by fluoroscopy
    - **thal**: Thalassemia
        - 0: Normal
        - 1: Fixed defect
        - 2: Reversible defect
    """)

# Add footer
st.markdown("""---
Created as part of a machine learning project | Heart Disease Prediction App | &copy; 2023
""")
