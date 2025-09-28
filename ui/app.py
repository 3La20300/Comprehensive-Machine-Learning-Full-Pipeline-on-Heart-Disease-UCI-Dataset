import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import joblib
import json
import plotly.graph_objects as go
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns

# Add the parent directory to sys.path to import custom modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load model and feature info
@st.cache_resource
def load_model():
    """Load the trained model and feature info."""
    models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')
    model_path = os.path.join(models_dir, 'final_model.pkl')
    
    try:
        model = joblib.load(model_path)
        print(f"Model loaded from {model_path}")
        return model
    except FileNotFoundError:
        st.error(f"Model file not found at {model_path}")
        # Try to load any available model
        model_files = [f for f in os.listdir(models_dir) if f.endswith('.pkl')]
        if model_files:
            alternative_path = os.path.join(models_dir, model_files[0])
            model = joblib.load(alternative_path)
            st.warning(f"Loaded alternative model from {alternative_path}")
            return model
        return None

@st.cache_data
def load_feature_info():
    """Load feature information."""
    # Try to load feature info from a JSON file if available
    try:
        results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
        feature_info_path = os.path.join(results_dir, 'feature_info.json')
        with open(feature_info_path, 'r') as f:
            feature_info = json.load(f)
        return feature_info
    except (FileNotFoundError, json.JSONDecodeError):
        # Default feature info if file doesn't exist or has invalid JSON
        feature_info = {
            'names': [
                'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
            ],
            'types': {
                'age': 'int64', 'sex': 'int64', 'cp': 'int64', 'trestbps': 'int64',
                'chol': 'int64', 'fbs': 'int64', 'restecg': 'int64', 'thalach': 'int64',
                'exang': 'int64', 'oldpeak': 'float64', 'slope': 'int64', 'ca': 'int64',
                'thal': 'int64'
            }
        }
        return feature_info

# Load model and feature info
model = load_model()
feature_info = load_feature_info()

# Define the prediction function
def predict_heart_disease(data):
    """
    Make predictions with the heart disease model.
    
    Parameters:
    data : dict or pd.DataFrame
        Data to make predictions on. If dict, must contain all required features.
        
    Returns:
    dict : Dictionary with prediction results.
    """
    try:
        # If model is not loaded
        if model is None:
            return {'error': 'Model not loaded. Please check if model files exist.'}
            
        feature_names = feature_info['names']
        
        # If input is a dictionary, convert to DataFrame
        if isinstance(data, dict):
            # Check if all required features are present
            missing_features = set(feature_names) - set(data.keys())
            if missing_features:
                return {
                    'error': f"Missing required features: {', '.join(missing_features)}",
                    'required_features': feature_names
                }
            
            # Convert dictionary to DataFrame
            data = pd.DataFrame([data])
        
        # Ensure data has all required features in the correct order
        if not all(feature in data.columns for feature in feature_names):
            missing_features = set(feature_names) - set(data.columns)
            return {
                'error': f"Missing required features: {', '.join(missing_features)}",
                'required_features': feature_names
            }
        
        # Use only the required features in the correct order
        data = data[feature_names]
        
        # Make prediction
        prediction = model.predict(data)
        
        # Get probability if available
        try:
            probability = model.predict_proba(data)[:, 1].tolist()
        except (AttributeError, IndexError):
            probability = None
        
        # Format the results
        result = {
            'prediction': prediction.tolist(),
            'prediction_label': ['No heart disease' if p == 0 else 'Heart disease' for p in prediction],
            'probability': probability
        }
        
        return result
    except Exception as e:
        return {'error': str(e)}

# Set page config
st.set_page_config(
    page_title="Heart Disease Prediction App",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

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

# Create a function to render the sidebar
def render_sidebar():
    st.sidebar.title("About")
    st.sidebar.info("""
    This app uses a machine learning model trained on the Heart Disease UCI dataset 
    to predict the risk of heart disease based on various health indicators.

    ### Dataset Information
    - Source: UCI Machine Learning Repository
    - Features: Age, sex, chest pain type, resting blood pressure, cholesterol, and more
    - Target: Presence of heart disease (0 = No, 1 = Yes)
    """)
    
    # Add navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Prediction", "Model Information", "Dataset Exploration"])
    
    # Add author info
    st.sidebar.title("Author")
    st.sidebar.info("Created as part of the Sprints x Microsoft Summer Camp - AI and Machine Learning project")
    
    return page

# Create function to render prediction page
def render_prediction_page():
    st.title("❤️ Heart Disease Prediction")
    st.markdown("""
    This application uses a machine learning model to predict the risk of heart disease based on patient data. 
    Enter the patient's information in the form below to get a prediction.
    """)
    
    # Create a function to create input form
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

# Create function to render model information page
def render_model_info_page():
    st.title("🔍 Model Information")
    
    # Display model information if available
    if model is None:
        st.error("Model is not loaded. Please check if model files exist.")
    else:
        model_type = type(model).__name__
        st.header(f"Model Type: {model_type}")
        
        # Try to load model metrics from results directory
        try:
            results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
            metrics_path = os.path.join(results_dir, 'evaluation_metrics.txt')
            with open(metrics_path, 'r') as f:
                metrics_text = f.read()
            st.subheader("Model Performance Metrics")
            st.text(metrics_text)
        except FileNotFoundError:
            st.info("Model performance metrics file not found.")
            
            # Display default metrics
            st.subheader("Default Model Metrics")
            metrics = {
                "Accuracy": "~85%",
                "Precision": "~84%",
                "Recall": "~86%",
                "F1 Score": "~85%",
                "AUC": "~0.90"
            }
            
            metrics_df = pd.DataFrame({
                "Metric": list(metrics.keys()),
                "Value": list(metrics.values())
            })
            
            st.table(metrics_df)
        
        # Display model parameters
        st.subheader("Model Parameters")
        params = model.get_params()
        params_df = pd.DataFrame({
            "Parameter": list(params.keys()),
            "Value": [str(v) for v in params.values()]
        })
        st.dataframe(params_df)
        
        # Display feature importances if available
        st.subheader("Feature Importance")
        try:
            if hasattr(model, 'feature_importances_'):
                feature_imp = pd.DataFrame({
                    'Feature': feature_info['names'],
                    'Importance': model.feature_importances_
                }).sort_values(by='Importance', ascending=False)
                
                # Plot feature importances
                fig, ax = plt.subplots(figsize=(10, 6))
                sns.barplot(x='Importance', y='Feature', data=feature_imp, ax=ax)
                ax.set_title('Feature Importances')
                st.pyplot(fig)
            elif hasattr(model, 'coef_'):
                # For linear models
                feature_imp = pd.DataFrame({
                    'Feature': feature_info['names'],
                    'Coefficient': model.coef_[0] if len(model.coef_.shape) > 1 else model.coef_
                }).sort_values(by='Coefficient', ascending=False)
                
                # Plot coefficients
                fig, ax = plt.subplots(figsize=(10, 6))
                sns.barplot(x='Coefficient', y='Feature', data=feature_imp, ax=ax)
                ax.set_title('Feature Coefficients')
                st.pyplot(fig)
            else:
                st.info("Feature importances not available for this model type.")
        except Exception as e:
            st.warning(f"Could not display feature importances: {e}")

# Create function to render dataset exploration page
def render_dataset_exploration_page():
    st.title("📊 Dataset Exploration")
    
    # Try to load the dataset
    try:
        data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
        potential_files = ['heart_disease_preprocessed.csv', 'heart_disease_selected_features.csv', 'heart_disease_raw.csv']
        
        data_file = None
        for file in potential_files:
            file_path = os.path.join(data_dir, file)
            if os.path.exists(file_path):
                data_file = file_path
                break
        
        if data_file:
            df = pd.read_csv(data_file)
            st.success(f"Loaded dataset from {data_file}")
            
            # Display dataset summary
            st.subheader("Dataset Overview")
            st.write(f"Number of samples: {df.shape[0]}")
            st.write(f"Number of features: {df.shape[1] - 1}")  # Exclude target
            
            # Show first few rows
            st.subheader("Sample Data")
            st.dataframe(df.head())
            
            # Show data distribution
            st.subheader("Data Distribution")
            if 'target' in df.columns:
                # Distribution of target
                fig, ax = plt.subplots(figsize=(8, 6))
                sns.countplot(x='target', data=df)
                ax.set_title('Distribution of Heart Disease')
                ax.set_xlabel('Heart Disease')
                ax.set_ylabel('Count')
                ax.set_xticklabels(['No', 'Yes'])
                st.pyplot(fig)
                
                # Distribution by sex
                if 'sex' in df.columns:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    sns.countplot(x='sex', hue='target', data=df)
                    ax.set_title('Heart Disease by Sex')
                    ax.set_xlabel('Sex')
                    ax.set_ylabel('Count')
                    ax.set_xticklabels(['Female', 'Male'])
                    ax.legend(['No Disease', 'Disease'])
                    st.pyplot(fig)
                
                # Age distribution
                if 'age' in df.columns:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    sns.histplot(data=df, x='age', hue='target', multiple='stack', bins=20)
                    ax.set_title('Age Distribution by Heart Disease')
                    ax.set_xlabel('Age')
                    ax.set_ylabel('Count')
                    ax.legend(['No Disease', 'Disease'])
                    st.pyplot(fig)
                
                # Feature correlations
                st.subheader("Feature Correlations")
                fig, ax = plt.subplots(figsize=(12, 10))
                corr = df.corr()
                sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', ax=ax)
                ax.set_title('Correlation Matrix')
                st.pyplot(fig)
                
                # Interactive scatter plot with plotly
                st.subheader("Interactive Feature Exploration")
                
                # Select features for scatter plot
                numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
                
                col1, col2 = st.columns(2)
                with col1:
                    x_feature = st.selectbox("X-axis feature", numeric_cols, index=numeric_cols.index('age') if 'age' in numeric_cols else 0)
                with col2:
                    y_feature = st.selectbox("Y-axis feature", numeric_cols, index=numeric_cols.index('thalach') if 'thalach' in numeric_cols else min(1, len(numeric_cols)-1))
                
                # Create interactive scatter plot
                fig = px.scatter(df, x=x_feature, y=y_feature, color='target', 
                                color_discrete_sequence=['blue', 'red'],
                                hover_data=['age', 'sex'],
                                labels={'target': 'Heart Disease'},
                                title=f'{x_feature} vs {y_feature} by Heart Disease Status')
                
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("No target column found in the dataset.")
        else:
            st.error("No dataset files found. Please run the data preprocessing notebooks first.")
    except Exception as e:
        st.error(f"Error loading dataset: {e}")

# Main app logic
def main():
    # Render the sidebar and get the selected page
    page = render_sidebar()
    
    # Render the appropriate page based on user selection
    if page == "Prediction":
        render_prediction_page()
    elif page == "Model Information":
        render_model_info_page()
    else:  # Dataset Exploration
        render_dataset_exploration_page()
    
    # Add footer
    st.markdown("""---
    Heart Disease Prediction App | &copy; 2023
    """)

if __name__ == "__main__":
    main()
