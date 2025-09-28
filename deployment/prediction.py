import pandas as pd
import joblib
import json
import os

# Path to the current directory
current_dir = os.path.dirname(os.path.abspath(__file__))

# Load the model and feature information
model_path = os.path.join(current_dir, 'heart_disease_model.pkl')
feature_info_path = os.path.join(current_dir, 'feature_info.json')

# Load model and feature information
model = joblib.load(model_path)
with open(feature_info_path, 'r') as f:
    feature_info = json.load(f)

def transform_features(data_df):
    """
    Transform raw features to match the model's expected features.
    Handles one-hot encoding for categorical variables.
    
    Parameters:
    data_df : pd.DataFrame
        DataFrame containing the raw features.
        
    Returns:
    pd.DataFrame : DataFrame with transformed features.
    """
    # Create a new DataFrame for transformed features
    transformed_df = pd.DataFrame()
    
    # Process existing features directly
    if 'exang' in data_df.columns:
        transformed_df['exang'] = data_df['exang'].astype(float)
    
    if 'oldpeak' in data_df.columns:
        transformed_df['oldpeak'] = data_df['oldpeak'].astype(float)
    
    # One-hot encode cp (chest pain type)
    if 'cp' in data_df.columns:
        transformed_df['cp_4.0'] = (data_df['cp'] == 3).astype(int)  # Asymptomatic (cp=3) maps to cp_4.0
    
    # One-hot encode ca (number of major vessels)
    if 'ca' in data_df.columns:
        transformed_df['ca_0.0'] = (data_df['ca'] == 0).astype(int)
        transformed_df['ca_2.0'] = (data_df['ca'] == 2).astype(int)
    
    # One-hot encode thal
    if 'thal' in data_df.columns:
        transformed_df['thal_3.0'] = (data_df['thal'] == 1).astype(int)  # Fixed defect (thal=1) maps to thal_3.0
        transformed_df['thal_7.0'] = (data_df['thal'] == 2).astype(int)  # Reversible defect (thal=2) maps to thal_7.0
    
    # One-hot encode slope
    if 'slope' in data_df.columns:
        transformed_df['slope_2.0'] = (data_df['slope'] == 2).astype(int)  # Downsloping (slope=2) maps to slope_2.0
    
    # Fill any missing columns with zeros
    for feature in feature_info['names']:
        if feature not in transformed_df.columns:
            transformed_df[feature] = 0
    
    return transformed_df

def predict_heart_disease(data):
    """
    Make predictions with the heart disease model.
    
    Parameters:
    data : dict or pd.DataFrame
        Data to make predictions on. If dict, must contain all required features.
        
    Returns:
    dict : Dictionary with prediction results.
    """
    feature_names = feature_info['names']
    
    try:
        # If input is a dictionary, convert to DataFrame
        if isinstance(data, dict):
            # Convert dictionary to DataFrame
            raw_data = pd.DataFrame([data])
        else:
            raw_data = data.copy()
            
        # Transform the raw features to match the model's expected features
        transformed_data = transform_features(raw_data)
        
        # Check if transformed data has all the required features
        missing_features = set(feature_names) - set(transformed_data.columns)
        if missing_features:
            return {
                'error': f"Missing required features: {', '.join(missing_features)}",
                'required_features': feature_names
            }
        
        # Use only the required features in the correct order
        data = transformed_data[feature_names]
        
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
