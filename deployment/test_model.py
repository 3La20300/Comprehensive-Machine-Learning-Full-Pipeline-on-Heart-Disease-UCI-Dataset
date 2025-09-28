# Test script for the heart disease prediction model
from prediction import predict_heart_disease
import pandas as pd
import json

# Load feature information
with open('feature_info.json', 'r') as f:
    feature_info = json.load(f)

feature_names = feature_info['names']
print(f"Required features for prediction: {feature_names}")

# Test with sample data
try:
    # Try to load test data from CSV if available
    try:
        test_df = pd.read_csv('../data/heart_disease_selected_features.csv')
        print("Loaded test data from CSV file")
        X_test = test_df.drop('target', axis=1).iloc[:5]
        y_test = test_df['target'].iloc[:5]
        sample_data = X_test.to_dict('records')
        print(f"Loaded {len(sample_data)} test samples")
    except FileNotFoundError:
        # If no test data is available, create a sample
        print("Creating sample test data")
        # This is just a sample and may not be representative of real data
        sample_data = [{
            'age': 63,
            'sex': 1,
            'cp': 3,
            'trestbps': 145,
            'chol': 233,
            'fbs': 1,
            'restecg': 0,
            'thalach': 150,
            'exang': 0,
            'oldpeak': 2.3,
            'slope': 0,
            'ca': 0,
            'thal': 1
        }]
        print("Created 1 sample data point")
    
    # Make predictions for each sample
    for i, data in enumerate(sample_data):
        print(f"Sample {i+1}:")
        for key, value in data.items():
            print(f"  - {key}: {value}")
        
        # Make prediction
        prediction_result = predict_heart_disease(data)
        print("\nPrediction result:")
        for key, value in prediction_result.items():
            print(f"  - {key}: {value}")
        print("\n" + "-"*50 + "\n")
    
except Exception as e:
    print(f"Error testing model: {e}")
