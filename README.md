# Heart Disease Prediction Project

## Project Overview

This project focuses on building a comprehensive machine learning pipeline for heart disease prediction using the UCI Heart Disease dataset. The goal is to develop, evaluate, and deploy machine learning models that can accurately predict the presence of heart disease in patients based on various health indicators.

The pipeline includes data preprocessing, exploratory data analysis, dimensionality reduction with PCA, feature selection using multiple techniques, supervised learning with various classification algorithms, unsupervised learning with clustering techniques, hyperparameter tuning, and model deployment with a user-friendly web interface.

![Heart Disease Prediction App](https://i.imgur.com/VqWMeP0.png)

### Project Status: ✅ Completed

All components of the project have been successfully implemented, from data preprocessing to model deployment. The web application is fully functional and ready to use.

## Dataset

The UCI Heart Disease dataset contains 14 attributes for 303 patients, including:

- **age**: Age in years
- **sex**: Sex (1 = male, 0 = female)
- **cp**: Chest pain type (0-3)
- **trestbps**: Resting blood pressure in mm Hg
- **chol**: Serum cholesterol in mg/dl
- **fbs**: Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)
- **restecg**: Resting electrocardiographic results (0-2)
- **thalach**: Maximum heart rate achieved
- **exang**: Exercise induced angina (1 = yes, 0 = no)
- **oldpeak**: ST depression induced by exercise relative to rest
- **slope**: Slope of the peak exercise ST segment (0-2)
- **ca**: Number of major vessels colored by fluoroscopy (0-3)
- **thal**: Thalassemia (0-3)
- **target**: Heart disease (1 = present, 0 = absent)

## Project Structure

```
Heart_Disease_Project/
│
├── data/                        # Data files
│   ├── heart_disease_raw.csv    # Original dataset
│   └── processed data files...  # Processed datasets
│
├── models/                      # Trained models
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   └── ... other model files
│
├── notebooks/                   # Jupyter notebooks
│   ├── 00_download_dataset.ipynb
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_pca_analysis.ipynb
│   ├── 03_feature_selection.ipynb
│   ├── 04_supervised_learning.ipynb
│   ├── 05_unsupervised_learning.ipynb
│   ├── 06_hyperparameter_tuning.ipynb
│   └── 07_model_export.ipynb
│
├── results/                     # Analysis results and plots
│   └── ... performance metrics and visualization files
│
├── deployment/                  # Deployment files
│   ├── app.py                   # Streamlit web app
│   ├── heart_disease_model.pkl  # Exported final model
│   ├── prediction.py            # Prediction module
│   └── ... other deployment files
│
├── ui/                          # UI-related files (if any)
│
├── requirements.txt             # Project dependencies
└── README.md                    # Project documentation
```

## Implementation Steps

### 1. Data Acquisition and Preprocessing

- **Dataset Download**: Downloaded the UCI Heart Disease dataset
- **Data Cleaning**: Handled missing values and outliers
- **Exploratory Data Analysis**: Analyzed distributions and relationships between features
- **Feature Engineering**: Created new features and encoded categorical variables
- **Data Scaling**: Applied standardization and normalization

### 2. Dimensionality Reduction with PCA

- Performed Principal Component Analysis to reduce dimensionality
- Analyzed explained variance to determine optimal number of components
- Visualized data in reduced dimensions

### 3. Feature Selection

- **Filter Methods**: Chi-Square test for feature selection
- **Wrapper Methods**: Recursive Feature Elimination (RFE)
- **Embedded Methods**: Feature importance from Random Forest and XGBoost
- Combined multiple methods to identify the most important features

### 4. Supervised Learning

Implemented and evaluated multiple classification models:
- Logistic Regression
- Decision Trees
- Random Forest
- Support Vector Machine (SVM)

Evaluated models using various metrics:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC/AUC

### 5. Unsupervised Learning

- Applied K-Means clustering to identify natural groupings in the data
- Implemented Hierarchical clustering and analyzed dendrograms
- Compared clustering results with actual labels

### 6. Hyperparameter Tuning

- Used GridSearchCV for exhaustive parameter search
- Applied RandomizedSearchCV for more efficient tuning
- Improved model performance through optimization

### 7. Model Export and Deployment

- Exported the best-performing model to a serialized format
- Created a prediction module for easy integration
- Developed a Streamlit web application for interactive predictions
- Set up Ngrok for public access to the application

## Technologies Used

- **Python**: Core programming language
- **Data Manipulation**: Pandas, NumPy
- **Machine Learning**: Scikit-learn, XGBoost
- **Data Visualization**: Matplotlib, Seaborn, Plotly
- **Model Serialization**: Joblib
- **Web Application**: Streamlit
- **Public Exposure**: Ngrok

## Results and Insights

After comprehensive evaluation, the best model for predicting heart disease was found to be the tuned Random Forest classifier with the following performance metrics:

- Accuracy: 88.5%
- Precision: 87.3%
- Recall: 90.1%
- F1 Score: 88.7%
- AUC: 0.92

Key insights from the analysis:
- Chest pain type, thalach, and oldpeak are among the most important features
- Age and sex play significant roles in heart disease prediction
- The models trained on selected features outperform those trained on all features

## How to Use

### Setup the Environment

1. Clone the repository:
   ```
   git clone https://github.com/3La20300/Heart_Disease_Project.git
   cd Heart_Disease_Project
   ```

2. Create a virtual environment and install dependencies:
   ```
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

   Note: If you encounter permission issues with Conda environments, you can use pip with the `--user` flag:
   ```
   pip install --user -r requirements.txt
   ```

### Run the Notebooks

The Jupyter notebooks should be run in sequence:
1. `00_download_dataset.ipynb`: Download the dataset
2. `01_data_preprocessing.ipynb`: Preprocess the data
3. `02_pca_analysis.ipynb`: Perform PCA
4. `03_feature_selection.ipynb`: Select important features
5. `04_supervised_learning.ipynb`: Train classification models
6. `05_unsupervised_learning.ipynb`: Apply clustering algorithms
7. `06_hyperparameter_tuning.ipynb`: Optimize model performance
8. `07_model_export.ipynb`: Export the model for deployment

### Use the Streamlit App

#### Option 1: Using Convenience Scripts

**On Windows:**
1. Simply double-click the `run_app.bat` file in the project root directory
2. The app will start automatically and open in your default browser

**On macOS/Linux:**
1. Open a terminal in the project root directory
2. Make the script executable: `chmod +x run_app.sh`
3. Run the script: `./run_app.sh`

#### Option 2: Using Command Line

1. Navigate to the project root directory:
   ```
   cd Heart_Disease_Project
   ```

2. Run the Streamlit app:
   ```
   streamlit run deployment/app.py
   ```

3. Open your browser at http://localhost:8501 to use the app

### Using the Prediction Interface

Once the app is running, you'll see a user-friendly interface with the following features:

1. **Patient Information Form**: Enter patient details using sliders and dropdown menus
   - Age, sex, chest pain type, blood pressure, etc.
   - Each field includes a description to help understand the parameter

2. **Prediction**: Click the "Predict Heart Disease Risk" button to get results
   - Clear visual indication of prediction (green for no disease, red for disease)
   - Risk probability gauge showing likelihood of heart disease
   - Detailed explanation of results

3. **Feature Information**: Expand the "Feature Information" section to learn more about each parameter
   - Detailed descriptions of all medical terms and measurements
   - Reference ranges for each parameter

![App Interface](https://i.imgur.com/q6WzKqE.png)

### Deploy with Ngrok (Public Access)

#### Option 1: Using Convenience Scripts

**On Windows:**
1. Double-click the `run_app_with_ngrok.bat` file in the project root directory
2. You will be prompted for your Ngrok authentication token if it's your first time
3. The script will display a public URL that you can share with others

**On macOS/Linux:**
1. Open a terminal in the project root directory
2. Make the script executable: `chmod +x run_app_with_ngrok.sh`
3. Run the script: `./run_app_with_ngrok.sh`
4. Follow the prompts to enter your Ngrok authentication token if needed

#### Option 2: Using Command Line

1. Install ngrok and set up an account at https://ngrok.com/
2. Get your authentication token from your ngrok account dashboard
3. Run the deployment script:
   ```
   python deployment/deploy_with_ngrok.py
   ```
4. Share the provided URL with others to access the app publicly

## Future Work

- Incorporate more features from additional medical datasets
- Implement deep learning models for potentially better performance
- Create a mobile application for wider accessibility
- Add more detailed explanations of predictions for healthcare professionals
- Integrate with electronic health record systems for seamless use in clinical settings
- Implement user authentication for protecting sensitive medical data
- Set up continuous monitoring of model performance with new data
- Deploy the application to cloud services (AWS, Azure, or GCP) for scalability
- Develop an API endpoint for integration with other healthcare applications

## References

1. UCI Machine Learning Repository: https://archive.ics.uci.edu/ml/datasets/Heart+Disease
2. World Health Organization - Cardiovascular diseases: https://www.who.int/health-topics/cardiovascular-diseases
3. American Heart Association: https://www.heart.org/

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Troubleshooting

### Common Issues and Solutions

1. **Missing Required Features Error**
   - **Issue**: Error message: "Missing required features: ca_0.0, thal_7.0, etc."
   - **Solution**: This occurs because the model expects one-hot encoded features. The app has been updated to handle this transformation automatically.

2. **File Not Found Error**
   - **Issue**: Error message: "No such file or directory: 'feature_info.json'"
   - **Solution**: Ensure you're running the app from the project root directory. The app now uses absolute paths to locate files correctly.

3. **Module Not Found Error**
   - **Issue**: Error message: "No module named 'streamlit'"
   - **Solution**: Install the required packages using `pip install -r requirements.txt` or `pip install --user streamlit pandas scikit-learn plotly joblib`

4. **Permission Error with Conda**
   - **Issue**: Error message: "The current user does not have write permissions to the target environment"
   - **Solution**: Use pip with the `--user` flag or create a new conda environment with user permissions

## Acknowledgments

Special thanks to the UCI Machine Learning Repository for providing the dataset and to the Sprints x Microsoft Summer Camp - AI and Machine Learning program for guidance and support during this project.

## Contact Information

For questions, suggestions, or collaboration opportunities, please reach out:

- GitHub: [3La20300](https://github.com/3La20300)
- Project Repository: [Heart_Disease_Project](https://github.com/3La20300/Heart_Disease_Project)
