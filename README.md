💧 Groundwater Level Prediction System

An AI-driven predictive model designed to forecast groundwater availability across various regions in India. This project utilizes the XGBoost (Extreme Gradient Boosting) algorithm with GPU acceleration to process historical environmental data and provide actionable insights for water resource management.

📌 Project Overview

Groundwater is a vital resource for drinking, agriculture, and industry. However, rapid urbanization and over-extraction have led to significant declines in water levels. This system uses machine learning to analyze historical groundwater data and environmental factors to forecast future levels accurately, supporting smarter irrigation planning and drought monitoring.


🚀 Features

1. High-Performance ML: Utilizes GPU-accelerated XGBoost for rapid training and high-accuracy regression.

2. Spatial & Temporal Analysis: Processes data across various Indian states and districts, accounting for seasonal changes (recorded in Jan, May, Aug, and Nov).

3. Real-time Interface: Includes a Streamlit web application for users to input specific regions and dates to get instant predictions.


🛠️ Methodology

The system follows a sequential learning approach where each decision tree corrects the errors of its predecessor.

1. Data Preprocessing: Converts wide-format historical measurements into a long-format suitable for time-series analysis.

2. Feature Engineering: Extracts month/year features and applies one-hot encoding for categorical spatial data (States/Districts).

3. Model Training: Employs tree_method="hist" and device="cuda" for GPU processing to optimize performance.

4. Ensemble Prediction: The final model builds an ensemble of trees to minimize the loss function and provide the most accurate forecast.


📁 Dataset

Source: Central Ground Water Board (CGWB), Government of India.
Content: Historical groundwater measurements from 1996 to 2017.
Attributes: Latitude, longitude, state, district, and seasonal water level measurements.


💻 Tech Stack

Language: Python
ML Library: XGBoost
Data Science: Pandas, NumPy, Scikit-learn
UI Framework: Streamlit
Serialization: Joblib


Installation & Setup

1. Install Dependencies
Run the following command to install the required Python libraries:

Bash
pip install pandas numpy scikit-learn xgboost joblib streamlit


🏃 How to Run

1. Training the Model
Ensure you have the CGWB_data_wide.csv dataset in your directory and a CUDA-enabled GPU.

Bash
python train_model.py

2. Launching the Web App
Run the Streamlit interface to interact with the model.

Bash
streamlit run app.py


📊 Applications

Smart Irrigation: Helping farmers plan water usage based on predicted availability.


Drought Monitoring: Early warning systems for water-scarce regions.


Policy Making: Supporting government bodies in groundwater conservation and allocation.