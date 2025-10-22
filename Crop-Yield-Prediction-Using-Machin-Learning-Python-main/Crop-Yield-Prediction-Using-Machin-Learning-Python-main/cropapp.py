import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import streamlit as st
import pickle

df = pd.read_csv("c:/Users/WELCOME/Application/yield_df.csv")

# Define features and target
features = ['Year', 'average_rain_fall_mm_per_year', 'pesticides_tonnes', 'avg_temp', 'Area', 'Item']
target = 'hg/ha_yield'

X = df[features]
y = df[target]

# Preprocessing: Handle categorical and numerical data
categorical_features = ['Area', 'Item']
numerical_features = ['Year', 'average_rain_fall_mm_per_year', 'pesticides_tonnes', 'avg_temp']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(), categorical_features)
    ]
)

X_transformed = preprocessor.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_transformed, y, test_size=0.2, random_state=0)

model = RandomForestRegressor(n_estimators=100, random_state=0)
model.fit(X_train, y_train)

with open('preprocessor.pkl', 'wb') as file:
    pickle.dump(preprocessor, file)
# Define prediction function
def prediction(Year, average_rain_fall_mm_per_year, pesticides_tonnes, avg_temp, Area, Item):
    # Create a DataFrame for the input
    input_data = pd.DataFrame(
        [[Year, average_rain_fall_mm_per_year, pesticides_tonnes, avg_temp, Area, Item]],
        columns=features
    )
    
    # Transform input data
    input_transformed = preprocessor.transform(input_data)
    
    predicted_yield = model.predict(input_transformed)
    return predicted_yield

# Streamlit Interface
st.title("Crop Yield Prediction System")

Year = st.number_input("Year", min_value=1900, max_value=2100, value=1990)
average_rain_fall_mm_per_year = st.number_input("Average Rainfall (mm/year)", min_value=0.0, value=1485.0)
pesticides_tonnes = st.number_input("Pesticides (tonnes)", min_value=0.0, value=121.0)
avg_temp = st.number_input("Average Temperature (°C)", min_value=-10.0, max_value=50.0, value=16.37)
Area = st.selectbox("Area", df['Area'].unique())
Item = st.selectbox("Crop Type", df['Item'].unique())

if st.button("Predict Yield"):
    result = prediction(Year, average_rain_fall_mm_per_year, pesticides_tonnes, avg_temp, Area, Item)
    st.success(f"Predicted Yield: {result[0]:.2f} hg/ha")
