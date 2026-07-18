# Q1. Setup and Libraries
# Streamlit is used to create an interactive web application
import streamlit as st
# Pandas is used for data handling and DataFrame creation
import pandas as pd
# Joblib is used to load the saved Machine Learning model
import joblib


# Q2. Loading Model and Preprocessing Objects
model = joblib.load("LR_model.pkl")
scaler = joblib.load("scaler.pkl")
encoded_columns = joblib.load("columns.pkl")


# Q3. Page Configuration
st.set_page_config(
    page_title="House Price Predictor",
    layout="centered"
)

# Q4. Title and Description
st.title(" House Price Predictor")
st.write("Enter the house details below to predict its selling price.")


# Q5. Numerical Input Fields
# Input for house area
area = st.number_input(
    "Area",
    min_value=100,
    max_value=10000,
    value=1000
)
# Input for number of bedrooms
bedrooms = st.number_input(
    "Bedrooms",
    min_value=1,
    max_value=10,
    value=3
)
# Input for number of bathrooms
bathrooms = st.number_input(
    "Bathrooms",
    min_value=1,
    max_value=10,
    value=2
)
# Input for number of stories
stories = st.number_input(
    "Stories",
    min_value=1,
    max_value=10,
    value=2
)


# Q6. Categorical Input Fields
# Dropdown for main road availability
mainroad = st.selectbox(
    "Main Road",
    ["yes", "no"])

# Dropdown for guest room availability
guestroom = st.selectbox(
    "Guest Room",
    ["yes", "no"])

# Dropdown for basement availability
basement = st.selectbox(
    "Basement",
    ["yes", "no"])

# Dropdown for hot water heating
hotwaterheating = st.selectbox(
    "Hot Water Heating",
    ["yes", "no"])

# Dropdown for air conditioning
airconditioning = st.selectbox(
    "Air Conditioning",
    ["yes", "no"])

# Dropdown for preferred area
prefarea = st.selectbox(
    "Preferred Area",
    ["yes", "no"])

# Dropdown for furnishing status
furnishingstatus = st.selectbox(
    "Furnishing Status",
    ["furnished", "semi-furnished", "unfurnished"]
)


# Q7. Text Input and Predict Button

car_model = st.text_input(
    "Enter Location")
predict_button = st.button(
    "Predict Price"
)


# Q8. Prepare User Input for Prediction
if predict_button:
    # Create DataFrame from user inputs
    input_data = pd.DataFrame({
        "area": [area],
        "bedrooms": [bedrooms],
        "bathrooms": [bathrooms],
        "stories": [stories],
        "mainroad": [mainroad],
        "guestroom": [guestroom],
        "basement": [basement],
        "hotwaterheating": [hotwaterheating],
        "airconditioning": [airconditioning],
        "prefarea": [prefarea],
        "furnishingstatus": [furnishingstatus]
    })

    # Apply One-Hot Encoding
    input_data = pd.get_dummies(input_data)
    input_data = input_data.reindex(
        columns=encoded_columns,
        fill_value=0
    )


# Q9. Scaling and Prediction
input_scaled = scaler.transform(input_data)
prediction = model.predict(input_scaled)



# Q9 AND Q10. COMPLETE PREDICTION APP
if predict_button:
    try:
        st.metric(
            "Predicted House Price",
            f"₹ {prediction[0]:,.2f}")
        st.info(
            "Price predicted using a trained Linear Regression model.")
    except Exception as error:
        st.error(
            "An error occurred while predicting the house price.")
        st.write("Error Details:", error)

        