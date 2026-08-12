
try:
    import streamlit as st  # type: ignore
except Exception:
    raise SystemExit("The 'streamlit' package is required to run this app. Install it with 'pip install streamlit' and rerun.")

from pathlib import Path
import pandas as pd  # type: ignore
import joblib  # type: ignore

# 1. Load the freshly generated .pkl file
try:
    model_path = Path(__file__).with_name('trained_housing_model.pkl')
    model = joblib.load(model_path)
except Exception:
    raise SystemExit("The trained model 'trained_housing_model.pkl' could not be loaded. Ensure the file exists in the app directory.")

# 2. Build the app interface
st.title("🏡 California Housing Predictor")
st.write("Enter the neighborhood details below to predict the median income.")

# 3. Create input boxes for the 7 features
st.sidebar.header("Neighborhood Features")
house_age = st.sidebar.number_input("House Age", value=25.0)
ave_rooms = st.sidebar.number_input("Average Rooms", value=5.0)
ave_bedrms = st.sidebar.number_input("Average Bedrooms", value=1.0)
population = st.sidebar.number_input("Population", value=1000.0)
ave_occup = st.sidebar.number_input("Average Occupancy", value=3.0)
latitude = st.sidebar.number_input("Latitude", value=35.0)
longitude = st.sidebar.number_input("Longitude", value=-120.0)

# 4. The Prediction Button
if st.button("Predict Median Income"):
    # Package the user's inputs into a DataFrame
    input_data = pd.DataFrame([[house_age, ave_rooms, ave_bedrms, population, ave_occup, latitude, longitude]], 
                              columns=['HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup', 'Latitude', 'Longitude'])
    
    # Make the prediction
    prediction = model.predict(input_data)[0]
    
    # Display the result
    st.success(f"Predicted Median Income: {prediction:.2f} (in tens of thousands of dollars)")