import pandas
from sklearn.ensemble import RandomForestClassifier

plants_data = pandas.read_csv("plant_health_data.csv")

x = plants_data.drop(columns=["Timestamp","Plant_ID","Plant_Health_Status"])
y = plants_data["Plant_Health_Status"]

test_data = pandas.DataFrame([

    {
        "Soil_Moisture": 21.8492038475619,
        "Ambient_Temperature": 26.8940128374615,
        "Soil_Temperature": 24.1092837465192,
        "Humidity": 47.1294857362918,
        "Light_Intensity": 568.419283746502,
        "Soil_pH": 5.81294857362918,
        "Nitrogen_Level": 19.0482736194852,
        "Phosphorus_Level": 46.1948273645192,
        "Potassium_Level": 12.1048273645182,
        "Chlorophyll_Content": 35.6192837465019,
        "Electrochemical_Signal": 0.712948573629184,
    },

    {
        "Soil_Moisture": 18.4102938475612,
        "Ambient_Temperature": 24.9182736451029,
        "Soil_Temperature": 17.6192837465019,
        "Humidity": 58.3102938475619,
        "Light_Intensity": 414.293847561928,
        "Soil_pH": 6.6482736194852,
        "Nitrogen_Level": 47.1948273645192,
        "Phosphorus_Level": 25.6192837465019,
        "Potassium_Level": 18.9102837465192,
        "Chlorophyll_Content": 46.4102938475612,
        "Electrochemical_Signal": 0.489203847561928,
    },

    {
        "Soil_Moisture": 32.1948273645192,
        "Ambient_Temperature": 28.0482736194852,
        "Soil_Temperature": 15.4920183746529,
        "Humidity": 52.1048273645182,
        "Light_Intensity": 648.918273645102,
        "Soil_pH": 7.3102938475619,
        "Nitrogen_Level": 31.6192837465019,
        "Phosphorus_Level": 22.7192837465102,
        "Potassium_Level": 11.8192837465019,
        "Chlorophyll_Content": 29.4102938475612,
        "Electrochemical_Signal": 1.684920183746512,
    },

    {
        "Soil_Moisture": 29.1048273645182,
        "Ambient_Temperature": 27.6192837465019,
        "Soil_Temperature": 23.4102938475612,
        "Humidity": 49.9182736451029,
        "Light_Intensity": 859.482736190421,
        "Soil_pH": 6.5920183746529,
        "Nitrogen_Level": 47.3102938475619,
        "Phosphorus_Level": 35.1948273645192,
        "Potassium_Level": 17.4920183746529,
        "Chlorophyll_Content": 22.0482736194852,
        "Electrochemical_Signal": 1.384920183746512,
    },
])

model = RandomForestClassifier(n_estimators=100,random_state=46)
model.fit(x,y)

Prediction = model.predict(test_data)

for item,value in enumerate(Prediction):
    confidence = model.predict_proba(test_data)[item]
    confidence = str(max(confidence) * 100) + "%"
    print(f"Prediction: {Prediction[item]} | Confidence: {confidence}")

''' 
Prediction must be: Prediction: Moderate Stress
                    Prediction: High Stress
                    Prediction: Healthy
                    Prediction: Moderate Stress
'''
