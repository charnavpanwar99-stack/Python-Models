import pandas
from sklearn.ensemble import RandomForestClassifier

plants_data = pandas.read_csv("plant_health_data.csv")

x = plants_data.drop(columns=["Timestamp","Plant_ID","Plant_Health_Status"])
y = plants_data["Plant_Health_Status"]

test_data = pandas.DataFrame([
    {
        "Soil_Moisture": 28.1948273619042,
        "Ambient_Temperature": 27.6104928174629,
        "Soil_Temperature": 22.1849302847561,
        "Humidity": 65.8920147382915,
        "Light_Intensity": 568.419283746502,
        "Soil_pH": 6.7182936475821,
        "Nitrogen_Level": 38.9102837465192,
        "Phosphorus_Level": 11.6029384756104,
        "Potassium_Level": 19.1048273645198,
        "Chlorophyll_Content": 41.2958473629104,
        "Electrochemical_Signal": 0.112948573629184,
    },
    {
        "Soil_Moisture": 16.0482736194852,
        "Ambient_Temperature": 29.8192837465019,
        "Soil_Temperature": 17.5920183746512,
        "Humidity": 66.4102938475619,
        "Light_Intensity": 230.918273645192,
        "Soil_pH": 7.2849301827364,
        "Nitrogen_Level": 15.4920183746529,
        "Phosphorus_Level": 39.1048273645182,
        "Potassium_Level": 30.8920183746519,
        "Chlorophyll_Content": 38.1948273645109,
        "Electrochemical_Signal": 0.884920183746512,
    },
    {
        "Soil_Moisture": 24.8192038475619,
        "Ambient_Temperature": 28.4102938475612,
        "Soil_Temperature": 20.1948273645192,
        "Humidity": 64.9182736451029,
        "Light_Intensity": 410.293847561928,
        "Soil_pH": 6.9482736451928,
        "Nitrogen_Level": 27.6192837465019,
        "Phosphorus_Level": 25.1948273645192,
        "Potassium_Level": 24.8192038475619,
        "Chlorophyll_Content": 39.9182736451029,
        "Electrochemical_Signal": 0.492018374651209,
    },
])

model = RandomForestClassifier(n_estimators=100,random_state=46)
model.fit(x,y)

Prediction = model.predict(test_data)

for item,value in enumerate(Prediction):
    confidence = model.predict_proba(test_data)[item]
    confidence = str(max(confidence) * 100) + "%"
    print(f"Prediction: {Prediction[0]} | Confidence: {confidence}")
