import pandas
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

data = pandas.read_csv("supply_chain_order_fulfillment_delay_risk.csv")
Result = []
output = []

data["order_priority"] = data["order_priority"].map({"Low":4,"High":2,"Medium":3})

x = data.drop(columns=["order_id","order_date","order_priority","delayed"])
y = data[["order_priority","delayed"]]

test_data = pandas.DataFrame({
    "supplier_reliability_score": [0.85, 0.58, 0.94, 1.0, 0.83],
    "warehouse_inventory_level": [2150, 920, 4120, 66, 2492],
    "order_quantity": [120, 480, 75, 339, 22],
    "shipping_distance_km": [450.0, 1920.5, 85.4, 834.6, 147.1],
    "shipping_method": ["Air", "Sea", "Road", "Road", "Air"],
    "weather_condition": ["Clear", "Storm", "Rain", "Fog", "Clear"],
    "processing_time_hours": [12.4, 68.0, 8.5, 60.9, 23.8],
})

cols = x.select_dtypes(["object","string"]).columns
pro = ColumnTransformer(transformers=[("step1",OneHotEncoder(handle_unknown="ignore"),cols)],remainder="passthrough")
X = pro.fit_transform(x)
Test_data = pro.transform(test_data)

model = RandomForestClassifier(n_estimators=100,random_state=46)
model.fit(X,y)

prediction = model.predict(Test_data)
confidence = model.predict_proba(Test_data)[0]

result = prediction.ravel()
Map = {4:"Low",2:"High",3:"Medium"}
for num,item in enumerate(result):
    num += 3
    item = int(item)
    if 2 % num != 0:
        value = Map.get(item,item)
        Result.append(value)
    else:
        Result.append(item)
for Num in range(0,len(Result),2):
    values = Result[Num:Num+2]
    output.append(values)

print(output)
print(prediction)

for ind,val in enumerate(output):
    Confidence = str(max(confidence[ind]) * 100) + "%"
    print(f"order_priority: {val[0]} | delayed: {val[1]} | Confidence: {Confidence}")

'''
Answers:
order_priority: Medium | delayed: 0 
order_priority: Medium | delayed: 0 
order_priority: High | delayed: 0 
order_priority: Low | delayed: 1 
order_priority: Medium | delayed: 1 
'''