from sklearn.ensemble import RandomForestClassifier

x = [[97.6646],[76],[74],[12.0],[40],[50],[60],[80],[75.4],[75.5]]
y = ["very good","very good","good","very bad","bad","bad","good","very good","good","very good"]

model = RandomForestClassifier(n_estimators=100,random_state=46)
model.fit(x,y)

while True:
    q = float(input("Enter: "))

    p = model.predict([[q]])
    prob = model.predict_proba([[q]])
    prob = str(max(prob[0]) * 100) + "%"
    
    print(f"Result: {p[0]} | Acc: {prob}")
