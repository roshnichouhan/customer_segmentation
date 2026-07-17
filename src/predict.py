import joblib

model = joblib.load("models/kmeans.pkl")

income = float(input("Income: "))

score = float(input("Spending Score: "))

cluster = model.predict([[income, score]])

print("Cluster =", cluster[0])