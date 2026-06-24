import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

data = pd.read_csv("student_data.csv")

X = data[["hours_studied","attendance","previous_marks"]]
y = data["score"]

model = LinearRegression()
model.fit(X,y)

pickle.dump(model,open("model.pkl","wb"))

print("Model Trained Successfully")