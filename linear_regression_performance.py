import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

np.random.seed(42)

rows = 150

data = {
    "StudyHours": np.random.randint(1, 10, rows),
    "Attendance": np.random.randint(60, 100, rows),
    "AssignmentScore": np.random.randint(40, 100, rows),
}

df = pd.DataFrame(data)

df["Performance"] = (
    2 * df["StudyHours"]
    + 0.3 * df["Attendance"]
    + 0.4 * df["AssignmentScore"]
    + np.random.randint(-5, 5, rows)
)

df.to_csv("student_performance.csv", index=False)

data = pd.read_csv("student_performance.csv")

X = data[["StudyHours", "Attendance", "AssignmentScore"]]
y = data["Performance"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Squared Error (MSE):", mse)
print("R2 Score:", r2)

plt.scatter(y_test, y_pred)

min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())

plt.plot([min_val, max_val], [min_val, max_val])

plt.xlabel("Actual Performance")
plt.ylabel("Predicted Performance")
plt.title("Actual vs Predicted Student Performance")
plt.show()

