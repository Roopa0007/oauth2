import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

data = {'Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9],
        'Marks': [20, 25, 35, 40, 50, 60, 65, 75, 85]}
df = pd.DataFrame(data)

X = df[['Hours']]
y = df['Marks']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Predicted Marks:", y_pred)

plt.scatter(X, y, color='blue')
plt.plot(X, model.predict(X), color='red')
plt.xlabel('Hours Studied')
plt.ylabel('Marks')
plt.title('Hours vs Marks Regression Line')
plt.show()
