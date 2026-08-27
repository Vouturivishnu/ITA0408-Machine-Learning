import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error

X = np.array([[1], [2], [3], [4], [5]])
y = np.array([1, 4, 9, 16, 25])

# Linear Regression
linear = LinearRegression()
linear.fit(X, y)

linear_pred = linear.predict(X)

# Polynomial Regression
poly = PolynomialFeatures(degree=2)

X_poly = poly.fit_transform(X)

polynomial = LinearRegression()
polynomial.fit(X_poly, y)

poly_pred = polynomial.predict(X_poly)

print("Linear MSE:",
      mean_squared_error(y, linear_pred))

print("Polynomial MSE:",
      mean_squared_error(y, poly_pred))
