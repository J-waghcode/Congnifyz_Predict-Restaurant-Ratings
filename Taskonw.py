import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("Dataset .csv")

print(df.head())
print(df.shape)

drop_cols = [
    "Restaurant ID",
    "Restaurant Name",
    "Address",
    "Locality Verbose",
    "Rating color",
    "Rating text"
]

df = df.drop(columns=drop_cols, errors="ignore")

target = "Aggregate rating"

df = df.dropna(subset=[target])

X = df.drop(columns=[target])
y = df[target]

num_cols = X.select_dtypes(include=np.number).columns
cat_cols = X.select_dtypes(exclude=np.number).columns

preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), cat_cols)
])

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nTASK 1 RESULTS")
print("MAE :", round(mae, 4))
print("MSE :", round(mse, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))

result = pd.DataFrame({
    "Actual Rating": y_test.values,
    "Predicted Rating": np.round(y_pred, 2)
})

print("\nSample Predictions:")
print(result.head(10))

plt.figure(figsize=(8, 5))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.5
)

minimum = min(y_test.min(), y_pred.min())
maximum = max(y_test.max(), y_pred.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Actual Rating")
plt.ylabel("Predicted Rating")
plt.title("Actual vs Predicted Restaurant Ratings")
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 5))

plt.hist(
    y_test,
    bins=20,
    alpha=0.6,
    label="Actual Rating"
)

plt.hist(
    y_pred,
    bins=20,
    alpha=0.6,
    label="Predicted Rating"
)

plt.xlabel("Restaurant Rating")
plt.ylabel("Number of Restaurants")
plt.title("Actual vs Predicted Rating Distribution")
plt.legend()
plt.grid(True)
plt.show()

errors = y_test.values - y_pred

plt.figure(figsize=(8, 5))

plt.scatter(
    y_pred,
    errors,
    alpha=0.5
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.xlabel("Predicted Rating")
plt.ylabel("Prediction Error")
plt.title("Prediction Error Analysis")
plt.grid(True)
plt.show()

feature_names = pipeline.named_steps[
    "preprocessor"
].get_feature_names_out()

importances = pipeline.named_steps[
    "model"
].feature_importances_

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 15 Important Features:")
print(feature_importance.head(15))

top_features = feature_importance.head(15)

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"][::-1],
    top_features["Importance"][::-1]
)

plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("Top 15 Features Affecting Restaurant Ratings")
plt.grid(axis="x")
plt.show()
