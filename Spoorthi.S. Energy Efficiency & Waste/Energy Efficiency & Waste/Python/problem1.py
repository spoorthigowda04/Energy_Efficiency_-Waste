import pandas as pd
import numpy as np
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.metrics import mean_squared_error

# 1. LOAD DATA
df = pd.read_csv("C:\Users\Spoorthi\OneDrive\Desktop\ENERGY EFFICIENCY & WASTE.csv")

# 2. PREPROCESSING

# Convert Timestamp
df["Timestamp"] = pd.to_datetime(df["Timestamp"], dayfirst=True)

# Extract Month
df["Month"] = df["Timestamp"].dt.month

# Drop Timestamp
df = df.drop(columns=["Timestamp"])

# Encode ONLY Plant (❌ remove MachineID to avoid leakage)
df = pd.get_dummies(df, columns=["Plant"], drop_first=True)

# 3. FEATURE ENGINEERING

df["Temp_Vibration"] = df["Temperature"] * df["Vibration"]
df["EnergyPerUnit"] = df["EnergyConsumption"] / df["ProductionUnits"]

# 4. SPLIT DATA

X = df.drop("EnergyConsumption", axis=1)
y = df["EnergyConsumption"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. MODELS

# Linear Regression
model1 = LinearRegression()
model1.fit(X_train, y_train)

# Random Forest (tuned)
model2 = RandomForestRegressor(
    n_estimators=300,
    max_depth=15,
    min_samples_split=3,
    random_state=42
)
model2.fit(X_train, y_train)

# 6. PREDICTIONS

pred1 = model1.predict(X_test)
pred2 = model2.predict(X_test)

# 7. RMSE CALCULATION

rmse1 = np.sqrt(mean_squared_error(y_test, pred1))
rmse2 = np.sqrt(mean_squared_error(y_test, pred2))

print("Linear Regression RMSE:", rmse1)
print("Random Forest RMSE:", rmse2)

# 8. GRAPH (MODEL COMPARISON)

models = ["Linear Regression", "Random Forest"]
rmse_values = [rmse1, rmse2]

plt.figure(figsize=(6,4))
bars = plt.bar(models, rmse_values)

# Add values on top
for i, v in enumerate(rmse_values):
    plt.text(i, v + 0.5, str(round(v,2)), ha='center')

plt.title("Model Comparison (RMSE)")
plt.ylabel("RMSE")
plt.xlabel("Models")

plt.show()

# 9. ACTUAL vs PREDICTED GRAPH

plt.scatter(y_test, pred1)
plt.xlabel("Actual Energy")
plt.ylabel("Predicted Energy")
plt.title("Linear Regression: Actual vs Predicted")
plt.show()

# 10. ANOMALY DETECTION

# Select important features
features = ["Temperature", "Vibration", "Pressure", "EnergyConsumption"]
X_anomaly = df[features]

# Isolation Forest
iso = IsolationForest(contamination=0.01, random_state=42)

iso.fit(X_anomaly)
df["Anomaly"] = iso.predict(X_anomaly)

# Extract anomalies
anomalies = df[df["Anomaly"] == -1]

print("Number of anomalies:", len(anomalies))

# 11. ANOMALY VISUALIZATION

plt.scatter(df["ProductionUnits"], df["EnergyConsumption"], c=df["Anomaly"])
plt.xlabel("Production Units")
plt.ylabel("Energy Consumption")
plt.title("Anomaly Detection")
plt.show()
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("C:\\Users\\Spoorthi\\OneDrive\\Desktop\\ENERGY EFFICIENCY & WASTE.csv")

FEATURES = ["ProductionUnits", "Temperature", "Pressure", "Vibration", "Plant", "MachineID"]
TARGET   = "EnergyConsumption"

data = df[FEATURES + [TARGET]].copy()

# Encode categorical columns
le_plant = LabelEncoder()
data["Plant"]     = le_plant.fit_transform(data["Plant"])
data["MachineID"] = data["MachineID"].astype(int)

X = data[FEATURES]
y = data[TARGET]

# Train / test split (80 / 20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale for Linear Regression
scaler  = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

models = {
    "Linear Regression":    LinearRegression(),
    "Random Forest":        RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    "Gradient Boosting":    GradientBoostingRegressor(n_estimators=200, learning_rate=0.1,
     max_depth=4, random_state=42),
}

results = {}

for name, model in models.items():
    # Use scaled data only for Linear Regression
    Xtr = X_train_sc if name == "Linear Regression" else X_train
    Xte = X_test_sc  if name == "Linear Regression" else X_test

    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)

    # 5-fold CV RMSE
    cv_scores = cross_val_score(model, Xtr, y_train,
                                scoring="neg_root_mean_squared_error", cv=5)
    cv_rmse = -cv_scores.mean()

    results[name] = {
        "model":   model,
        "y_pred":  y_pred,
        "RMSE":    rmse,
        "R2":      r2,
        "CV_RMSE": cv_rmse,
    }


print("=" * 58)
print(f"{'Model':<22}  {'Test RMSE':>10}  {'CV RMSE':>10}  {'R²':>6}")
print("=" * 58)
for name, r in results.items():
    print(f"{name:<22}  {r['RMSE']:>10.4f}  {r['CV_RMSE']:>10.4f}  {r['R2']:>6.4f}")
print("=" * 58)

best = min(results, key=lambda k: results[k]["RMSE"])
print(f"\nBest model by Test RMSE: {best}  (RMSE = {results[best]['RMSE']:.4f})")


rf_model   = results["Random Forest"]["model"]
importances = pd.Series(rf_model.feature_importances_, index=FEATURES).sort_values(ascending=True)

fig = plt.figure(figsize=(18, 12))
fig.suptitle("Energy Consumption Regression — Model Comparison", fontsize=16, fontweight="bold")
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

COLORS = ["#4C72B0", "#55A868", "#C44E52"]
names  = list(results.keys())


ax0 = fig.add_subplot(gs[0, 0])
rmse_vals = [results[n]["RMSE"] for n in names]
bars = ax0.bar(names, rmse_vals, color=COLORS, edgecolor="white", width=0.5)
ax0.set_title("Test RMSE by Model", fontweight="bold")
ax0.set_ylabel("RMSE")
ax0.set_xticks(range(len(names)))
ax0.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
for bar, val in zip(bars, rmse_vals):
    ax0.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f"{val:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")


ax1 = fig.add_subplot(gs[0, 1])
r2_vals = [results[n]["R2"] for n in names]
bars2 = ax1.bar(names, r2_vals, color=COLORS, edgecolor="white", width=0.5)
ax1.set_title("R² Score by Model", fontweight="bold")
ax1.set_ylabel("R²")
ax1.set_ylim(0, 1.05)
ax1.set_xticks(range(len(names)))
ax1.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
for bar, val in zip(bars2, r2_vals):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f"{val:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

ax2 = fig.add_subplot(gs[0, 2])
importances.plot(kind="barh", ax=ax2, color="#55A868", edgecolor="white")
ax2.set_title("Feature Importance\n(Random Forest)", fontweight="bold")
ax2.set_xlabel("Importance")

# ── (D–F) Actual vs Predicted scatter for each model ─────
sample_n = min(500, len(y_test))
idx = np.random.choice(len(y_test), sample_n, replace=False)
y_test_arr = np.array(y_test)

for col_i, (name, color) in enumerate(zip(names, COLORS)):
    ax = fig.add_subplot(gs[1, col_i])
    y_pred_arr = results[name]["y_pred"]
    ax.scatter(y_test_arr[idx], y_pred_arr[idx],
               alpha=0.35, s=12, color=color, linewidths=0)
    mn = min(y_test_arr.min(), y_pred_arr.min())
    mx = max(y_test_arr.max(), y_pred_arr.max())
    ax.plot([mn, mx], [mn, mx], "k--", lw=1.2, label="Perfect fit")
    ax.set_title(f"{name}\nRMSE={results[name]['RMSE']:.2f}  R²={results[name]['R2']:.3f}",
                 fontweight="bold", fontsize=9)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.legend(fontsize=7)

plt.savefig("/mnt/user-data/outputs/energy_regression_results.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n Plot saved → energy_regression_results.png")