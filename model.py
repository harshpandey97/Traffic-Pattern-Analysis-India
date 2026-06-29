"""
Traffic Volume Prediction — ML Model Comparison
Models: Linear Regression, Random Forest, XGBoost
Metrics: RMSE, MAE, R²
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
import warnings, os
warnings.filterwarnings("ignore")

os.makedirs("output", exist_ok=True)
DARK, PANEL, WHITE = "#0f1117", "#1a1d27", "#f0f0f0"

# ── Load & Feature Engineer ───────────────────────────────────────────────────
df = pd.read_csv("data/raw/traffic_data.csv", parse_dates=["datetime"])

le = LabelEncoder()
df["weather_enc"] = le.fit_transform(df["weather"])

features = ["hour","day_of_week","month","is_weekend","is_holiday",
            "temperature_c","weather_enc"]
target = "traffic_volume"

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ── Train Models ─────────────────────────────────────────────────────────────
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest":     RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
}

results = {}
predictions = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)
    results[name] = {"RMSE": round(rmse,1), "MAE": round(mae,1), "R²": round(r2,4)}
    predictions[name] = y_pred
    print(f"{name:22s} | RMSE: {rmse:7.1f} | MAE: {mae:7.1f} | R²: {r2:.4f}")

results_df = pd.DataFrame(results).T
results_df.to_csv("data/processed/model_results.csv")
print("\nModel results saved.")

# ── Feature Importance (Random Forest) ───────────────────────────────────────
rf_model = models["Random Forest"]
fi = pd.Series(rf_model.feature_importances_, index=features).sort_values(ascending=True)

# ── Visualization ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(17, 11), facecolor=DARK)
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)
fig.suptitle("Traffic Volume Prediction — ML Model Comparison", 
             fontsize=15, color=WHITE, fontweight="bold", y=0.97)

palette = ["#e74c3c","#2ecc71","#3498db"]

# Plot 1: RMSE comparison
ax1 = fig.add_subplot(gs[0, 0])
ax1.set_facecolor(PANEL)
model_names = list(results.keys())
rmse_vals   = [results[m]["RMSE"] for m in model_names]
bars = ax1.bar(model_names, rmse_vals, color=palette, edgecolor="white", linewidth=0.4)
ax1.set_title("RMSE (Lower = Better)", color=WHITE, fontsize=11)
ax1.set_ylabel("RMSE", color="#aaa"); ax1.tick_params(colors=WHITE, labelsize=8)
ax1.set_xticklabels(model_names, color=WHITE, fontsize=7.5, rotation=10)
for bar, v in zip(bars, rmse_vals):
    ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5, str(v),
             ha="center", color=WHITE, fontsize=9, fontweight="bold")
for sp in ax1.spines.values(): sp.set_color("#333")

# Plot 2: R² comparison
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_facecolor(PANEL)
r2_vals = [results[m]["R²"] for m in model_names]
bars2 = ax2.bar(model_names, r2_vals, color=palette, edgecolor="white", linewidth=0.4)
ax2.set_title("R² Score (Higher = Better)", color=WHITE, fontsize=11)
ax2.set_ylabel("R²", color="#aaa"); ax2.tick_params(colors=WHITE, labelsize=8)
ax2.set_xticklabels(model_names, color=WHITE, fontsize=7.5, rotation=10)
ax2.set_ylim(0, 1.05)
for bar, v in zip(bars2, r2_vals):
    ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01, str(v),
             ha="center", color=WHITE, fontsize=9, fontweight="bold")
for sp in ax2.spines.values(): sp.set_color("#333")

# Plot 3: Feature Importance
ax3 = fig.add_subplot(gs[0, 2])
ax3.set_facecolor(PANEL)
feat_labels = {"hour":"Hour","day_of_week":"Day of Week","month":"Month",
               "is_weekend":"Is Weekend","is_holiday":"Is Holiday",
               "temperature_c":"Temperature","weather_enc":"Weather"}
fi.index = [feat_labels.get(i,i) for i in fi.index]
colors_fi = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(fi)))
ax3.barh(fi.index, fi.values, color=colors_fi, edgecolor="white", linewidth=0.3)
ax3.set_title("Feature Importance (Random Forest)", color=WHITE, fontsize=11)
ax3.set_xlabel("Importance", color="#aaa"); ax3.tick_params(colors=WHITE, labelsize=9)
for sp in ax3.spines.values(): sp.set_color("#333")

# Plot 4: Actual vs Predicted (best model = RF)
ax4 = fig.add_subplot(gs[1, 0:2])
ax4.set_facecolor(PANEL)
sample = 200
idx = np.arange(sample)
ax4.plot(idx, y_test.values[:sample], color="#3498db", linewidth=1.5, label="Actual", alpha=0.8)
ax4.plot(idx, predictions["Random Forest"][:sample], color="#e74c3c",
         linewidth=1.5, label="Random Forest Predicted", alpha=0.8, linestyle="--")
ax4.set_title("Actual vs Predicted — Random Forest (first 200 test samples)", color=WHITE, fontsize=11)
ax4.set_xlabel("Sample Index", color="#aaa"); ax4.set_ylabel("Traffic Volume", color="#aaa")
ax4.tick_params(colors=WHITE)
ax4.legend(facecolor="#222", labelcolor=WHITE)
for sp in ax4.spines.values(): sp.set_color("#333")

# Plot 5: Residuals
ax5 = fig.add_subplot(gs[1, 2])
ax5.set_facecolor(PANEL)
residuals = y_test.values - predictions["Random Forest"]
ax5.hist(residuals, bins=40, color="#9b59b6", edgecolor="white", linewidth=0.3, alpha=0.85)
ax5.axvline(0, color="#e74c3c", linewidth=2, linestyle="--")
ax5.set_title("Residual Distribution (RF)", color=WHITE, fontsize=11)
ax5.set_xlabel("Residual (Actual − Predicted)", color="#aaa")
ax5.set_ylabel("Count", color="#aaa"); ax5.tick_params(colors=WHITE)
for sp in ax5.spines.values(): sp.set_color("#333")

plt.savefig("output/05_model_comparison.png", dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close()
print("Chart saved: output/05_model_comparison.png")
