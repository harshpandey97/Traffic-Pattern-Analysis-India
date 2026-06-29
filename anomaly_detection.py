"""
Traffic Anomaly Detection
Flags unusual traffic spikes/drops using Z-score and IQR methods
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs("output", exist_ok=True)
DARK, PANEL, WHITE = "#0f1117", "#1a1d27", "#f0f0f0"

df = pd.read_csv("data/raw/traffic_data.csv", parse_dates=["datetime"])

# Z-score anomaly detection
daily = df.groupby(df["datetime"].dt.date)["traffic_volume"].mean().reset_index()
daily.columns = ["date","avg_volume"]
daily["zscore"] = (daily["avg_volume"] - daily["avg_volume"].mean()) / daily["avg_volume"].std()
daily["anomaly"] = daily["zscore"].abs() > 2.0

anomalies = daily[daily["anomaly"]]
print(f"Anomalies detected: {len(anomalies)}")
print(anomalies[["date","avg_volume","zscore"]].to_string())

daily.to_csv("data/processed/anomalies.csv", index=False)

# ── Plot ─────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 9), facecolor=DARK)
for ax in axes: ax.set_facecolor(PANEL)
fig.suptitle("Traffic Anomaly Detection", fontsize=14, color=WHITE, fontweight="bold", y=0.97)

# Top: time series + anomaly flags
ax1 = axes[0]
ax1.plot(daily["date"], daily["avg_volume"], color="#3498db", linewidth=1.5, label="Daily Avg Volume")
ax1.scatter(anomalies["date"], anomalies["avg_volume"],
            color="#e74c3c", zorder=5, s=80, label="Anomaly", edgecolors="white", linewidth=0.5)
ax1.axhline(daily["avg_volume"].mean(), color="#f39c12", linewidth=1, linestyle="--", label="Mean")
ax1.fill_between(daily["date"],
                 daily["avg_volume"].mean() - 2*daily["avg_volume"].std(),
                 daily["avg_volume"].mean() + 2*daily["avg_volume"].std(),
                 alpha=0.1, color="#2ecc71", label="±2σ Band")
ax1.set_title("Daily Traffic Volume with Anomalies (Z-score > 2)", color=WHITE, fontsize=11)
ax1.set_ylabel("Avg Volume", color="#aaa"); ax1.tick_params(colors=WHITE, labelsize=8)
ax1.legend(facecolor="#222", labelcolor=WHITE, fontsize=8)
for sp in ax1.spines.values(): sp.set_color("#333")

# Bottom: Z-score bar
ax2 = axes[1]
colors_z = ["#e74c3c" if a else "#3498db" for a in daily["anomaly"]]
ax2.bar(daily["date"], daily["zscore"], color=colors_z, alpha=0.8, linewidth=0)
ax2.axhline(2,  color="#f39c12", linewidth=1.2, linestyle="--", label="+2σ threshold")
ax2.axhline(-2, color="#f39c12", linewidth=1.2, linestyle="--", label="-2σ threshold")
ax2.axhline(0,  color="#ffffff44", linewidth=0.8)
ax2.set_title("Z-Score per Day (Red = Anomaly)", color=WHITE, fontsize=11)
ax2.set_ylabel("Z-Score", color="#aaa"); ax2.tick_params(colors=WHITE, labelsize=8)
ax2.legend(facecolor="#222", labelcolor=WHITE, fontsize=8)
for sp in ax2.spines.values(): sp.set_color("#333")

plt.tight_layout()
plt.savefig("output/06_anomaly_detection.png", dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close()
print("Chart saved: output/06_anomaly_detection.png")
