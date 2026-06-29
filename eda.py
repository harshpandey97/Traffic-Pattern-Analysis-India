"""
Traffic Pattern Analysis — EDA & Visualizations
Generates all charts saved to output/
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os

os.makedirs("output", exist_ok=True)
df = pd.read_csv("data/raw/traffic_data.csv", parse_dates=["datetime"])

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
DARK  = "#0f1117"
PANEL = "#1a1d27"
WHITE = "#f0f0f0"

# ── Chart 1: Main Dashboard ───────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 12), facecolor=DARK)
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)
fig.suptitle("Traffic Pattern Analysis Dashboard — Jan–Jun 2024",
             fontsize=17, fontweight="bold", color=WHITE, y=0.97)

palette = ["#e74c3c","#3498db","#2ecc71","#f39c12","#9b59b6","#1abc9c","#e67e22"]

# 1a — Hourly avg volume
ax1 = fig.add_subplot(gs[0, 0])
ax1.set_facecolor(PANEL)
hourly = df.groupby("hour")["traffic_volume"].mean()
ax1.plot(hourly.index, hourly.values, color="#e74c3c", linewidth=2.5, marker="o", markersize=4)
ax1.fill_between(hourly.index, hourly.values, alpha=0.2, color="#e74c3c")
ax1.axvspan(7, 9,  alpha=0.15, color="yellow", label="AM Rush")
ax1.axvspan(17, 19, alpha=0.15, color="orange", label="PM Rush")
ax1.set_title("Avg Traffic Volume by Hour", color=WHITE, fontsize=11)
ax1.set_xlabel("Hour of Day", color="#aaa"); ax1.set_ylabel("Volume (vehicles)", color="#aaa")
ax1.tick_params(colors=WHITE); ax1.legend(fontsize=8, facecolor="#222", labelcolor=WHITE)
for sp in ax1.spines.values(): sp.set_color("#333")

# 1b — Day-of-week
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_facecolor(PANEL)
day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
dow = df.groupby("day_name")["traffic_volume"].mean().reindex(day_order)
colors_dow = ["#e74c3c"]*5 + ["#3498db"]*2
ax2.bar(range(7), dow.values, color=colors_dow, edgecolor="white", linewidth=0.4)
ax2.set_xticks(range(7))
ax2.set_xticklabels(["Mon","Tue","Wed","Thu","Fri","Sat","Sun"], color=WHITE, fontsize=9)
ax2.set_title("Avg Volume by Day of Week", color=WHITE, fontsize=11)
ax2.set_ylabel("Volume", color="#aaa"); ax2.tick_params(colors=WHITE)
for sp in ax2.spines.values(): sp.set_color("#333")

# 1c — Weather impact
ax3 = fig.add_subplot(gs[0, 2])
ax3.set_facecolor(PANEL)
weather_vol = df.groupby("weather")["traffic_volume"].mean().sort_values(ascending=False)
colors_w = ["#2ecc71","#3498db","#e74c3c","#f39c12","#9b59b6"][:len(weather_vol)]
ax3.bar(weather_vol.index, weather_vol.values, color=colors_w, edgecolor="white", linewidth=0.4)
ax3.set_title("Avg Volume by Weather", color=WHITE, fontsize=11)
ax3.set_ylabel("Volume", color="#aaa"); ax3.tick_params(colors=WHITE)
ax3.set_xticklabels(weather_vol.index, color=WHITE, fontsize=9)
for sp in ax3.spines.values(): sp.set_color("#333")

# 1d — Congestion heatmap (hour × day)
ax4 = fig.add_subplot(gs[1, 0:2])
ax4.set_facecolor(PANEL)
pivot = df.pivot_table(values="congestion_index", index="day_name", columns="hour", aggfunc="mean")
pivot = pivot.reindex(day_order)
sns.heatmap(pivot, ax=ax4, cmap="RdYlGn_r", linewidths=0,
            cbar_kws={"label": "Congestion Index", "shrink": 0.8})
ax4.set_title("Congestion Heatmap: Hour × Day of Week", color=WHITE, fontsize=11, pad=10)
ax4.set_xlabel("Hour of Day", color="#aaa"); ax4.set_ylabel("", color="#aaa")
ax4.tick_params(colors=WHITE, labelsize=8)
ax4.set_xticklabels(ax4.get_xticklabels(), color=WHITE, fontsize=7)
ax4.set_yticklabels(ax4.get_yticklabels(), color=WHITE, fontsize=9)

# 1e — Monthly trend
ax5 = fig.add_subplot(gs[1, 2])
ax5.set_facecolor(PANEL)
monthly = df.groupby("month")["traffic_volume"].mean()
month_names = ["Jan","Feb","Mar","Apr","May","Jun"]
ax5.plot(range(1,7), monthly.values, color="#9b59b6", linewidth=2.5, marker="s", markersize=7)
ax5.fill_between(range(1,7), monthly.values, alpha=0.2, color="#9b59b6")
ax5.set_xticks(range(1,7)); ax5.set_xticklabels(month_names, color=WHITE, fontsize=9)
ax5.set_title("Monthly Avg Traffic Trend", color=WHITE, fontsize=11)
ax5.set_ylabel("Volume", color="#aaa"); ax5.tick_params(colors=WHITE)
for sp in ax5.spines.values(): sp.set_color("#333")

plt.savefig("output/01_dashboard.png", dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close()
print("Chart 1 saved: output/01_dashboard.png")

# ── Chart 2: Speed vs Volume Scatter ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6), facecolor=DARK)
ax.set_facecolor(PANEL)
weather_colors = {"Clear":"#2ecc71","Cloudy":"#3498db","Rain":"#e74c3c",
                  "Snow":"#9b59b6","Storm":"#e67e22","Fog":"#f39c12"}
for weather, grp in df.groupby("weather"):
    ax.scatter(grp["traffic_volume"], grp["avg_speed_kmph"],
               alpha=0.3, s=8, color=weather_colors.get(weather,"#aaa"), label=weather)
ax.set_title("Traffic Volume vs Average Speed by Weather", color=WHITE, fontsize=13)
ax.set_xlabel("Traffic Volume (vehicles/hr)", color="#aaa")
ax.set_ylabel("Avg Speed (km/h)", color="#aaa")
ax.tick_params(colors=WHITE)
ax.legend(facecolor="#222", labelcolor=WHITE, markerscale=2)
for sp in ax.spines.values(): sp.set_color("#333")
plt.tight_layout()
plt.savefig("output/02_speed_volume_scatter.png", dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close()
print("Chart 2 saved: output/02_speed_volume_scatter.png")

# ── Chart 3: Weekly rolling average ──────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 5), facecolor=DARK)
ax.set_facecolor(PANEL)
daily = df.groupby(df["datetime"].dt.date)["traffic_volume"].mean()
rolling = daily.rolling(7).mean()
ax.plot(daily.index, daily.values, color="#3498db", alpha=0.4, linewidth=1, label="Daily Avg")
ax.plot(rolling.index, rolling.values, color="#e74c3c", linewidth=2.5, label="7-Day Rolling Avg")
ax.fill_between(rolling.index, rolling.values, alpha=0.1, color="#e74c3c")
ax.set_title("Daily Traffic Volume with 7-Day Rolling Average", color=WHITE, fontsize=13)
ax.set_xlabel("Date", color="#aaa"); ax.set_ylabel("Avg Volume", color="#aaa")
ax.tick_params(colors=WHITE)
ax.legend(facecolor="#222", labelcolor=WHITE)
for sp in ax.spines.values(): sp.set_color("#333")
plt.tight_layout()
plt.savefig("output/03_rolling_trend.png", dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close()
print("Chart 3 saved: output/03_rolling_trend.png")

# ── Chart 4: Congestion distribution by hour buckets ─────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor=DARK)
for ax in axes: ax.set_facecolor(PANEL)

df["time_bucket"] = pd.cut(df["hour"],
    bins=[-1,5,9,12,16,19,23],
    labels=["Night\n(0-5)","AM Rush\n(6-9)","Mid-Morning\n(10-12)",
            "Afternoon\n(13-16)","PM Rush\n(17-19)","Evening\n(20-23)"])

bucket_colors = ["#3498db","#e74c3c","#f39c12","#2ecc71","#e67e22","#9b59b6"]
bucket_vol = df.groupby("time_bucket", observed=True)["traffic_volume"].mean()
axes[0].bar(bucket_vol.index, bucket_vol.values, color=bucket_colors, edgecolor="white", linewidth=0.4)
axes[0].set_title("Avg Volume by Time Bucket", color=WHITE, fontsize=11)
axes[0].set_ylabel("Volume", color="#aaa"); axes[0].tick_params(colors=WHITE, labelsize=8)
for sp in axes[0].spines.values(): sp.set_color("#333")

# Congestion box by day
day_data = [df[df["day_name"]==d]["congestion_index"].values for d in day_order]
bp = axes[1].boxplot(day_data, patch_artist=True,
                     boxprops=dict(facecolor="#3498db", alpha=0.6),
                     medianprops=dict(color="#e74c3c", linewidth=2),
                     whiskerprops=dict(color="#aaa"),
                     capprops=dict(color="#aaa"),
                     flierprops=dict(markerfacecolor="#e74c3c", markersize=3, alpha=0.4))
axes[1].set_xticklabels(["Mon","Tue","Wed","Thu","Fri","Sat","Sun"], color=WHITE, fontsize=9)
axes[1].set_title("Congestion Index Distribution by Day", color=WHITE, fontsize=11)
axes[1].set_ylabel("Congestion Index", color="#aaa"); axes[1].tick_params(colors=WHITE)
for sp in axes[1].spines.values(): sp.set_color("#333")

plt.tight_layout()
plt.savefig("output/04_congestion_analysis.png", dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close()
print("Chart 4 saved: output/04_congestion_analysis.png")

print("\nAll EDA charts generated in output/")
