# 🚦 Traffic Pattern Analysis Engine

> An end-to-end data analysis project covering EDA, ML prediction, and anomaly detection on urban traffic data.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-2.x-green)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-orange)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7+-red)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📌 Project Overview

This project analyzes urban traffic patterns using hourly data across 6 months (Jan–Jun 2024). It answers key questions:

- 🕐 **When** is traffic highest? (rush hours, weekdays vs weekends)
- 🌧️ **What** factors drive congestion? (weather, temperature, holidays)
- 🤖 **Can we predict** future traffic volume using ML?
- 🚨 **How** do we detect anomalous traffic events automatically?

---

## 📊 Visualizations

### 1️⃣ Main Analysis Dashboard
![Dashboard](output/01_dashboard.png)
> Hourly patterns, weekday vs weekend volume, weather impact, congestion heatmap, and monthly trends — all in one view.

---

### 2️⃣ Speed vs Volume by Weather Condition
![Speed Volume Scatter](output/02_speed_volume_scatter.png)
> As traffic volume increases, average speed drops. Storm and snow conditions show the most disruption.

---

### 3️⃣ Daily Traffic with 7-Day Rolling Average
![Rolling Trend](output/03_rolling_trend.png)
> Smoothed trend line reveals seasonal patterns and week-over-week consistency.

---

### 4️⃣ Congestion Analysis by Time & Day
![Congestion Analysis](output/04_congestion_analysis.png)
> Left: Average volume by time bucket (AM rush, PM rush, night). Right: Congestion distribution per weekday.

---

### 5️⃣ ML Model Comparison
![Model Comparison](output/05_model_comparison.png)
> Random Forest and Gradient Boosting both achieve R²=0.97. Feature importance shows hour and day_of_week as top drivers.

---

### 6️⃣ Anomaly Detection
![Anomaly Detection](output/06_anomaly_detection.png)
> Z-score method flags 2 anomalous days — both linked to holidays causing unusual volume drops.

---

## 📁 Project Structure

```
traffic-pattern-analysis/
│
├── data/
│   ├── raw/
│   │   ├── traffic_data.csv        # Main dataset (4345 hourly records)
│   │   └── generate_data.py        # Dataset generation script
│   └── processed/
│       ├── model_results.csv       # ML model comparison metrics
│       └── anomalies.csv           # Detected anomaly dates
│
├── src/
│   ├── eda.py                      # Exploratory Data Analysis + Charts 1–4
│   ├── model.py                    # ML Training + Evaluation (Chart 5)
│   └── anomaly_detection.py        # Z-score anomaly detection (Chart 6)
│
├── output/
│   ├── 01_dashboard.png
│   ├── 02_speed_volume_scatter.png
│   ├── 03_rolling_trend.png
│   ├── 04_congestion_analysis.png
│   ├── 05_model_comparison.png
│   └── 06_anomaly_detection.png
│
├── requirements.txt
└── README.md
```

---

## 📊 Dataset Features

| Column | Description |
|--------|-------------|
| `datetime` | Hourly timestamp (Jan–Jun 2024) |
| `traffic_volume` | Vehicles per hour |
| `avg_speed_kmph` | Average vehicle speed |
| `congestion_index` | 0.0 (free flow) → 1.0 (gridlock) |
| `weather` | Clear / Cloudy / Rain / Snow / Storm / Fog |
| `temperature_c` | Ambient temperature (°C) |
| `is_holiday` | Binary holiday flag |
| `hour` | Hour of day (0–23) |
| `day_of_week` | 0=Monday … 6=Sunday |
| `is_weekend` | Binary weekend flag |

---

## 🔍 Key Findings

### 🕐 Traffic Patterns
- **Peak hours**: 7–9 AM and 5–7 PM (up to 2× baseline volume)
- **Weekdays** are ~35% busier than weekends on average
- **PM rush** is consistently higher than AM rush

### 🌧️ Weather Impact
- **Storm conditions** reduce traffic volume by ~45%
- **Snow** causes ~30% volume drop + significant speed reduction
- **Clear weather** has the highest throughput

### 🤖 ML Model Performance

| Model | RMSE | MAE | R² |
|-------|------|-----|----|
| Linear Regression | 779.4 | 674.4 | 0.206 |
| Random Forest | 152.4 | 120.9 | **0.970** ✅ |
| Gradient Boosting | 147.8 | 117.4 | **0.972** ✅ |

→ **Gradient Boosting wins** with R²=0.972 — `hour`, `day_of_week`, and `weather` are top predictors.

### 🚨 Anomalies Detected
- **2024-04-14** — Easter holiday, volume dropped 60% below normal
- **2024-06-30** — End-of-period data edge anomaly

---

## ⚙️ Setup & Run

```bash
# 1. Clone the repo
git clone https://github.com/HARSHPANDEY9756/traffic-pattern-analysis.git
cd traffic-pattern-analysis

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate dataset
python data/raw/generate_data.py

# 4. Run EDA
python src/eda.py

# 5. Train & evaluate models
python src/model.py

# 6. Detect anomalies
python src/anomaly_detection.py
```

All charts are saved to the `output/` folder automatically.

---

## 🛠️ Tech Stack

| Layer | Tools |
|-------|-------|
| Data Wrangling | Python, Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| ML Modeling | Scikit-learn (RF, GBM, Linear Regression) |
| Anomaly Detection | Z-score statistical method |

---

## 👤 Author

**Harsh Pandey**
BCA Graduate | Aspiring Data Analyst
📧 harshpandey6012@gmail.com
🔗 [LinkedIn](https://linkedin.com/in/harsh-pandey-395a10237) | [GitHub](https://github.com/HARSHPANDEY9756)

---

## 📄 License

MIT License — free to use and modify.
