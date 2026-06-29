# 🚦 Traffic Pattern Analysis Engine

> An end-to-end data analysis project covering EDA, ML prediction, and anomaly detection on urban traffic data.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-2.x-green)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📌 Project Overview

This project analyzes urban traffic patterns using hourly data across 6 months. It answers key questions:
- **When** is traffic highest? (rush hours, weekdays vs weekends)
- **What** factors drive congestion? (weather, temperature, holidays)
- **Can we predict** future traffic volume using ML?
- **How** do we detect anomalous traffic events automatically?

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
│   ├── 01_dashboard.png            # Main analysis dashboard
│   ├── 02_speed_volume_scatter.png # Speed vs Volume by weather
│   ├── 03_rolling_trend.png        # 7-day rolling average trend
│   ├── 04_congestion_analysis.png  # Time-bucket & box plots
│   ├── 05_model_comparison.png     # ML model metrics & predictions
│   └── 06_anomaly_detection.png    # Anomaly flags on timeline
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
| `temperature_c` | Ambient temperature |
| `is_holiday` | Binary holiday flag |
| `hour` | Hour of day (0–23) |
| `day_of_week` | 0=Monday … 6=Sunday |
| `is_weekend` | Binary weekend flag |

---

## 🔍 Key Findings

### Traffic Patterns
- **Peak hours**: 7–9 AM and 5–7 PM (up to 2× baseline volume)
- **Weekdays** are ~35% busier than weekends on average
- **PM rush** is consistently higher than AM rush

### Weather Impact
- **Storm conditions** reduce traffic volume by ~45%
- **Snow** causes ~30% volume drop + significant speed reduction
- **Clear weather** has the highest throughput

### ML Model Performance

| Model | RMSE | MAE | R² |
|-------|------|-----|----|
| Linear Regression | 779.4 | 674.4 | 0.206 |
| Random Forest | 152.4 | 120.9 | **0.970** |
| Gradient Boosting | 147.8 | 117.4 | **0.972** |

→ **Gradient Boosting wins** with R²=0.97 — hour, day of week, and weather are top predictors.

### Anomalies Detected
- **2024-04-14** (Easter holiday) — volume dropped 60% below normal
- **2024-06-30** (End of period) — data edge anomaly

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

# 5. Train models
python src/model.py

# 6. Detect anomalies
python src/anomaly_detection.py
```

All charts are saved to the `output/` folder.

---

## 🛠️ Tech Stack

| Layer | Tools |
|-------|-------|
| Data Wrangling | Python, Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| ML Modeling | Scikit-learn (RF, GBM, LR) |
| Anomaly Detection | Z-score statistical method |

---

## 📈 Output Visualizations

| Chart | Description |
|-------|-------------|
| `01_dashboard.png` | 5-panel overview: hourly patterns, weekday vs weekend, weather, congestion heatmap, monthly trend |
| `02_speed_volume_scatter.png` | Speed-volume relationship colored by weather condition |
| `03_rolling_trend.png` | Daily volume with 7-day rolling average |
| `04_congestion_analysis.png` | Time-bucket volume bars + congestion box plots |
| `05_model_comparison.png` | RMSE/R² bars, feature importance, actual vs predicted, residuals |
| `06_anomaly_detection.png` | Z-score timeline with ±2σ bands and flagged anomaly days |

---

## 👤 Author

**Harsh Pandey**  
BCA Graduate | Data Analyst  
📧 harshpandey6012@gmail.com  
🔗 [LinkedIn](https://linkedin.com/in/harsh-pandey-395a10237) | [GitHub](https://github.com/HARSHPANDEY9756)

---

## 📄 License

MIT License — free to use and modify.
