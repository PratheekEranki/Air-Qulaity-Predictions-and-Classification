# Air Quality Level Prediction and Clustering Using Machine Learning

**Course:** COMP 7/8150 — Fundamentals of Data Science  
**Instructor:** Dr. Md Zahangir Alom  
**Team Members:**
- Pratheek Eranki (U00936347)
- Sai Teja Koppolu (U00958893)

**Date:** December 6, 2025

---

## Project Overview

This project develops a comprehensive machine learning pipeline for predicting air quality levels and discovering pollution patterns across 200+ global cities. The dataset spans April to November 2025, with hourly measurements of pollutants (CO, NO, NO₂, O₃, SO₂, PM2.5, PM10, NH₃), weather parameters, and Air Quality Index (AQI) ratings.

### Key Achievements
- **1,215,217 hourly records** from 200+ cities across all continents
- **99.9% accuracy** on AQI category prediction using tree-based models
- **Unsupervised clustering** reveals distinct pollution regimes and extreme events
- **End-to-end ML pipeline** from data collection to model deployment

---

## Repository Structure

```
Air_Quality/
├── README.md                          # This file
├── air_quality_report.tex             # LaTeX thesis document
├── methodology_diagram.py             # Visual workflow diagram
├── requirements.txt                   # Python dependencies
│
├── air_quality/                       # Virtual environment
│   ├── Scripts/
│   ├── Lib/
│   └── ...
│
├── data/
│   ├── air_pollution_history.csv      # Raw hourly pollution records (1.2M+ rows)
│   ├── air_weather_merged.csv         # Pollution + weather aligned dataset
│   ├── cleaned_air_quality.csv        # Cleaned/preprocessed data
│   ├── models.joblib                  # Trained supervised models
│   ├── unsupervised_metrics.csv       # Clustering evaluation metrics
│   ├── weather_current.csv            # Weather snapshots
│   ├── api_cache/                     # Cached API responses (hash-indexed)
│   └── ...
│
├── images/
│   ├── continent_city_counts.png              # Cities per continent
│   ├── aqi_category_counts.png                # AQI distribution
│   ├── pollutants_by_aqi.png                  # Pollutant boxplots by AQI
│   ├── pm25_vs_pm10_scatter.png               # PM2.5 vs PM10 relationship
│   ├── aqi_by_continent.png                   # AQI by geographic region
│   ├── top_polluted_cities.png                # Top 10 most polluted cities
│   ├── hourly_aqi_pattern.png                 # 24-hour AQI cycle
│   ├── pollutant_correlation.png              # Correlation heatmap
│   ├── temperature_vs_pm25.png                # Weather-pollution relationship
│   ├── monthly_aqi_trend.png                  # April-November trend
│   ├── model_comparison_metrics.png           # Supervised model performance
│   ├── decisiontree_feature_importance.png    # Decision tree feature weights
│   ├── randomforest_feature_importance.png    # Random forest feature weights
│   ├── tsne_kmeans_(k=5).png                  # t-SNE K-Means clustering
│   ├── umap_kmeans_(k=5).png                  # UMAP K-Means clustering
│   ├── cities_map.html                        # Interactive geographic map
│   └── ...
│
├── notebooks/
│   ├── analysis_plots.ipynb                   # Data exploration & visualization
│   ├── final_code.ipynb                       # Full ML pipeline & models
│   └── ...
│
└── src/
    └── download_aqi.py                        # API data collection script

```

---

## Dataset Description

### Data Collection
- **Source:** OpenWeatherMap Air Pollution API v2.5 + Historical endpoint
- **Period:** April 1, 2025 – November 30, 2025 (8 months, hourly)
- **Locations:** 200+ global cities across 6 continents
- **Total Records:** 1,215,217 hourly observations

### Features (38 total)

#### Pollutants (µg/m³)
- **PM2.5, PM10** — Particulate matter (fine & coarse)
- **O₃** — Ozone
- **NO, NO₂** — Nitrogen oxides (traffic emissions)
- **SO₂** — Sulfur dioxide
- **CO** — Carbon monoxide
- **NH₃** — Ammonia

#### Air Quality Index
- **aqi** — Numeric (1–5)
- **aqi_category** — Categorical: Good, Fair, Moderate, Poor, Very Poor

#### Weather Covariates
- **temp, feels_like** — Temperature (°C)
- **humidity** — Relative humidity (%)
- **pressure** — Atmospheric pressure (hPa)
- **wind_speed, wind_deg** — Wind magnitude & direction

#### Temporal Features
- **dt_unix** — Unix timestamp
- **dt_iso_utc** — ISO-8601 datetime
- **hour, day_of_week, month** — Time components

#### Derived Features
- **total_pm** — PM2.5 + PM10 (combined particulates)
- **pm2_5_to_pm10_ratio** — Fine/coarse particle ratio
- **no2_to_co_ratio** — NOx-to-CO ratio (traffic indicator)
- **temp_humidity_index** — Temperature × humidity interaction
- **wind_pollution_factor** — Wind × pressure interaction

#### Geographic
- **city** — City name and country code (e.g., "New York,US")
- **country_code** — ISO-3166-1 alpha-2 code
- **continent** — Continent mapping (derived)

---

## Methodology

### Phase 1: Data Collection & Preprocessing

**Script:** `src/download_aqi.py`

1. **API Integration**
   - Fetches hourly air quality & weather from 200+ cities
   - Implements hash-based caching to avoid redundant API calls
   - Handles rate limiting with exponential backoff

2. **Data Cleaning**
   - Removes "Unknown" AQI values
   - Clips negative pollutant concentrations
   - Imputes missing values using median within each city

3. **Feature Engineering**
   - Derives temporal features (hour, day-of-week, month)
   - Computes total PM, pollutant ratios, interaction terms
   - Aligns pollution & weather data by city and timestamp

### Phase 2: Exploratory Data Analysis

**Notebook:** `notebooks/analysis_plots.ipynb`

Generates 10+ publication-ready visualizations:
- Continent-level city distributions
- Global AQI category prevalence
- Pollutant correlations (heatmap)
- Temporal patterns (hourly, monthly)
- Geographic disparities (top polluted cities)
- Weather-pollution relationships

### Phase 3: Supervised Learning (Classification)

**Notebook:** `notebooks/final_code.ipynb`

**Task:** Predict AQI category (5-class classification)

**Algorithms Tested:**
- K-Nearest Neighbors (KNN)
- Linear SVM
- RBF SVM
- Decision Tree
- Random Forest

**Data Split:** 70% train / 15% validation / 15% test (stratified)

**Hyperparameter Tuning:** Grid search on 25% "fast mode" subset

**Results:**
| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Random Forest | 99.9% | 0.999 | 0.999 | 0.999 |
| Decision Tree | 99.9% | 0.999 | 0.999 | 0.999 |
| RBF SVM | 96.0% | 0.960 | 0.960 | 0.960 |
| KNN (k=5) | 92.3% | 0.923 | 0.923 | 0.923 |
| Linear SVM | 77.1% | 0.771 | 0.771 | 0.771 |

**Key Finding:** Tree models achieve near-perfect accuracy because AQI is defined by strict pollutant thresholds—models essentially learn the AQI formula itself.

### Phase 4: Unsupervised Learning (Clustering)

**Task:** Discover natural pollution regimes without labels

**Preprocessing:**
- Downsampled to 100k random rows (computational efficiency)
- Applied PCA → 14 components (85% variance retained)

**Algorithms:**
- **K-Means** (k=5, 8, 10)
- **DBSCAN** (ε=0.5, min_pts=10)

**Dimensionality Reduction for Visualization:**
- **t-SNE** — Nonlinear manifold learning (perplexity=30)
- **UMAP** — Scalable alternative to t-SNE

**Insights:**
- K-Means identifies broad pollution regimes: Clean, Urban, Industrial, Severe
- DBSCAN isolates extreme pollution events (outliers)
- t-SNE/UMAP reveal strong clustering by pollutant composition
- Clear separation between Good/Fair vs. Moderate/Poor/Very Poor regions

---

## Key Results & Insights

### 1. Supervised Learning (AQI Prediction)
- **Tree-based models dominate:** Random Forest & Decision Tree achieve 99.9% accuracy
- **Why?** AQI categories are defined by fixed pollutant thresholds—deterministic mapping
- **Not overfitting:** Dataset structure (pollution → AQI formula) makes high accuracy expected
- **Feature Importance:** O₃, PM2.5, PM10 dominate; ratios & temporal features minor

### 2. Unsupervised Learning (Pollution Regimes)
- **5 distinct clusters emerge:**
  - **Clean:** Low all pollutants (Good AQI)
  - **Urban:** Elevated NOx, CO (traffic-dominated)
  - **Industrial:** High PM, SO₂ (industrial zones)
  - **Mixed:** Moderate all pollutants (Fair AQI)
  - **Severe:** Extreme PM, O₃ (Very Poor AQI)

- **Temporal Pattern:** Hourly variation ±0.5 AQI units; peak pollution mid-day
- **Geographic Variation:** Asia & Middle East average AQI ~2.5; Europe & Oceania ~1.8
- **Seasonal Trend:** Slight improvement Aug→Nov (post-monsoon/cooler)

### 3. Pollutant Relationships
- **Strongest Correlation:** PM2.5 ↔ PM10 (r=0.87) — co-emission sources
- **Traffic Signal:** NO ↔ NO₂ (r=0.82) — vehicle exhaust
- **Inverse with Ozone:** NO/NO₂ negatively correlated with O₃ (photochemical reaction)
- **Temperature Effect:** Inverse PM2.5 relationship (atmospheric mixing height)

### 4. Geographic Insights
- **Most Polluted Cities:** Delhi, Kanpur, Lahore, Beijing (PM2.5 avg 60–120 µg/m³)
- **Cleanest Regions:** Scandinavia, Oceania, Canada (avg 5–15 µg/m³)
- **Continent Rankings (AQI):** Middle East > South Asia > East Asia > Europe > Oceania

---

## How to Use

### 1. Setup Environment

```bash
# Navigate to project
cd D:\projects\Air_Quality

# Activate virtual environment
.\air_quality\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Collection (Optional)

```bash
# Set up .env file with OpenWeatherMap API key
echo OPENWEATHER_API_KEY=your_key_here > .env

# Run data collection
python src/download_aqi.py
```

**Note:** Large CSV files (>50MB) are pre-downloaded. Fetching new data requires API key and takes ~30 min for 200+ cities.

### 3. Run Analysis

```bash
# Execute Jupyter notebooks
jupyter lab notebooks/analysis_plots.ipynb          # Visualizations
jupyter lab notebooks/final_code.ipynb              # ML pipeline
```

Or run pre-built notebook:
```bash
python run_notebook.py
```

### 4. Access Results

- **Plots:** Open PNGs in `images/` folder for presentations
- **Interactive Map:** Open `images/cities_map.html` in browser
- **Model Weights:** Loaded from `data/models.joblib`
- **Metrics:** Clustering scores in `data/unsupervised_metrics.csv`

---

## Dependencies

**Core Libraries:**
- `pandas` — Data manipulation
- `numpy` — Numerical computing
- `scikit-learn` — ML algorithms, preprocessing, metrics
- `matplotlib`, `seaborn` — Visualization
- `plotly` — Interactive maps
- `pycountry`, `pycountry_convert` — Geolocation
- `requests` — API calls
- `python-dotenv` — Environment variables

**Optional:**
- `jupyterlab` — Interactive notebook environment
- `nbconvert` — Notebook conversion
- `umap-learn` — Advanced dimensionality reduction

See `requirements.txt` for versions.

---

## Project Timeline

| Phase | Timeline | Deliverables |
|-------|----------|--------------|
| **Data Collection** | Apr–Nov 2025 | 1.2M+ records, 200+ cities |
| **Preprocessing** | Nov 2025 | Cleaned CSV, feature engineering |
| **EDA** | Nov–Dec 2025 | 10+ visualizations, insights |
| **Supervised ML** | Dec 2025 | 5 models, 99.9% best accuracy |
| **Unsupervised ML** | Dec 2025 | 5 clusters, t-SNE/UMAP visualizations |
| **Documentation** | Dec 6, 2025 | This README, presentation slides |

---

## Presentation Slides

**16-slide final presentation** covers:

**Slides 1–8 (Pratheek):**
1. Title slide
2. Motivation & problem statement
3. Data collection methodology
4. Data preprocessing & feature engineering
5. Correlation analysis & AQI patterns
6. Machine learning models overview
7. Supervised model performance
8. Feature importance rankings

**Slides 9–16 (Teja):**
9. Why tree models achieve perfect accuracy
10. Unsupervised learning approach (PCA, K-Means, DBSCAN)
11. Clustering results (t-SNE visualizations)
12. Clustering results (UMAP visualizations)
13. Supervised vs. unsupervised comparison
14. Project limitations & caveats
15. Conclusions & future work
16. Thank you slide

---

## Limitations & Future Work

### Current Limitations
1. **Deterministic AQI:** High supervised accuracy due to formula-based thresholds (not predictive depth)
2. **Temporal Gaps:** No winter months (Dec–Mar); seasonal variation underexplored
3. **Missing Metadata:** No elevation, land use, traffic volume, industrial proximity
4. **Independence Assumption:** Ignores time-series dependencies (hourly autocorrelation)
5. **International Variance:** AQI thresholds differ between US EPA, WHO, EU standards

### Future Enhancements
- **LSTM/GRU models** for time-series forecasting
- **SHAP explanability** for feature interaction analysis
- **Satellite data integration** (NASA/ESA pollution estimates)
- **Causal inference** (e.g., traffic → pollutant time lags)
- **Real-time alert system** using edge deployment
- **Multi-country standards** comparative analysis

---

## References & Resources

### Data Sources
- **OpenWeatherMap Air Pollution API:** https://openweathermap.org/api/air-pollution
- **Countries & Coordinates:** Natural Earth, OpenStreetMap

### ML Frameworks
- Scikit-learn: https://scikit-learn.org/
- Plotly: https://plotly.com/python/
- UMAP: https://umap-learn.readthedocs.io/

### Related Literature
- WHO Air Quality Guidelines: https://www.who.int/publications/i/item/9789240034228
- EPA AQI Scale: https://www.epa.gov/air-quality/air-quality-index-aqi

---

## Contact & Support

**Questions or Issues?**
- Pratheek Eranki: [U00936347@student.uta.edu]
- Sai Teja Koppolu: [U00958893@student.uta.edu]

**Course Instructor:**
- Dr. Md Zahangir Alom (COMP 7/8150 — Fundamentals of Data Science)

---

**Last Updated:** December 6, 2025  
**Repository:** https://github.com/PratheekEranki/projects (Branch: main)  
**License:** Educational use only
