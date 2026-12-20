# Coffee Quality Analysis (CQI Arabica May-2023)

An exploratory data analysis and machine learning project exploring what objective characteristics of green Arabica coffee predict its **Total Cup Points** — without relying on sensory cupping scores.

## Project Goal
To clean, visualize, and model coffee quality data using only **pre-tasting, objective features** (origin, processing method, moisture, defects, color, and lot size) to prevent data leakage and evaluate how well quality can be predicted before cupping.

## Dataset
- **Source:** Coffee Quality Data (CQI May-2023), `df_arabica_clean.csv`
- **Size after cleaning:** 207 Arabica coffee samples, 0 missing values

## Project Stages

### 1. Data Cleaning
- Removed technical index (`Unnamed: 0`), constant columns (`Clean Cup`, `Sweetness`, `Defects`, `Status`), administrative certification fields, `ICO Number` (>60% missing), `Lot Number`, and `ID` (which showed an artificial `-0.96` correlation due to dataset sorting).
- Fixed date parsing issues by stripping English ordinal suffixes (`st`, `nd`, `rd`, `th`).
- Filled remaining missing values with `'Unknown'`.

### 2. Exploratory Data Analysis (EDA)
- Analyzed the distribution of `Total Cup Points`.
- Compared coffee scores by **Country of Origin** and **Processing Method** (excluding categories with fewer than 5 samples and `'Unknown'` from leader comparisons).
- **Key findings:**
  - Median scores across main processing methods differ by only **0.5 points**: `Natural / Dry` (`84.00`), `Pulped natural / honey` (`83.67`), `Washed / Wet` (`83.50`).
  - Skewed distributions matter: in *El Salvador* (7 samples), the mean (`81.53`) is lower than the median (`82.33`) due to a few weaker lots pulling the average down.
  - Objective features with the strongest negative correlation to quality: `Quakers` (`-0.32`), `Category Two Defects` (`-0.31`), and `Number of Bags` (`-0.24`).

### 3. Modeling
Trained on **8 objective features** (`Moisture Percentage`, `Category One Defects`, `Category Two Defects`, `Quakers`, `Number of Bags`, `Country of Origin`, `Processing Method`, `Color`) using an **80/20 train-test split** (165 train / 42 test) and scikit-learn `Pipeline`. Sensory scores (`Flavor`, `Aroma`, `Overall`, etc.) were excluded to prevent data leakage.

| Model | MAE (points) | R² |
| :--- | :---: | :---: |
| Linear Regression | `1.488` | `-0.551` |
| Baseline (Mean) | `1.218` | `-0.037` |
| **Random Forest** | **`1.091`** | **`0.273`** |

**Top features (Random Forest):** `Moisture Percentage`, `Category Two Defects`, `Number of Bags`, `Quakers`, and `Country of Origin_Brazil`.

### 4. Key Takeaways & Limitations
- Objective pre-tasting metrics explain **~27%** of the variation in cup points (`Random Forest` beats simple mean guessing with an average error of `±1.09` points).
- The remaining **~73%** depends on factors outside this dataset (roasting profile, soil, microclimate, taster subjectivity).
- The dataset is small (**207 samples**), so rare countries and experimental processing methods have very few data points.

## How to Run
1. Clone the repository.
2. Install required packages:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter