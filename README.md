# Machine Learning in the Hotel Industry
### Price Analysis in Armenia and Booking Cancellation Prediction

Machine Learning final project, Faculty of Computer Science and Applied Mathematics, French University in Armenia (UFAR).

**Author:** Mariam Tonoyan

**Supervisors:** Varazdat Avetisyan, Varuzhan Baghdasaryan 

---

## Table of Contents
- [Overview](#overview)
- [Key Results](#key-results)
- [Repository Structure](#repository-structure)
- [Data Sources](#data-sources)
- [Methodology](#methodology)
- [How to Run](#how-to-run)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Tools and Libraries](#tools-and-libraries)
- [References](#references)

---

## Overview

This project follows a complete, reproducible data science workflow (data collection, cleaning, preprocessing, exploratory analysis, modeling, evaluation, comparison and interpretation) on two complementary problems in the hotel industry. Everything is implemented in one Jupyter Notebook.

| | Part I: Pricing | Part II: Risk |
|---|---|---|
| **Question** | Which factors are related to the price of a hotel per night in Armenia? | Can a booking cancellation be predicted at booking time? |
| **Data** | 346 hotel listings scraped from hotel.am and hyurservice.com (310 after cleaning) | Kaggle "Hotel booking demand": 119,390 bookings (87,223 after cleaning) |
| **Task** | Data preprocessing and exploratory data analysis (EDA) | Supervised binary classification |
| **Outcome** | Clean dataset and findings on the factors that relate to price | Best model: balanced Random Forest (F1 = 0.713) |

The two parts use different datasets because the Armenian data contain no cancellation variable and are too small (310 hotels) for a reliable comparison of machine learning models.

---

## Key Results

### Part I: Armenian hotel prices
- Raw data: 346 listings → 325 after removing listings without a price → **310** after removing 15 outliers above 137.5 USD (IQR rule).
- Median price: 61 USD. Average price by star rating: 3 stars 56.5 USD, 4 stars 72.9 USD, 5 stars 88.5 USD.
- Price is related to the **star rating, the city and luxury amenities** (spa, gym, pool). Distance from the centre and the website rating are almost unrelated to price.
- 45% of the hotels have no star rating (`stars = 0` means "not classified"), so they were treated as a separate *Unrated* group.
- For the 43 hotels listed on both websites, hyurservice is on average 8.6 USD cheaper.

![Price by star rating](images/price_by_stars.png)

### Part II: Booking cancellation prediction
- 119,390 → **87,223** bookings after removing duplicates and invalid values. 27.5% of the bookings are cancelled (imbalanced classes).
- Data leakage was controlled: `reservation_status`, `reservation_status_date`, `assigned_room_type` and `required_car_parking_spaces` were removed.
- The cancellation rate rises from 16% (booked up to 30 days ahead) to 41% (booked more than a year ahead).

![Cancellation rate by lead time](images/cancellation_by_lead_time.png)

**Model comparison (test set, 17,445 bookings; metrics for the cancelled class):**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Majority-class baseline | 0.725 | 0.000 | 0.000 | 0.000 | – |
| Logistic Regression | 0.791 | 0.677 | 0.458 | 0.547 | 0.835 |
| Decision Tree (tuned, depth 12) | 0.823 | 0.702 | 0.618 | 0.658 | 0.869 |
| Gradient Boosting | 0.826 | 0.747 | 0.558 | 0.639 | 0.883 |
| Random Forest | 0.842 | 0.758 | 0.627 | 0.686 | 0.899 |
| **Random Forest (balanced)** | **0.836** | **0.688** | **0.740** | **0.713** | **0.901** |

The **balanced Random Forest** is the best model: best F1-score and ROC-AUC, stable five-fold cross-validation (F1 = 0.707 ± 0.002) and fast training. It finds about 74% of the real cancellations. The most important features are the lead time, the total cost and price per night, the guest's country, the number of special requests and the arrival month.

| Confusion matrix | Feature importance |
|---|---|
| ![Confusion matrix](images/confusion_matrix.png) | ![Feature importance](images/feature_importance.png) |

---

## Repository Structure

```
.
├── ML_Project_Final.ipynb      # Complete analysis (Part I and Part II)
├── README.md
├── requirements.txt            # Python libraries
├── images/                     # Plots used in this README
├── hotelam_raw.csv             # Raw scraped data, hotel.am (created by the notebook)
├── hyurservice_raw.csv         # Raw scraped data, hyurservice.com (created by the notebook)
├── hotels_combined_raw.csv     # Both sources stacked (created by the notebook)
├── hotels_clean.csv            # Clean Armenian dataset, 310 hotels (created by the notebook)
├── hotels_encoded.csv          # One-hot encoded version (created by the notebook)
└── docs/                       # Technical report and presentation (optional)
```

---

## Data Sources

1. **Armenian hotel data (Part I)**: scraped on 9 December 2026 from [hotel.am](https://hotel.am) (224 hotels) and [hyurservice.com](https://hyurservice.com) (122 hotels). Prices are "starting from" prices of one day, and hotel.am prices were converted from AMD to USD at 385 AMD per USD. Only public pages were accessed, with a one-second pause between requests. Please check the websites' terms of use before reusing the scraped data.
2. **Hotel booking demand (Part II)**: public Kaggle dataset ([jessemostipak/hotel-booking-demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)) with bookings of a city hotel and a resort hotel in Portugal (July 2015 – August 2017), described in Antonio et al. (2019). The data are downloaded automatically by the notebook and are not stored in this repository.

---

## Methodology

**Part I: Preprocessing and EDA**
- Integration of two heterogeneous sources (stacking, and fuzzy matching of 43 hotels found on both sites).
- Cleaning with a justification for each step: data types, duplicates, missing values (the distance and rating exist for one website only and were not imputed), IQR outlier rule, English city names, the `stars = 0` problem.
- Derived variables (amenity count, log price, price category), one-hot encoding and a scaling demonstration.
- Univariate, bivariate and multivariate analysis, correlations, group comparisons.

**Part II: Machine learning**
- Problem definition, feature engineering (total nights, total guests, total cost, family and company flags) and leakage control.
- Encoding (top-10 countries and agents plus "Other", then one-hot encoding) → 67 features.
- Stratified 80/20 train/test split; imputer and scaler fitted on the training set only.
- Models: baseline, Logistic Regression, Decision Tree, Random Forest, Gradient Boosting.
- Five-fold cross-validation, decision-tree depth tuning, Random Forest grid search, class weighting (`class_weight="balanced"`).
- Evaluation with precision, recall, F1-score, ROC-AUC and the confusion matrix; model comparison, best-model selection and interpretation (feature importance and logistic regression coefficients).

---

## How to Run

**1. Clone the repository and install the libraries**
```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
pip install -r requirements.txt
```

**2. Open the notebook**
```bash
jupyter notebook ML_Project_Final.ipynb
```

**3. Run all cells** (*Kernel → Restart & Run All*).

Notes:
- **Scraping takes several minutes and the websites change over time.** To reproduce the reported results without scraping again, set `RELOAD_FROM_CSV = True` in the data-collection section. The notebook then loads `hotelam_raw.csv` and `hyurservice_raw.csv`, which must be in the same folder as the notebook.
- **Part II downloads the Kaggle dataset** with `kagglehub`, so an internet connection is needed (Kaggle may ask you to log in).
- All random operations use `random_state=42`. Fit times depend on the computer.
- Library versions were not recorded in the notebook; the results were produced with recent versions of the libraries listed in `requirements.txt`.

---

## Limitations

- The Armenian dataset is small (310 hotels), contains "starting from" prices of a single day, and its amenities come from keyword search. Findings in Part I are descriptive.
- The two parts use different datasets; the Armenian data were not used for machine learning.
- The booking data come from only two hotels in Portugal (2015–2017).
- The train/test split is random, not time-based, so the model was not tested on future bookings.
- The Random Forest overfits the training data to some extent (train accuracy 0.995, test accuracy 0.836).
- Gradient Boosting was not tuned; the decision threshold stayed at 0.5; the preference for recall assumes that a missed cancellation costs more than a false alarm.
- Feature importances and coefficients show associations, not causes.

## Future Work

- Time-based validation on the most recent bookings.
- Tune Gradient Boosting or try XGBoost / LightGBM.
- Choose the decision threshold using real costs and calibrate the probabilities.
- Explain predictions with SHAP values.
- Add external data (holidays, events, weather, competitor prices) and repeat the Armenian scraping over time.

---

## Tools and Libraries

Python, Jupyter Notebook, `requests`, Beautiful Soup, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `kagglehub`.

## References

- Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief, 22*, 41–49. https://doi.org/10.1016/j.dib.2018.11.126
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

The full list of references is in the technical report.

---

## License

Add a license of your choice (for example MIT) as a `LICENSE` file. The Kaggle dataset and the scraped website data keep their own terms of use.
