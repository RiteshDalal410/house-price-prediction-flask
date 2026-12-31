# House Price Prediction Web App

A Flask web app that estimates the median house value of a California census block using a Random Forest model.

## Features

- Price estimate with a likely range (10th to 90th percentile of the trees)
- Interactive Plotly charts: price map, feature importance, actual vs predicted, model comparison
- Batch predictions from a CSV upload
- JSON API
- Dark, responsive interface

## Tech stack

Python, Flask, scikit-learn, pandas, NumPy, Plotly, Waitress, HTML and CSS

## How it works

1. The data is split 80/20, stratified by income group.
2. Numeric columns are median-imputed and scaled; `ocean_proximity` is one-hot encoded.
3. Linear Regression, Decision Tree and Random Forest are compared with 5-fold cross-validation.
4. The Random Forest pipeline is evaluated on the test set and saved as `model.joblib`.

Test set R², RMSE and MAE are shown on the **Model insights** page.

## Getting started

```bash
git clone https://github.com/riteshdalal410-cloud/house-price-prediction-flask.git
cd house-price-prediction-flask
python -m venv venv
venv\Scripts\activate        # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
python train.py              # run once, takes a few minutes
python app.py
```

Open http://127.0.0.1:8000

## API

`POST /api/predict`

```json
{
  "longitude": -122.23,
  "latitude": 37.88,
  "housing_median_age": 41,
  "total_rooms": 880,
  "total_bedrooms": 129,
  "population": 322,
  "households": 126,
  "median_income": 8.3252,
  "ocean_proximity": "NEAR BAY"
}
```

The response contains `price`, `low`, `high` and `warnings`.

## Project structure

```
├── app.py            # Flask routes and prediction
├── train.py          # training and evaluation
├── housing.csv       # dataset
├── requirements.txt
├── templates/        # HTML pages
└── static/           # stylesheet
```

## Limitations

The data is historical California census data with prices in US dollars. The estimates are for learning and do not reflect current market prices.

## Author

**Ritesh Dalal**: [GitHub](https://github.com/riteshdalal410-cloud) | [LinkedIn](https://linkedin.com/in/ritesh-dalal-7444323a0)
