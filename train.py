"""Train, compare and save the model. Run once: python train.py"""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

TARGET = "median_house_value"
CAT = ["ocean_proximity"]

def build(estimator, num):
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])
    return Pipeline([("prep", prep), ("model", estimator)])

def main():
    df = pd.read_csv("housing.csv")
    strata = pd.cut(df["median_income"], [0, 1.5, 3, 4.5, 6, np.inf], labels=False)
    train, test = train_test_split(df, test_size=0.2, stratify=strata, random_state=42)
    X, y = train.drop(columns=TARGET), train[TARGET]
    num = [c for c in X.columns if c not in CAT]

    candidates = {
        "Linear regression": LinearRegression(),
        "Decision tree": DecisionTreeRegressor(random_state=42),
        "Random forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    }
    cv = {}
    for name, est in candidates.items():
        print("Cross-validating", name)
        cv[name] = -cross_val_score(build(est, num), X, y, cv=5,
                                    scoring="neg_root_mean_squared_error").mean()

    model = build(candidates["Random forest"], num).fit(X, y)
    pred = model.predict(test.drop(columns=TARGET))
    names = [n.split("__")[1] for n in model["prep"].get_feature_names_out()]
    joblib.dump({
        "model": model,
        "features": list(X.columns),
        "numeric": num,
        "stats": X[num].agg(["min", "median", "max"]).to_dict(),
        "categories": sorted(X[CAT[0]].unique()),
        "metrics": {"r2": r2_score(test[TARGET], pred),
                    "rmse": root_mean_squared_error(test[TARGET], pred),
                    "mae": mean_absolute_error(test[TARGET], pred)},
        "cv": cv,
        "importance": dict(zip(names, model["model"].feature_importances_)),
        "test": pd.DataFrame({"actual": test[TARGET], "predicted": pred}),
        "map": df.sample(min(4000, len(df)), random_state=1),
    }, "model.joblib", compress=3)
    print("Saved model.joblib")

if __name__ == "__main__":
    main()
