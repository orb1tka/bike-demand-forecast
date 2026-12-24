"""Make one forecast per calendar day for the following 24 hourly slots."""

from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from source import ROOT, archive

REPORT = ROOT / "reports"
METHODS = ["week_ago", "four_weeks", "ridge", "boosting"]
TEST_START = pd.Timestamp("2012-10-01")


def load():
    with ZipFile(archive()) as z:
        hourly = pd.read_csv(z.open("hour.csv"), parse_dates=["dteday"])
        calendar = pd.read_csv(z.open("day.csv"), parse_dates=["dteday"]).set_index("dteday")
    hourly.index = hourly.dteday + pd.to_timedelta(hourly.hr, unit="h")
    if hourly.index.has_duplicates:
        raise ValueError("Duplicate hour")
    grid = pd.date_range(
        calendar.index.min(), calendar.index.max() + pd.Timedelta(hours=23), freq="h"
    )
    frame = calendar[["holiday", "workingday"]].reindex(grid.normalize())
    frame.index = grid
    frame["count"] = hourly.cnt.reindex(grid)
    return frame


def features(frame):
    y = frame["count"]
    idx = frame.index
    x = frame[["holiday", "workingday"]].copy()
    x["weekday"] = idx.dayofweek
    x["hour"] = idx.hour
    x["trend"] = (idx - idx[0]).days
    for func in (np.sin, np.cos):
        x[func.__name__ + "_year"] = func(2 * np.pi * idx.dayofyear / 365.25)
    for lag in (24, 48, 168, 336, 504, 672):
        x[f"lag_{lag}"] = y.shift(lag)
    x["four_weeks"] = x[["lag_168", "lag_336", "lag_504", "lag_672"]].mean(axis=1)
    # Every row of the day has the same cutoff, midnight. Never use a partial target day.
    daily = y.resample("D").mean().shift(1)
    for window in (1, 7, 28):
        x[f"mean_{window}d"] = (
            daily.rolling(window, min_periods=1).mean().reindex(idx.normalize()).to_numpy()
        )
    return x


def backtest(frame):
    x = features(frame)
    y = frame["count"]
    hours = pd.get_dummies(x.hour + 24 * x.workingday, prefix="profile", dtype=float)
    linear = x.join(hours)
    blocks = []
    for start in pd.date_range("2012-07-01", "2012-12-01", freq="MS"):
        end = start + pd.DateOffset(months=1)
        train = (x.index < start) & y.notna() & (x.trend >= 28)
        test = (x.index >= start) & (x.index < end)
        ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=50))
        ridge.fit(linear.loc[train], y[train])
        gb = HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.07,
            max_leaf_nodes=20,
            min_samples_leaf=24,
            early_stopping=False,
            random_state=21,
        )
        gb.fit(x.loc[train], y[train])
        pred = pd.DataFrame(index=x.index[test])
        pred["actual"] = y[test]
        average = x.loc[test, "four_weeks"].fillna(x.loc[test, "lag_24"]).fillna(y[train].median())
        pred["week_ago"] = x.loc[test, "lag_168"].fillna(average)
        pred["four_weeks"] = average
        pred["ridge"] = ridge.predict(linear.loc[test]).clip(min=0)
        pred["boosting"] = gb.predict(x.loc[test]).clip(min=0)
        pred["fit_before"] = start
        blocks.append(pred)
    return pd.concat(blocks).rename_axis("hour_start")


def metrics(frame):
    observed = frame.dropna(subset=["actual"])
    rows = []
    for name in METHODS:
        error = observed[name] - observed.actual
        rows.append(
            dict(
                model=name,
                n=len(observed),
                mae=error.abs().mean(),
                rmse=np.sqrt((error**2).mean()),
                wape=error.abs().sum() / observed.actual.sum(),
                bias=error.mean(),
            )
        )
    return pd.DataFrame(rows).set_index("model")


def evaluate(pred):
    calibration = pred.loc[pred.index < TEST_START]
    holdout = pred.loc[pred.index >= TEST_START].copy()
    validation = metrics(calibration)
    chosen = validation.mae.idxmin()
    abs_error = (calibration[chosen] - calibration.actual).abs()
    radius = abs_error.groupby(abs_error.index.hour).quantile(0.90, interpolation="higher")
    margin = radius.reindex(holdout.index.hour).to_numpy()
    holdout["forecast"] = holdout[chosen]
    holdout["low"] = (holdout.forecast - margin).clip(lower=0)
    holdout["high"] = holdout.forecast + margin
    holdout["error"] = holdout.forecast - holdout.actual
    observed = holdout.dropna(subset=["actual"])
    coverage = observed.actual.between(observed.low, observed.high).mean()
    return chosen, validation, holdout, coverage


def run():
    frame = load()
    pred = backtest(frame)
    chosen, validation, test, coverage = evaluate(pred)
    results = pd.concat({"validation": validation, "test": metrics(test)}, names=["split"])
    monthly = pd.concat(
        {m: metrics(g) for m, g in pred.groupby(pred.index.strftime("%Y-%m"))}, names=["month"]
    )
    REPORT.mkdir(exist_ok=True)
    for name, table in (
        ("metrics", results),
        ("monthly", monthly),
        ("hourly", test),
        ("backtest", pred),
    ):
        table.to_csv(REPORT / f"{name}.csv", float_format="%.8f")
    print("Gaps:", frame["count"].isna().sum(), "test gaps:", test.actual.isna().sum())
    print(results.round(3))
    print("Selected:", chosen, "coverage", round(coverage, 4))
    print(monthly.mae.unstack().round(1))
    print(test.error.abs().groupby(test.index.date).mean().nlargest(4))
    return test, chosen, results


if __name__ == "__main__":
    run()
