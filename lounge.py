"""Fit seat-weighted rates on April–September and test on October."""
import pandas as pd

KEY = ["HAUL", "TIME_OF_DAY"]
TIERS = [f"TIER{i}_ELIGIBLE_PAX" for i in range(1, 4)]
SEATS = ["FIRST_CLASS_SEATS", "BUSINESS_CLASS_SEATS", "ECONOMY_SEATS"]


def forecast(schedule):
    rows = schedule[KEY + ["FLIGHT_DATE"] + SEATS + TIERS].copy()
    if rows.isna().any().any() or (rows[SEATS + TIERS] < 0).any().any():
        raise ValueError("Missing fields or negative counts")
    rows["capacity"] = rows[SEATS].sum(axis=1)
    if (rows.capacity <= 0).any():
        raise ValueError("Flight capacity must be positive")
    dates = pd.to_datetime(rows.FLIGHT_DATE)
    fit = rows[(dates >= "2025-04-01") & (dates < "2025-10-01")]
    test = rows[(dates >= "2025-10-01") & (dates < "2025-11-01")]
    if fit.empty or test.empty:
        raise ValueError("Need both training and October departures")
    totals = fit.groupby(KEY)[TIERS + ["capacity"]].sum()
    rates = totals[TIERS].div(totals.capacity, axis=0)
    volume = test.groupby(KEY).capacity.sum()
    if not volume.index.isin(rates.index).all():
        raise ValueError("Unseen October group")
    prediction = rates.loc[volume.index].mul(volume, axis=0).sum()
    observed = test[TIERS].sum()
    return dict(training=len(fit), holdout=len(test), days=test.FLIGHT_DATE.nunique(),
                rates=rates.reset_index().to_dict("records"),
                estimated=prediction.to_dict(), recorded=observed.to_dict())
