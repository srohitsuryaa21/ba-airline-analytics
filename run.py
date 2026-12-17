"""Run either a synthetic demonstration or the two private simulation inputs."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from booking import FIELDS, TARGET, evaluate
from lounge import KEY, SEATS, TIERS, forecast


def synthetic():
    rng = np.random.default_rng(21)
    n = 1200
    def pick(values):
        return rng.choice(values, n)
    country = pick(["A", "B", "C"])
    route = pick(["AAABBB", "AAACCC", "DDDEEE"])
    attempts = pd.DataFrame(dict(zip(FIELDS, [
        pick([1, 2, 3]), pick(["Mobile", "Web"]), pick(["Return", "Single"]),
        pick(range(200)), pick(range(30)), pick(range(24)), pick(["Mon", "Fri"]),
        route, country, pick([0, 1]), pick([0, 1]), pick([0, 1]), pick([2., 6.])
    ], strict=True)))
    attempts[TARGET] = (rng.random(n) < .06 + .32*(country == "A") + .12*(route == "AAACCC")).astype(int)
    flights = pd.DataFrame([
        [haul, period, f"2025-{month:02d}-01", 0, 20, seats, 1, 6, 22 + month]
        for month in range(4, 11) for haul, seats in [("SHORT", 150), ("LONG", 250)]
        for period in ["Morning", "Lunchtime", "Afternoon", "Evening"]
    ], columns=KEY + ["FLIGHT_DATE"] + SEATS + TIERS)
    return attempts, flights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Folder containing both original files")
    args = parser.parse_args()
    if args.data:
        attempts = pd.read_csv(args.data / "customer_booking.csv", encoding="latin1")
        flights = pd.read_excel(args.data / "British Airways Summer Schedule Dataset - Forage Data Science Task 1.xlsx")
        mode, options = "simulation", {}
    else:
        attempts, flights = synthetic()
        mode, options = "synthetic", dict(iterations=30, repeats=1)
    result = dict(mode=mode, lounge=forecast(flights), booking=evaluate(attempts, **options))
    Path("out").mkdir(exist_ok=True)
    output = Path("out") / f"{mode}.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(mode, result["booking"]["mean"], output)
