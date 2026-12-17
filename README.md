![Airline analytics. 15% of all attempts resulted in a booking versus 44.8% in the highest scoring tenth.](assets/overview.svg)

# British Airways Data Science Job Simulation

[Booking prediction](#booking-prediction) · [Lounge planning](#lounge-planning) · [Run the demo](#run-the-demo) · [Validation results](results/booking.json)

**If an airline could follow up on just one in ten booking attempts, how many eventual purchases would it reach?** In this simulation, the highest-scoring tenth contained **2,207 of 7,391 completed bookings**. That gives a marketing team a starting point for a trial. The same customers might also have booked without any contact.

I explored two decisions in the [British Airways simulation on Forage](https://www.theforage.com/simulations/british-airways/data-science-yqoz). The first needs a ranking of individual attempts. The second needs a forecast that still works when an airport planner only knows the broad schedule.

## Booking prediction

[Python model](booking.py) · [All five folds and 13 importance scores](results/booking.json)

Of 50,000 attempts, 719 were exact repeats. I removed those rows and kept identical predictor profiles together across five stratified folds. Without a customer identifier, separate attempts by the same person could still cross folds.

CatBoost learned from itinerary details, purchase timing and optional extras. Splitting each route into two airport codes lets the model draw on other routes that share an airport. Each attempt received a score from a model trained without its fold.

| Validation measure | CatBoost | Baseline |
|:--|--:|--:|
| ROC AUC, higher is better | **0.798** | 0.500 for random ranking |
| Average precision, higher is better | **0.386** | 0.150 completion rate |
| Brier score, lower is better | **0.108** | 0.1275 at a constant 15% probability |

The model metrics are means across folds. Selecting the top 10% within each fold gave **4,930 attempts** with a pooled **44.8%** completion rate, about **2.98 times** the overall rate. The chart above rounds each group to the nearest whole booking per 100 attempts.

![Shuffling booking country reduced ROC AUC by 0.1154 and shuffling route reduced it by 0.0958. Length of stay ranked third at 0.0113.](assets/importance.svg)

I shuffled each variable four times per validation fold, keeping both airport codes with their route. The bars measure how much the model relied on each input. Related variables can share information, so the scores do not add up to the model's AUC.

**What I would test next.** Check that each preference is known when scoring and validate on a later period. Randomly send reminders to half the eligible customers in each score band. Compare completion rates with the other half to measure additional bookings.

## Lounge planning

[Forecast code](lounge.py) · [Eight lookup groups and October totals](results/lounge.json)

How many travellers might qualify for each lounge if flight numbers and aircraft change? I grouped **8,655 departures** from April through September 2025 by haul and departure period. In each group I divided eligible passengers by total seats, then multiplied those rates by capacity on **1,345 October departures**.

| Lounge tier | October estimate | Recorded eligibility | Relative error |
|:--|--:|--:|--:|
| Concorde Room (hypothetical at T3) | 807 | 850 | −5.1% |
| First Lounge | 10,616 | 10,761 | −1.3% |
| Club Lounge | 40,627 | 41,112 | −1.2% |

All three estimates fell short. Club had the largest absolute gap at about **485 travellers** across 30 days. The smallest tier had the largest percentage error. Errors use unrounded estimates.

The Heathrow schedule lacks terminal assignments and passenger loads. Seats serve as a volume proxy. To size a Terminal 3 lounge, planners would also need terminal-specific traffic, arrival times, visit rates and dwell times.

## Run the demo

Use Python 3.14. The default command generates fictional examples locally and runs a smaller model. It needs no credentials or downloads beyond the Python packages.

```bash
git clone https://github.com/srohitsuryaa21/ba-airline-analytics.git
cd ba-airline-analytics
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS or Linux users can activate with source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python run.py
```

Open `out/synthetic.json` to inspect the demonstration. The numbers above come from the simulation data. To reproduce them with authorised access, place the two original files in the ignored `data/` directory and run `python run.py --data data`.

- `customer_booking.csv`
- `British Airways Summer Schedule Dataset - Forage Data Science Task 1.xlsx`

The full run writes `out/simulation.json`. Compare its two sections with the aggregate snapshots in [results](results/). The pipeline uses fixed seeds, 280 boosting iterations per fold and four permutation repeats per feature.

---

Independent portfolio project by [Rohit Suryaa Saravanan](https://github.com/srohitsuryaa21). The results describe a job simulation. Original datasets, templates and branded submissions remain private.
