# Predictive Maintenance

The notebooks study air leak alerts for the compressor of one Porto metro train, using the MetroPT-3 log of 2020 and its report of four air leaks. After showing what a leak looks like in the signals and checking that the features look only backwards, the notebooks compare five detectors by leaks caught, hours of warning left and false alarms within a crew's budget. Three example windows are then scored the way a planner would see the result, and six long loaded stretches that the failure report does not mention get a close look.

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)

## The question

The main question is which detector catches the most air leaks while keeping false alarms within what a crew can absorb, and how much warning each catch leaves before the train has to be withdrawn. It splits into smaller ones. What does a leak look like in the log, and is there anything in the day before it? Do the features use only the past, and how much do folds drawn at random flatter a model? At a fixed budget of 2 false alerts per unit per 30 days, which detector wins, and by how much? Which leak is missed, and why? What would a planner see for a short window of readings? Are the long loaded stretches the report leaves out failures or something else? Withdrawing a train takes two hours, so the operator needs an alert at least that long before the reported end of a leak. An alert therefore counts as useful from 24 hours before a reported start until 2 hours before its end.

## The data

`data/metropt3_bins_10min.csv.bz2` is the full MetroPT-3 log (UCI dataset 791), 1,516,948 readings of fifteen signals from February 1 to September 1, 2020, reduced to 30,697 ten minute bins. Of those, 24,500 are usable, 79.8% of the period, and the rest have no readings or frozen logger output. The four reported air leaks last 24.0, 6.5, 52.5 and 4.5 hours. The usable bins split into 23,359 healthy ones, 856 in a warning zone and 285 late, so warning bins make up only 3.5% of the warning and healthy bins.

`data/metropt3_sample.csv.gz` keeps every third raw reading, 33,915 in all, from two days before each reported leak to twelve hours after it. The checks that need raw readings use it, such as the healthy sawtooth, a bin recomputed by hand and the example windows, and it also shows how far a sample built around failures distorts every rate. `data/metropt2_bins_10min.csv.bz2` is the full MetroPT2 log of 2022 from the same operator, reduced to 13,104 ten minute bins, and is used only to test the shipped rule. [DATA_SOURCES.md](DATA_SOURCES.md) has the sources, licences and citations, how the bins were made, the columns and the audit of each file.

## Results

In the Training and Evaluation notebook, five detectors run through the same protocol on the full log. Each fold holds out one reported leak, with the time around it and a day of purge on each side. The alert threshold for each budget is chosen on the other folds alone, and the alerts are judged against the report. After an alert a unit stays quiet for 12 hours. The intervals are exact 95% intervals, binomial for leaks caught and Poisson for the false alert rate, over 162.2 days of healthy running.

| Detector | Leaks caught (95% interval) | False alerts | Per 30 days (95% interval) | Median hours left |
|---|---|---|---|---|
| Duty cycle rule, share of the last hour loaded | 2 of 4 (0.27 to 3.73) | 11 | 2.03 (1.02 to 3.64) | 14.41 |
| Run length rule, hours loaded without a break (shipped) | 3 of 4 (0.78 to 3.97) | 8 | 1.48 (0.64 to 2.92) | 21.82 |
| IsolationForest | 3 of 4 (0.78 to 3.97) | 12 | 2.22 (1.15 to 3.88) | 15.82 |
| Gradient boosting, warning window | 2 of 4 (0.27 to 3.73) | 8 | 1.48 (0.64 to 2.92) | 10.40 |
| Gradient boosting, 24 hours before each start | 0 of 4 (0.00 to 2.41) | 8 | 1.48 (0.64 to 2.92) | none |

Every interval overlaps every other, so the race is a tie. The run length rule ships under a selection rule fixed before the first run, which ranks by most leaks caught, then fewest false alerts, then most warning. Dropping leak 2 alone would hand the win to IsolationForest. The rule fires 2.2, 1.3 and 1.7 hours into leaks 1 to 3 and misses leak 4, because that fold's threshold of 4.83 hours is longer than the 2.5 hours the leak leaves before the operator's two. Replayed on the committed sample, it gives the same alert times to the minute. None of the learned models beats a rule that fits nothing, and the model trained on the day before each leak catches nothing at any budget. Out of fold on the full log, the PR AUC on the warning target is 0.333 for the run length rule, 0.324 for the duty cycle rule, 0.266 for IsolationForest and 0.085 for gradient boosting on the warning window, against a base rate of 0.035.

| Budget, false alerts per 30 days | 0.5 | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| Run length rule, leaks caught | 2 | 2 | 3 | 4 | 4 | 4 | 4 |
| Run length rule, false alerts per 30 days | 0.37 | 1.11 | 1.48 | 1.66 | 3.33 | 5.36 | 5.55 |
| Shipped threshold, hours loaded without a break | 13.33 | 10.21 | 1.34 | 1.34 | 0.83 | 0.33 | 0.33 |

A budget of 3 buys the fourth leak for one more false alarm over seven months. Once a missed leak costs more than 3.66 inspections, the run length rule at a budget of 3 is the cheapest option of any detector at any budget. The default of 2 stays, since picking the budget after seeing all four outcomes would mean choosing on the test.

Random folds flatter gradient boosting. In the Feature Engineering and Preprocessing notebook, drawing the folds at random takes its PR AUC from 0.872 to 1.000 on the committed sample with three seeds, even with no label in the features and no oversampling. IsolationForest moves by at most 0.008. Under random folds the nearest training bin is ten minutes from the median test bin, and neighboring bins correlate at about 0.99.

The Unreported Episodes notebook looks at six stretches of 4.2 to 21.5 hours of loading without a break, between March 12 and May 20, 2020, that the report does not mention. The shipped rule's false alerts all land on these, 8 alerts on 6 stretches, and the six set the shipped threshold for every budget up to the default. In length and peak oil temperature the stretches match the reported leaks, with Mann Whitney p values of 0.81 and 0.63, but half of the windows on those stretches took the panel pressure below 4 bar, which no reported leak did. If the stretches were failures, the rule would have caught 9 of 10 with no false alert. The 2022 log has no such stretch, with no false alert in 77.0 healthy days at any budget, and its compressor was loaded about half as often in healthy running.

## The notebooks

Read the notebooks in this order. Each one reads its files from `data/` and rebuilds every feature and detector it needs with seed 42, so any notebook also runs on its own. Run times are from the committed run and vary with the load on the machine. Together the notebooks take about three minutes.

| Notebook | Question it answers | Run time |
|---|---|---|
| [Exploratory Data Analysis](notebooks/Predictive_Maintenance_Exploratory_Data_Analysis_%28EDA%29.ipynb) | How much of the log is usable, what does a leak look like, is there anything in the day before it, and does the leak signature appear where the report says nothing? | about 10 seconds |
| [Feature Engineering and Preprocessing](notebooks/Predictive_Maintenance_Feature_Engineering_and_Preprocessing.ipynb) | Do the features look only backwards, what do gaps and frozen output do to the features, and why do random folds flatter one model and not the other? | about 20 seconds |
| [Training and Evaluation](notebooks/Predictive_Maintenance_Training_and_Evaluation.ipynb) | Which detector catches the most leaks within the budget, how sure is that, which leak is missed and why, and what budget should a planner run once a miss has a price? | about 75 seconds |
| [Scoring the Example Windows](notebooks/Predictive_Maintenance_Scoring_the_Example_Windows.ipynb) | What would a planner see for three windows of readings, does a short window get the same answer as a longer history, and what does the budget change? | about 10 seconds |
| [The Unreported Episodes](notebooks/Predictive_Maintenance_The_Unreported_Episodes.ipynb) | Are the six long loaded stretches the report leaves out failures, how do the stretches shape the results, and does the 2022 log have any? | about 65 seconds |

## Quickstart

```bash
make setup       # uv sync --locked into .venv
make notebooks   # rerun all notebooks in place and keep the outputs
make check       # ruff, then execute every notebook without saving
```

All three data files are committed, so nothing needs the network after `make setup`. jupyterlab is not a dependency of the project. If it is installed in `.venv`, `uv run jupyter lab` opens the notebooks, and on a fresh setup `uv run --with jupyterlab jupyter lab` adds it for that session only. `make help` lists every target.

## Project structure

```text
Predictive-Maintenance/
├── data/
│   ├── metropt2_bins_10min.csv.bz2   MetroPT2 2022 log in ten minute bins, 13,104 rows
│   ├── metropt3_bins_10min.csv.bz2   MetroPT-3 2020 log in ten minute bins, 30,697 rows
│   └── metropt3_sample.csv.gz        raw MetroPT-3 readings around each leak, 33,915 rows
├── notebooks/
│   ├── Predictive_Maintenance_Exploratory_Data_Analysis_(EDA).ipynb
│   ├── Predictive_Maintenance_Feature_Engineering_and_Preprocessing.ipynb
│   ├── Predictive_Maintenance_Training_and_Evaluation.ipynb
│   ├── Predictive_Maintenance_Scoring_the_Example_Windows.ipynb
│   └── Predictive_Maintenance_The_Unreported_Episodes.ipynb
├── .gitattributes
├── .gitignore
├── .pre-commit-config.yaml
├── DATA_SOURCES.md
├── Makefile
├── README.md
├── pyproject.toml
└── uv.lock
```

## Tech stack

| Part | Choice |
|---|---|
| Language | Python 3.12 and 3.13 |
| Environment | uv with `uv.lock`, `package = false` |
| Data | pandas, NumPy |
| Detectors and metrics | scikit-learn (IsolationForest, histogram gradient boosting, average precision, ROC AUC), and two rules that fit nothing |
| Statistics | SciPy (exact binomial and Poisson intervals, Mann Whitney test) |
| Threads | threadpoolctl, to keep every fit on one thread |
| Plots | seaborn on matplotlib |
| Notebook execution | Jupyter through nbclient and ipykernel |
| Lint and format | ruff, pre-commit |

## Limitations and next steps

Every result rests on four air leaks on one train's compressor over seven months of 2020, so one leak more or less can reverse the order of the detectors, and every interval is wide. The failure report may be incomplete, its times are the operator's estimates, and leak 1's window is exactly one calendar day. About one bin in five is missing or frozen, and the logger saw only 6.0 of the 24 hours before leak 1, so any claim of early warning rests on at most three leaks. Only leak 4 shows a precursor. For about 15 hours its panel lost pressure at rest about four times as fast as in healthy running, and a single example cannot be validated.

Every detector here flags a leak that has already begun. The run length rule was added after the first run, when the planned duty cycle rule saturated, so its lead is optimistic. Because the six unreported stretches set the shipped thresholds up to the default budget, every precision figure is a lower bound if those stretches are failures. The 2022 test covers one air leak and one oil leak on a compressor that worked about half as hard in healthy running. The rule's clean record there says as much about a quieter compressor as about the rule. The oil level flag is on almost all the time and is left out of every model, and the data has no maintenance history.

Work orders or depot records for the six unreported stretches would settle whether those stretches are failures, and adding any that are to the report would move every threshold and precision figure here. More failures, from more trains or more years, would narrow the intervals enough to rank the detectors. A model of the precursor seen before leak 4 needs more leaks like it before it can be tested. Any scoring of a train should use at least 24 hours of readings, since the Scoring the Example Windows notebook shows that a short window can hide a leak from IsolationForest.
