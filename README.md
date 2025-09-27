# Predictive Maintenance (air leak detection)

The notebooks study air leak alerts for the compressor of one Porto metro train, using the MetroPT-3 log of 2020 and its report of four air leaks. After showing what a leak looks like in the signals and checking that the features look only backwards, the notebooks compare eight detectors by leaks caught, how soon each catch comes, hours of warning left and false alarms within a crew's budget. Three example windows are then scored the way a planner would see the result, and six long loaded stretches that the failure report does not mention get a close look. The project sits under predictive maintenance, but what this data supports is fast detection of a leak that has begun, and the results say so.

![Python](https://img.shields.io/badge/python-3.13-blue)

## The question

The main question is which detector catches the most air leaks while keeping false alarms within what a crew can absorb, and how much warning each catch leaves before the train has to be withdrawn. It splits into smaller ones. What does a leak look like in the log, and is there anything in the day before it? Do the features use only the past, and how much do folds drawn at random flatter a model? At a fixed budget of 2 false alerts per unit per 30 days, which detector wins, and by how much? Which leak is missed, and why? Does a catch measure detection, or agreement with the way the report was drawn? What would a planner see for a day of readings? Are the long loaded stretches the report leaves out failures or something else? Withdrawing a train takes two hours, so the operator needs an alert at least that long before the reported end of a leak. An alert therefore counts as useful from 24 hours before a reported start until 2 hours before its end.

## The data

`data/metropt3_bins_10min.csv.bz2` is the full MetroPT-3 log (UCI dataset 791), 1,516,948 readings of fifteen signals from February 1 to September 1, 2020, reduced to 30,697 ten minute bins. Of those, 24,500 are usable, 79.8% of the period, and the rest have no readings or frozen logger output. The four reported air leaks last 24.0, 6.5, 52.5 and 4.5 hours. The usable bins split into 23,359 healthy ones, 856 in a warning zone and 285 late, so warning bins make up only 3.5% of the warning and healthy bins.

`data/metropt3_sample.csv.gz` keeps every third raw reading, 33,915 in all, from two days before each reported leak to twelve hours after it. The checks that need raw readings use it, such as the healthy sawtooth, a bin recomputed by hand and the example windows, and it also shows how far a sample built around failures distorts every rate. `data/metropt2_bins_10min.csv.bz2` is the full MetroPT2 log of 2022 from the same operator, reduced to 13,104 ten minute bins, and is used only to test the chosen rule. [DATA_SOURCES.md](DATA_SOURCES.md) has the sources, licences and citations, how the bins were made, the columns and the audit of each file.

## Results

In the Training and Evaluation notebook, eight detectors run through the same protocol on the full log, two rules that fit nothing, two CUSUM control charts, IsolationForest, an autoencoder and two configurations of gradient boosting. Each fold holds out one reported leak, with the time around it and a day of purge on each side. The alert threshold for each budget is chosen on the other folds alone, and the alerts are judged against the report. After an alert a unit stays quiet for 12 hours. The intervals are exact 95% intervals, binomial for leaks caught and Poisson for the false alert rate, over 162.2 days of healthy running. Delay is measured from the reported start, since the reported ends are the operator's estimates, and the range based F1 follows Tatbul et al. (2018).

| Detector | Leaks caught (95% interval) | False alerts | Per 30 days (95% interval) | Median hours after the start | Median hours left | Range F1 |
|---|---|---|---|---|---|---|
| Duty cycle rule (share of the last hour loaded) | 2 of 4 (0.27 to 3.73) | 11 | 2.03 (1.02 to 3.64) | 0.83 | 14.41 | 0.24 |
| Run length rule (hours loaded without a break, chosen) | 3 of 4 (0.78 to 3.97) | 8 | 1.48 (0.64 to 2.92) | 1.67 | 21.82 | 0.48 |
| CUSUM chart on the loaded share | 2 of 4 (0.27 to 3.73) | 15 | 2.77 (1.55 to 4.58) | 5.08 | 33.16 | 0.30 |
| CUSUM chart on idle decay | 1 of 4 (0.03 to 3.22) | 8 | 1.48 (0.64 to 2.92) | 9.17 before | 13.67 | 0.17 |
| IsolationForest | 3 of 4 (0.78 to 3.97) | 12 | 2.22 (1.15 to 3.88) | 8.17 | 15.82 | 0.38 |
| Autoencoder (seven analog signals) | 1 of 4 (0.03 to 3.22) | 1 | 0.18 (0.00 to 1.03) | 33.83 | 18.67 | 0.20 |
| Gradient boosting (warning window) | 2 of 4 (0.27 to 3.73) | 8 | 1.48 (0.64 to 2.92) | 4.84 | 10.40 | 0.26 |
| Gradient boosting (24 hours before each start) | 0 of 4 (0.00 to 2.41) | 8 | 1.48 (0.64 to 2.92) | none | none | 0.00 |

Every interval overlaps every other, so the race is a tie. The run length rule is chosen under a selection rule fixed before the first run, which ranks by most leaks caught, then fewest false alerts, then most warning. Dropping leak 2 alone would hand the win to IsolationForest. The rule fires 2.2, 1.3 and 1.7 hours into leaks 1 to 3 and misses leak 4, because that fold's threshold of 4.83 hours is longer than the 2.5 hours the leak leaves before the operator's two. Replayed on the committed sample, it gives the same alert times to the minute. None of the learned models or charts beats a rule that fits nothing, and the model trained on the day before each leak catches nothing at any budget. Out of fold on the full log, the PR AUC on the warning target is 0.347 for the run length rule, 0.324 for the duty cycle rule, 0.270 for IsolationForest and 0.085 for gradient boosting on the warning window, against a base rate of 0.035.

The CUSUM chart on idle decay, which watches how fast the panel loses pressure while the compressor rests, catches only leak 4, 9.17 hours before its reported start, the one early warning out of fold at the default budget. The autoencoder belongs to the method class Davari et al. (2021) used on this unit. Run on ten minute bins under these folds and this budget, it catches 1 of 4. Their published figures come from raw readings with their own thresholds and scoring, so the two are not set side by side here.

| Budget (false alerts per 30 days) | 0.5 | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| Run length rule, leaks caught | 2 | 2 | 3 | 4 | 4 | 4 | 4 |
| Run length rule, false alerts per 30 days | 0.37 | 1.11 | 1.48 | 1.66 | 3.33 | 5.36 | 5.55 |
| Chosen threshold, hours loaded without a break | 13.33 | 10.21 | 1.34 | 1.34 | 0.83 | 0.33 | 0.33 |

A budget of 3 buys the fourth leak for one more false alarm over seven months. Once a missed leak costs more than 3.66 inspections, the run length rule at a budget of 3 is the cheapest option of any detector at any budget. The default of 2 stays, since picking the budget after seeing all four outcomes would mean choosing on the test.

The labels and the chosen rule come from the same signal, which is the main threat to every figure above. In The Unreported Episodes notebook, the raw readings show that for leaks 2 to 4 each reported start and end falls 3.2 to 14.7 minutes after the compressor began or stopped loading without a break, on the next half hour mark, while leak 1's window is a calendar day. A rule that counts loaded hours, scored against windows drawn around loaded hours, largely measures agreement with the annotator. Detectors that never see the loading do far worse. Besides the idle decay chart's 1 of 4, IsolationForest on the 21 panel pressure inputs alone catches none at the default budget. Out of fold, the evidence of detection that does not rest on the labels' own signal is one leak in four.

Logger gaps are handled explicitly. The run carries across a gap of up to an hour without growing and ends at a longer one, since the log's 49 gaps of 2.5 to 4 hours are mostly the train switched off overnight, after which the compressor refills the system. Tolerances of none and of an hour give identical results, longer ones start to move the thresholds, and in a dropout an hour into a leak the carried run saves the hour already counted. In use a planner sees no data during a gap and a flag on any run carried across one.

Random folds flatter gradient boosting. In the Feature Engineering and Preprocessing notebook, drawing the folds at random takes its PR AUC from 0.872 to 1.000 on the committed sample with three seeds, even with no label in the features and no oversampling. IsolationForest moves by at most 0.008. Under random folds the nearest training bin is ten minutes from the median test bin, and neighboring bins correlate at about 0.99.

The Unreported Episodes notebook looks at six stretches of 4.2 to 21.5 hours of loading without a break, between March 12 and May 20, 2020, that the report does not mention. The chosen rule's false alerts all land on these, 8 alerts on 6 stretches, and the six set the chosen threshold for every budget up to the default. In length and peak oil temperature the stretches match the reported leaks, with Mann Whitney p values of 0.65 and 0.36, but half of the windows on those stretches took the panel pressure below 4 bar, which no reported leak did. If the stretches were failures, the rule would have caught 9 of 10 with no false alert. The 2022 log has no such stretch, with no false alert in 77.0 healthy days at any budget, and its compressor was loaded about half as often in healthy running.

## The notebooks

Read the notebooks in this order. Each one reads its files from `data/` and rebuilds every feature and detector it needs with seed 42, so any notebook also runs on its own. Run times are from the committed run and vary with the load on the machine. Together the notebooks take about five minutes.

| Notebook | Question it answers | Run time |
|---|---|---|
| [Exploratory Data Analysis](notebooks/Predictive_Maintenance_Exploratory_Data_Analysis_%28EDA%29.ipynb) | How much of the log is usable, what does a leak look like, is there anything in the day before it, and does the leak signature appear where the report says nothing? | about 10 seconds |
| [Feature Engineering and Preprocessing](notebooks/Predictive_Maintenance_Feature_Engineering_and_Preprocessing.ipynb) | Do the committed bins match the binning step, do the features look only backwards, what do gaps and frozen output do to the features, and why do random folds flatter one model and not the other? | about 20 seconds |
| [Training and Evaluation](notebooks/Predictive_Maintenance_Training_and_Evaluation.ipynb) | Which detector catches the most leaks within the budget, how sure is that, which leak is missed and why, what do logger gaps cost, can signals the report was not drawn from find the leaks, and what budget should a planner run once a miss has a price? | about three minutes |
| [Scoring the Example Windows](notebooks/Predictive_Maintenance_Scoring_the_Example_Windows.ipynb) | What would a planner see for a day of readings in three windows, how does the rule treat a logger gap, what does the budget change, and why must a window hold 24 hours? | about 10 seconds |
| [The Unreported Episodes](notebooks/Predictive_Maintenance_The_Unreported_Episodes.ipynb) | Were the reported windows drawn from the loading signal, are the six long loaded stretches the report leaves out failures, how do the stretches shape the results, and does the 2022 log have any? | about 90 seconds |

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
| Language | Python 3.13, the version of the committed run (`requires-python` allows 3.12 and later) |
| Environment | uv with `uv.lock`, `package = false` |
| Data | pandas, NumPy |
| Detectors and metrics | scikit-learn (IsolationForest, histogram gradient boosting, an MLP autoencoder, average precision, ROC AUC), two CUSUM charts and two rules that fit nothing, and a range based F1 after Tatbul et al. (2018) |
| Statistics | SciPy (exact binomial and Poisson intervals, Mann Whitney test) |
| Threads | threadpoolctl, to keep every fit on one thread |
| Plots | seaborn on matplotlib |
| Notebook execution | Jupyter through nbclient and ipykernel |
| Lint and format | ruff, pre-commit |

## Limitations and next steps

Every result rests on four air leaks on one train's compressor over seven months of 2020, so one leak more or less can reverse the order of the detectors, and every interval is wide. The failure report may be incomplete, its times are the operator's estimates, leak 1's window is exactly one calendar day, and the windows of leaks 2 to 4 follow the loading signal the chosen rule counts, so the labels and the detector are not independent. About one bin in five is missing or frozen, and the logger saw only 6.0 of the 24 hours before leak 1, so any claim of early warning rests on at most three leaks. Only leak 4 shows a precursor. For about 15 hours its panel lost pressure at rest about four times as fast as in healthy running, and a single example cannot be validated.

Every detector here flags a leak that has already begun, apart from the idle decay chart's catch of leak 4's precursor. The run length rule was added after the first run, when the planned duty cycle rule saturated, so its lead is optimistic. Because the six unreported stretches set the chosen thresholds up to the default budget, every precision figure is a lower bound if those stretches are failures. The 2022 test covers one air leak and one oil leak on a compressor that worked about half as hard in healthy running. The rule's clean record there says as much about a quieter compressor as about the rule. The oil level flag is on almost all the time and is left out of every model, and the data has no maintenance history.

Work orders or depot records for the four reported leaks and the six unreported stretches would give labels drawn independently of the loading, settle whether the stretches are failures, and move every threshold and precision figure here. More failures, from more trains or more years, would narrow the intervals enough to rank the detectors. A model of the precursor seen before leak 4 needs more leaks like it before it can be tested. Any scoring of a train should use at least 24 hours of readings, which `score_window` in the Scoring the Example Windows notebook enforces, since a short window can hide a leak from the run length rule and from IsolationForest.
