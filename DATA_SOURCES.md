# Data sources

## MetroPT-3 (UCI dataset 791)

| | |
|---|---|
| Files | `data/metropt3_bins_10min.csv.bz2`, 30,697 rows and 29 columns, 1,629,203 bytes compressed and 8,925,280 bytes with LF line endings once decompressed, committed. `data/metropt3_sample.csv.gz`, 33,915 rows and 16 columns, 489,704 bytes compressed and 2,650,995 bytes with LF line endings once decompressed, committed |
| Source | UCI Machine Learning Repository, dataset 791, https://archive.ics.uci.edu/dataset/791/metropt+3+dataset, zip at https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip (218,381,995 bytes, SHA 256 `aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a`). The zip holds `MetroPT3(AirCompressor).csv` and `Data Description_Metro.pdf` |
| What it is | 1,516,948 readings from the air production unit of one Porto metro train, February 1 to September 1, 2020. The unit's compressor feeds the brakes, the suspension and the doors. The logger records at 1 Hz and the published file keeps every tenth reading, so the usual interval is 10 seconds |
| Terms | CC BY 4.0, as the UCI page states. Redistribution and adaptation are allowed with attribution |
| Citation | Davari, N., Veloso, B., Ribeiro, R. P., Gama, J. (2021). MetroPT-3 Dataset. UCI Machine Learning Repository. https://doi.org/10.24432/C5VW3R. UCI also asks for Davari et al. (2021), "Predictive maintenance based on anomaly detection using deep learning for air production unit in the railway industry", IEEE DSAA, https://doi.org/10.1109/DSAA53316.2021.9564181 |
| Accessed | August 29, 2025, the licence read on the UCI page and the zip downloaded the same day |
| SHA 256 | bins `58295a1a77b4cbbb50e56c1ee7c9d2ee2d500223b075b153cca5d69c61d5955a`, sample `6967083d85816265a2b14c253e94ef0be83693600b1497ff02a40127e60e1780` |

The licence allows redistribution with the citation above, but the raw CSV is too large to commit. Two derived files are committed instead, and the notebooks run offline on those.

### How the committed files were made

The sample keeps every third reading, one every 30 seconds, from two days before each reported leak to twelve hours after it, with the timestamp and the fifteen signals renamed to the names below. Values are exactly as in the source.

The bins reduce the whole raw file to ten minute bins, labeled by the bin's end and closed on the right, on a regular grid from the first reading to the last. The binning is the same `bin_readings` step the notebooks define and run on the sample, and the feature engineering notebook checks the committed bins against the sample binned by that step. Each bin holds the mean of every signal, with the mean of `dv_electric` as `load_share`, the lowest, highest and spread of TP3, the highest TP2, oil temperature and motor current, the spread of the motor current, the number of compressor starts (`load_starts`), the idle decay (how fast TP3 falls while the compressor rests, in bar per minute), the gap between TP3 and the reservoirs, the number of readings, the coverage (readings over the usual count, at most 1) and a frozen flag. A bin is frozen when it has at least two readings and every analog signal is constant across it, and the signals of a frozen bin are set to missing. Bins with no readings keep a row with missing signals. The file stores full precision floats, and reading it with `float_precision="round_trip"` gives back the binned values exactly.

### Rebuilding the binned logs

The raw files are too large to commit. With the UCI zip saved as `data/raw/metropt+3+dataset.zip` and the Zenodo file as `data/raw/MetroPT2.csv`, the steps below check both against their published checksums, run the `bin_readings` step of the feature engineering notebook on every reading, and compare the result value by value with the committed bins. They read the notebook's own code rather than a copy, so the two cannot drift apart. MetroPT2 is first thinned to the first reading in each 10 seconds. Saved as a file outside the repository, the steps run from `notebooks/` with `../.venv/bin/python`, and `data/raw/` is ignored by git.

```python
import hashlib
import zipfile

import nbformat
import pandas as pd

notebook = "Predictive_Maintenance_Feature_Engineering_and_Preprocessing.ipynb"
for cell in nbformat.read(notebook, as_version=4).cells[3:5]:
    exec(cell.source)  # settings and feature code, bin_readings among them

RENAME = {
    "TP2": "tp2", "TP3": "tp3", "H1": "h1", "DV_pressure": "dv_pressure",
    "Reservoirs": "reservoirs", "Oil_temperature": "oil_temperature",
    "Motor_current": "motor_current", "COMP": "comp", "DV_eletric": "dv_electric",
    "Towers": "towers", "MPG": "mpg", "LPS": "lps", "Pressure_switch": "pressure_switch",
    "Oil_level": "oil_level", "Caudal_impulses": "caudal_impulses",
}


def verified(path, algorithm, expected):
    digest = hashlib.new(algorithm)
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"{path} does not match the published checksum")
    return path


def rebuilt(readings, committed_path):
    readings = readings.rename(columns=RENAME)[["timestamp", *RENAME.values()]]
    readings["timestamp"] = pd.to_datetime(readings["timestamp"])
    readings[ANALOG + DIGITAL] = readings[ANALOG + DIGITAL].astype(float)
    bins = bin_readings(readings)
    committed = pd.read_csv(
        committed_path, index_col="time", parse_dates=["time"], float_precision="round_trip"
    )
    pd.testing.assert_frame_equal(bins[committed.columns], committed, check_dtype=False, check_freq=False)
    print(committed_path, "rebuilt:", len(bins), "bins match")


zip_path = verified("../data/raw/metropt+3+dataset.zip", "sha256", "aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a")
with zipfile.ZipFile(zip_path) as archive, archive.open("MetroPT3(AirCompressor).csv") as handle:
    rebuilt(pd.read_csv(handle), "../data/metropt3_bins_10min.csv.bz2")

metropt2 = pd.read_csv(
    verified("../data/raw/MetroPT2.csv", "md5", "056e04fd1874eaef4697d6b6657502c3"),
    usecols=["timestamp", *RENAME],
)
first = pd.to_datetime(metropt2["timestamp"]).dt.floor("10s")
rebuilt(metropt2[~first.duplicated()], "../data/metropt2_bins_10min.csv.bz2")
```

### Columns

| Source column | Name here | Unit | What it is |
|---|---|---|---|
| `TP2` | `tp2` | bar | Compressor outlet pressure. Near zero while the compressor rests and about 10 bar while it loads |
| `TP3` | `tp3` | bar | Pneumatic panel pressure. About 8 to 10 bar in healthy running, falling slowly between loads |
| `H1` | `h1` | bar | Pressure drop across the cyclonic separator filter |
| `DV_pressure` | `dv_pressure` | bar | Air dryer tower discharge pressure. Near zero at rest |
| `Reservoirs` | `reservoirs` | bar | Reservoir pressure, close to TP3 |
| `Oil_temperature` | `oil_temperature` | °C | Compressor oil temperature. Healthy median about 63 °C in the full log, up to 89.1 °C during leak 4 |
| `Motor_current` | `motor_current` | A | Current in one phase of the motor. About 5.5 A while loaded |
| `COMP` | `comp` | 0 or 1 | Compressor flag, almost always the opposite of `dv_electric` |
| `DV_eletric` (spelled so in the source) | `dv_electric` | 0 or 1 | 1 when the compressor is loaded. Its bin mean is the loaded share |
| `Towers` | `towers` | 0 or 1 | Which dryer tower is active |
| `MPG` | `mpg` | 0 or 1 | Pressure governor flag |
| `LPS` | `lps` | 0 or 1 | Low pressure switch, documented as active below 7 bar |
| `Pressure_switch` | `pressure_switch` | 0 or 1 | Pressure switch flag, on most of the time |
| `Oil_level` | `oil_level` | 0 or 1 | Documented as active when the oil is low, but on almost all the time. Kept in the files, never a model input |
| `Caudal_impulses` | `caudal_impulses` | 0 or 1 | Flow impulse flag, on most of the time |

The notebooks add trailing means over 1, 6 and 24 hours, six hour extremes, last hour against last day changes and the hours loaded without a break, for 51 model inputs in all. The run of hours loaded without a break is carried across a logger gap of up to an hour, without growing, and ends at a longer gap.

### Failure labels

The file has no labels, so the four failures come from the "Failure Information" table on the UCI page, which matches the one in `Data Description_Metro.pdf`. All four are air leaks. Times are local, as printed in the report, and match the CSV's timestamps. Each notebook defines the four in its setup cell.

| Leak | Start | End | Hours | Maintenance in the report | Used as repaired at |
|---|---|---|---|---|---|
| 1 | April 18, 2020, 00.00 | April 18, 2020, 23.59 | 24.0 | none given | end plus 12 h |
| 2 | May 29, 2020, 23.30 | May 30, 2020, 06.00 | 6.5 | "30Apr at 12.00" | May 30, 2020, 12.00, then end plus 12 h |
| 3 | June 5, 2020, 10.00 | June 7, 2020, 14.30 | 52.5 | June 8, 16.00 | June 8, 2020, 16.00 |
| 4 | July 15, 2020, 14.30 | July 15, 2020, 19.00 | 4.5 | July 16, 00.00 | end plus 12 h |

Transcribing the table took three decisions. The source numbers the rows #1, #1, #3, #4, so the second row is taken as leak 2. Leak 2's maintenance date of "30 Apr" falls a month before the leak and is read as May 30. Leak 1 has no maintenance entry, so its window is the whole calendar day. A unit counts as faulty until the reported repair or 12 hours after the end, whichever is later. The report does not say how its windows were drawn. For leaks 2 to 4 every reported start and end comes 3.2 to 14.7 minutes after the compressor began or stopped loading without a break, on the next half hour mark, as the unreported episodes notebook shows from the raw readings, so those windows appear to have been read off the loading signal. Leak 1's window is a calendar day. The operator's requirement of an alert at least two hours before the train stops working comes from Veloso et al. (2022), "The MetroPT dataset for predictive maintenance", Scientific Data 9, 764, https://doi.org/10.1038/s41597-022-01877-3.

### Data audit

The counts come from the exploratory notebook.

| Check | Value |
|---|---|
| Readings and bins | 1,516,948 readings in 30,697 ten minute bins |
| Bins with no readings | 5,175 |
| Frozen bins | 1,022, 170.3 hours, the longest stretch on April 17 before leak 1 |
| Usable bins | 24,500, 79.8% of the period |
| Usable hours in the 24 before each start | 6.0, 21.0, 24.0 and 17.0 for leaks 1 to 4 |
| Usable bins by zone | 23,359 healthy, 856 warning, 285 late |
| Compressor loaded | 15.2% of usable readings, against 42.2% in the sample |
| Oil level flag on | 97.3% to 100% of readings each month from February to July, 44.7% in August |
| Stretches of 3 hours or more loaded without a break | 11, five inside reported leaks and six the report does not mention |

The sample is far from an average stretch of the log. It holds 1,607 usable bins, including all 856 warning bins of the full log but only 488 of its healthy ones, so 63.7% of its warning and healthy bins are warning, against 3.5% in the full log. Its healthy bins do look like the full log's healthy running, with a median loaded share of 11.5% against 11.0% and oil at 64.6 against 63.2 °C. The distortion lies in the mix of zones, while each zone looks as it does in the full log. None of the six unreported stretches falls inside it.

### What the data cannot show

The log covers one compressor on one train in Porto over seven months of 2020, a period that includes the pandemic restrictions of spring 2020, when service patterns may have changed. Nothing here describes a fleet, another climate or another kind of train, and every threshold would need to be set again on another operator's data.

All four failures are air leaks, so nothing here can detect an oil leak, a motor fault or a valve failure. The report may be incomplete, and its times are the operator's estimates. No maintenance history is published, so the six long loaded stretches the report does not mention cannot be checked against work orders.

The ten minute bins hide anything shorter than a bin, and the frozen flag only catches bins in which every analog signal is constant, so one sensor stuck while the others move would pass.

## MetroPT2 (Zenodo record 7766691)

| | |
|---|---|
| File | `data/metropt2_bins_10min.csv.bz2`, 13,104 rows and 29 columns, 753,576 bytes compressed and 4,128,796 bytes with LF line endings once decompressed, committed |
| Source | Zenodo record 7766691, https://zenodo.org/records/7766691, file `MetroPT2.csv` (1,209,663,443 bytes, MD5 `056e04fd1874eaef4697d6b6657502c3` as Zenodo publishes it) |
| What it is | The air production unit of a Porto metro train of the same operator, April 28 to July 28, 2022, logged at 1 Hz, with the fifteen MetroPT-3 signals, a flowmeter and four GPS columns |
| Terms | CC BY 4.0, the record's licence field. Redistribution and adaptation are allowed with attribution |
| Citation | Veloso, B., Gama, J., Ribeiro, R. P., Pereira, P. M. (2022). MetroPT2, A Benchmark dataset for predictive maintenance. Zenodo. https://doi.org/10.5281/zenodo.7766691 |
| Accessed | August 29, 2025, the licence and the failure table read from the Zenodo record and the file downloaded the same day |
| SHA 256 | `eb99b53686a4a3dbd46094fed0ab416c3cb784573b64be3cf49d561a983480ff` |

The record's title has a colon after "MetroPT2", replaced here with a comma.

### How the committed file was made

Of the 7,116,940 rows, the first reading in each 10 seconds was kept, 705,563 readings from April 28, 2022, at 12.33 to July 28, 2022, at 12.24, so the bins see the same sampling as MetroPT-3. The flowmeter and GPS columns were dropped, since no model here has seen those columns. The kept readings then went through the binning used for MetroPT-3, with the same 29 columns.

### Failure labels

The record's "Failure Information" table lists an air leak on June 4, 2022, from 10.19 to 14.22, and an oil leak from July 11, 2022, at 10.10 to July 14, 2022, at 10.22. With no repair times in the table, each unit counts as faulty until 12 hours after the reported end. The Unreported Episodes notebook defines both in the cell that reads the file.

### Data audit

The file has 13,104 bins, 11,846 with readings and none frozen, which leaves 11,083 healthy usable bins, 77.0 days. The compressor was loaded in 7.3% of the kept readings, against 16.1% of the raw MetroPT-3 readings, and in healthy running it never stayed loaded for as long as 20 minutes. The oil level flag is on in 100%, 100%, 98.8% and 88.9% of readings from April to July.

### What the data cannot show

The file comes from the same operator two years later, so it tests a new period with the same fleet, climate and operator, and the logs cannot show whether the two years come from the same train. Of its two failures, one is an oil leak that no detector here was built for, so the result is a count out of two. The file is used only to replay the chosen rule, never to fit or tune anything.

## Looked at and not used

* MetroPT, the first 2022 release (Zenodo record 6854240, CC BY 4.0), overlaps MetroPT2 in time, so MetroPT2 is used instead of both.
* SCANIA Component X (researchdata.se, CC BY 4.0) has many trucks and many failures, which would narrow the intervals, but it is not rail and its features are anonymized histograms.
* NASA C-MAPSS turbofan degradation is simulated engines with remaining useful life targets, not rail and not real failures, and its catalog entry states no licence.
* UCI AI4I 2020 predictive maintenance is synthetic, with no devices or dates.
* The Kaggle "predictive maintenance dataset" of 124,494 daily rows from 1,169 devices names no original source and no licence, so it was not downloaded.
* No public, licensed sensor dataset for rolling stock in Kenya or elsewhere in Africa could be found.
