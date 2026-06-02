# Data

The pipeline expects:

```text
data/raw/historical_tropical_storm.csv
```

The source table contains 59,228 observations and these original columns:

```text
FID,YEAR,MONTH,DAY,AD_TIME,BTID,NAME,LAT,LONG,WIND_KTS,PRESSURE,CAT,BASIN,Shape_Leng
```

The CSV is not committed because dataset distribution terms should be checked
separately from the MIT-licensed project code.

## Obtain the file

A course mirror is available at:

```text
https://dq-content.s3.amazonaws.com/251/storm_data.csv
```

Download it with:

```bash
uv run python scripts/download_data.py
```

The related Dataquest course page describes a project that stores storm data
in PostgreSQL:

```text
https://www.dataquest.io/course/postgres-for-data-engineers/
```

The source is a static historical dataset. It spans 1851 through 2008 and is
not a current storm feed.
