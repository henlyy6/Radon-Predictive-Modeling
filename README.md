# Radon Predictive Modeling

**Can an air-quality monitor's other sensors predict indoor radon?** The first version of this project said yes, with an XGBoost model scoring R² = 0.915. This version shows why that number was wrong, what a fair test gives, and what five months of data do say about radon.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/validation-dark.png">
  <img alt="Bar chart of R² for the same XGBoost setup: random split with 7 sensors {{XGB_ORIGINAL}}, random split with only the timestamp {{XGB_TIMESTAMP}}, final 20% held out {{XGB_FINAL}}, five time blocks {{XGB_BLOCKS}}" src="figures/validation.png">
</picture>

## Summary

- **The 0.915 came from leakage.** Airthings reports radon as a rolling 24-hour average that updates hourly, so readings an hour apart are almost identical (correlation 0.995). A random 80/20 split puts each test row's neighbours in the training set. Given **only the timestamp**, the same model scores R² = {{XGB_TIMESTAMP}}.
- **On time the model hasn't seen, the indoor sensors don't predict radon.** Trained on the first 80% of the record and tested on the rest, XGBoost scores R² = {{XGB_FINAL}}. Below 0 means worse than always guessing the average.
- **Outdoor weather adds a modest signal.** With one row per day, Oslo weather and time-blocked cross-validation, the best model (ridge regression on indoor and weather data) reaches R² = 0.16. Its typical error is 42 Bq/m³, against 50 for always guessing the average.
- **The physics shows up in the day-to-day swings.** Colder-than-usual days bring more radon, about 4.7 Bq/m³ per °C (r = −0.30, 95% CI −0.44 to −0.15). That fits the stack effect: warm indoor air rises and draws soil gas in. Windy and wet days bring slightly less. The effect is real but small, and nothing measured here explains the slide from about 160 Bq/m³ in October to about 50 in March.

## Data

- **Indoor:** an Airthings monitor at home in the Oslo area, 11 October 2024 to 9 March 2025. That's 96,347 rows of radon, CO₂, VOC, PM1, PM2.5, temperature, humidity and air pressure, with each sensor on its own rows. Timestamps are UTC.
- **Outdoor:** daily weather for Oslo-Blindern (temperature, humidity, rain, snow, pressure, wind, and soil temperature and moisture). It comes from the [Open-Meteo](https://open-meteo.com) historical weather API (ERA5 reanalysis) and is licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/season-dark.png">
  <img alt="Daily radon falling from about 160 to about 50 Bq/m³ between October and March, above outdoor temperature at Oslo-Blindern" src="figures/season.png">
</picture>

## Method

1. **Reproduce the original model.** Interpolate between rows, then train XGBoost with default settings on a random 80/20 split.
2. **Test the split itself.** Train the same model on the timestamp alone. Then test on time it has never seen: the final 20% of the record, and 5 consecutive time blocks with a 1-day gap on each side.
3. **Make the test fair.** Use one row per day, since the last 24-hour average of a day is that day's radon, so no two rows overlap. Add outdoor weather, and run time-blocked cross-validation: 5 blocks of about a month, each predicted by a model trained on the others, with a 2-day gap on each side. Compare everything with always predicting the training average.
4. **Look at the swings.** Subtract each variable's 7-day centred average and correlate what's left. The 95% intervals allow for day-to-day autocorrelation.

## Results

Daily radon, time-blocked cross-validation (148 days):

| Features | Model | R² | MAE (Bq/m³) |
|---|---|---:|---:|
| None | Training average | −0.17 | 50.1 |
| Indoor sensors | Ridge regression | −0.31 | 52.1 |
| Indoor sensors | XGBoost | {{XGB_IN_R2}} | {{XGB_IN_MAE}} |
| Outdoor weather | Ridge regression | −0.06 | 47.3 |
| Outdoor weather | XGBoost | {{XGB_WX_R2}} | {{XGB_WX_MAE}} |
| Indoor + weather | Ridge regression | **0.16** | **41.7** |
| Indoor + weather | XGBoost | {{XGB_BOTH_R2}} | {{XGB_BOTH_MAE}} |

Even the training average scores below 0 here, because each month's radon level differs from the average of the other months.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/predictions-dark.png">
  <img alt="Measured daily radon against out-of-fold predictions from ridge regression and XGBoost" src="figures/predictions.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/cold_days-dark.png">
  <img alt="Scatter of daily radon against outdoor temperature, both relative to their 7-day averages, with a downward-sloping fit" src="figures/cold_days.png">
</picture>

## What would make it work

- **More time.** At least a full year, so the model sees the seasonal cycle instead of a single winter.
- **Better radon resolution.** The hourly samples behind the 24-hour average, or a faster sensor. Airthings itself advises judging radon on averages of 30 days or more, because short-term values fluctuate a lot.
- **Weather measured at the house.** Including wind direction and frost depth, at hourly resolution.
- **More homes,** to separate what's general from what's specific to one building.

## Lessons

- When neighbouring rows overlap in time, split by time, never at random.
- Check what a trivial model (the timestamp, the average) scores under the same split. If it scores well, the split is leaking.
- Know what your sensor reports. A rolling average is not a fresh measurement.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook radon_analysis.ipynb
```

| Path | Contents |
|---|---|
| `radon_analysis.ipynb` | The full analysis, with outputs |
| `radon.py` | Data loading, daily table, time-blocked cross-validation, figures |
| `data/airthings_export.csv` | The original Airthings export |
| `data/weather_oslo_daily.csv` | Daily Oslo-Blindern weather (rebuild with `radon.download_weather()`) |
| `figures/` | Charts used here, in light and dark versions |

## License

Code: [MIT](LICENSE). Weather data: [Open-Meteo](https://open-meteo.com), CC BY 4.0.
