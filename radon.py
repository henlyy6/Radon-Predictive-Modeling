"""Helpers for radon_analysis.ipynb.

Loading the Airthings export and the outdoor weather, building the daily
table, time-aware cross-validation, and the figures.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.dates import DateFormatter, MonthLocator
from matplotlib.patches import PathPatch
from matplotlib.path import Path as Curve
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"

# --------------------------------------------------------------------------- data

AIRTHINGS_COLUMNS = {
    "recorded": "time",
    "RADON_SHORT_TERM_AVG Bq/m3": "radon",
    "PM2_5 μg/m3": "pm25",
    "CO2 ppm": "co2",
    "HUMIDITY %": "humidity",
    "TEMP °C": "temperature",
    "VOC ppb": "voc",
    "PRESSURE hPa": "pressure",
    "PM1 μg/m3": "pm1",
}
SENSORS = ["pm25", "co2", "humidity", "temperature", "voc", "pressure", "pm1"]


def load_airthings(path: Path = DATA / "airthings_export.csv") -> pd.DataFrame:
    """The Airthings export: one row per sensor reading, indexed by UTC time."""
    df = pd.read_csv(path).rename(columns=AIRTHINGS_COLUMNS)
    df["time"] = pd.to_datetime(df["time"], format="ISO8601")  # about 2% of rows have no seconds
    return df.set_index("time")


def original_table(raw: pd.DataFrame) -> pd.DataFrame:
    """The first version's preprocessing: fill every gap by straight-line
    interpolation between neighbouring rows, then back-fill the start."""
    return raw.interpolate().bfill()


# Oslo-Blindern, the Norwegian Meteorological Institute's main Oslo station.
OSLO_BLINDERN = (59.9423, 10.72)
WEATHER_VARIABLES = [
    "temperature_2m", "relative_humidity_2m", "precipitation", "snowfall", "snow_depth",
    "surface_pressure", "wind_speed_10m", "wind_gusts_10m", "soil_temperature_0_to_7cm",
    "soil_moisture_0_to_7cm", "soil_moisture_7_to_28cm",
]
WEATHER_DECIMALS = {"snow_depth": 2, "soil_m0_7": 3, "soil_m7_28": 3}


def download_weather(start: str = "2024-10-08", end: str = "2025-03-09",
                     place: tuple[float, float] = OSLO_BLINDERN) -> pd.DataFrame:
    """Daily outdoor weather from the Open-Meteo historical archive (ERA5 reanalysis, UTC days)."""
    url = ("https://archive-api.open-meteo.com/v1/archive"
           f"?latitude={place[0]}&longitude={place[1]}&start_date={start}&end_date={end}"
           f"&hourly={','.join(WEATHER_VARIABLES)}&timezone=GMT")
    with urlopen(url) as response:
        hourly = pd.DataFrame(json.load(response)["hourly"])
    hourly["time"] = pd.to_datetime(hourly["time"])
    day = hourly.set_index("time").resample("D")
    daily = pd.DataFrame({
        "t_mean": day["temperature_2m"].mean(),
        "t_min": day["temperature_2m"].min(),
        "t_max": day["temperature_2m"].max(),
        "rh_mean": day["relative_humidity_2m"].mean().round().astype(int),
        "precip": day["precipitation"].sum(),
        "snowfall": day["snowfall"].sum(),
        "snow_depth": day["snow_depth"].mean(),
        "p_mean": day["surface_pressure"].mean(),
        "wind_mean": day["wind_speed_10m"].mean(),
        "gust_max": day["wind_gusts_10m"].max(),
        "soil_t": day["soil_temperature_0_to_7cm"].mean(),
        "soil_m0_7": day["soil_moisture_0_to_7cm"].mean(),
        "soil_m7_28": day["soil_moisture_7_to_28cm"].mean(),
    })
    daily = daily.round({c: WEATHER_DECIMALS.get(c, 1) for c in daily.columns if c != "rh_mean"})
    daily.index = daily.index.rename("date")
    return daily


def load_weather(path: Path = DATA / "weather_oslo_daily.csv") -> pd.DataFrame:
    """Cached daily weather. `download_weather().to_csv(path)` rebuilds it; the archive is
    occasionally revised, so a fresh download can differ slightly in the last decimal."""
    return pd.read_csv(path, parse_dates=["date"], index_col="date")


INDOOR = ["in_co2", "in_co2_max", "in_voc", "in_temperature", "in_humidity", "in_pm25"]
WEATHER = ["t_mean", "t_min", "rh_mean", "precip", "precip_3d", "snowfall", "snow_depth",
           "p_mean", "p_change", "wind_mean", "gust_max", "soil_t", "soil_m0_7", "soil_m7_28"]
BOTH = INDOOR + WEATHER + ["dT"]


def daily_table(raw: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """One row per full UTC day: that day's radon, indoor means and outdoor weather.

    The last 24-hour average reported on a day covers that day, so it is the
    day's radon level, and no two rows share any hours.
    """
    by_day = raw.resample("D")
    day = pd.DataFrame({"radon": by_day["radon"].last()})
    for column in ["co2", "voc", "temperature", "humidity", "pm25"]:
        day[f"in_{column}"] = by_day[column].mean()
    day["in_co2_max"] = by_day["co2"].max()
    day = day.iloc[1:-1]  # the first and last days are partial

    outdoor = weather.copy()
    outdoor["precip_3d"] = outdoor["precip"].rolling(3).sum()
    outdoor["p_change"] = outdoor["p_mean"].diff()
    day = day.join(outdoor, how="left")
    day["dT"] = day["in_temperature"] - day["t_mean"]  # drives the stack effect
    day.index = day.index.rename("date")
    return day


# --------------------------------------------------------------------- validation

def blocked_cv(X: pd.DataFrame, y: pd.Series, make_model: Callable, n_blocks: int = 5,
               embargo: str = "2D") -> pd.Series:
    """Out-of-fold predictions from consecutive time blocks.

    Each block is predicted by a model trained on everything else, minus an
    `embargo` on both sides so no training row overlaps the block in time.
    """
    t = X.index
    edges = np.linspace(0, len(X), n_blocks + 1).astype(int)
    gap = pd.Timedelta(embargo)
    pred = pd.Series(np.nan, index=t, name="prediction")
    for start, stop in zip(edges[:-1], edges[1:], strict=True):
        train = (t < t[start] - gap) | (t > t[stop - 1] + gap)
        model = make_model().fit(X[train], y[train])
        pred.iloc[start:stop] = model.predict(X.iloc[start:stop])
    return pred


def score(y: pd.Series, pred: pd.Series) -> dict[str, float]:
    return {"R²": r2_score(y, pred), "MAE (Bq/m³)": mean_absolute_error(y, pred)}


def anomalies(df: pd.DataFrame, window: int = 7) -> pd.DataFrame:
    """Each value minus its centred 7-day mean: the day-to-day swings without the seasonal drift."""
    return df - df.rolling(window, center=True, min_periods=4).mean()


def correlation(x: pd.Series, y: pd.Series) -> tuple[float, float, float, float]:
    """Pearson r with a 95% interval that allows for day-to-day autocorrelation.

    Returns (r, low, high, effective n), using Bartlett's effective sample size.
    """
    both = pd.concat([x, y], axis=1).dropna()
    a, b = both.iloc[:, 0], both.iloc[:, 1]
    r = a.corr(b)
    rho = a.autocorr(1) * b.autocorr(1)
    n_eff = len(both) * (1 - rho) / (1 + rho)
    half = 1.96 / np.sqrt(n_eff - 3)
    return r, np.tanh(np.arctanh(r) - half), np.tanh(np.arctanh(r) + half), n_eff


# ------------------------------------------------------------------------ figures

THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7",
              "axis": "#c2c2c2", "series": ["#257de0", "#f47230", "#00b894"]},
    "dark": {"surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030",
             "axis": "#474747", "series": ["#338ced", "#e76624", "#00a888"]},
}
WIDTH = 8.0  # inches


def _canvas(theme: dict, height: float, rows: int = 1, top: float = 0.8):
    fig, axes = plt.subplots(rows, 1, figsize=(WIDTH, height), sharex=True, squeeze=False,
                             facecolor=theme["surface"])
    for ax in axes[:, 0]:
        ax.set_facecolor(theme["surface"])
        ax.grid(axis="y", color=theme["grid"], linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(theme["axis"])
        ax.tick_params(colors=theme["ink2"], labelsize=9, length=0, pad=6)
    fig.subplots_adjust(left=0.1, right=0.97, top=top, bottom=0.12)
    return fig, axes[:, 0]


def _titles(fig, theme: dict, title: str, subtitle: str) -> None:
    height = fig.get_figheight()
    fig.text(0.1, 1 - 0.2 / height, title, color=theme["ink"], fontsize=13, fontweight="bold", va="top")
    fig.text(0.1, 1 - 0.5 / height, subtitle, color=theme["ink2"], fontsize=9.5, va="top")


def _label(ax, theme: dict, text: str) -> None:
    ax.set_ylabel(text, color=theme["ink2"], fontsize=9, labelpad=8)


def _months(ax) -> None:
    ax.xaxis.set_major_locator(MonthLocator())
    ax.xaxis.set_major_formatter(DateFormatter("%b %Y"))


def plot_season(daily: pd.DataFrame, theme: dict = THEMES["light"]):
    fig, (top, bottom) = _canvas(theme, 4.8, rows=2, top=0.83)
    _titles(fig, theme, "Radon fell all winter, even as it got colder outside",
            "Daily radon from the Airthings monitor, and outdoor temperature at Oslo-Blindern")
    top.plot(daily.index, daily["radon"], color=theme["series"][0], lw=2, solid_capstyle="round")
    _label(top, theme, "Radon (Bq/m³)")
    top.set_ylim(0, None)
    bottom.plot(daily.index, daily["t_mean"], color=theme["series"][1], lw=2, solid_capstyle="round")
    bottom.axhline(0, color=theme["axis"], lw=0.8)
    _label(bottom, theme, "Outdoor temp. (°C)")
    _months(bottom)
    fig.subplots_adjust(hspace=0.25, bottom=0.08)
    return fig


def _rounded_hbar(ax, y: float, value: float, height: float, color: str, radius_px: float = 4) -> None:
    """A horizontal bar from 0 to `value`: square at the baseline, rounded at the data end."""
    fig = ax.figure
    fig.canvas.draw()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    px_x = ax.bbox.width / (x1 - x0)
    px_y = ax.bbox.height / abs(y1 - y0)
    rx, ry = radius_px / px_x, radius_px / px_y
    rx = min(rx, abs(value) / 2)
    s = np.sign(value) or 1.0
    top, bot = y + height / 2, y - height / 2
    end = value
    verts = [(0, bot), (end - s * rx, bot), (end, bot), (end, bot + ry), (end, top - ry),
             (end, top), (end - s * rx, top), (0, top), (0, bot)]
    codes = [Curve.MOVETO, Curve.LINETO, Curve.CURVE3, Curve.CURVE3, Curve.LINETO,
             Curve.CURVE3, Curve.CURVE3, Curve.LINETO, Curve.CLOSEPOLY]
    ax.add_patch(PathPatch(Curve(verts, codes), facecolor=color, edgecolor="none"))


def plot_validation(scores: pd.Series, theme: dict = THEMES["light"]):
    fig, (ax,) = _canvas(theme, 3.4, top=0.76)
    fig.subplots_adjust(left=0.36, right=0.93, bottom=0.17)
    _titles(fig, theme, "A random split rewards memory, not understanding",
            "R² of the same XGBoost setup under four ways of choosing the test data")
    fig.texts[0].set_x(0.02)
    fig.texts[1].set_x(0.02)
    labels = list(scores.index)[::-1]
    values = scores.values[::-1]
    low = min(-1.0, np.floor((values.min() - 0.5) * 2) / 2)  # room for the value labels
    ax.set_xlim(low, 1.12)
    ax.set_ylim(-0.6, len(values) - 0.4)
    ax.set_yticks(range(len(values)), labels, color=theme["ink"], fontsize=9.5)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=theme["grid"], linewidth=0.8)
    ax.spines["bottom"].set_visible(False)
    ax.axvline(0, color=theme["axis"], lw=1)
    for i, v in enumerate(values):
        _rounded_hbar(ax, i, v, 0.42, theme["series"][0])
        ax.text(v + (0.03 if v >= 0 else -0.03), i, f"{v:.2f}".replace("-", "−"), va="center",
                ha="left" if v >= 0 else "right", color=theme["ink"], fontsize=9.5)
    ax.set_xlabel("R² on the test data (1 = perfect, 0 = no better than the average)",
                  color=theme["ink2"], fontsize=9, labelpad=8)
    return fig


def plot_predictions(predictions: pd.DataFrame, theme: dict = THEMES["light"]):
    """Measured radon against each model's out-of-fold predictions, one panel per model."""
    measured, models = predictions.columns[0], list(predictions.columns[1:])
    fig, axes = _canvas(theme, 2.2 + 1.9 * len(models), rows=len(models), top=0.8)
    _titles(fig, theme, "On unseen months, the models miss most of the ups and downs",
            "Daily radon and out-of-fold predictions from time-blocked cross-validation")
    handles = []
    for i, (ax, name) in enumerate(zip(axes, models, strict=True)):
        (h_model,) = ax.plot(predictions.index, predictions[name], color=theme["series"][i + 1], lw=2,
                             solid_capstyle="round", label=name)
        (h_meas,) = ax.plot(predictions.index, predictions[measured], color=theme["series"][0], lw=2,
                            solid_capstyle="round", label=measured)
        handles += [h_meas] if i == 0 else []
        handles.append(h_model)
        ax.set_ylim(0, predictions.max().max() * 1.05)
        _label(ax, theme, "Radon (Bq/m³)")
    _months(axes[-1])
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.1, 0.875), ncol=len(handles),
               frameon=False, fontsize=9, labelcolor=theme["ink2"], handlelength=1.6)
    fig.subplots_adjust(hspace=0.18, bottom=0.07, top=0.8)
    return fig


def plot_cold_days(swings: pd.DataFrame, theme: dict = THEMES["light"]):
    fig, (ax,) = _canvas(theme, 4.2, top=0.8)
    fig.subplots_adjust(bottom=0.15)
    _titles(fig, theme, "Colder-than-usual days bring more radon",
            "Each dot is one day, compared with the average of the 7 days around it")
    data = swings[["t_mean", "radon"]].dropna()
    ax.scatter(data["t_mean"], data["radon"], s=42, color=theme["series"][0],
               edgecolors=theme["surface"], linewidths=1.5, zorder=3)
    slope, intercept = np.polyfit(data["t_mean"], data["radon"], 1)
    xs = np.linspace(data["t_mean"].min(), data["t_mean"].max(), 2)
    ax.plot(xs, slope * xs + intercept, color=theme["ink2"], lw=2, zorder=4, solid_capstyle="round")
    fit = "Straight-line fit: " + f"{slope:+.1f}".replace("-", "−") + " Bq/m³ per °C"
    ax.text(0.99, 0.97, fit, transform=ax.transAxes, color=theme["ink2"], fontsize=9, ha="right", va="top")
    ax.axhline(0, color=theme["axis"], lw=0.8, zorder=1)
    ax.axvline(0, color=theme["axis"], lw=0.8, zorder=1)
    ax.set_xlabel("Outdoor temperature vs. its 7-day average (°C)", color=theme["ink2"], fontsize=9, labelpad=8)
    _label(ax, theme, "Radon vs. its 7-day average (Bq/m³)")
    return fig


def figure(name: str, plot: Callable, data, folder: Path = FIGURES):
    """Draw a figure in the light theme (returned for display) and save light and dark PNGs."""
    folder.mkdir(exist_ok=True)
    for mode in ("dark", "light"):
        fig = plot(data, THEMES[mode])
        suffix = "" if mode == "light" else "-dark"
        fig.savefig(folder / f"{name}{suffix}.png", dpi=200, facecolor=fig.get_facecolor())
        if mode == "dark":
            plt.close(fig)
    return fig
