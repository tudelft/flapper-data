# -*- coding: utf-8 -*-
"""
code to plot all signals of onboard log csvs (as written by write_to_csv.py),
from either BLHeli or Bluejay (rpm logging) firmware

usage: uv run src/flapper_data/utils/plot_onboard.py ../log_rpm_data/onboard/some_log.csv [more.csv ...]
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator
from scipy.signal import butter, filtfilt

from flapper_data.data_loader import rpm_to_freq

CUTOFF = 10.0  # Hz, low-pass applied to the plotted signals
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb",
    "axes.facecolor": "#fcfcfb",
    "axes.grid": True,
    "grid.color": "#e1e0d9",
    "grid.linewidth": 0.6,
    "axes.edgecolor": "#c3c2b7",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.labelcolor": "#52514e",
    "axes.titlecolor": "#0b0b0b",
    "axes.titleweight": "bold",
    "xtick.color": "#52514e",
    "ytick.color": "#52514e",
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.labelcolor": "#52514e",
    "lines.linewidth": 1.5,
})


def lowpass(signals, cutoff, fs):
    # zero-phase, so the filtered signals are not shifted in time
    b, a = butter(4, cutoff, fs=fs)
    return pd.DataFrame(filtfilt(b, a, signals, axis=0), columns=signals.columns, index=signals.index)


# (title, unit, {legend label: csv column}), covering every variable in the standard
# uSD logging config.txt. Older logs were recorded with fewer variables (no rate
# setpoints, no RPM, no m4, no vbat/z), so missing columns are skipped and panels
# with nothing left are dropped. The flapping frequency is derived from the motor RPM,
# see add_flapping_frequency.
PANELS = [
    ("Controller attitude", "deg", {k: f"controller.{k}" for k in ("roll", "pitch", "yaw")}),
    ("Controller rate setpoint", "deg/s", {k: f"controller.{k}Rate" for k in ("roll", "pitch", "yaw")}),
    ("Thrust command", "", {"thrust": "controller.cmd_thrust"}),
    ("Accelerometer", "g", {k: f"acc.{k}" for k in "xyz"}),
    ("Gyroscope", "deg/s", {k: f"gyro.{k}" for k in "xyz"}),
    ("Mocap orientation", "quaternion", {k: f"locSrv.{k}" for k in ("qx", "qy", "qz", "qw")}),
    ("Height estimate", "m", {"z": "stateEstimate.z"}),
    ("Motor output", "PWM", {f"m{i}": f"motor.m{i}" for i in range(1, 5)}),
    ("Flapping frequency", "Hz", {side: f"freq_{side}" for side in ("left", "right")}),
    ("Battery", "V", {"vbat": "pm.vbat"}),
]


# Flapping motor of each wing pair
RPM_COLUMNS = {"left": "motor.m2_rpm", "right": "motor.m4_rpm"}


def add_flapping_frequency(data):
    # converted before the low-pass, so the RPM dropouts are interpolated instead of filtered
    for side, col in RPM_COLUMNS.items():
        if col in data:
            data[f"freq_{side}"] = rpm_to_freq(data[col])
    return data


def panels(data):
    groups = []
    for title, unit, columns in PANELS:
        series = {label: data[col] for label, col in columns.items() if col in data}
        if series:
            groups.append((title, unit, series))
    return groups


def plot_file(path):
    data = add_flapping_frequency(pd.read_csv(path))
    t = (data["timestamp"] - data["timestamp"].iloc[0]) / 1000
    signals = lowpass(data.drop(columns="timestamp"), CUTOFF, fs=1 / t.diff().median())
    groups = panels(signals)
    fig, axes = plt.subplots(len(groups), 1, sharex=True, squeeze=False, figsize=(18.5, 9.6), layout="constrained")
    axes = axes[:, 0]
    for ax, (title, unit, series) in zip(axes, groups):
        for (label, values), color in zip(series.items(), COLORS):
            ax.plot(t, values, color=color, label=label)
        ax.set_title(title, loc="left")
        ax.set_ylabel(unit)
        ax.yaxis.set_major_locator(MaxNLocator(3))
        if len(series) > 1:
            # one row on the title line, so a legend never makes its panel taller
            ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=len(series), frameon=False,
                      borderaxespad=0, handlelength=1.2, columnspacing=1.2)
    axes[-1].set_xlabel("time since log start (s)")
    fig.suptitle(path.name, x=0.01, ha="left", fontweight="bold")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path, help="log csv files to plot")
    args = parser.parse_args()
    for path in args.files:
        plot_file(path)
    plt.show()


if __name__ == "__main__":
    main()
