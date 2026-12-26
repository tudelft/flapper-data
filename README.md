# flapper-data
Collection of scripts to process data captured with a Flapper Drone: the onboard log and the OptiTrack recording of the same flight are synced and merged into one CSV at 200 Hz.

## Setup and usage

```bash
uv sync                                                    # create the environment
uv run src/flapper_data/data_loader.py                     # list the datasets and flights in flights.yaml
uv run src/flapper_data/process_data.py inplane/lateral_slow01  # process one flight
uv run src/flapper_data/process_data.py inplane                 # process every flight of a dataset (no argument: all datasets not archived)
uv run src/flapper_data/rerun_visuals.py inplane/lateral_slow01 # replay the mocap of a flight in the Rerun viewer
uv run src/flapper_data/rerun_visuals.py inplane/lateral_slow01 --processed  # replay the processed flight instead
uv run src/flapper_data/utils/write_to_csv.py ../datasets/Bluejay/thrust_estimation/onboard/bin --outdir ../datasets/Bluejay/thrust_estimation/onboard  # decode the uSD-card logs in a directory to csv
uv run src/flapper_data/utils/onboard_rerun.py ../datasets/Bluejay/archive/paper_inplane/inplane07.csv  # show every signal of onboard log csvs in Rerun, with the pose streamed to the drone in 3D
uv run src/flapper_data/utils/plot_rl.py <log>.csv                            # plot RL-controller flight logs
```

A flight is named `dataset/flight`; the bare flight name also works when no other dataset has a flight of that name. The dataset folders in `flights.yaml` are relative to `flights.yaml` itself, so they don't depend on the current directory; the paths given to the `utils` scripts are relative to the current directory.

## Data layout

The data lives outside the repository, one folder per dataset (a measurement campaign), e.g. `../datasets/Bluejay/thrust_estimation`:

```
<dataset folder>/
├── onboard/
│   └── <log>.csv                     # e.g. lateral_slow01.csv, decoded uSD-card log
├── mocap/
│   └── <take>.csv                    # e.g. lateral_slow01.csv, OptiTrack (Motive) export
└── processed/
    └── <flight>.csv                  # written by process_data
```

`flights.yaml` lists the datasets, with their folder and flights. Every flight names its `onboard` log and its `mocap` take; several flights can use the same take:

```yaml
datasets:
  inplane:
    folder: ../datasets/Bluejay/archive/inplane
    archived: true
    flights:
      lateral_slow01:      {onboard: lateral_slow01,      mocap: lateral_slow01}  # onboard/lateral_slow01.csv + mocap/lateral_slow01.csv
      longitudinal_slow01: {onboard: longitudinal_slow01, mocap: longitudinal_slow01_dihedral}
```

`../datasets/Bluejay` holds the current datasets (`thrust_estimation`, `reinforcement_learning`, and the new flights flown with low-level setpoints only). The datasets they supersede are kept in `../datasets/Bluejay/archive` (`inplane`, `inplane_extra`, `doublets`, `paper_inplane`, `BLHeli_comparison`); in `flights.yaml` they are marked `archived: true`, so `process_data.py` without arguments skips them, but they are processed when named. The reinforcement learning flights have no mocap take and are not in `flights.yaml`: view them with `onboard_rerun.py` or `plot_rl.py`.

- **onboard/\<log\>.csv**: Crazyflie log at a nominal 200 Hz. It must contain `timestamp` (ms), `gyro.x/y/z` (deg/s) and `controller.cmd_thrust`; `process_data` stops with the names of any that are missing. All columns are carried through to the output unchanged, so datasets can log different variables; the `inplane` logs also hold the controller attitude, the accelerometer, the attitude streamed to the drone (`locSrv.qx/qy/qz/qw`), the motor commands and the RPM of the two flapping motors.
- **mocap/\<take\>.csv**: Motive CSV export at 240 Hz (tested with format version 1.23, Y up), with the rotation as Euler angles or as a quaternion. The pose of the drone's rigid body (`FlapperRL` by default) is used and, in the takes that have them, the two labeled markers on the dihedral arms (`dihedral:left`/`dihedral:right`). The `<take>_dihedral.csv` files are a second export of `<take>.csv` with those markers added.

## Files

| File | What it does |
|---|---|
| `flights.yaml` | Groups the flights by dataset folder and pairs each onboard log with the mocap take of the same flight, plus the processing settings (rigid body name, mocap low-pass, hover window of the dihedral angles), overridable per dataset and per flight. |
| `src/flapper_data/process_data.py` | Main pipeline, described below. |
| `src/flapper_data/rerun_visuals.py` | Replays a flight in the [Rerun](https://rerun.io) viewer. From the raw mocap: body markers, body axes and position, the dihedral markers when the take has them, plus the wing markers, dihedral angle and flapping frequency when the wing rigid bodies were recorded (`FlapperLeftWing`/`FlapperRightWing`, oldest recordings only). With `--processed`: body pose (the body axes and a skeleton of the drone) and trajectory, onboard gyro vs OptiTrack body rates, attitude, position, velocity, the dihedral markers and, when the flight has them, the dihedral angles, and the flapping frequency of each wing pair (from the logged motor RPM, which also drives the wing animation). With `--processed`, the flights with the dihedral markers also show the dihedral arms on the drone, a view of them from above in the body frame, and their angles around the mechanism hinge, 10 mm ahead of the top marker and midway between the dihedral markers (see Processing; markers low-passed at 5 Hz, zero while hovering). The exported angles are around the same hinge, but low-passed at `mocap_cutoff_hz`; their plot is hidden by default. |
| `src/flapper_data/data_loader.py` | Reads `flights.yaml`, and the rigid-body pose and markers from the Motive export. Run it to list the flights. |
| `src/flapper_data/utils/write_to_csv.py` | Decodes every Crazyflie uSD-card binary log in a directory (recognised by the format's magic byte) to `<log>.csv`, using `cfusdlog.py`. Existing csvs are skipped. |
| `src/flapper_data/utils/onboard_rerun.py` | Shows onboard log csvs in the [Rerun](https://rerun.io) viewer, one recording per file, with no mocap take needed: every signal of the log, and the drone in 3D from the pose streamed to it (`locSrv.x/y/z` and `locSrv.qx/qy/qz/qw`), turned to NED and FRD with the angles in degrees. The attitude has the locSrv attitude and the setpoint (`controller.roll/pitch/yaw`), the position the locSrv position, the setpoint (`ctrltarget.x/y/z`, also drawn in 3D while the thrust command is on) and the height estimate (`stateEstimate.z`), the velocity the derivative of the locSrv position (low-passed at 10 Hz), with its magnitude, and the onboard estimate (`stateEstimate.vx/vy/vz`); then the gyro, the flapping frequency of each wing pair (from the motor RPM), the thrust command, the motor outputs, the accelerometer (low-passed at 10 Hz), the battery voltage, the rate setpoints (`controller.*Rate`) and the attitude commands (`controller.cmd_roll/pitch/yaw`), the last two as logged. The time series are in tabs next to the 3D view (attitude, position, controller, actuators, sensors). Older logs show the signals they have; without the locSrv position there is no 3D view. The mocap sometimes mis-solves the rigid body for a few frames and streams that pose (typically half a turn off): a pose whose attitude is more than 60° from the last good one, turned by the gyro since, is not used, and is drawn as a magenta point. |
| `src/flapper_data/utils/plot_rl.py` | Plots RL-controller flight log csvs (logs with the `stateEstimate.*` columns, not the ones in `flights.yaml`) in the `flapper_rl` sim frame, with the fig8 gate crossings and the window where the NN is in control. |

## Processing

1. **OptiTrack, at 240 Hz.** The rigid-body pose is rotated from the Motive frame to NED (body axes FRD). Frames where the rigid body is not tracked or is mis-solved (e.g. orientation flipped for a few frames: the pose is far from the median pose of the surrounding 0.25 s) are dropped and interpolated. Position and quaternion are low-passed (zero phase, `mocap_cutoff_hz`, 30 Hz by default, above the ~16 Hz flapping frequency), then differentiated: the velocity by central differences, the body rates from the relative rotation between neighbouring frames. The dihedral markers are expressed in the body frame with the unfiltered pose of the same frame, mislabeled ones (more than 3 cm from their median position) are dropped, and they are low-passed like the pose.
2. **Sync.** The onboard timestamps are not accurate: the onboard clock runs ~1.1% slow compared to OptiTrack. The pipeline fits `mocap time = scale * onboard time + offset`: the scale and offset that maximise the cross-correlation of the gyro with the OptiTrack body rates, with the offset searched over the whole take. It prints the result and the gyro/OptiTrack correlation while flying (low-passed at 5 Hz), which should be close to 1. If the sync fails, `clock_scale` and `time_offset` can be set per flight in `flights.yaml`.
3. **Merge, at 200 Hz.** The output covers the time both systems were recording, on a uniform 200 Hz grid. Each row takes the nearest onboard sample, unchanged (the log runs at ~199.8 Hz, so a sample is repeated every few seconds), and the OptiTrack states interpolated at that time.
4. **Dihedral angles.** For the flights with the dihedral markers, the angle of each arm is measured from above (in the body x-y plane): the angle of its marker around the hinge of the mechanism, from the lateral axis, positive with the arm forward on both sides. It is zero at its median while hovering, `dihedral_hover` seconds after takeoff (3 to 6 s by default; takeoff is the first sample with thrust). Both arms turn around the same hinge, 10 mm ahead of the top marker and midway between the dihedral markers in hover. OptiTrack sometimes detects the top marker several mm to the side, so its position is the median over the airborne frames where it is within 2 mm of the plane midway between the dihedral markers. The two sides are measured independently. The markers are low-passed at `mocap_cutoff_hz` like the pose, so the angles still show the flapping.

## Output

Each row of `<flight>.csv` is one 200 Hz sample; `time` starts at 0 s. The other columns start with `onboard.` or `optitrack.`:

- `onboard.*`: the columns of the onboard log, unfiltered and in their original units and frames.
- `optitrack.ned.x/y/z` [m]: position of the rigid body in NED (origin at the OptiTrack origin).
- `optitrack.ned.qw/qx/qy/qz`, `optitrack.ned.roll/pitch/yaw` [rad]: attitude of the FRD body frame relative to NED, as a quaternion and as ZYX Euler angles.
- `optitrack.ned.velx/vely/velz` [m/s]: velocity in NED.
- `optitrack.frd.velx/vely/velz` [m/s]: velocity in the body frame.
- `optitrack.frd.p/q/r` [rad/s]: body rates.
- `optitrack.frd.dihedral_left.x/y/z`, `optitrack.frd.dihedral_right.x/y/z` [m]: position of the dihedral markers in the body frame, relative to the rigid-body origin. Only for the flights whose take has these markers.
- `optitrack.dihedral_left`, `optitrack.dihedral_right` [rad]: dihedral angle of each arm, zero while hovering and positive with the arm forward (see Processing). Only for the flights whose take has the dihedral markers.

Rows that fall in a mocap dropout longer than 0.05 s have NaN OptiTrack columns; the same holds for the columns of a dihedral marker while it is not seen.
