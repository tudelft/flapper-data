import re
import pandas as pd
import rerun as rr
import rerun.blueprint as rrb
import numpy as np
from scipy import signal
from scipy.spatial.transform import Rotation as R
import argparse
from flapper_data.data_loader import load, read_mocap_markers, rpm_to_freq
from flapper_data.process_data import OUTPUT_RATE, hinge_position, hovering, top_marker

# Frame definition: x forward, y left, z up
# OptiTrack z,x,y --> x,y,z, switch also for quaternions

TRAIL_SECONDS = 1.5  # length of the trail drawn behind the body
TRAIL_COLOR = [255, 200, 0]

# Wing animation of the processed view. Only the flapping frequency is measured: the
# stroke phase, the amplitude and the wing outline are illustrative.
RPM_COLUMNS = {"left": "onboard.motor.m2_rpm", "right": "onboard.motor.m4_rpm"}
WING_STROKE = np.radians(44)  # sweep of each wing between clap and fully open
WING_SPAN = 0.20  # root to tip [m]
WING_CHORD = 0.09  # [m]
WING_ROOT = np.array([0.0, 0.04, -0.09])  # FRD, right side; used without dihedral markers

# Skeleton of the drone in the body FRD frame, as illustrative as the wings: the fuselage,
# the bar between the wing roots and the four legs
FUSELAGE_BOTTOM = np.array([0.0, 0.0, 0.04])
FOOT = np.array([0.05, 0.05, 0.085])  # the rigid-body origin is 8.5 cm above the floor on the ground
SKELETON = [
    [WING_ROOT * [1, 0, 1], FUSELAGE_BOTTOM],
    [WING_ROOT * [1, -1, 1], WING_ROOT],
    *([FUSELAGE_BOTTOM, FOOT * [x, y, 1]] for x in (1, -1) for y in (1, -1)),
]
SKELETON_COLOR = [200, 200, 200]
MIS_SOLVED_COLOR = [255, 0, 255]

# Dihedral arms of the processed view
DIHEDRAL_CUTOFF = 5  # Hz, low-pass of the dihedral markers; the flapping is at ~12 Hz
ARM_LENGTH = 0.06  # m, as drawn: past the markers
ARC_RADIUS = 0.05  # m, of the drawn angles
ARM_COLORS = {"left": [70, 130, 255], "right": [255, 80, 80]}
HINGE_COLOR = [255, 200, 0]
TOP_MARKER_COLOR = [0, 200, 0]


def trail_view(**kwargs):
    """A 3D view of /flapper/ where /flapper/trail only shows its last TRAIL_SECONDS."""
    trail_range = rrb.VisibleTimeRanges(
        timeline="time",
        start=rrb.TimeRangeBoundary.cursor_relative(seconds=-TRAIL_SECONDS),
        end=rrb.TimeRangeBoundary.cursor_relative(),
    )
    return rrb.Spatial3DView(origin="/flapper/", name="flapper", overrides={"/flapper/trail": trail_range}, **kwargs)


def _calculate_flapping_frequency(signal_window, sample_rate, fft_size, freq_range):
    """Calculate dominant frequency from signal window using FFT."""
    signal = signal_window - np.mean(signal_window)
    padded_signal = np.zeros(fft_size)
    padded_signal[: len(signal)] = signal

    freqs = np.fft.fftfreq(fft_size, 1 / sample_rate)
    fft_vals = np.abs(np.fft.fft(padded_signal))

    mask = (freqs >= freq_range[0]) & (freqs <= freq_range[1])
    valid_freqs = freqs[mask]
    valid_fft = fft_vals[mask]

    if len(valid_freqs) > 0:
        return valid_freqs[np.argmax(valid_fft)]
    return None


def _pt(df, col, i, prefix=""):
    """Read a ZXY OptiTrack point and return it in the rerun XYZ frame."""
    return np.array([
        df[f"{prefix}{col}z"].iloc[i],
        df[f"{prefix}{col}x"].iloc[i],
        df[f"{prefix}{col}y"].iloc[i],
    ])


def _quat(df, col, i, prefix=""):
    """Read a ZXY OptiTrack quaternion and return it in the rerun frame."""
    return np.array([
        df[f"{prefix}{col}z"].iloc[i],
        df[f"{prefix}{col}x"].iloc[i],
        df[f"{prefix}{col}y"].iloc[i],
        df[f"{prefix}{col}w"].iloc[i],
    ])


class FlapperLogger:
    """Encapsulates all Rerun logging for flapper flight data.

    Parameters
    ----------
    df : pd.DataFrame
        Raw OptiTrack data, as returned by data_loader.read_mocap_markers.
    marker_radius, line_radius, axes_radius : float
        Visual sizes for points, lines, and axes.
    show_body, show_wings, show_axes, show_dihedral, show_position : bool
        Toggle individual visualization layers.
    window_size, fft_size, sample_rate : int
        FFT parameters for flapping-frequency estimation.
    freq_range : tuple[float, float]
        Frequency band of interest (Hz).
    """

    BLUEPRINT = rrb.Blueprint(
        rrb.Vertical(
            trail_view(),
            rrb.TimeSeriesView(origin="/dihedral/", name="dihedral", visible=False),
            rrb.TimeSeriesView(origin="/rotations/", name="rotations", visible=False),
            rrb.TimeSeriesView(origin="/frequency/", name="frequency", visible=False),
            rrb.TimeSeriesView(origin="/position/", name="position", visible=True),
            rrb.TimeSeriesView(origin="/accelerations/", name="accelerations", visible=False),
        ),
        collapse_panels=False,
    )

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        marker_radius: float = 0.02,
        line_radius: float = 0.007,
        axes_radius: float = 0.002,
        prefix: str = "",
        yaw_offset: float = 0.0,
        wing_marker_right: int = 2,
        wing_marker_left: int = 3,
        show_body: bool = True,
        show_wings: bool = True,
        show_axes: bool = True,
        show_dihedral: bool = True,
        show_position: bool = True,
        window_size: int = 16,
        fft_size: int = 256,
        sample_rate: int = 100,
        freq_range: tuple[float, float] = (5, 25),
        dihedral_offset_skip: float = 2.0,
        dihedral_offset_window: float = 1.0,
    ):
        self.df = df
        self.prefix = prefix
        self.marker_radius = marker_radius
        self.line_radius = line_radius
        self.axes_radius = axes_radius

        # Pre-compute yaw correction rotation (applied to all quaternions)
        self._yaw_correction = R.from_euler("z", yaw_offset, degrees=True)
        self._wing_marker = {"r": wing_marker_right, "l": wing_marker_left}

        self.show_body = show_body
        self.show_wings = show_wings
        self.show_axes = show_axes
        self.show_dihedral = show_dihedral
        self.show_position = show_position

        self.window_size = window_size
        self.fft_size = fft_size
        self.sample_rate = sample_rate
        self.freq_range = freq_range

        self.dihedral_offset_skip = dihedral_offset_skip
        self.dihedral_offset_window = dihedral_offset_window

        # Flapping-angle history for frequency estimation
        self._angle_values_R: list[float] = []
        self._angle_values_L: list[float] = []

        # Pre-compute number of body markers once
        self._n_body_markers = sum(
            1 for c in df.columns if re.match(rf"^{re.escape(prefix)}fb\d+x$", c)
        )

        # The wing layers need the wing rigid bodies, which only the oldest recordings have
        self._has_wings = any(c.startswith(f"{prefix}fblw") for c in df.columns)

        # Labeled markers on the dihedral arms, only in some of the takes
        self._has_dihedral_markers = f"{prefix}dlx" in df.columns

        # Last valid body position, start of the next trail segment
        self._trail_prev = None

        # Pre-compute per-wing dihedral offsets from initial window
        self._dihedral_offsets = self._calculate_dihedral_offset() if self._has_wings else {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, i: int) -> None:
        """Log all enabled layers for timestep *i*."""
        rr.set_time("time", duration=self.df["time"].iloc[i])

        if self.show_body:
            self._log_body_markers(i)
            self._log_body_strips(i)
            self._log_trail(i)

        if self.show_wings and self._has_wings:
            for wing in ("right", "left"):
                self._log_wing_markers(i, wing)
                self._log_wing_strips(i, wing)

        if self.show_body and self._has_dihedral_markers:
            self._log_dihedral_markers(i)

        if self.show_axes:
            self._log_body_axes(i)

        if self.show_dihedral and self._has_wings:
            self._log_dihedral_frequency(i)
            self._log_dihedral(i)

        if self.show_position:
            self._log_position(i)

    # ------------------------------------------------------------------
    # Body
    # ------------------------------------------------------------------

    def _log_body_markers(self, i: int) -> None:
        p = self.prefix
        for idx in range(1, self._n_body_markers + 1):
            rr.log(
                f"/flapper/fb_body_{idx}",
                rr.Points3D(
                    _pt(self.df, f"fb{idx}", i, p),
                    colors=[0, 255, 0],
                    radii=[self.marker_radius],
                ),
            )
        rr.log(
            "/flapper/fb_body",
            rr.Points3D(
                _pt(self.df, "fb", i, p),
                colors=[0, 255, 0],
                radii=[self.marker_radius],
            ),
        )

    def _log_body_strips(self, i: int) -> None:
        p = self.prefix
        fb = _pt(self.df, "fb", i, p)

        # Connect every marker to the rigid-body pivot
        rr.log(
            "/flapper/fb_body_strips",
            rr.LineStrips3D(
                [[fb, _pt(self.df, f"fb{n}", i, p)] for n in range(1, self._n_body_markers + 1)],
                radii=[self.line_radius],
                colors=[[0, 255, 0]],
            ),
        )

    def _log_trail(self, i: int) -> None:
        """Log the path since the previous sample; the blueprint keeps the last TRAIL_SECONDS."""
        pt = _pt(self.df, "fb", i, self.prefix)
        if np.any(np.isnan(pt)):
            self._trail_prev = None
            return
        if self._trail_prev is not None:
            rr.log(
                "/flapper/trail",
                rr.LineStrips3D([[self._trail_prev, pt]], radii=self.line_radius / 2, colors=TRAIL_COLOR),
            )
        self._trail_prev = pt

    def _log_dihedral_markers(self, i: int) -> None:
        for side, color in (("l", [0, 0, 255]), ("r", [255, 0, 0])):
            rr.log(
                f"/flapper/dihedral_{side}",
                rr.Points3D(_pt(self.df, f"d{side}", i, self.prefix), colors=color, radii=[self.marker_radius]),
            )

    def _log_position(self, i: int) -> None:
        pt = _pt(self.df, "fb", i, self.prefix)
        rr.log("/position/x", rr.Scalars(pt[0]))
        rr.log("/position/y", rr.Scalars(pt[1]))
        rr.log("/position/z", rr.Scalars(pt[2]))

    # ------------------------------------------------------------------
    # Wings
    # ------------------------------------------------------------------

    def _log_wing_markers(self, i: int, wing: str) -> None:
        color = [255, 0, 0] if wing == "right" else [0, 0, 255]
        w = wing[0]
        p = self.prefix
        rr.log(
            f"/flapper/fb_{wing}_wing",
            rr.Points3D(
                _pt(self.df, f"fb{w}w", i, p),
                colors=[255, 0, 255],
                radii=[self.marker_radius],
            ),
        )
        for idx in (1, 2, 3):
            rr.log(
                f"/flapper/fb_{wing}_wing_{idx}",
                rr.Points3D(
                    _pt(self.df, f"fb{w}w{idx}", i, p),
                    colors=color,
                    radii=[self.marker_radius],
                ),
            )

    def _log_wing_strips(self, i: int, wing: str) -> None:
        color = [255, 0, 0] if wing == "right" else [0, 0, 255]
        w = wing[0]
        p = self.prefix
        rr.log(
            f"/flapper/fb_{w}w",
            rr.LineStrips3D(
                [
                    _pt(self.df, f"fb{w}w1", i, p),
                    _pt(self.df, f"fb{w}w2", i, p),
                    _pt(self.df, f"fb{w}w3", i, p),
                ],
                radii=[self.line_radius] * 3,
                colors=[color] * 3,
            ),
        )

    # ------------------------------------------------------------------
    # Body axes
    # ------------------------------------------------------------------

    def _log_body_axes(self, i: int) -> None:
        origin = _pt(self.df, "fb", i, self.prefix)
        quat = _quat(self.df, "fbq", i, self.prefix)
        if np.any(np.isnan(quat)) or np.linalg.norm(quat) == 0:
            return
        r = (R.from_quat(quat) * self._yaw_correction).apply(np.eye(3))

        rr.log(
            "/flapper/axes",
            rr.Arrows3D(
                origins=origin,
                vectors=r * 0.5,
                radii=self.axes_radius,
                colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            ),
        )

    # ------------------------------------------------------------------
    # Dihedral & flapping frequency
    # ------------------------------------------------------------------
    def _calculate_dihedral_offset(self):
        """Compute per-wing forward-component bias in body frame over the initial window.

        Returns a dict mapping wing letter ('l'/'r') to the average forward
        component of top_to_root in the body frame.  Subtracting
        ``offset * forward_body`` from top_to_root each frame zeros the
        dihedral at the start without suffering from arctan2 nonlinearity.
        """
        start_frame = min(
            int(self.dihedral_offset_skip * self.sample_rate), len(self.df)
        )
        end_frame = min(
            start_frame + int(self.dihedral_offset_window * self.sample_rate),
            len(self.df),
        )
        offsets: dict[str, float] = {}

        for wing in ("l", "r"):
            fwd_components: list[float] = []
            for i in range(start_frame, end_frame):
                top_marker = _pt(self.df, "fb1", i, self.prefix)
                quat_body = _quat(self.df, "fbq", i, self.prefix)

                if np.any(np.isnan(quat_body)) or np.linalg.norm(quat_body) == 0:
                    continue

                r = R.from_quat(quat_body, scalar_first=False) * self._yaw_correction
                wing_root = _pt(
                    self.df, f"fb{wing}w{self._wing_marker[wing]}", i, self.prefix
                )

                top_to_root = wing_root - top_marker
                top_to_root_body = r.inv().apply(top_to_root)
                fwd_components.append(top_to_root_body[0])

            offsets[wing] = float(np.mean(fwd_components)) if fwd_components else 0.0

        return offsets


    def _log_dihedral(self, i):
        wings = ["l", "r"]

        p = self.prefix

        top_marker = _pt(self.df, "fb1", i, p)
        quat_body = _quat(self.df, "fbq", i, p)

        if np.any(np.isnan(quat_body)) or np.linalg.norm(quat_body) == 0:
            return
        
        r = R.from_quat(quat_body, scalar_first=False) * self._yaw_correction
        forward_body = r.apply([1, 0, 0])
        lateral_body = r.apply([0, 1, 0])
        up_body = r.apply([0, 0, 1])

        for wing in wings:
            wing_root = _pt(self.df, f"fb{wing}w{self._wing_marker[wing]}", i, p)

            offset = self._dihedral_offsets[wing] * forward_body
            top_to_root = wing_root - top_marker - offset

            lateral_body_oriented =  lateral_body if wing == "l" else -1 * lateral_body

            # Project the vector from the top marker to the wing root to the xy plane
            projected = top_to_root - np.dot(top_to_root, up_body) * up_body
            norm_proj = np.linalg.norm(projected)
            norm_lat = np.linalg.norm(lateral_body_oriented)

            if norm_proj < 1e-9 or norm_lat < 1e-9:
                dihedral_new = 0.0
            else:
                denom = norm_proj * norm_lat
                cos_angle = np.dot(lateral_body_oriented, projected) / denom
                handedness = 1.0 if wing == "l" else  - 1.0
                sin_angle = handedness * np.dot(
                    np.cross(lateral_body_oriented, projected),
                    up_body,
                ) / denom
                dihedral_new = np.arctan2(sin_angle, cos_angle)

            rr.log(f"/dihedral/dihedral_{wing[0].upper()}", rr.Scalars(dihedral_new))

    def _log_dihedral_frequency(self, i: int) -> None:
        p = self.prefix
        body = _pt(self.df, "fb", i, p)
        top_marker = _pt(self.df, "fb1", i, p)
        quat_body = _quat(self.df, "fbq", i, p)

        if np.any(np.isnan(quat_body)) or np.linalg.norm(quat_body) == 0:
            return
        r = R.from_quat(quat_body, scalar_first=False) * self._yaw_correction
        forward_body = r.apply([1, 0, 0])

        for wing, angle_buf, label in (
            ("r", self._angle_values_R, "right"),
            ("l", self._angle_values_L, "left"),
        ):
            wing_root = _pt(self.df, f"fb{wing}w", i, p)
            wing_last = _pt(self.df, f"fb{wing}w3", i, p)

            BA = body - top_marker 
            BC = wing_root - body

            # print(BC, offset)
            norm_dihedral = np.cross(BA, BC)

            wing_vec = wing_last - wing_root
            flapping_angle = np.arcsin(
                np.dot(wing_vec, norm_dihedral)
                / (np.linalg.norm(wing_vec) * np.linalg.norm(norm_dihedral))
            )
            angle_buf.append(flapping_angle)

            if len(angle_buf) >= self.window_size:
                freq = _calculate_flapping_frequency(
                    angle_buf[-self.window_size :],
                    self.sample_rate,
                    self.fft_size,
                    self.freq_range,
                )
                if freq is not None:
                    rr.log(f"/frequency/frequency_{label}", rr.Scalars(freq))


DIHEDRAL_ANGLES = {side: f"optitrack.dihedral_{side}" for side in ("left", "right")}

def processed_blueprint(top: np.ndarray | None = None) -> rrb.Blueprint:
    """Layout of a processed flight; the dihedral views only when given its top_marker."""
    flapper, angles = trail_view(), []
    if top is not None:
        # The arms on the still body, seen from right above the top marker with the nose up
        above = rrb.Spatial3DView(
            origin="/flapper/body",
            contents="/flapper/body/dihedral/**",
            name="dihedral from above (x up, y right)",
            eye_controls=rrb.EyeControls3D(position=(top[0], top[1], top[2] - 0.05), look_target=top, eye_up=(1, 0, 0)),
        )
        flapper = rrb.Vertical(flapper, above, row_shares=[3, 2])
        angles = [
            rrb.TimeSeriesView(origin="/hinge_angle/", name=f"dihedral angle around the hinge, {DIHEDRAL_CUTOFF} Hz [deg]"),
            rrb.TimeSeriesView(origin="/dihedral_angle/", name="dihedral angle, as exported [deg]", visible=False),
        ]
    return rrb.Blueprint(
        rrb.Horizontal(
            flapper,
            rrb.Vertical(
                rrb.TimeSeriesView(origin="/rates/", name="body rates FRD [rad/s]"),
                rrb.TimeSeriesView(origin="/attitude/", name="attitude [rad]"),
                rrb.TimeSeriesView(origin="/position/", name="position NED [m]"),
                rrb.TimeSeriesView(origin="/flapping_frequency/", name="flapping frequency [Hz]"),
                *angles,
                rrb.TimeSeriesView(origin="/velocity/", name="velocity NED [m/s]", visible=False),
                rrb.TimeSeriesView(origin="/dihedral/", name="dihedral markers FRD [m]", visible=False),
            ),
        ),
        collapse_panels=False,
    )


def _wing_strips(df: pd.DataFrame, side: str) -> np.ndarray | None:
    """Outlines of the two wings of one side in the body FRD frame, shape (len(df), 2, 4, 3).

    The wings open and close at the measured flapping frequency, starting from a clap. The
    roots follow the dihedral marker of that side when the flight has one.
    """
    if RPM_COLUMNS[side] not in df:
        return None
    freq = rpm_to_freq(df[RPM_COLUMNS[side]])
    if np.isnan(freq).all():
        return None
    time = df["time"].to_numpy()
    phase = 2 * np.pi * np.concatenate([[0.0], np.cumsum(freq[:-1] * np.diff(time))])
    theta = WING_STROKE / 2 * (1 - np.cos(phase))

    sign = 1.0 if side == "right" else -1.0
    root = np.tile(WING_ROOT * [1, sign, 1], (len(df), 1))
    marker = [f"optitrack.frd.dihedral_{side}.{axis}" for axis in "xyz"]
    if all(c in df for c in marker):
        measured = df[marker].to_numpy()
        seen = np.isfinite(measured).all(axis=1)
        root[seen] = measured[seen]

    chord = np.array([0.0, 0.0, WING_CHORD])  # down the body
    root_bottom = root * [0, 1, 1] + chord  # the trailing edge root stays on the fuselage
    wings = []
    for k in (1.0, -1.0):  # the wing sweeping forward and the one sweeping backward
        along = np.stack([k * np.sin(theta), sign * np.cos(theta), np.zeros_like(theta)], axis=1)
        tip = root + WING_SPAN * along
        wings.append(np.stack([root, tip, root + 0.75 * WING_SPAN * along + chord, root_bottom], axis=1))
    return np.stack(wings, axis=1)


def hinge_angles(df: pd.DataFrame, hinge: np.ndarray, hover: tuple[float, float]):
    """Angle of each dihedral arm around the hinge (x, y in the body FRD frame) [rad].

    Measured from the lateral axis, positive with the arm forward, from the markers
    low-passed at DIHEDRAL_CUTOFF. Returns {side: (angle, zero)}, where zero is the
    median angle while hovering, hover = (start, end) in seconds after takeoff.
    """
    hover_rows = hovering(df, hover)
    b, a = signal.butter(4, DIHEDRAL_CUTOFF, fs=OUTPUT_RATE)
    angles = {}
    for side, sign in (("left", -1), ("right", 1)):
        raw = df[[f"optitrack.frd.dihedral_{side}.{axis}" for axis in "xy"]]
        xy = signal.filtfilt(b, a, raw.interpolate(limit_direction="both").to_numpy(), axis=0)
        xy[raw.isna().any(axis=1)] = np.nan
        angle = np.arctan2(xy[:, 0] - hinge[0], sign * (xy[:, 1] - hinge[1]))
        angles[side] = angle, float(np.nanmedian(angle[hover_rows]))
    return angles


def log_dihedral_arms(df: pd.DataFrame, top: np.ndarray, hover: tuple[float, float]) -> None:
    """Log the hinge, the dihedral arms and their angles, on the body; top is its top_marker."""
    root = "/flapper/body/dihedral"
    hinge = hinge_position(df, top, hover)
    print(f"Dihedral hinge at x {hinge[0] * 1000:.1f}, y {hinge[1] * 1000:.1f}, z {hinge[2] * 1000:.1f} mm")

    def static(path, archetype):
        rr.log(f"{root}/{path}", archetype, static=True)

    static("top_marker", rr.Points3D([top], radii=0.0025, colors=TOP_MARKER_COLOR))
    static("hinge", rr.Points3D([hinge], radii=0.002, colors=HINGE_COLOR))
    # Down from the top marker to the plane of the arms, then forward to the hinge
    static("hinge_offset", rr.LineStrips3D([[top, [*top[:2], hinge[2]], hinge]], radii=0.0004, colors=HINGE_COLOR))

    time = rr.TimeColumn("time", duration=df["time"])
    for side, (angle, zero) in hinge_angles(df, hinge, hover).items():
        sign, color = (1 if side == "right" else -1), ARM_COLORS[side]

        def ray(angle, radius):
            """Point at a radius from the hinge, at an angle from the lateral axis."""
            return hinge + radius * np.stack([np.sin(angle), sign * np.cos(angle), np.zeros_like(angle)], axis=-1)

        static(f"{side}/lateral", rr.LineStrips3D([[hinge, ray(0.0, ARM_LENGTH)]], radii=0.0002, colors=[110, 110, 110]))
        static(f"{side}/hover_zero", rr.LineStrips3D([[hinge, ray(zero, ARM_LENGTH)]], radii=0.0003, colors=[255, 255, 255]))
        static(f"{side}/marker", rr.Points3D.from_fields(radii=0.002, colors=color))
        static(f"{side}/arm", rr.LineStrips3D.from_fields(radii=0.0008, colors=color))
        static(f"{side}/angle", rr.LineStrips3D.from_fields(radii=0.0006, colors=HINGE_COLOR, show_labels=True))

        seen = np.isfinite(angle)
        moving = angle[seen]
        seen_time = [rr.TimeColumn("time", duration=df["time"][seen])]
        marker = df.loc[seen, [f"optitrack.frd.dihedral_{side}.{axis}" for axis in "xyz"]].to_numpy()
        arm = np.stack([np.tile(hinge, (len(moving), 1)), ray(moving, ARM_LENGTH)], axis=1)
        arc = ray(zero + (moving - zero)[:, np.newaxis] * np.linspace(0, 1, 16), ARC_RADIUS)
        labels = [f"{d:+.1f}°" for d in np.degrees(moving - zero)]
        rr.send_columns(f"{root}/{side}/marker", indexes=seen_time, columns=rr.Points3D.columns(positions=marker))
        rr.send_columns(f"{root}/{side}/arm", indexes=seen_time, columns=rr.LineStrips3D.columns(strips=arm))
        rr.send_columns(f"{root}/{side}/angle", indexes=seen_time, columns=rr.LineStrips3D.columns(strips=arc, labels=labels))

        rr.log(f"/hinge_angle/{side}", rr.SeriesLines(colors=color, names=side), static=True)
        rr.send_columns(f"/hinge_angle/{side}", indexes=[time], columns=rr.Scalars.columns(scalars=np.degrees(angle - zero)))


def log_processed(df: pd.DataFrame) -> None:
    """Log a processed flight: the body pose in 3D and the onboard and OptiTrack time series."""
    time = rr.TimeColumn("time", duration=df["time"])

    def series(path, values):
        rr.send_columns(path, indexes=[time], columns=rr.Scalars.columns(scalars=values))

    # The gyro is in x forward, y left, z up
    gyro = np.radians(df[["onboard.gyro.x", "onboard.gyro.y", "onboard.gyro.z"]].to_numpy()) * [1, -1, -1]

    for i, axis in enumerate(("p", "q", "r")):
        series(f"/rates/{axis}/onboard", gyro[:, i])
        series(f"/rates/{axis}/optitrack", df[f"optitrack.frd.{axis}"])
    for angle in ("roll", "pitch", "yaw"):
        series(f"/attitude/{angle}", df[f"optitrack.ned.{angle}"])
    for i, axis in enumerate(("x", "y", "z")):
        series(f"/position/{axis}", df[f"optitrack.ned.{axis}"])
        series(f"/velocity/{axis}", df[f"optitrack.ned.vel{axis}"])
        for side in ("left", "right"):
            if f"optitrack.frd.dihedral_{side}.{axis}" in df:
                series(f"/dihedral/{side}/{axis}", df[f"optitrack.frd.dihedral_{side}.{axis}"])
    for side, col in RPM_COLUMNS.items():
        if col in df:
            series(f"/flapping_frequency/{side}", rpm_to_freq(df[col]))
    for side, col in DIHEDRAL_ANGLES.items():
        if col in df:
            series(f"/dihedral_angle/{side}", np.degrees(df[col]))

    tracked = df["optitrack.ned.x"].notna().to_numpy()
    pos = df.loc[tracked, ["optitrack.ned.x", "optitrack.ned.y", "optitrack.ned.z"]].to_numpy()
    quat = df.loc[tracked, ["optitrack.ned.qx", "optitrack.ned.qy", "optitrack.ned.qz", "optitrack.ned.qw"]].to_numpy()
    log_flapper(df, tracked, pos, quat)


def log_flapper(df: pd.DataFrame, tracked: np.ndarray, pos: np.ndarray, quat: np.ndarray) -> None:
    """Log the drone in a NED world: its trajectory and trail, and the body with its wings.

    pos and quat (x, y, z, w) are the pose of the FRD body frame at the tracked rows of df.
    """
    t = df.loc[tracked, "time"].to_numpy()

    rr.log("/flapper", rr.ViewCoordinates.FRD, static=True)
    rr.log("/flapper/trajectory", rr.LineStrips3D([pos], radii=0.002, colors=[128, 128, 128]), static=True)
    rr.log(
        "/flapper/body",
        rr.Arrows3D(vectors=np.eye(3) * 0.2, colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]], radii=0.005),
        static=True,
    )
    rr.log("/flapper/body/skeleton", rr.LineStrips3D(SKELETON, radii=0.004, colors=SKELETON_COLOR), static=True)
    rr.send_columns(
        "/flapper/body",
        indexes=[rr.TimeColumn("time", duration=t)],
        columns=rr.Transform3D.columns(translation=pos, quaternion=quat),
    )

    # Trail: one segment per sample, of which the blueprint shows the last TRAIL_SECONDS
    joined = np.diff(t) < 0.05  # no segment across a tracking gap
    rr.log("/flapper/trail", rr.LineStrips3D.from_fields(radii=0.004, colors=TRAIL_COLOR), static=True)
    rr.send_columns(
        "/flapper/trail",
        indexes=[rr.TimeColumn("time", duration=t[1:][joined])],
        columns=rr.LineStrips3D.columns(strips=np.stack([pos[:-1], pos[1:]], axis=1)[joined]),
    )

    # Wings, in the body frame
    time = rr.TimeColumn("time", duration=df["time"])
    for side, color in (("left", [0, 0, 255]), ("right", [255, 0, 0])):
        strips = _wing_strips(df, side)
        if strips is None:
            continue
        path = f"/flapper/body/wing_{side}"
        rr.log(path, rr.LineStrips3D.from_fields(radii=0.002, colors=color), static=True)
        rr.send_columns(
            path,
            indexes=[time],
            columns=rr.LineStrips3D.columns(strips=strips.reshape(-1, 4, 3)).partition([2] * len(df)),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rerun visuals for flapper flight data")
    parser.add_argument(
        "flight",
        help="Flight from flights.yaml: dataset/flight, or the flight name if unique",
    )
    parser.add_argument(
        "--processed",
        action="store_true",
        default=False,
        help="Use processed data instead of raw data",
    )
    parser.add_argument("--save", help="Write a .rrd recording instead of opening the viewer")
    args = parser.parse_args()

    cfg = load(args.flight)

    rr.init("Rerun_Flapper", spawn=not args.save)
    if args.save:
        rr.save(args.save)

    if args.processed:
        df = pd.read_csv(cfg.processed_path)
        top = None
        if DIHEDRAL_ANGLES["left"] in df:
            # The top marker is only in the raw take
            top = top_marker(read_mocap_markers(cfg.mocap_path, cfg.rigid_body)[0])
        rr.send_blueprint(processed_blueprint(top))
        log_processed(df)
        if top is not None:
            log_dihedral_arms(df, top, cfg.dihedral_hover)
    else:
        df, fps = read_mocap_markers(cfg.mocap_path, cfg.rigid_body)
        rr.send_blueprint(FlapperLogger.BLUEPRINT)

        logger = FlapperLogger(
            df,
            sample_rate=int(fps),
            show_body=True,
            show_wings=True,
            show_axes=True,
            show_dihedral=True,
            show_position=True,
        )

        for i in range(len(df)):
            logger.update(i)
