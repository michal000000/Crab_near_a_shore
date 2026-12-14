import os
from datetime import datetime, timezone
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot
from PyMPDATA import ScalarField, Solver, Stepper, VectorField, Options, boundary_conditions

GRAVITY = 9.81

DOMAIN_LENGTH_Y = 800.0
DEEP_EDGE_DEPTH = 10.0
SHALLOW_EDGE_DEPTH = 1.5
BATHYMETRY_SLOPE_Y = (DEEP_EDGE_DEPTH - SHALLOW_EDGE_DEPTH) / DOMAIN_LENGTH_Y

DEFORMATION_AMPLITUDE = 0.6
DEFORMATION_SIGMA = 70.0
DEFORMATION_INITIAL_X = 200.0
DEFORMATION_Y = 240.0
DEFORMATION_VELOCITY_X = 10.0

SPINUP_MARGIN_TIME = 35.0
SHORE_OBSERVATION_TIME = 60.0

BACKGROUND_WAVE_AMPLITUDE = 0.08
BACKGROUND_WAVE_PERIOD = 35.0

RANDOM_SEED = 42
MIN_BOUNDARY_PERTURBATIONS = 4
MAX_BOUNDARY_PERTURBATIONS = 10
PERTURBATION_AMPLITUDE_RANGE = (0.02, 0.05)
PERTURBATION_PERIOD_RANGE = (25.0, 50.0)
PERTURBATION_GAUSSIAN_WIDTH = 55.0

INITIAL_GRID_SIZE = 16
CONVERGENCE_RELATIVE_THRESHOLD = 0.1
MAX_CONVERGENCE_ITERATIONS = 7
TARGET_WAVE_CFL = 0.45
CFL_CHECK_FREQUENCY = 10
SNAPSHOT_TIME_FRACTIONS = (0.35, 0.7, 1.0)


def linear_wave_travel_time(
    *,
    y_start: float,
    y_end: float,
    deep_depth: float,
    slope_y: float,
    gravity: float,
):
    depth_start = deep_depth - slope_y * y_start
    depth_end = deep_depth - slope_y * y_end
    return float(
        (2.0 * abs(y_end - y_start))
        / (np.sqrt(gravity) * (np.sqrt(depth_start) + np.sqrt(depth_end)))
    )


DEEP_TO_SHORE_TRAVEL_TIME = linear_wave_travel_time(
    y_start=0.0,
    y_end=DOMAIN_LENGTH_Y,
    deep_depth=DEEP_EDGE_DEPTH,
    slope_y=BATHYMETRY_SLOPE_Y,
    gravity=GRAVITY,
)
DEFORMATION_TO_SHORE_TRAVEL_TIME = linear_wave_travel_time(
    y_start=DEFORMATION_Y,
    y_end=DOMAIN_LENGTH_Y,
    deep_depth=DEEP_EDGE_DEPTH,
    slope_y=BATHYMETRY_SLOPE_Y,
    gravity=GRAVITY,
)

SPINUP_TIME = DEEP_TO_SHORE_TRAVEL_TIME + SPINUP_MARGIN_TIME
SIMULATION_TIME = DEFORMATION_TO_SHORE_TRAVEL_TIME + SHORE_OBSERVATION_TIME
DOMAIN_LENGTH_X = 2.0 * DEFORMATION_INITIAL_X + DEFORMATION_VELOCITY_X * SIMULATION_TIME

DEFORMATION_BASE_DEPTH = DEEP_EDGE_DEPTH - BATHYMETRY_SLOPE_Y * DEFORMATION_Y
CRITICAL_VELOCITY_AT_TRACK = float(np.sqrt(GRAVITY * DEFORMATION_BASE_DEPTH))
FROUDE_NUMBER = DEFORMATION_VELOCITY_X / CRITICAL_VELOCITY_AT_TRACK

COARSEST_DX = DOMAIN_LENGTH_X / INITIAL_GRID_SIZE
COARSEST_DY = DOMAIN_LENGTH_Y / INITIAL_GRID_SIZE
MAX_LINEAR_WAVE_SPEED = float(np.sqrt(GRAVITY * DEEP_EDGE_DEPTH))
MAX_BASE_DT = TARGET_WAVE_CFL * min(COARSEST_DX, COARSEST_DY) / MAX_LINEAR_WAVE_SPEED
BASE_TIME_STEPS = max(1, int(np.ceil(SIMULATION_TIME / MAX_BASE_DT)))


def generate_boundary_perturbations(
    *,
    seed: int,
    domain_length_x: float,
    min_count: int,
    max_count: int,
    amplitude_range: tuple,
    period_range: tuple,
    gaussian_width: float,
):
    rng = np.random.default_rng(seed)
    count = int(rng.integers(min_count, max_count + 1))
    centers_x = rng.uniform(0.0, domain_length_x, size=count)
    amplitudes = rng.uniform(amplitude_range[0], amplitude_range[1], size=count)
    periods = rng.uniform(period_range[0], period_range[1], size=count)
    return [
        (float(center_x), float(amplitude), float(period), float(gaussian_width))
        for center_x, amplitude, period in zip(centers_x, amplitudes, periods)
    ]


def periodic_distance(coord, center, period_length):
    return (coord - center + 0.5 * period_length) % period_length - 0.5 * period_length


def make_bathymetry_function(
    *,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    y_grid: np.ndarray,
    deep_depth: float,
    slope_y: float,
    domain_length_x: float,
    amplitude: float,
    sigma: float,
    initial_x: float,
    center_y: float,
    velocity_x: float,
    motion_start_time: float = 0.0,
):
    base_bathymetry = deep_depth - slope_y * y_grid
    gaussian_y = np.exp(-0.5 * ((y_coords - center_y) / sigma) ** 2)
    bathymetry_buffer = np.empty_like(base_bathymetry)

    def bathymetry_at_time(time_seconds: float):
        if amplitude == 0.0:
            return base_bathymetry
        elapsed_motion_time = max(0.0, time_seconds - motion_start_time)
        current_x = initial_x + velocity_x * elapsed_motion_time
        dx_periodic = periodic_distance(x_coords, current_x, domain_length_x)
        gaussian_x = np.exp(-0.5 * (dx_periodic / sigma) ** 2)
        np.multiply(gaussian_x[:, None], gaussian_y[None, :], out=bathymetry_buffer)
        np.multiply(bathymetry_buffer, -amplitude, out=bathymetry_buffer)
        np.add(bathymetry_buffer, base_bathymetry, out=bathymetry_buffer)
        return bathymetry_buffer

    return bathymetry_at_time


def make_boundary_elevation_function(
    *,
    x_coords: np.ndarray,
    domain_length_x: float,
    background_amplitude: float,
    background_period: float,
    perturbations: list,
):
    spatial_profiles = [
        np.exp(-0.5 * (periodic_distance(x_coords, center_x, domain_length_x) / width) ** 2)
        for center_x, _, _, width in perturbations
    ]

    def elevation_at_time(time_seconds: float):
        elevation = np.full_like(
            x_coords,
            background_amplitude * np.sin(2.0 * np.pi * time_seconds / background_period),
        )
        for (_, amplitude, period, _), profile in zip(perturbations, spatial_profiles):
            elevation += amplitude * np.sin(2.0 * np.pi * time_seconds / period) * profile
        return elevation

    return elevation_at_time


def integrate_trapezoid_uniform(values: np.ndarray, step: float, axis: int = 0):
    first = np.take(values, 0, axis=axis)
    last = np.take(values, -1, axis=axis)
    interior = np.take(values, np.arange(1, values.shape[axis] - 1), axis=axis)
    return step * (0.5 * first + np.sum(interior, axis=axis) + 0.5 * last)


class ShallowWaterEquationsIntegratorWithBathymetry:
    def __init__(
        self,
        *,
        h_initial: np.ndarray,
        bathymetry_fn,
        uh_initial: np.ndarray = None,
        vh_initial: np.ndarray = None,
        boundary_elevation_fn=None,
        options: Options = None,
        stepper: Stepper = None,
    ):
        assert np.all(h_initial > 0.0)
        options = options or Options(nonoscillatory=True, infinite_gauge=True)
        self.bathymetry_fn = bathymetry_fn
        self.boundary_elevation_fn = boundary_elevation_fn
        X, Y, grid = 0, 1, h_initial.shape
        if stepper is None:
            stepper = Stepper(options=options, n_dims=len(grid), n_threads=1)
        scalar_kwargs = {
            'boundary_conditions': [
                boundary_conditions.Periodic(),
                boundary_conditions.Extrapolated(),
            ],
            'halo': options.n_halo,
        }
        wall_kwargs = {
            'boundary_conditions': [
                boundary_conditions.Periodic(),
                boundary_conditions.Constant(0),
            ],
            'halo': options.n_halo,
        }
        initial_uh_field = np.zeros(grid) if uh_initial is None else uh_initial.copy()
        initial_vh_field = np.zeros(grid) if vh_initial is None else vh_initial.copy()
        advectees = {
            'h': ScalarField(h_initial.copy(), **scalar_kwargs),
            'uh': ScalarField(initial_uh_field, **wall_kwargs),
            'vh': ScalarField(initial_vh_field, **wall_kwargs),
        }
        self.advector = VectorField(
            (
                np.zeros((grid[X] + 1, grid[Y])),
                np.zeros((grid[X], grid[Y] + 1)),
            ),
            **wall_kwargs,
        )
        self.solvers = {k: Solver(stepper, v, self.advector) for k, v in advectees.items()}
        self._mask = np.empty(grid, dtype=bool)
        self._velocity = np.empty(grid, dtype=float)
        self._surface_elevation = np.empty(grid, dtype=float)
        self._gradient = np.empty(grid, dtype=float)
        self._wave_speed = np.empty(grid, dtype=float)
        self._abs_velocity = np.empty(grid, dtype=float)

    def __getitem__(self, key):
        return self.solvers[key].advectee.get()

    def _compute_surface_gradient(self, *, axis: int):
        elevation = self._surface_elevation
        gradient = self._gradient
        if axis == 0:
            np.subtract(elevation[2:, :], elevation[:-2, :], out=gradient[1:-1, :])
            np.subtract(elevation[1, :], elevation[-1, :], out=gradient[0, :])
            np.subtract(elevation[0, :], elevation[-2, :], out=gradient[-1, :])
            gradient *= 0.5
        else:
            np.subtract(elevation[:, 2:], elevation[:, :-2], out=gradient[:, 1:-1])
            gradient[:, 1:-1] *= 0.5
            np.subtract(elevation[:, 1], elevation[:, 0], out=gradient[:, 0])
            np.subtract(elevation[:, -1], elevation[:, -2], out=gradient[:, -1])

    def _apply_half_rhs(
        self,
        *,
        key: str,
        axis: int,
        current_bathymetry: np.ndarray,
        g_times_dt_over_dxy: float,
    ):
        np.subtract(self['h'], current_bathymetry, out=self._surface_elevation)
        self._compute_surface_gradient(axis=axis)
        self._gradient *= self['h']
        self._gradient *= 0.5 * g_times_dt_over_dxy
        self[key][:] -= self._gradient

    def _update_courant_numbers(
        self,
        *,
        axis: int,
        key: str,
        dt_over_dxy: tuple,
    ):
        self._velocity.fill(0.0)
        np.divide(self[key], self['h'], where=self._mask, out=self._velocity)
        courant_component = self.advector.get_component(axis)
        if axis == 0:
            np.add(self._velocity[:-1, :], self._velocity[1:, :], out=courant_component[1:-1, :])
            np.add(self._velocity[-1, :], self._velocity[0, :], out=courant_component[0, :])
            courant_component[-1, :] = courant_component[0, :]
            courant_component *= 0.5 * dt_over_dxy[0]
        else:
            np.add(self._velocity[:, :-1], self._velocity[:, 1:], out=courant_component[:, 1:-1])
            courant_component[:, 1:-1] *= 0.5 * dt_over_dxy[1]
            courant_component[:, 0] = 0.0
            courant_component[:, -1] = 0.0
        max_abs_courant = max(
            abs(float(courant_component.min())),
            abs(float(courant_component.max())),
        )
        assert max_abs_courant <= 1.0

    def _verify_hyperbolic_cfl(
        self,
        *,
        g: float,
        dt_over_dxy: tuple,
    ):
        np.maximum(self['h'], 0.0, out=self._wave_speed)
        self._wave_speed *= g
        np.sqrt(self._wave_speed, out=self._wave_speed)

        self._abs_velocity.fill(0.0)
        np.abs(self['uh'], out=self._velocity)
        np.divide(self._velocity, self['h'], where=self._mask, out=self._abs_velocity)
        self._abs_velocity += self._wave_speed
        max_cfl_x = float(self._abs_velocity.max()) * dt_over_dxy[0]

        self._abs_velocity.fill(0.0)
        np.abs(self['vh'], out=self._velocity)
        np.divide(self._velocity, self['h'], where=self._mask, out=self._abs_velocity)
        self._abs_velocity += self._wave_speed
        max_cfl_y = float(self._abs_velocity.max()) * dt_over_dxy[1]

        assert max(max_cfl_x, max_cfl_y) < 1.0

    def _apply_deep_boundary_elevation(
        self,
        *,
        time_seconds: float,
        current_bathymetry: np.ndarray,
    ):
        if self.boundary_elevation_fn is None:
            return
        forced_elevation = self.boundary_elevation_fn(time_seconds)
        self['h'][:, 0] = current_bathymetry[:, 0] + forced_elevation

    def _apply_deep_boundary_state(
        self,
        *,
        time_seconds: float,
        current_bathymetry: np.ndarray,
        g: float,
    ):
        if self.boundary_elevation_fn is None:
            return
        forced_elevation = self.boundary_elevation_fn(time_seconds)
        deep_depth = current_bathymetry[:, 0]
        forced_h = deep_depth + forced_elevation
        wave_speed = np.sqrt(g * deep_depth)
        self['h'][:, 0] = forced_h
        self['vh'][:, 0] = forced_h * (wave_speed / deep_depth) * forced_elevation
        self['uh'][:, 0] = 0.0

    def __call__(
        self,
        *,
        nt: int,
        dt: float,
        g: float,
        dt_over_dxy: tuple,
        start_time: float = 0.0,
        cfl_check_frequency: int = 10,
        snapshot_steps: tuple = (),
        eps: float = 1e-7,
    ):
        nx = self['h'].shape[0]
        shore_elevation = np.empty((nt + 1, nx))
        times = np.arange(nt + 1) * dt
        snapshot_step_set = set(snapshot_steps)
        surface_snapshots = []
        bathymetry_snapshots = []
        snapshot_times = []

        for it in range(nt + 1):
            relative_time = it * dt
            global_time = start_time + relative_time
            current_bathymetry = self.bathymetry_fn(global_time)
            if it != 0:
                np.greater(self['h'], eps, out=self._mask)
                for axis, key in enumerate(('uh', 'vh')):
                    self._update_courant_numbers(
                        axis=axis,
                        key=key,
                        dt_over_dxy=dt_over_dxy,
                    )
                if it == 1 or it % cfl_check_frequency == 0:
                    self._verify_hyperbolic_cfl(g=g, dt_over_dxy=dt_over_dxy)
                self.solvers['h'].advance(n_steps=1)
                self._apply_deep_boundary_elevation(
                    time_seconds=global_time,
                    current_bathymetry=current_bathymetry,
                )
                for axis, key in enumerate(('uh', 'vh')):
                    self._apply_half_rhs(
                        key=key,
                        axis=axis,
                        current_bathymetry=current_bathymetry,
                        g_times_dt_over_dxy=g * dt_over_dxy[axis],
                    )
                    self.solvers[key].advance(n_steps=1)
                    self._apply_half_rhs(
                        key=key,
                        axis=axis,
                        current_bathymetry=current_bathymetry,
                        g_times_dt_over_dxy=g * dt_over_dxy[axis],
                    )
                self._apply_deep_boundary_state(
                    time_seconds=global_time,
                    current_bathymetry=current_bathymetry,
                    g=g,
                )

            shore_elevation[it] = self['h'][:, -1] - current_bathymetry[:, -1]
            if it in snapshot_step_set:
                surface_snapshots.append((self['h'] - current_bathymetry).copy())
                bathymetry_snapshots.append(current_bathymetry.copy())
                snapshot_times.append(relative_time)

        return {
            'times': times,
            'shore_elevation': shore_elevation,
            'surface_snapshots': surface_snapshots,
            'bathymetry_snapshots': bathymetry_snapshots,
            'snapshot_times': snapshot_times,
            'final_h': self['h'].copy(),
            'final_uh': self['uh'].copy(),
            'final_vh': self['vh'].copy(),
        }


def run_comparison_experiment(
    *,
    grid_size: int,
    spinup_nt: int,
    measurement_nt: int,
    dt: float,
    perturbations: list,
    options: Options,
    stepper: Stepper,
    cfl_check_frequency: int = 10,
    snapshot_time_fractions: tuple = (),
):
    dx = DOMAIN_LENGTH_X / grid_size
    dy = DOMAIN_LENGTH_Y / grid_size
    dt_over_dxy = (dt / dx, dt / dy)
    spinup_duration = spinup_nt * dt

    x_centers = (np.arange(grid_size) + 0.5) * dx
    y_centers = (np.arange(grid_size) + 0.5) * dy
    x_grid, y_grid = np.meshgrid(x_centers, y_centers, indexing='ij')

    snapshot_steps = tuple(
        sorted({int(round(frac * measurement_nt)) for frac in snapshot_time_fractions})
    )

    boundary_elevation_fn = make_boundary_elevation_function(
        x_coords=x_centers,
        domain_length_x=DOMAIN_LENGTH_X,
        background_amplitude=BACKGROUND_WAVE_AMPLITUDE,
        background_period=BACKGROUND_WAVE_PERIOD,
        perturbations=perturbations,
    )

    reference_bathymetry_fn = make_bathymetry_function(
        x_coords=x_centers,
        y_coords=y_centers,
        y_grid=y_grid,
        deep_depth=DEEP_EDGE_DEPTH,
        slope_y=BATHYMETRY_SLOPE_Y,
        domain_length_x=DOMAIN_LENGTH_X,
        amplitude=0.0,
        sigma=DEFORMATION_SIGMA,
        initial_x=DEFORMATION_INITIAL_X,
        center_y=DEFORMATION_Y,
        velocity_x=DEFORMATION_VELOCITY_X,
        motion_start_time=spinup_duration,
    )

    deformed_bathymetry_fn = make_bathymetry_function(
        x_coords=x_centers,
        y_coords=y_centers,
        y_grid=y_grid,
        deep_depth=DEEP_EDGE_DEPTH,
        slope_y=BATHYMETRY_SLOPE_Y,
        domain_length_x=DOMAIN_LENGTH_X,
        amplitude=DEFORMATION_AMPLITUDE,
        sigma=DEFORMATION_SIGMA,
        initial_x=DEFORMATION_INITIAL_X,
        center_y=DEFORMATION_Y,
        velocity_x=DEFORMATION_VELOCITY_X,
        motion_start_time=spinup_duration,
    )

    spinup_output = ShallowWaterEquationsIntegratorWithBathymetry(
        h_initial=reference_bathymetry_fn(0.0),
        bathymetry_fn=reference_bathymetry_fn,
        boundary_elevation_fn=boundary_elevation_fn,
        options=options,
        stepper=stepper,
    )(
        nt=spinup_nt,
        dt=dt,
        g=GRAVITY,
        dt_over_dxy=dt_over_dxy,
        start_time=0.0,
        cfl_check_frequency=cfl_check_frequency,
    )

    spinup_surface_elevation = (
        spinup_output['final_h'] - reference_bathymetry_fn(spinup_duration)
    )
    deformed_h_initial = (
        deformed_bathymetry_fn(spinup_duration) + spinup_surface_elevation
    )

    deformed_output = ShallowWaterEquationsIntegratorWithBathymetry(
        h_initial=deformed_h_initial,
        uh_initial=spinup_output['final_uh'],
        vh_initial=spinup_output['final_vh'],
        bathymetry_fn=deformed_bathymetry_fn,
        boundary_elevation_fn=boundary_elevation_fn,
        options=options,
        stepper=stepper,
    )(
        nt=measurement_nt,
        dt=dt,
        g=GRAVITY,
        dt_over_dxy=dt_over_dxy,
        start_time=spinup_duration,
        cfl_check_frequency=cfl_check_frequency,
        snapshot_steps=snapshot_steps,
    )

    reference_output = ShallowWaterEquationsIntegratorWithBathymetry(
        h_initial=spinup_output['final_h'],
        uh_initial=spinup_output['final_uh'],
        vh_initial=spinup_output['final_vh'],
        bathymetry_fn=reference_bathymetry_fn,
        boundary_elevation_fn=boundary_elevation_fn,
        options=options,
        stepper=stepper,
    )(
        nt=measurement_nt,
        dt=dt,
        g=GRAVITY,
        dt_over_dxy=dt_over_dxy,
        start_time=spinup_duration,
        cfl_check_frequency=cfl_check_frequency,
        snapshot_steps=snapshot_steps,
    )

    abs_shore_difference = np.abs(
        deformed_output['shore_elevation'] - reference_output['shore_elevation']
    )
    time_integrated_shore_l1 = integrate_trapezoid_uniform(abs_shore_difference, dt, axis=0)
    space_integrated_shore_l1 = dx * np.sum(abs_shore_difference, axis=1)

    difference_snapshots = [
        deformed_frame - reference_frame
        for deformed_frame, reference_frame in zip(
            deformed_output['surface_snapshots'],
            reference_output['surface_snapshots'],
        )
    ]

    return {
        'grid_size': grid_size,
        'spinup_nt': spinup_nt,
        'nt': measurement_nt,
        'dx': dx,
        'dy': dy,
        'dt': dt,
        'spinup_duration': spinup_duration,
        'x_centers': x_centers,
        'y_centers': y_centers,
        'x_grid': x_grid,
        'y_grid': y_grid,
        'times': deformed_output['times'],
        'time_integrated_shore_l1': time_integrated_shore_l1,
        'space_integrated_shore_l1': space_integrated_shore_l1,
        'difference_snapshots': difference_snapshots,
        'bathymetry_snapshots': deformed_output['bathymetry_snapshots'],
        'snapshot_times': deformed_output['snapshot_times'],
    }


def compute_convergence_metrics(*, coarse_res: dict, fine_res: dict):
    coarse_n = coarse_res['grid_size']
    fine_time_integral_restricted = (
        fine_res['time_integrated_shore_l1'].reshape(coarse_n, 2).mean(axis=1)
    )
    error_along_shore = coarse_res['dx'] * np.sum(
        np.abs(coarse_res['time_integrated_shore_l1'] - fine_time_integral_restricted)
    )

    fine_space_integral_restricted = fine_res['space_integrated_shore_l1'][::2]
    abs_diff_over_time = np.abs(
        coarse_res['space_integrated_shore_l1'] - fine_space_integral_restricted
    )
    error_over_time = integrate_trapezoid_uniform(abs_diff_over_time, coarse_res['dt'], axis=0)

    total_shore_norm_x = fine_res['dx'] * np.sum(fine_res['time_integrated_shore_l1'])
    total_shore_norm_t = integrate_trapezoid_uniform(
        fine_res['space_integrated_shore_l1'],
        fine_res['dt'],
        axis=0,
    )
    relative_error_along_shore = float(error_along_shore / max(total_shore_norm_x, 1e-12))
    relative_error_over_time = float(error_over_time / max(total_shore_norm_t, 1e-12))

    return {
        'coarse_n': coarse_n,
        'fine_n': fine_res['grid_size'],
        'coarse_dx': coarse_res['dx'],
        'coarse_dt': coarse_res['dt'],
        'error_along_shore': float(error_along_shore),
        'error_over_time': float(error_over_time),
        'relative_error_along_shore': relative_error_along_shore,
        'relative_error_over_time': relative_error_over_time,
        'max_relative_error': max(relative_error_along_shore, relative_error_over_time),
    }


def format_sci_latex(value: float):
    mantissa, exponent = f'{value:.2e}'.split('e')
    return f'${mantissa} \\times 10^{{{int(exponent)}}}$'


def save_field_snapshots_figure(*, result: dict, output_path: str):
    snapshots = result['difference_snapshots']
    bathymetries = result['bathymetry_snapshots']
    times = result['snapshot_times']
    vmax = max(float(np.max(np.abs(snapshots))), 1e-4)

    fig, axes = pyplot.subplots(
        1,
        len(snapshots),
        figsize=(11.2, 2.85),
        sharey=True,
        constrained_layout=True,
    )
    if len(snapshots) == 1:
        axes = [axes]

    mesh = None
    for ax, diff_field, bathy_field, snap_time in zip(axes, snapshots, bathymetries, times):
        mesh = ax.pcolormesh(
            result['x_grid'],
            result['y_grid'],
            diff_field,
            cmap='RdBu_r',
            vmin=-vmax,
            vmax=vmax,
            shading='auto',
        )
        ax.contour(
            result['x_grid'],
            result['y_grid'],
            bathy_field,
            levels=8,
            colors='black',
            linewidths=0.55,
            alpha=0.65,
        )
        current_x = (DEFORMATION_INITIAL_X + DEFORMATION_VELOCITY_X * snap_time) % DOMAIN_LENGTH_X
        ax.plot(current_x, DEFORMATION_Y, marker='x', color='black', markersize=6, markeredgewidth=1.4)
        ax.set_title(f'$t = {snap_time:.1f}$ s', fontsize=10)
        ax.set_xlabel('$x$ [m]', fontsize=9)
        ax.tick_params(labelsize=8)

    axes[0].set_ylabel('$y$ [m] (0: głębia, $L_y$: brzeg)', fontsize=9)
    cbar = fig.colorbar(mesh, ax=axes, shrink=0.92, pad=0.015)
    cbar.set_label(r'$\Delta\zeta$ [m]', fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    fig.savefig(output_path, dpi=250)
    pyplot.close(fig)


def save_shore_integrals_figure(*, result: dict, output_path: str):
    fig, (ax_along_shore, ax_over_time) = pyplot.subplots(
        1,
        2,
        figsize=(11.0, 3.05),
        constrained_layout=True,
    )

    ax_along_shore.plot(
        result['x_centers'],
        result['time_integrated_shore_l1'],
        color='navy',
        linewidth=1.8,
    )
    ax_along_shore.set_xlabel('Położenie wzdłuż brzegu $x$ [m]', fontsize=9)
    ax_along_shore.set_ylabel(r'$\int_0^T |\Delta\zeta(t, x, L_y)|\,dt$ [m$\cdot$s]', fontsize=9)
    ax_along_shore.set_title(
        f"Norma $L^1$ na brzegu po czasie ({result['grid_size']}×{result['grid_size']})",
        fontsize=10,
    )
    ax_along_shore.grid(True, alpha=0.3)
    ax_along_shore.tick_params(labelsize=8)

    ax_over_time.plot(
        result['times'],
        result['space_integrated_shore_l1'],
        color='darkred',
        linewidth=1.8,
    )
    ax_over_time.axvline(
        DEFORMATION_TO_SHORE_TRAVEL_TIME,
        linestyle='--',
        color='black',
        linewidth=1.1,
        label=rf'$\tau(y_0 \to L_y) = {DEFORMATION_TO_SHORE_TRAVEL_TIME:.1f}$ s',
    )
    ax_over_time.set_xlabel('Czas od startu odkształcenia $t$ [s]', fontsize=9)
    ax_over_time.set_ylabel(r'$\int_0^{L_x} |\Delta\zeta(t, x, L_y)|\,dx$ [m$^2$]', fontsize=9)
    ax_over_time.set_title(
        f"Norma $L^1$ na brzegu po linii brzegu ({result['grid_size']}×{result['grid_size']})",
        fontsize=10,
    )
    ax_over_time.grid(True, alpha=0.3)
    ax_over_time.legend(fontsize=8)
    ax_over_time.tick_params(labelsize=8)

    fig.savefig(output_path, dpi=250)
    pyplot.close(fig)


def save_convergence_figure(*, history: list, output_path: str):
    coarse_dx_array = np.array([item['coarse_dx'] for item in history])
    rel_errors_shore_array = np.array([item['relative_error_along_shore'] for item in history])
    rel_errors_time_array = np.array([item['relative_error_over_time'] for item in history])

    fig, ax = pyplot.subplots(figsize=(7.2, 3.45), constrained_layout=True)
    ax.loglog(
        coarse_dx_array,
        rel_errors_shore_array,
        marker='o',
        linewidth=1.9,
        label=r'$e_x(\Delta x)$ (norma po linii brzegu)',
    )
    ax.loglog(
        coarse_dx_array,
        rel_errors_time_array,
        marker='s',
        linewidth=1.9,
        label=r'$e_t(\Delta x)$ (norma po czasie)',
    )
    ax.axhline(
        CONVERGENCE_RELATIVE_THRESHOLD,
        linestyle='-.',
        color='green',
        linewidth=1.4,
        label=f'Próg zbieżności ({100.0 * CONVERGENCE_RELATIVE_THRESHOLD:.1f}%)',
    )

    if len(coarse_dx_array) >= 2:
        reference_anchor = max(rel_errors_shore_array[0], rel_errors_time_array[0])
        ax.loglog(
            coarse_dx_array,
            reference_anchor * (coarse_dx_array / coarse_dx_array[0]),
            linestyle='--',
            color='gray',
            label=r'Odniesienie $\mathcal{O}(\Delta x)$',
        )
        ax.loglog(
            coarse_dx_array,
            reference_anchor * (coarse_dx_array / coarse_dx_array[0]) ** 2,
            linestyle=':',
            color='black',
            label=r'Odniesienie $\mathcal{O}(\Delta x^2)$',
        )

    ax.invert_xaxis()
    ax.set_xlabel(r'Krok przestrzenny grubszej siatki $\Delta x$ [m] ($\Delta t \propto \Delta x$)', fontsize=9)
    ax.set_ylabel('Względna norma $L^1$ różnicy', fontsize=9)
    ax.set_title('Zbieżność numeryczna miar wpływu odkształcenia na brzegu', fontsize=10)
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    ax.tick_params(labelsize=8)

    fig.savefig(output_path, dpi=250)
    pyplot.close(fig)


def write_latex_artifacts(
    *,
    main_result: dict,
    history: list,
    perturbation_count: int,
    convergence_reached: bool,
):
    os.makedirs('generated', exist_ok=True)
    commit_sha = os.environ.get('GITHUB_SHA', 'lokalne')[:7]
    run_date = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')

    last_metrics = history[-1]
    if len(history) >= 2:
        final_order_x = (
            f"{np.log2(history[-2]['error_along_shore'] / max(last_metrics['error_along_shore'], 1e-30)):.2f}"
        )
        final_order_t = (
            f"{np.log2(history[-2]['error_over_time'] / max(last_metrics['error_over_time'], 1e-30)):.2f}"
        )
    else:
        final_order_x = 'n/d'
        final_order_t = 'n/d'

    total_l1_norm = float(main_result['dx'] * np.sum(main_result['time_integrated_shore_l1']))
    max_shore_time_int = float(np.max(main_result['time_integrated_shore_l1']))
    max_shore_space_int = float(np.max(main_result['space_integrated_shore_l1']))

    if convergence_reached:
        conv_status = (
            f"Osiągnięto zadany próg względny $\\le {100.0 * CONVERGENCE_RELATIVE_THRESHOLD:.1f}\\%$ "
            f"po {len(history)} iteracjach (siatka końcowa "
            f"${main_result['grid_size']}\\times{main_result['grid_size']}$)."
        )
    else:
        conv_status = (
            f"Osiągnięto limit {MAX_CONVERGENCE_ITERATIONS} iteracji "
            f"(siatka końcowa ${main_result['grid_size']}\\times{main_result['grid_size']}$, "
            f"błąd maksymalny ${100.0 * last_metrics['max_relative_error']:.2f}\\%$)."
        )

    macros = [
        f"\\newcommand{{\\CommitSha}}{{{commit_sha}}}",
        f"\\newcommand{{\\RunDate}}{{{run_date}}}",
        f"\\newcommand{{\\DomainLx}}{{{DOMAIN_LENGTH_X:.1f}}}",
        f"\\newcommand{{\\DomainLy}}{{{DOMAIN_LENGTH_Y:.1f}}}",
        f"\\newcommand{{\\DepthDeep}}{{{DEEP_EDGE_DEPTH:.1f}}}",
        f"\\newcommand{{\\DepthShallow}}{{{SHALLOW_EDGE_DEPTH:.1f}}}",
        f"\\newcommand{{\\BathymetrySlope}}{{{BATHYMETRY_SLOPE_Y:.5f}}}",
        f"\\newcommand{{\\DeformAmp}}{{{DEFORMATION_AMPLITUDE:.2f}}}",
        f"\\newcommand{{\\DeformSigma}}{{{DEFORMATION_SIGMA:.1f}}}",
        f"\\newcommand{{\\DeformXInit}}{{{DEFORMATION_INITIAL_X:.1f}}}",
        f"\\newcommand{{\\DeformY}}{{{DEFORMATION_Y:.1f}}}",
        f"\\newcommand{{\\DeformVel}}{{{DEFORMATION_VELOCITY_X:.1f}}}",
        f"\\newcommand{{\\CritVel}}{{{CRITICAL_VELOCITY_AT_TRACK:.2f}}}",
        f"\\newcommand{{\\FroudeNum}}{{{FROUDE_NUMBER:.2f}}}",
        f"\\newcommand{{\\SpinupTime}}{{{main_result['spinup_duration']:.1f}}}",
        f"\\newcommand{{\\DeepTravelTime}}{{{DEEP_TO_SHORE_TRAVEL_TIME:.1f}}}",
        f"\\newcommand{{\\SimTime}}{{{SIMULATION_TIME:.1f}}}",
        f"\\newcommand{{\\DeformTravelTime}}{{{DEFORMATION_TO_SHORE_TRAVEL_TIME:.1f}}}",
        f"\\newcommand{{\\BgAmp}}{{{BACKGROUND_WAVE_AMPLITUDE:.2f}}}",
        f"\\newcommand{{\\BgPeriod}}{{{BACKGROUND_WAVE_PERIOD:.1f}}}",
        f"\\newcommand{{\\RandomSeedVal}}{{{RANDOM_SEED}}}",
        f"\\newcommand{{\\PerturbCount}}{{{perturbation_count}}}",
        f"\\newcommand{{\\FinalGrid}}{{{main_result['grid_size']}}}",
        f"\\newcommand{{\\FinalDx}}{{{main_result['dx']:.1f}}}",
        f"\\newcommand{{\\FinalDy}}{{{main_result['dy']:.1f}}}",
        f"\\newcommand{{\\FinalDt}}{{{main_result['dt']:.3f}}}",
        f"\\newcommand{{\\MaxShoreTimeInt}}{{{max_shore_time_int:.2f}}}",
        f"\\newcommand{{\\MaxShoreSpaceInt}}{{{max_shore_space_int:.2f}}}",
        f"\\newcommand{{\\TotalShoreLOneNorm}}{{{total_l1_norm:.1f}}}",
        f"\\newcommand{{\\ConvThresholdPct}}{{{100.0 * CONVERGENCE_RELATIVE_THRESHOLD:.1f}}}",
        f"\\newcommand{{\\FinalRelExPct}}{{{100.0 * last_metrics['relative_error_along_shore']:.2f}}}",
        f"\\newcommand{{\\FinalRelEtPct}}{{{100.0 * last_metrics['relative_error_over_time']:.2f}}}",
        f"\\newcommand{{\\FinalOrderX}}{{{final_order_x}}}",
        f"\\newcommand{{\\FinalOrderT}}{{{final_order_t}}}",
        f"\\newcommand{{\\ConvStatusSentence}}{{{conv_status}}}",
    ]
    with open('generated/summary_macros.tex', 'w', encoding='utf-8') as macro_file:
        macro_file.write('\n'.join(macros) + '\n')

    table_lines = [
        '\\begin{table}[H]',
        '\\centering',
        '\\footnotesize',
        '\\caption{Wyniki pętli zbieżności dla zagnieżdżonych siatek przy stałej falowej liczbie Couranta.}',
        '\\begin{tabular}{ccccccccc}',
        '\\toprule',
        'Para siatek & $\\Delta x$ [m] & $\\Delta t$ [s] & $E_x$ [m$^2\\cdot$s] & $e_x$ [\\%] & $E_t$ [m$^2\\cdot$s] & $e_t$ [\\%] & $p_x$ & $p_t$ \\\\',
        '\\midrule',
    ]
    for idx, item in enumerate(history):
        if idx == 0:
            order_x_str = '--'
            order_t_str = '--'
        else:
            prev = history[idx - 1]
            order_x_str = f"{np.log2(prev['error_along_shore'] / max(item['error_along_shore'], 1e-30)):.2f}"
            order_t_str = f"{np.log2(prev['error_over_time'] / max(item['error_over_time'], 1e-30)):.2f}"
        pair_str = f"${item['coarse_n']}\\to{item['fine_n']}$"
        row = (
            f"{pair_str} & {item['coarse_dx']:.1f} & {item['coarse_dt']:.3f} & "
            f"{format_sci_latex(item['error_along_shore'])} & {100.0 * item['relative_error_along_shore']:.2f} & "
            f"{format_sci_latex(item['error_over_time'])} & {100.0 * item['relative_error_over_time']:.2f} & "
            f"{order_x_str} & {order_t_str} \\\\"
        )
        table_lines.append(row)

    table_lines.extend([
        '\\bottomrule',
        '\\end{tabular}',
        '\\end{table}',
    ])
    with open('generated/convergence_table.tex', 'w', encoding='utf-8') as table_file:
        table_file.write('\n'.join(table_lines) + '\n')


def main():
    os.makedirs('figures', exist_ok=True)
    os.makedirs('generated', exist_ok=True)

    shared_options = Options(nonoscillatory=True, infinite_gauge=True)
    shared_stepper = Stepper(options=shared_options, n_dims=2, n_threads=1)

    boundary_perturbations = generate_boundary_perturbations(
        seed=RANDOM_SEED,
        domain_length_x=DOMAIN_LENGTH_X,
        min_count=MIN_BOUNDARY_PERTURBATIONS,
        max_count=MAX_BOUNDARY_PERTURBATIONS,
        amplitude_range=PERTURBATION_AMPLITUDE_RANGE,
        period_range=PERTURBATION_PERIOD_RANGE,
        gaussian_width=PERTURBATION_GAUSSIAN_WIDTH,
    )

    base_dt = SIMULATION_TIME / BASE_TIME_STEPS
    base_spinup_steps = int(round(SPINUP_TIME / base_dt))

    convergence_results = {}
    tested_grid_sizes = [INITIAL_GRID_SIZE]
    convergence_history = []
    convergence_reached = False

    initial_result = run_comparison_experiment(
        grid_size=INITIAL_GRID_SIZE,
        spinup_nt=base_spinup_steps,
        measurement_nt=BASE_TIME_STEPS,
        dt=base_dt,
        perturbations=boundary_perturbations,
        options=shared_options,
        stepper=shared_stepper,
        cfl_check_frequency=CFL_CHECK_FREQUENCY,
        snapshot_time_fractions=SNAPSHOT_TIME_FRACTIONS,
    )
    convergence_results[INITIAL_GRID_SIZE] = initial_result
    print(
        f"Siatka bazowa {INITIAL_GRID_SIZE}x{INITIAL_GRID_SIZE} policzona "
        f"(dx={initial_result['dx']:.1f} m, dt={initial_result['dt']:.3f} s).",
        flush=True,
    )

    current_grid_size = INITIAL_GRID_SIZE
    for iteration_index in range(1, MAX_CONVERGENCE_ITERATIONS + 1):
        next_grid_size = current_grid_size * 2
        refinement_factor = next_grid_size // INITIAL_GRID_SIZE
        dt = base_dt / refinement_factor
        spinup_nt = base_spinup_steps * refinement_factor
        measurement_nt = BASE_TIME_STEPS * refinement_factor

        fine_res = run_comparison_experiment(
            grid_size=next_grid_size,
            spinup_nt=spinup_nt,
            measurement_nt=measurement_nt,
            dt=dt,
            perturbations=boundary_perturbations,
            options=shared_options,
            stepper=shared_stepper,
            cfl_check_frequency=CFL_CHECK_FREQUENCY,
            snapshot_time_fractions=SNAPSHOT_TIME_FRACTIONS,
        )
        coarse_res = convergence_results[current_grid_size]
        coarse_res['difference_snapshots'] = []
        coarse_res['bathymetry_snapshots'] = []

        convergence_results[next_grid_size] = fine_res
        tested_grid_sizes.append(next_grid_size)

        metrics = compute_convergence_metrics(coarse_res=coarse_res, fine_res=fine_res)
        convergence_history.append(metrics)
        current_grid_size = next_grid_size

        pair_label = f"{metrics['coarse_n']}->{metrics['fine_n']}"
        print(
            f"[Iteracja {iteration_index}/{MAX_CONVERGENCE_ITERATIONS}] "
            f"Para {pair_label:>7s} | e_x={100.0 * metrics['relative_error_along_shore']:.2f}% "
            f"| e_t={100.0 * metrics['relative_error_over_time']:.2f}%",
            flush=True,
        )

        if metrics['max_relative_error'] <= CONVERGENCE_RELATIVE_THRESHOLD:
            convergence_reached = True
            break

    main_result = convergence_results[tested_grid_sizes[-1]]
    save_field_snapshots_figure(result=main_result, output_path='figures/field_snapshots.png')
    save_shore_integrals_figure(result=main_result, output_path='figures/shore_l1_integrals.png')
    save_convergence_figure(history=convergence_history, output_path='figures/convergence_study.png')
    write_latex_artifacts(
        main_result=main_result,
        history=convergence_history,
        perturbation_count=len(boundary_perturbations),
        convergence_reached=convergence_reached, 
        f"\\newcommand{{\\InitialGrid}}{{{INITIAL_GRID_SIZE}}}",
    )


if __name__ == '__main__':
    main()
