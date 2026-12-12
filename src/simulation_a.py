"""Simulation A: charge trajectory and conserved quantities.
Extracted from the supplied final notebook; physics and defaults retained.
"""
# @title
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp
from IPython.display import display

# ============================================================
# MODIFY THESE PARAMETERS
# ============================================================
kappa = 0.5+(96/100)                  # Dimensionless, signed coupling
initial_angle_deg = 30+(96/2)     # Angle between initial r and v
final_time = 5             # Time in units r0/v0

# Compare integrator tolerances with identical initial conditions.
relative_tolerances = [1e-4, 1e-6, 1e-8, 1e-10]
absolute_tolerance_factor = 1e-3  # atol = factor * rtol

# Index of the run used for trajectory and conservation plots.
plot_run_index = -1           # -1 selects the tightest tolerance

method = "DOP853"
number_of_plot_points = 4001

# Stop before reaching the singular monopole position.
minimum_radius = 1e-6




# @title
# ============================================================
# VALIDATION AND INITIAL CONDITIONS
# ============================================================
if not np.isfinite(kappa):
    raise ValueError("kappa must be finite.")
if not 0.0 <= initial_angle_deg <= 180.0:
    raise ValueError("The initial angle must lie between 0 and 180 degrees.")
if not np.isfinite(final_time) or final_time <= 0:
    raise ValueError("final_time must be positive and finite.")
if not 0 < minimum_radius < 1:
    raise ValueError("minimum_radius must lie between 0 and 1.")
if absolute_tolerance_factor <= 0:
    raise ValueError("absolute_tolerance_factor must be positive.")
if number_of_plot_points < 4:
    raise ValueError("Use at least four plot points.")

relative_tolerances = np.asarray(relative_tolerances, dtype=float)
if (
    relative_tolerances.size == 0
    or not np.all(np.isfinite(relative_tolerances))
    or np.any(relative_tolerances < 1e-13)
    or np.any(relative_tolerances >= 1)
):
    raise ValueError("Use relative tolerances between 1e-13 and 1.")

theta0 = np.deg2rad(initial_angle_deg)
cos_theta0 = np.cos(theta0)
sin_theta0 = np.sin(theta0)

# Make exactly radial initial conditions exact in floating point.
if initial_angle_deg == 0.0:
    cos_theta0, sin_theta0 = 1.0, 0.0
elif initial_angle_deg == 180.0:
    cos_theta0, sin_theta0 = -1.0, 0.0

initial_position = np.array([1.0, 0.0, 0.0])
initial_velocity = np.array([cos_theta0, sin_theta0, 0.0])
initial_state = np.concatenate([initial_position, initial_velocity])

theoretical_speed = 1.0
theoretical_J = (
    np.cross(initial_position, initial_velocity)
    - kappa * initial_position
)
theoretical_J_magnitude = np.sqrt(sin_theta0**2 + kappa**2)

# The exact radial relation is r(t)^2 = 1 + 2*cos(theta0)*t + t^2.
# Use it to stop before the singularity for nearly radial,
# inward motion, without modifying the physical force.
integration_end = final_time
if cos_theta0 < 0 and abs(sin_theta0) <= minimum_radius:
    cutoff_time = (
        -cos_theta0
        - np.sqrt(max(0.0, minimum_radius**2 - sin_theta0**2))
    )
    if cutoff_time <= integration_end:
        integration_end = cutoff_time
        print(
            f"Integration ends at t = {integration_end:.9g}, "
            f"where the theoretical radius reaches {minimum_radius:g}."
        )

# Four common times for every tolerance, including the initial state.
observation_times = np.linspace(0.0, integration_end, 4)
plot_times = np.linspace(
    0.0, integration_end, number_of_plot_points
)


# @title
# ============================================================
# EQUATION OF MOTION AND DIAGNOSTICS
# ============================================================
def equation_of_motion(time, state):
    position = state[:3]
    velocity = state[3:]
    radius = np.linalg.norm(position)

    if radius == 0:
        raise FloatingPointError("The monopole field is singular at r = 0.")

    acceleration = (
        kappa * np.cross(velocity, position) / radius**3
    )
    return np.concatenate([velocity, acceleration])


def calculate_diagnostics(states):
    """Input shape (N, 6); return speed, J vector, and |J|."""
    positions = states[:, :3]
    velocities = states[:, 3:]
    radii = np.linalg.norm(positions, axis=1)
    radial_unit_vectors = positions / radii[:, None]

    speeds = np.linalg.norm(velocities, axis=1)
    angular_momenta = (
        np.cross(positions, velocities)
        - kappa * radial_unit_vectors
    )
    magnitudes = np.linalg.norm(angular_momenta, axis=1)
    return speeds, angular_momenta, magnitudes



# @title
# ============================================================
# INTEGRATE FOR EACH TOLERANCE
# ============================================================
runs = []
observation_rows = []
summary_rows = []

for rtol in relative_tolerances:
    atol = absolute_tolerance_factor * rtol

    solution = solve_ivp(
        equation_of_motion,
        t_span=(0.0, integration_end),
        y0=initial_state,
        method=method,
        rtol=rtol,
        atol=atol,
        dense_output=True,
    )

    if not solution.success:
        raise RuntimeError(
            f"Integration failed for rtol={rtol:g}: "
            f"{solution.message}"
        )

    # Dense output evaluates all runs at identical physical times.
    states = solution.sol(plot_times).T
    speeds, J_vectors, J_magnitudes = calculate_diagnostics(states)

    speed_errors = speeds - theoretical_speed
    J_errors = J_magnitudes - theoretical_J_magnitude
    J_vector_errors = np.linalg.norm(
        J_vectors - theoretical_J, axis=1
    )

    sampled_states = solution.sol(observation_times).T
    sampled_speeds, sampled_J_vectors, sampled_J_magnitudes = (
        calculate_diagnostics(sampled_states)
    )

    for index, time in enumerate(observation_times):
        observation_rows.append({
            "rtol": rtol,
            "atol": atol,
            "time": time,
            "speed": sampled_speeds[index],
            "speed_theory": theoretical_speed,
            "delta_speed": sampled_speeds[index] - theoretical_speed,
            "|J|": sampled_J_magnitudes[index],
            "|J|_theory": theoretical_J_magnitude,
            "delta_|J|": (
                sampled_J_magnitudes[index] - theoretical_J_magnitude
            ),
            "||J-J0||": np.linalg.norm(
                sampled_J_vectors[index] - theoretical_J
            ),
        })

    summary_rows.append({
        "rtol": rtol,
        "atol": atol,
        "max_sampled_abs_delta_speed": np.max(np.abs(speed_errors)),
        "max_sampled_abs_delta_|J|": np.max(np.abs(J_errors)),
        "max_sampled_||J-J0||": np.max(J_vector_errors),
        "accepted_steps": len(solution.t) - 1,
        "function_evaluations": solution.nfev,
    })

    runs.append({
        "rtol": rtol,
        "atol": atol,
        "states": states,
        "speeds": speeds,
        "J_magnitudes": J_magnitudes,
        "speed_errors": speed_errors,
        "J_errors": J_errors,
        "sampled_states": sampled_states,
        "sampled_speeds": sampled_speeds,
        "sampled_J_magnitudes": sampled_J_magnitudes,
    })

observations = pd.DataFrame(observation_rows)
tolerance_summary = pd.DataFrame(summary_rows)
selected_run = runs[plot_run_index]

print(f"\nMethod: {method}")
print(f"kappa = {kappa:g}, initial angle = {initial_angle_deg:g} degrees")
print(f"Theoretical speed = {theoretical_speed:.12g}")
print(f"Theoretical J vector = {theoretical_J}")
print(f"Theoretical |J| = {theoretical_J_magnitude:.12g}")

print("\nFour-time measurements for each tolerance")
print("Signed errors are numerical value minus theoretical value.")
display(observations)

print("\nTolerance comparison")
print("Maximum errors are sampled on the common plotting grid.")
display(tolerance_summary)


# @title
# ============================================================
# FIGURE 1: 3D TRAJECTORY AND THEORETICAL CONE
# ============================================================
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

positions = selected_run["states"][:, :3]
radii = np.linalg.norm(positions, axis=1)

fig = plt.figure(figsize=(11, 8))
ax = fig.add_subplot(111, projection="3d")

ax.plot(
    positions[:, 0], positions[:, 1], positions[:, 2],
    color="tab:blue", linewidth=2.2,
)
ax.scatter(
    0, 0, 0, color="black", marker="*", s=180,
    depthshade=False,
)
ax.scatter(
    *initial_position, color="tab:blue", s=40,
    depthshade=False,
)

# Initial position and velocity arrows
ax.quiver(
    0, 0, 0, *initial_position,
    color="tab:green", linewidth=2.5,
    arrow_length_ratio=0.15,
)

velocity_arrow_scale = 1.0
velocity_arrow = velocity_arrow_scale * initial_velocity
velocity_tip = initial_position + velocity_arrow

ax.quiver(
    *initial_position, *velocity_arrow,
    color="tab:orange", linewidth=2.5,
    arrow_length_ratio=0.15,
)

handles = [
    Line2D([0], [0], color="tab:blue", lw=2.2,
           label="Charge trajectory"),
    Line2D([0], [0], color="black", marker="*", linestyle="None",
           markersize=12, label="Magnetic monopole"),
    Line2D([0], [0], color="tab:blue", marker="o", linestyle="None",
           label="Initial charge position"),
    Line2D([0], [0], color="tab:green", lw=2.5,
           label=r"Initial position $\mathbf{r}_0$"),
    Line2D([0], [0], color="tab:orange", lw=2.5,
           label=r"Initial velocity $\mathbf{v}_0$"),
]

visible_points = np.vstack([
    positions, velocity_tip, np.zeros(3)
])

if theoretical_J_magnitude > 0:
    J_direction = theoretical_J / theoretical_J_magnitude
    cone_axis = J_direction.copy()

    if kappa != 0:
        cone_axis = -np.sign(kappa) * J_direction

    cos_beta = np.clip(
        abs(kappa) / theoretical_J_magnitude, 0.0, 1.0
    )
    sin_beta = np.sqrt(max(0.0, 1.0 - cos_beta**2))

    reference = np.eye(3)[np.argmin(np.abs(cone_axis))]
    basis_1 = np.cross(cone_axis, reference)
    basis_1 /= np.linalg.norm(basis_1)
    basis_2 = np.cross(cone_axis, basis_1)

    surface_radius = 1.05 * max(np.max(radii), 1.0)
    azimuth, distance = np.meshgrid(
        np.linspace(0, 2 * np.pi, 100),
        np.linspace(0, surface_radius, 45),
    )

    directions = (
        cos_beta * cone_axis
        + sin_beta * (
            np.cos(azimuth)[..., None] * basis_1
            + np.sin(azimuth)[..., None] * basis_2
        )
    )
    surface = distance[..., None] * directions

    if sin_beta > 1e-12:
        ax.plot_surface(
            surface[:, :, 0],
            surface[:, :, 1],
            surface[:, :, 2],
            color="skyblue", alpha=0.18,
            linewidth=0, shade=False,
        )
        surface_label = (
            "Theoretical plane" if kappa == 0 else "Theoretical cone"
        )
        handles.append(
            Patch(facecolor="skyblue", alpha=0.3,
                  label=surface_label)
        )
    else:
        endpoint = surface_radius * cone_axis
        ax.plot(
            [0, endpoint[0]], [0, endpoint[1]], [0, endpoint[2]],
            color="skyblue", linewidth=4, alpha=0.5,
        )
        handles.append(
            Line2D([0], [0], color="skyblue", lw=4,
                   label="Degenerate cone")
        )

    visible_points = np.vstack([
        visible_points, surface.reshape(-1, 3)
    ])

plot_limit = 1.1 * max(np.max(np.abs(visible_points)), 1.0)

if theoretical_J_magnitude > 0:
    axis_endpoint = 0.9 * plot_limit * J_direction

    ax.plot(
        [-axis_endpoint[0], axis_endpoint[0]],
        [-axis_endpoint[1], axis_endpoint[1]],
        [-axis_endpoint[2], axis_endpoint[2]],
        color="tab:purple", linestyle="--", linewidth=1.8,
    )
    ax.quiver(
        0, 0, 0, *(0.75 * axis_endpoint),
        color="tab:purple", linewidth=2.2,
        arrow_length_ratio=0.12,
    )
    handles.append(
        Line2D([0], [0], color="tab:purple", linestyle="--",
               label=r"$\mathbf{J}_0$ axis, arrow toward $+\mathbf{J}_0$")
    )

ax.set_xlim(-plot_limit, plot_limit)
ax.set_ylim(-plot_limit, plot_limit)
ax.set_zlim(-plot_limit, plot_limit)
ax.set_box_aspect((1, 1, 1))

ax.set_xlabel(r"$x/r_0$")
ax.set_ylabel(r"$y/r_0$")
ax.set_zlabel(r"$z/r_0$")
ax.set_title("Charge trajectory and theoretical surface")
ax.view_init(elev=25, azim=40)

ax.legend(
    handles=handles,
    loc="upper left",
    bbox_to_anchor=(1.02, 1),
    fontsize=9,
)
plt.tight_layout()
plt.show()


# ============================================================
# FIGURE 3: ERROR VERSUS INTEGRATOR TOLERANCE
# ============================================================
fig, ax = plt.subplots(figsize=(8, 5))

error_columns = {
    "max_sampled_abs_delta_speed": r"Maximum sampled $|\Delta v|$",
    "max_sampled_abs_delta_|J|": r"Maximum sampled $|\Delta J|$",
    "max_sampled_||J-J0||": r"Maximum sampled $\|\mathbf{J}-\mathbf{J}_0\|$",
}

# Read tolerances directly from the corresponding results table.
sorted_results = tolerance_summary.sort_values("rtol")
tolerances = sorted_results["rtol"].to_numpy()

for column, label in error_columns.items():
    errors = sorted_results[column].to_numpy()
    valid = np.isfinite(errors) & (errors > 0)

    ax.loglog(
        tolerances[valid],
        errors[valid],
        "o-",
        label=label,
    )

ax.set_xlabel("Relative tolerance (rtol)")
ax.set_ylabel("Maximum sampled absolute error")
ax.set_title(
    f"Tolerance study: {method}\n"
    f"atol = {absolute_tolerance_factor:g} × rtol"
)
ax.grid(True, which="both", alpha=0.3)
ax.legend()

plt.tight_layout()
plt.show()
# ============================================================
# FIGURE 2: CONSERVATION AND ANGULAR-MOMENTUM DIRECTION
# ============================================================
states = selected_run["states"]
positions = states[:, :3]
velocities = states[:, 3:]

radii = np.linalg.norm(positions, axis=1)
radial_directions = positions / radii[:, None]

# Mechanical angular momentum
L_vectors = np.cross(positions, velocities)
L_initial = np.cross(initial_position, initial_velocity)
L_magnitudes = np.linalg.norm(L_vectors, axis=1)
L_initial_magnitude = np.linalg.norm(L_initial)
L_dot_initial = L_vectors @ L_initial

# Total angular momentum
J_vectors = L_vectors - kappa * radial_directions
J_magnitudes = np.linalg.norm(J_vectors, axis=1)
J_dot_initial = J_vectors @ theoretical_J

# Layout
fig = plt.figure(figsize=(14, 12), constrained_layout=True)
grid = fig.add_gridspec(3, 2)

ax_speed = fig.add_subplot(grid[0, 0])
ax_J = fig.add_subplot(grid[0, 1], sharex=ax_speed)
ax_speed_error = fig.add_subplot(grid[1, 0], sharex=ax_speed)
ax_J_error = fig.add_subplot(grid[1, 1], sharex=ax_speed)
ax_L = fig.add_subplot(grid[2, :], sharex=ax_speed)

# ------------------------------------------------------------
# Speed
# ------------------------------------------------------------
sample_colors = ["tab:green", "tab:orange", "tab:purple", "tab:red"]

ax_speed.plot(
    plot_times, selected_run["speeds"],
    color="tab:blue", label="Numerical",
)
ax_speed.axhline(
    theoretical_speed,
    color="black", linestyle="--", label="Theory",
)
ax_speed.scatter(
    observation_times,
    selected_run["sampled_speeds"],
    c=sample_colors, zorder=4,
)
ax_speed.set_ylabel(r"$|\mathbf{v}|$")
ax_speed.set_title("Speed")
ax_speed.ticklabel_format(
    axis="y", style="plain", useOffset=False
)
ax_speed.legend()

# ------------------------------------------------------------
# Total and mechanical angular momentum
# Left axis: magnitude
# Right axis: dot product with the initial vector
# ------------------------------------------------------------
angular_panels = [
    (
        ax_J,
        J_magnitudes,
        J_dot_initial,
        theoretical_J_magnitude,
        "J",
        "Total angular momentum",
    ),
    (
        ax_L,
        L_magnitudes,
        L_dot_initial,
        L_initial_magnitude,
        "L",
        "Mechanical angular momentum",
    ),
]

for ax_left, magnitudes, dot_products, reference, symbol, title in angular_panels:
    ax_right = ax_left.twinx()

    magnitude_line, = ax_left.plot(
        plot_times,
        magnitudes,
        color="tab:blue",
        linewidth=1.6,
        label=rf"$|\mathbf{{{symbol}}}(t)|$",
    )

    theory_line = ax_left.axhline(
        reference,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label="Theoretical magnitude",
    )

    dot_line, = ax_right.plot(
        plot_times,
        dot_products,
        color="tab:orange",
        linestyle=":",
        linewidth=1.8,
        label=rf"$\mathbf{{{symbol}}}(t)\cdot\mathbf{{{symbol}}}_0$",
    )

    ax_left.set_ylabel(
        rf"$|\mathbf{{{symbol}}}|$",
        color="tab:blue",
    )
    ax_right.set_ylabel(
        rf"$\mathbf{{{symbol}}}(t)\cdot\mathbf{{{symbol}}}_0$",
        color="tab:orange",
    )

    ax_left.tick_params(axis="y", labelcolor="tab:blue")
    ax_right.tick_params(axis="y", labelcolor="tab:orange")

    # Automatic scaling preserves visibility of small deviations.
    ax_left.ticklabel_format(
        axis="y", style="plain", useOffset=False
    )
    ax_right.ticklabel_format(
        axis="y", style="plain", useOffset=False
    )

    ax_left.set_title(title)
    ax_left.legend(
        handles=[magnitude_line, theory_line, dot_line],
        loc="best",
        fontsize=9,
    )

# Four-time markers in the original total-magnitude panel
ax_J.scatter(
    observation_times,
    selected_run["sampled_J_magnitudes"],
    c=sample_colors, zorder=4,
)

# ------------------------------------------------------------
# Signed conservation errors
# ------------------------------------------------------------
ax_speed_error.plot(
    plot_times,
    selected_run["speed_errors"],
    color="tab:blue",
)
ax_speed_error.set_ylabel(r"$|\mathbf{v}|-|\mathbf{v}_0|$")
ax_speed_error.set_title("Speed error")

ax_J_error.plot(
    plot_times,
    J_magnitudes - theoretical_J_magnitude,
    color="tab:blue",
)
ax_J_error.set_ylabel(r"$|\mathbf{J}|-|\mathbf{J}_0|$")
ax_J_error.set_title("Total angular momentum magnitude error")

for ax in [ax_speed_error, ax_J_error]:
    ax.axhline(
        0, color="black", linestyle="--", linewidth=0.8
    )
    ax.ticklabel_format(
        axis="y", style="sci", scilimits=(0, 0), useOffset=False
    )

for ax in [ax_speed, ax_J, ax_speed_error, ax_J_error, ax_L]:
    ax.set_xlabel("Dimensionless time")
    ax.grid(alpha=0.3)

fig.suptitle(
    f"Conservation diagnostics: rtol = {selected_run['rtol']:.0e}, "
    f"atol = {selected_run['atol']:.0e}",
    fontsize=13,
)
plt.show()