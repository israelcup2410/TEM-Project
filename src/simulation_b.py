"""Charge--monopole field angular momentum. Runs in Google Colab."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import roots_legendre
from IPython.display import display
from functools import lru_cache

pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", lambda x: f"{x:.8e}")

# ---------------- User parameters ----------------
kappa = 1.46                  # mu_0*q*q_m/(4*pi); any nonzero signed value
d_reference = 1.0             # positive charge separation
separations = np.array([0.25, 0.5, 1., 2., 4.])
orders = [8, 16, 32, 64, 128]  # Gauss nodes PER panel, per coordinate
cutoff_ratios = np.array([8, 16, 32, 64, 128, 256, 512, 1024])
resolution_cutoff_ratio = 128
n_fine = 128
n_phi = 64
assert kappa != 0 and d_reference > 0 and np.all(separations > 0)

@lru_cache(None)
def gauss_rule(n):
    return roots_legendre(n)

def geometric_edges(length, scale):
    """A source-adjacent panel followed by geometrically growing panels."""
    edges = [0., min(scale, length)]
    while edges[-1] < length:
        edges.append(min(2 * edges[-1], length))
    return np.array(edges)

def panel_nodes(edges, n):
    x, w = gauss_rule(n)
    for a, b in zip(edges[:-1], edges[1:]):
        yield (a+b)/2 + (b-a)*x/2, (b-a)*w/2

def angular_momentum(d, cutoff, n, nphi=n_phi):
    """Integrate 0<rho<C, -C<z<C, 0<phi<2*pi (cylindrical cutoff).

    Return L/kappa. Endpoints are never sampled. No source holes or
    softening are used. Both source singularities lie on panel boundaries.
    The azimuthal sum is computed rather than setting Lx and Ly to zero.
    """
    if not (d > 0 and cutoff > d and n >= 2 and nphi >= 4):
        raise ValueError('Require d>0, cutoff>d, n>=2, nphi>=4.')
    radial_edges = geometric_edges(cutoff, d)
    # Negative half, [0,d], and the region beyond the electric charge.
    z_edges = np.unique(np.r_[
        -geometric_edges(cutoff, d)[::-1], 0., d,
        d + geometric_edges(cutoff-d, d)])
    radial_panels = list(panel_nodes(radial_edges, n))
    z_panels = list(panel_nodes(z_edges, n))
    transverse_integral = 0.
    vertical_integral = 0.
    for rho, wr in radial_panels:
        rho = rho[:, None]
        for z, wz in z_panels:
            z = z[None, :]
            denominator = (rho*rho+z*z)**1.5 * (rho*rho+(z-d)**2)**1.5
            weights = wr[:, None]*wz[None, :]
            # Include the cylindrical Jacobian rho.
            transverse_integral += np.sum(weights*rho**2*z/denominator)
            vertical_integral += np.sum(weights*rho**3/denominator)
    phi = (np.arange(nphi)+0.5)*2*np.pi/nphi
    wphi = np.full(nphi, 2*np.pi/nphi)
    azimuthal_integrals = np.array([
        np.dot(wphi, np.cos(phi)), np.dot(wphi, np.sin(phi)), wphi.sum()])
    result = d/(4*np.pi)*np.array([
        transverse_integral*azimuthal_integrals[0],
        transverse_integral*azimuthal_integrals[1],
        -vertical_integral*azimuthal_integrals[2]])
    nodes_2d = n*n*len(radial_panels)*len(z_panels)
    return result, nodes_2d

# ---------------- 1. Grid/quadrature resolution ----------------
# At fixed cutoff, increasing n isolates quadrature error. The exact
# infinite-domain answer is not the correct finite-domain reference.
C_resolution = resolution_cutoff_ratio*d_reference
reference, _ = angular_momentum(d_reference, C_resolution, 2*n_fine)
resolution_rows = []
for n in orders:
    L, nodes = angular_momentum(d_reference, C_resolution, n)
    resolution_rows.append([n, nodes, *L,
                            abs(L[2]-reference[2]), abs(L[2]+1)])
resolution = pd.DataFrame(resolution_rows, columns=[
    'n per panel', '2D nodes', 'Lx/kappa', 'Ly/kappa', 'Lz/kappa',
    'difference from refined finite-domain result', 'error vs Part 1'])
print('\nRESOLUTION STUDY (fixed cutoff C/d =', resolution_cutoff_ratio, ')')
print('Refined finite-domain reference uses n =', 2*n_fine,
      '(a numerical estimate, not an exact value).')
display(resolution)

# ---------------- 2. Infinite-domain cutoff ----------------
# Recompute at n_fine and 2*n_fine so quadrature uncertainty can be
# compared with the remaining missing-tail error.
cutoff_rows = []
for ratio in cutoff_ratios:
    coarse, _ = angular_momentum(d_reference, ratio*d_reference, n_fine)
    fine, _ = angular_momentum(d_reference, ratio*d_reference, 2*n_fine)
    cutoff_rows.append([ratio, *fine, abs(fine[2]+1), abs(fine[2]-coarse[2])])
cutoffs = pd.DataFrame(cutoff_rows, columns=[
    'C/d', 'Lx/kappa', 'Ly/kappa', 'Lz/kappa',
    'error vs Part 1', 'change on doubling n'])
print('\nCUTOFF STUDY (cylindrical boundary rho=C, z=+-C)')
display(cutoffs)

# ---------------- 3. Several separations ----------------
# Use SAME physical cutoff for all separations. A scaled domain C/d=const
# would give identical normalized integrals by change of variables alone.
# Here the different finite-domain biases should decrease as C increases.
physical_cutoffs = np.array([32., 128., 512., 2048.])*max(separations)
separation_rows = []
for C in physical_cutoffs:
    for d in separations:
        L, _ = angular_momentum(d, C, n_fine)
        separation_rows.append([d, C, C/d, *L, abs(L[2]+1)])
separation_results = pd.DataFrame(separation_rows, columns=[
    'd', 'C', 'C/d', 'Lx/kappa', 'Ly/kappa', 'Lz/kappa', 'error vs Part 1'])
print('\nSEPARATION STUDY (same physical cutoff for every d in each group)')
display(separation_results)

# ---------------- 4. Plots ----------------
fig, ax = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
last = separation_results[separation_results['C'] == physical_cutoffs[-1]]
for name, style in [('Lx/kappa', 'o-'), ('Ly/kappa', 's-'), ('Lz/kappa', '^-')]:
    ax[0, 0].plot(last['d'], last[name], style, label=name)
ax[0, 0].axhline(-1, color='k', ls='--', label='Part 1: Lz/kappa = -1')
ax[0, 0].axhline(0, color='gray', ls=':')
ax[0, 0].set(xlabel='Separation d', ylabel='Normalized angular momentum',
             title='All components at the largest cutoff')
ax[0, 0].legend()

ax[0, 1].loglog(resolution['n per panel'],
               resolution['difference from refined finite-domain result'],
               'o-', label='Difference from refined finite-domain result')
ax[0, 1].loglog(resolution['n per panel'], resolution['error vs Part 1'],
               's-', label='Error relative to infinite-domain theory')
ax[0, 1].set(xlabel='Gauss nodes per panel, per coordinate',
             ylabel='Absolute error in Lz/kappa', title='Resolution at fixed cutoff')
ax[0, 1].legend(fontsize=8)

ax[1, 0].loglog(cutoffs['C/d'], cutoffs['error vs Part 1'],
               'o-', label='Error relative to Part 1')
ax[1, 0].loglog(cutoffs['C/d'], cutoffs['change on doubling n'],
               's-', label='Change on doubling quadrature order')
tail_guide = cutoffs['error vs Part 1'].iloc[-1]*cutoff_ratios[-1]/cutoff_ratios
ax[1, 0].loglog(cutoff_ratios, tail_guide, 'k--', label='Reference slope: 1/(C/d)')
ax[1, 0].set(xlabel='Cutoff ratio C/d', ylabel='Absolute error in Lz/kappa',
             title='Convergence toward the infinite domain')
ax[1, 0].legend(fontsize=8)

for C, group in separation_results.groupby('C'):
    ax[1, 1].plot(group['d'], group['Lz/kappa'], 'o-', label=f'C = {C:g}')
ax[1, 1].axhline(-1, color='k', ls='--', label='Part 1')
ax[1, 1].set(xlabel='Separation d', ylabel='Lz/kappa',
             title='Separation dependence disappears as cutoff grows')
ax[1, 1].ticklabel_format(axis='y', style='plain', useOffset=False)
ax[1, 1].legend(fontsize=8)
for a in ax.flat:
    a.grid(True, which='both', alpha=0.3)
plt.show()

print('\nSUMMARY')
print('Theory: (Lx, Ly, Lz) = (0, 0, -kappa) =', (0., 0., -kappa))
print('Largest-cutoff results (multiply normalized components by kappa):')
display(last)
print('Largest |Lx/kappa| or |Ly/kappa| in separation study:',
      np.abs(separation_results[['Lx/kappa', 'Ly/kappa']].to_numpy()).max())
print('Symmetric azimuthal quadrature cancels transverse components to roundoff;')
print('this is a numerical symmetry check, not an independent proof of symmetry.')
print('Do not interpret finite-cutoff d-dependence as a physical effect.')
print('The order-doubling difference estimates resolution sensitivity, not a rigorous error bound.')

# Optional exports: uncomment to save tables and the figure in Colab.
# resolution.to_csv('simulation_B_resolution.csv', index=False)
# cutoffs.to_csv('simulation_B_cutoffs.csv', index=False)
# separation_results.to_csv('simulation_B_separations.csv', index=False)
# fig.savefig('simulation_B_convergence.png', dpi=220, bbox_inches='tight')
