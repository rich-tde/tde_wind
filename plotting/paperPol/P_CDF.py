
#!/usr/bin/env python3

abspath = '/Users/paolamartire/shocks'
import sys
sys.path.append(abspath)

import numpy as np
import matplotlib.pyplot as plt
from plotting.paperPol.P_moll import extract_poli
from Utilities.operators import get_snapshot_time

# =============================================================================
# Parameters
# =============================================================================

m = 4
Mbh = 10**m
beta = 1
mstar = 0.5
Rstar = 0.47
n = 1.5
compton = 'Compton'
check = 'MG'
snaps = [250, 320, 429]
colors_line = ['navy', 'darkorange', 'forestgreen']
generat = 7500
snr_thresh = 5
folder = f'R{Rstar}M{mstar}BH{Mbh}beta{beta}S60n{n}{compton}{check}'


# =============================================================================
# Extract optical polarization and luminosity for each observer
# =============================================================================

def extract_optical(path_file, snr_thresh=5):

    P_group_all = []
    Lum_group_all = []

    # Optical band: groups 1 and 2
    for group in [1, 2]:

        P_field = f"forward_polarization_degree_group_{group:03d}"
        snr_field = f"forward_polarization_snr_group_{group:03d}"
        Lum_field = f"forward_group_{group}_luminosity"

        data = extract_poli(
            path_file,
            fields=[P_field, snr_field, Lum_field]
        )

        P = np.asarray(data[P_field], dtype=float).copy()
        snr_P = np.asarray(data[snr_field])
        Lum = np.asarray(data[Lum_field])

        # Mask low-S/N polarization
        P[(snr_P < snr_thresh) | ~np.isfinite(snr_P)] = np.nan

        P_group_all.append(P)
        Lum_group_all.append(Lum)

    P_group_all = np.asarray(P_group_all)
    Lum_group_all = np.asarray(Lum_group_all)

    # Same optical band definition as in P_with_latitude
    P_opt = np.nanmedian(P_group_all, axis=0)
    L_opt = np.nansum(Lum_group_all, axis=0)

    return P_opt, L_opt


# =============================================================================
# Cumulative distribution function
# =============================================================================

def polarization_CDF(P_opt, L_opt):

    # Keep only observers with reliable polarization
    valid = (
        np.isfinite(P_opt) &
        np.isfinite(L_opt) &
        (L_opt > 0)
    )

    P = P_opt[valid]
    L = L_opt[valid]

    if len(P) == 0:
        raise ValueError("No valid observers")

    # Sort observers by increasing polarization
    idx = np.argsort(P)

    P_sorted = P[idx]
    L_sorted = L[idx]

    # Luminosity-weighted CDF
    CDF_L = np.cumsum(L_sorted) / np.sum(L_sorted)

    # Unweighted CDF for comparison
    CDF_unweighted = np.arange(1, len(P_sorted) + 1) / len(P_sorted)

    # Fraction of observers and luminosity retained
    valid_L = np.isfinite(L_opt) & (L_opt > 0)

    print(f"Valid observers: {np.sum(valid)}/{len(P_opt)}")

    print(
        f"Luminosity retained: "
        f"{100 * np.sum(L) / np.sum(L_opt[valid_L]):.2f}%"
    )

    # Start the CDF at zero
    P_sorted = np.insert(P_sorted, 0, 0)
    CDF_L = np.insert(CDF_L, 0, 0)
    CDF_unweighted = np.insert(CDF_unweighted, 0, 0)

    return P_sorted, CDF_L, CDF_unweighted



# =============================================================================
# File
# =============================================================================

fig, ax = plt.subplots(figsize=(9, 7))
for s, snap_chosen in enumerate(snaps):
    time_chosen = get_snapshot_time(
        Mbh, Rstar, mstar, beta, n,
        compton, check, snap_chosen)
    if snap_chosen in [250, 320]:
        path_file = (
            f'{abspath}/TDE/{folder}/Polarization/{snap_chosen}/'
            f'tde_10000polarization{snap_chosen}.vtk'
        )
    else:
        path_file = (
            f'{abspath}/TDE/{folder}/Polarization/{snap_chosen}/'
            f'tde_{generat}polarization{snap_chosen}.vtk'
        )


    P_opt, L_opt = extract_optical(
        path_file,
        snr_thresh=snr_thresh
    )

    P_sorted, CDF_L, CDF_unweighted = polarization_CDF(
        P_opt, L_opt
    )

    # =============================================================================
    # Plot
    # =============================================================================


    ax.step(
        100 * P_sorted,
        CDF_L,
        where='post',
        color=colors_line[s],
        lw=2.5,
        label=r'$t = %.1f\,t_{\rm fb}$' % time_chosen
    )

    ax.step(
        100 * P_sorted,
        CDF_unweighted,
        where='post',
        color=colors_line[s],
        linestyle='--',
        lw=2,
        label='Unweighted' if s == 0 else None
    )

ax.set_xlabel(r'$P_{\rm opt}$ (%)', fontsize=25)
ax.set_ylabel(r'Cumulative probability', fontsize=25)

ax.set_xlim(left=0)
ax.set_ylim(0, 1.02)

ax.tick_params(axis='both', labelsize=20)
ax.legend(fontsize=18)
ax.grid(alpha=0.3)


fig.tight_layout()

    # fig.savefig(
    #     f'{abspath}/Figs/3.paperPol/CDF_snap_{snap_chosen}.pdf',
    #     dpi=300
    # )
