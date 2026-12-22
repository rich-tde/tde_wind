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

m = 5
Mbh = 10**m
beta = 1
mstar = 0.5
Rstar = 0.47
n = 1.5
compton = 'Compton'
check = 'HiResNewAMR' # 'MG' or 'HiResNewAMR'

generat = 75
snr_thresh = 5

snap_chosen = 250
time_chosen = get_snapshot_time(Mbh, Rstar, mstar, beta, n, compton, check, snap_chosen)


folder = f'R{Rstar}M{mstar}BH{Mbh}beta{beta}S60n{n}{compton}{check}'


# Broad bands
BAND_SLICES = {
    "Optical": slice(1, 3),   # groups 1, 2
    "UV":      slice(3, 5),   # groups 3, 4
    # "X-ray":   slice(8, None) # groups 8, 9
}

groups = np.arange(10)


# =============================================================================
# File
# =============================================================================

if snap_chosen == 320:
    path_file = (
        f'{abspath}/TDE/{folder}/Polarization/{snap_chosen}/'
        f'tde_10000polarization{snap_chosen}.vtk')
else:
    path_file = (
        f'{abspath}/TDE/{folder}/Polarization/{snap_chosen}/'
        f'tde_{generat}polarization{snap_chosen}.vtk')


# =============================================================================
# Coordinates
# =============================================================================

def P_with_latitude(path_file, groups = np.arange(10), dlat = 5, snr_thresh = 5):
    data_coord = extract_poli(
        path_file,
        fields=[
            "forward_polarization_degree",
            "forward_polarization_snr"
        ]
    )

    theta = data_coord["theta"]

    # theta already has the convention:
    # 0 deg   = North pole
    # 90 deg  = Equator
    # 180 deg = South pole
    latitude = np.degrees(theta)

    # =============================================================================
    # Read frequency-dependent quantities
    # =============================================================================

    P_group_all = []
    snr_group_all = []
    R_group_all = []
    Lum_group_all = []

    for group in groups:
        data = extract_poli(
            path_file,
            fields=[
                f"forward_polarization_degree_group_{group:03d}",
                f"forward_polarization_snr_group_{group:03d}",
                f"photosphere_g{group}_radius_thermalization", 
                f"photosphere_g{group}_radius_tau_total",
                f'forward_group_{group}_luminosity'
            ])

        x = data["x"]
        P = data[f"forward_polarization_degree_group_{group:03d}"]
        snr_P = data[f"forward_polarization_snr_group_{group:03d}"]
        r_th = data[f"photosphere_g{group}_radius_thermalization"]
        r_ph = data[f"photosphere_g{group}_radius_tau_total"]
        Lum = data[f'forward_group_{group}_luminosity']

        # Do NOT remove observers here.
        # Mask low-S/N values with NaN, as in your time-evolution script.
        P_filtered = P.copy()
        P_filtered[snr_P < snr_thresh] = np.nan

        P_group_all.append(P_filtered)
        snr_group_all.append(snr_P)
        R_group_all.append(r_ph)
        Lum_group_all.append(Lum)


    P_group_all = np.asarray(P_group_all)
    snr_group_all = np.asarray(snr_group_all)
    R_group_all = np.asarray(R_group_all)
    Lum_group_all = np.asarray(Lum_group_all)


    # =============================================================================
    # Construct broad bands
    # =============================================================================

    P_bands = {}
    R_bands = {}
    Lum_bands = {}
    for band, band_slice in BAND_SLICES.items():
        # Median polarization between the frequency groups belonging to the band
        P_bands[band] = np.nanmedian(
            P_group_all[band_slice],
            axis=0)

        R_bands[band] = np.nanmedian(
            R_group_all[band_slice],
            axis=0)

        Lum_bands[band] = np.nansum(
            Lum_group_all[band_slice],
            axis=0)


    # =============================================================================
    # Bin in latitude
    # =============================================================================
    # 5-degree bins
    lat_edges = np.arange(0, 180 + dlat, dlat)
    lat_centres = 0.5 * (lat_edges[:-1] + lat_edges[1:])

    P_lat_pos = {}
    P_lat_neg = {}

    for band, P_band in P_bands.items():
        P_med_pos = np.full(len(lat_centres), np.nan)
        P_16_pos  = np.full(len(lat_centres), np.nan)
        P_84_pos  = np.full(len(lat_centres), np.nan)
        Nobs_pos  = np.zeros(len(lat_centres), dtype=int)
        Rph_med_pos = np.full(len(lat_centres), np.nan)
        Rph_16_pos  = np.full(len(lat_centres), np.nan)
        Rph_84_pos  = np.full(len(lat_centres), np.nan)
        Lum_med_pos = np.full(len(lat_centres), np.nan)
        Lum_16_pos  = np.full(len(lat_centres), np.nan)
        Lum_84_pos  = np.full(len(lat_centres), np.nan)

        P_med_neg = np.full(len(lat_centres), np.nan)
        P_16_neg  = np.full(len(lat_centres), np.nan)
        P_84_neg  = np.full(len(lat_centres), np.nan)
        Nobs_neg  = np.zeros(len(lat_centres), dtype=int)
        Rph_med_neg = np.full(len(lat_centres), np.nan)
        Rph_16_neg  = np.full(len(lat_centres), np.nan) 
        Rph_84_neg  = np.full(len(lat_centres), np.nan)
        Lum_med_neg = np.full(len(lat_centres), np.nan)
        Lum_16_neg  = np.full(len(lat_centres), np.nan)
        Lum_84_neg  = np.full(len(lat_centres), np.nan)
        for i in range(len(lat_centres)):
            cut_lat = (
                (latitude >= lat_edges[i]) &
                (latitude < lat_edges[i+1]) &
                (x >= 0))

            P_here = P_band[cut_lat]
            Rph_here = R_bands[band][cut_lat]
            Lum_here = Lum_bands[band][cut_lat]

            if len(Rph_here) > 0:
                Rph_med_pos[i] = np.median(Rph_here)
                Rph_16_pos[i]  = np.percentile(Rph_here, 16)
                Rph_84_pos[i]  = np.percentile(Rph_here, 84)
                Lum_med_pos[i] = np.median(Lum_here)
                Lum_16_pos[i]  = np.percentile(Lum_here, 16)
                Lum_84_pos[i]  = np.percentile(Lum_here, 84)
            else:
                Rph_med_pos[i] = np.nan
                Rph_16_pos[i]  = np.nan
                Rph_84_pos[i]  = np.nan
                Lum_med_pos[i] = np.nan
                Lum_16_pos[i]  = np.nan
                Lum_84_pos[i]  = np.nan

            # P_band already has NaN where S/N is insufficient
            valid = np.isfinite(P_here)
            Nobs_pos[i] = np.sum(valid)
            if np.any(valid):
                P_valid = P_here[valid]
                P_med_pos[i] = np.median(P_valid)
                P_16_pos[i]  = np.percentile(P_valid, 16)
                P_84_pos[i]  = np.percentile(P_valid, 84)

            cut_lat = (
                    (latitude >= lat_edges[i]) &
                    (latitude < lat_edges[i+1]) &
                    (x < 0))
        
            P_here = P_band[cut_lat]
            Rph_here = R_bands[band][cut_lat]
            Lum_here = Lum_bands[band][cut_lat]

            if len(Rph_here) > 0:
                Rph_med_neg[i] = np.median(Rph_here)
                Rph_16_neg[i]  = np.percentile(Rph_here, 16)
                Rph_84_neg[i]  = np.percentile(Rph_here, 84)

                Lum_med_neg[i] = np.median(Lum_here)
                Lum_16_neg[i]  = np.percentile(Lum_here, 16)
                Lum_84_neg[i]  = np.percentile(Lum_here, 84)
            else:
                Rph_med_neg[i] = np.nan
                Rph_16_neg[i]  = np.nan
                Rph_84_neg[i]  = np.nan

                Lum_med_neg[i] = np.nan
                Lum_16_neg[i]  = np.nan
                Lum_84_neg[i]  = np.nan
        
            valid = np.isfinite(P_here)
            Nobs_neg[i] = np.sum(valid)
            if np.any(valid):
                P_valid = P_here[valid]
                P_med_neg[i] = np.median(P_valid)
                P_16_neg[i]  = np.percentile(P_valid, 16)
                P_84_neg[i]  = np.percentile(P_valid, 84)

        P_lat_pos[band] = {
            'P_median': P_med_pos,
            'P_p16': P_16_pos,
            'P_p84': P_84_pos,
            'N': Nobs_pos,
            'Rph_median': Rph_med_pos,
            'Rph_p16': Rph_16_pos,
            'Rph_p84': Rph_84_pos,
            'Lum_median': Lum_med_pos,
            'Lum_p16': Lum_16_pos,
            'Lum_p84': Lum_84_pos
        }

        P_lat_neg[band] = {
            'P_median': P_med_neg,
            'P_p16': P_16_neg,
            'P_p84': P_84_neg,
            'N': Nobs_neg,
            'Rph_median': Rph_med_neg,
            'Rph_p16': Rph_16_neg,
            'Rph_p84': Rph_84_neg,
            'Lum_median': Lum_med_neg,
            'Lum_p16': Lum_16_neg,
            'Lum_p84': Lum_84_neg
        }

    return P_lat_pos, P_lat_neg, lat_centres


# =============================================================================
# Plot
# =============================================================================
if __name__ == "__main__":
    P_lat_pos, P_lat_neg, lat_centres = P_with_latitude(path_file, groups=groups, dlat=5, snr_thresh=snr_thresh)
    np.savez(f'{abspath}/data/{folder}/Polarization/P_lat{snap_chosen}.npz', P_lat_pos=P_lat_pos, P_lat_neg=P_lat_neg, lat_centres=lat_centres)
    theta_plot = np.deg2rad(lat_centres)
    for g, band in enumerate(P_lat_pos.keys()):
        fig, ax = plt.subplots(1, 3, figsize=(27, 8), sharex=True)
        P_med_pos = 100 * P_lat_pos[band]['P_median']
        P_16_pos  = 100 * P_lat_pos[band]['P_p16']
        P_84_pos  = 100 * P_lat_pos[band]['P_p84']
        Rph_med_pos = P_lat_pos[band]['Rph_median']
        Rph_16_pos  = P_lat_pos[band]['Rph_p16']
        Rph_84_pos  = P_lat_pos[band]['Rph_p84']
        Lum_med_pos = P_lat_pos[band]['Lum_median']
        Lum_16_pos  = P_lat_pos[band]['Lum_p16']
        Lum_84_pos  = P_lat_pos[band]['Lum_p84']

        P_med_neg = 100 * P_lat_neg[band]['P_median']
        P_16_neg  = 100 * P_lat_neg[band]['P_p16']
        P_84_neg  = 100 * P_lat_neg[band]['P_p84']
        Rph_med_neg = P_lat_neg[band]['Rph_median']
        Rph_16_neg  = P_lat_neg[band]['Rph_p16']
        Rph_84_neg  = P_lat_neg[band]['Rph_p84']
        Lum_med_neg = P_lat_neg[band]['Lum_median']
        Lum_16_neg  = P_lat_neg[band]['Lum_p16']
        Lum_84_neg  = P_lat_neg[band]['Lum_p84']

        ax[0].plot(theta_plot, P_med_neg, 'o-', markersize=8, color='navy', label='x < 0')
        ax[0].fill_between(theta_plot, P_16_neg, P_84_neg, alpha=0.2, color='navy')
        ax[1].plot(theta_plot, Rph_med_neg, 'o-', markersize=8, color='navy', label='x < 0')
        ax[1].fill_between(theta_plot, Rph_16_neg, Rph_84_neg, alpha=0.2, color='navy')
        ax[2].plot(theta_plot, Lum_med_neg/1e37, 'o-', markersize=8, color='navy', label='x < 0')
        ax[2].fill_between(theta_plot, Lum_16_neg/1e37, Lum_84_neg/1e37, alpha=0.2, color='navy')

        ax[0].plot(theta_plot, P_med_pos, 'o-', markersize=8, label=r'x $\geq$ 0')
        ax[0].fill_between(theta_plot, P_16_pos, P_84_pos, alpha=0.2)
        ax[1].plot(theta_plot, Rph_med_pos, 'o-', markersize=8, label=r'x $\geq$ 0')
        ax[1].fill_between(theta_plot, Rph_16_pos, Rph_84_pos, alpha=0.2)
        ax[2].plot(theta_plot, Lum_med_pos/1e37, 'o-', markersize=8, label=r'x $\geq$ 0')    
        ax[2].fill_between(theta_plot, Lum_16_pos/1e37, Lum_84_pos/1e37, alpha=0.2)

        for i in range(3):
            ax[i].set_xlabel(r'$\theta$ (rad)')
            ax[i].set_xlim(0, np.pi)

            ax[i].set_xticks([
                0,
                np.pi/6,
                np.pi/3,
                np.pi/2,
                2*np.pi/3,
                5*np.pi/6,
                np.pi])

            ax[i].set_xticklabels([
                r'$0$',
                r'$\pi/6$',
                r'$\pi/3$',
                r'$\pi/2$',
                r'$2\pi/3$',
                r'$5\pi/6$',
                r'$\pi$'])

            ax[i].tick_params(
                axis='both',
                which='major',
                length=8,
                width=1.5)

            ax[i].tick_params(
                axis='both',
                which='minor',
                length=6,
                width=1)

            ax[i].grid()


        ax[0].set_ylabel(r'median $P$ (%)', fontsize=30)
        ax[0].legend(fontsize=20)
        ax[0].tick_params(axis='both', labelsize=30)
        ax[1].set_ylabel(r'median $r_{\rm ph}$ (cm)', fontsize=30)
        ax[1].set_yscale('log')
        ax[1].tick_params(axis='both', labelsize=30)
        ax[1].tick_params(axis='y', which='major', width=1.5, length=12)
        ax[1].tick_params(axis='y', which='minor', width=1, length=8)
        ax[2].set_ylabel(r'median $L$ ($10^{37}$ erg/s)', fontsize=30)
        ax[2].tick_params(axis='both', labelsize=30)
        # ax[2].set_yscale('log')
        # Same approximate limits as your current plot
        # ax[0].set_ylim(0, 8)
        # ax[1].set_ylim(0, 8)
        # ax[2].set_ylim(0, 18)

        fig.suptitle(f't = {time_chosen:.1f}' + r't$_{\rm fb}$', fontsize=25)

        fig.tight_layout()

        # fig.savefig(f'{abspath}/Figs/3.paperPol/{band}_latitude_snap_{snap_chosen}.pdf',dpi=300)
