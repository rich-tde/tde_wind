#!/usr/bin/env python3
abspath = '/Users/paolamartire/shocks'
import sys

sys.path.append(abspath)
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from matplotlib.patches import ConnectionPatch
import Utilities.prelude as prel
from Utilities.basic_units import radians
from src import orbits as orb
from Utilities.operators import split_cells
from plotting.paperPol.P_moll import extract_poli
from Utilities.operators import get_snapshot_time

m = 4
Mbh = 10**m
beta = 1
mstar = .5
Rstar = .47
n = 1.5
compton = 'Compton'
check = 'MG' 
generat = 7500
snr_thresh = 5
snaps = [250, 279, 320, 360, 393, 429]
snaps_moll = [250, 320, 429]
moll_data = {}
choice = 'split_stream'
how = 'mix_bands' #'' or 'mix_bands'
if how == "mix_bands":
    groups = np.arange(10)
else:
    groups = [2, 4, 6, 8]

# Frequency groups used for broad-band quantities.
# Python slices are [start:end), so:
# Optical -> groups 1, 2
# UV      -> groups 3, 4
# X-ray   -> groups 8, 9
BAND_SLICES = {
    "Optical": slice(1, 3),
    "UV": slice(3, 5),
    "X-ray": slice(8, None)}

folder = f'R{Rstar}M{mstar}BH{Mbh}beta{beta}S60n{n}{compton}{check}'
params = [Mbh, Rstar, mstar, beta]
things = orb.get_things_about(params)
tfallback = things['t_fb_days']
tfallback_cgs = tfallback * 24 * 3600

tfbs = np.zeros(len(snaps))
Pangle_tot = np.zeros(len(snaps))
P_gray_evol = []
snr_P_gray_evol = []
P_evol = {}
P_evol_arr = []
P_16_arr = []
P_84_arr = []
X_op_arr = []
snr_P_evol_arr = []
Pangle_evol = []
Pangle_16evol = []
Pangle_84evol = []

def plot_moll(ax, snap, band="Optical", vmin=0.1, vmax=8):

    data = moll_data[snap]

    lon = data["longitude"]
    lat = data["latitude"]
    P = data["P"][band] * 100
    snr = data["snr"][band]

    lon_grid = np.linspace(lon.min(), lon.max(), 360)
    lat_grid = np.linspace(lat.min(), lat.max(), 180)

    lon_mesh, lat_mesh = np.meshgrid(lon_grid, lat_grid)

    P_grid = griddata(
        (lon, lat), P,
        (lon_mesh, lat_mesh),
        method="linear"
    )

    snr_grid = griddata(
        (lon, lat), snr,
        (lon_mesh, lat_mesh),
        method="linear"
    )

    img = ax.pcolormesh(
        lon_mesh, lat_mesh, P_grid,
        cmap="plasma",
        vmin=vmin, vmax=vmax,
        shading="auto",
        rasterized=True
    )

    ax.contour(
        lon_mesh, lat_mesh,
        np.ma.masked_invalid(snr_grid),
        levels=[snr_thresh],
        colors="white",
        linewidths=2
    )

    ax.grid(alpha=0.3)
    ax.set_xticklabels([])
    ax.set_yticklabels([])

    return img

for s, snap in enumerate(snaps):  
    tfbs[s] = get_snapshot_time(Mbh, Rstar, mstar, beta, n, compton, check, snap)

    if snap in [250, 320]:
        path_file =  f'{abspath}/TDE/{folder}/Polarization/{snap}/tde_10000polarization{snap}.vtk'
    else:
        path_file =  f'{abspath}/TDE/{folder}/Polarization/{snap}/tde_{generat}polarization{snap}.vtk'

    # -------------------------------------------------------------------------
    # Gray polarization
    # -------------------------------------------------------------------------
    data_gray = extract_poli(
                path_file,
                fields=["forward_polarization_degree",
                        "forward_polarization_snr",
                        "forward_polarization_angle",
                        "forward_stokes_Q",
                        "forward_stokes_U"]) # or grey_polarization_angle and grey_stokes_Q??
    x = data_gray["x"]
    y = data_gray["y"]
    z = data_gray["z"]
    theta = data_gray["theta"]
    phi = data_gray["phi"]
    longitude_moll = phi 
    latitude_moll = np.pi/2 - theta
    indices_sec, labels_sec, color_obs = split_cells(x, y, z, choice=choice)

    P_gray = data_gray["forward_polarization_degree"]
    snr_P_gray = data_gray["forward_polarization_snr"]
    Pangle = data_gray["forward_polarization_angle"]

    # Total polarization angle
    valid = snr_P_gray > snr_thresh
    Pangle_tot[s] = (np.median(Pangle[valid])
                        if np.any(valid)
                        else np.nan)
    # Gray polarization statistics in each angular sector
    P_med_sec = np.full(len(indices_sec), np.nan)
    snr_P_med_sec = np.full(len(indices_sec), np.nan)
    Pangle_med_sec = np.full(len(indices_sec), np.nan)
    Pangle_16_sec = np.full(len(indices_sec), np.nan)
    Pangle_84_sec = np.full(len(indices_sec), np.nan)

    for i, indices in enumerate(indices_sec):
        P_sector = P_gray[indices]
        snr_P_sector = snr_P_gray[indices]
        Pangle_sector = Pangle[indices]
        valid = snr_P_sector > snr_thresh

        if np.any(valid):
            P_med_sec[i] = np.median(P_sector[valid])
            snr_P_med_sec[i] = np.median(snr_P_sector[valid])
            Pangle_med_sec[i] = np.median(Pangle_sector[valid])
            Pangle_16_sec[i] = np.percentile(Pangle_sector[valid], 16)
            Pangle_84_sec[i] = np.percentile(Pangle_sector[valid], 84)

    P_gray_evol.append(P_med_sec)
    snr_P_gray_evol.append(snr_P_med_sec)
    Pangle_evol.append(Pangle_med_sec)
    Pangle_16evol.append(Pangle_16_sec)
    Pangle_84evol.append(Pangle_84_sec)

    # -------------------------------------------------------------------------
    # Frequency-dependent polarization
    # -------------------------------------------------------------------------
    P_group = []
    snr_P_group = []
    P_16_group = []
    P_84_group = []
    P_group_all = []
    P_group_raw = []
    snr_group_all = []
    # P_16_group_all = []
    # P_84_group_all = []
    # X_op_group = []
    L_group_all = []
    for group in groups:
        data = extract_poli(
            path_file,
            fields=[f"photosphere_g{group}_radius_thermalization", 
                    f"photosphere_g{group}_radius_tau_total",
                    f"forward_polarization_degree_group_{group:03d}",
                    f"forward_polarization_snr_group_{group:03d}",
                    f'forward_group_{group}_luminosity'])
        
        P = data[f"forward_polarization_degree_group_{group:03d}"]
        snr_P = data[f"forward_polarization_snr_group_{group:03d}"]
        Lum = data[f'forward_group_{group}_luminosity']
        r_th = data[f"photosphere_g{group}_radius_thermalization"]
        r_ph = data[f"photosphere_g{group}_radius_tau_total"]

        # check if any ratio r_th/r_ph > 1
        if np.any(r_th/r_ph > 1):
            sec_wrong = np.where(r_th/r_ph > 1)[0]
            print(f"Warning: r_th/r_ph > 1 for group {group} at indices {sec_wrong}")
            print(f"r_th/r_ph values: {r_th[sec_wrong] / r_ph[sec_wrong]}")

        if how == "mix_bands":
            P_filtered = P.copy()
            P_group_raw.append(P.copy())
            snr_group_all.append(snr_P.copy())
            P_filtered[snr_P < snr_thresh] = np.nan
            P_group_all.append(P_filtered)
            L_group_all.append(Lum)

        elif how == '':
            P_med_sec = np.full(len(indices_sec), np.nan)
            P_16_sec = np.full(len(indices_sec), np.nan)
            P_84_sec = np.full(len(indices_sec), np.nan)
            snr_P_med_sec = np.full(len(indices_sec), np.nan)
            for i, indices in enumerate(indices_sec):
                P_sector = P[indices]
                snr_P_sector = snr_P[indices]
                valid = snr_P_sector > snr_thresh
                if np.any(valid):
                    P_valid = P_sector[valid]
                    snr_valid = snr_P_sector[valid]

                    P_med_sec[i] = np.median(P_valid)
                    P_16_sec[i] = np.percentile(P_valid, 16)
                    P_84_sec[i] = np.percentile(P_valid, 84)

                    snr_P_med_sec[i] = np.median(snr_valid)
            
            P_group.append(P_med_sec) # at the end:shape: (len(groups), len(indices_sec))
            P_16_group.append(P_16_sec)
            P_84_group.append(P_84_sec)
            snr_P_group.append(snr_P_med_sec)

    # -------------------------------------------------------------------------
    # Polarization and luminosity in broad bands
    # -------------------------------------------------------------------------
    if how == 'mix_bands':
        P_bands = {}
        Lum_bands = {}
        for band, band_slice in BAND_SLICES.items():
            P_bands[band] = np.nanmedian(P_group_all[band_slice], axis=0)
            Lum_bands[band] = np.nansum( L_group_all[band_slice], axis=0)

        if snap in snaps_moll:
            moll_data[snap] = {
                "longitude": longitude_moll.copy(),
                "latitude": latitude_moll.copy(),

                "P": {
                    band: np.nanmedian(P_group_raw[sl], axis=0)
                    for band, sl in BAND_SLICES.items()
                },

                "snr": {
                    band: np.nanmax(snr_group_all[sl], axis=0)
                    for band, sl in BAND_SLICES.items()
                }
            }

        Lum_X_op = np.zeros_like( Lum_bands["X-ray"], dtype=float)
        np.divide(Lum_bands["X-ray"],
            Lum_bands["Optical"],
            out=Lum_X_op,
            where=Lum_bands["Optical"] != 0)

        # Median ratio in each angular sector
        X_op_med_sec = np.zeros(len(indices_sec))
        for i, indices in enumerate(indices_sec):
            X_op_med_sec[i] = np.median(Lum_X_op[indices])
        X_op_arr.append(X_op_med_sec)

        # Polarization statistics in each angular sector
        for band, P_band in P_bands.items():
            P_med_sec = np.full(len(indices_sec), np.nan)
            P_16_sec = np.full(len(indices_sec), np.nan)
            P_84_sec = np.full(len(indices_sec), np.nan)

            for i, indices in enumerate(indices_sec):
                P_sector = P_band[indices]
                valid = np.isfinite(P_sector)

                if np.any(valid):
                    P_med_sec[i] = np.median(P_sector[valid])
                    P_16_sec[i] = np.percentile(P_sector[valid], 16)
                    P_84_sec[i] = np.percentile(P_sector[valid], 84)

            P_group.append(P_med_sec)
            P_16_group.append(P_16_sec)
            P_84_group.append(P_84_sec)

        P_label_list = list(P_bands.keys())
    else:
        snr_P_evol_arr.append(snr_P_group)

    P_evol_arr.append(P_group) # at the end:shape: (len(snaps), len(groups), len(indices_sec))
    P_16_arr.append(P_16_group)
    P_84_arr.append(P_84_group)
        
P_evol['time']= tfbs 
P_gray_evol = np.transpose(P_gray_evol)
snr_P_gray_evol = np.transpose(snr_P_gray_evol)
Pangle_evol = np.transpose(Pangle_evol)
Pangle_16evol = np.transpose(Pangle_16evol)
Pangle_84evol = np.transpose(Pangle_84evol)
# From (snapshot, Ngroup, Nsector) to (Nsector, Ngroup, snapshot)
P_evol_arr = np.transpose(P_evol_arr, (2, 1, 0))
P_16_arr = np.transpose(P_16_arr, (2, 1, 0))
P_84_arr = np.transpose(P_84_arr, (2, 1, 0))
snr_P_evol_arr = np.transpose(snr_P_evol_arr)

figPgray, axgray = plt.subplots(2, 1, figsize=(10, 16))
figPangle, axangle = plt.subplots(1, 1, figsize=(10, 8))
if how == '':
    figP, ax = plt.subplots(2, len(groups), figsize=(9*len(groups), 8))
    axes = ([axgray[0], axgray[1], axangle] + [ax[i][j] for i in range(2) for j in range(len(groups))])
    ax[0][0].set_ylabel(r'median $P$ (%)')
    for j in range(len(groups)):
        ax[0][j].set_ylim(0.5, 5)
        # ax[1][j].set_ylim(1, 80)
        # ax[1][j].set_yscale('log')
        ax[1][j].set_xlabel(r't/t$_{\rm fb}$', fontsize=30)
    ax[0][j].legend(fontsize=16)
    ax[1][0].set_ylabel(r'median $S/N$')
else:
    X_op_arr = np.transpose(X_op_arr)
    groups = P_label_list
    figP, ax = plt.subplots(1, len(groups), figsize=(8*len(groups), 8))
    figXop, (ax_XopP, ax_XopL) = plt.subplots(1, 2, figsize=(18, 8))
    axes = ([axgray[0], axgray[1], axangle, ax_XopP, ax_XopL] + [ax[j] for j in range(len(groups))])
    ax[0].set_ylabel(r'median $P$ (%)', fontsize=30)
    ax[0].set_ylim(0, 8)
    ax[1].set_ylim(0, 8)
    ax[2].set_ylim(0, 18)
    ax_XopP.set_ylabel(r'median $P$ (%)')
    ax_XopP.set_xlabel(r'$L_{\rm X}/L_{\rm opt}$')
    ax_XopP.set_xscale('log')
    ax_XopL.set_yscale('log')
    ax_XopL.set_ylabel(r'$L_{\rm X}/L_{\rm opt}$')

for m in range(len(labels_sec)): 
    P_evol[labels_sec[m]] = {}
    for g, group in enumerate(groups):
        P_evol[labels_sec[m]][f'group {group}'] = P_evol_arr[m][g]
        P_evol[labels_sec[m]][f'P_16 group {group}'] = P_16_arr[m][g]
        P_evol[labels_sec[m]][f'P_84 group {group}'] = P_84_arr[m][g]
        if how == '':
            P_evol[labels_sec[m]][f'snr group {group}'] = snr_P_evol_arr[m][g]

figmoll = plt.figure(figsize=(12,10))
axLmoll = figmoll.add_subplot(projection='mollweide')

time_plot = P_evol['time']
axangle.plot(time_plot, Pangle_tot, '--', color='k', label='Total')
for l, lab in enumerate(labels_sec):  
    axLmoll.scatter(longitude_moll[indices_sec[l]], latitude_moll[indices_sec[l]], c=color_obs[l], s=40, marker = 'H')
    if lab == 'South pole':    
        continue
    axgray[0].plot(time_plot, P_gray_evol[l]*100, 'o-', color=color_obs[l], label=lab)
    axgray[1].plot(time_plot, snr_P_gray_evol[l], 'o-', color=color_obs[l])
    axangle.plot(time_plot, Pangle_evol[l]*radians, 'o-', color=color_obs[l], label=lab)
    axangle.fill_between(time_plot, Pangle_16evol[l]*radians, Pangle_84evol[l]*radians, color=color_obs[l], alpha=0.1)
    if how == 'mix_bands':
        ax_XopP.plot(X_op_arr[l], P_evol[lab][f'group Optical']*100, 'o-', color=color_obs[l], label=lab)
        ax_XopL.plot(time_plot, X_op_arr[l], 'o-', color=color_obs[l], label=lab)
    for g, group in enumerate(groups): 
        P_line = 100*P_evol[lab][f'group {group}']
        P_16_line = 100*P_evol[lab][f'P_16 group {group}']
        P_84_line = 100*P_evol[lab][f'P_84 group {group}']
        yerr = [P_line - P_16_line, P_84_line - P_line]
        if how == '':
            snr_line = P_evol[lab][f'snr group {group}']
            ax[1][g].plot(time_plot, snr_line, 'o-', color=color_obs[l], label=lab)
            ax[0][g].plot(time_plot, P_line, 'o-', color=color_obs[l], label=lab)
            ax[0][g].fill_between(time_plot, P_16_line, P_84_line, color=color_obs[l], alpha=0.2)
            ax[0][g].set_title(f'Group {group}', fontsize = 25)
        else:
            ax[g].set_title(f'{group}', fontsize = 25)
            ax[g].plot(time_plot, P_line, 'o-', color=color_obs[l], label=lab, markersize=8)
            ax[g].fill_between(time_plot, P_16_line, P_84_line, color=color_obs[l], alpha=0.1)
            # ax[g].errorbar(time_plot, P_line, yerr=yerr, fmt='o', color=color_obs[l])
if how == 'mix_bands':
    ax[len(groups)-1].legend(fontsize=18)
axgray[1].set_ylabel(r'median $S/N$')
axgray[0].set_ylabel(r'median $P$ (%)', fontsize=30)
axangle.set_ylabel(r'median $\chi$ (rad)')
axangle.set_ylim(-np.pi/2, np.pi/2)
for a in axes:
    a.tick_params(axis='both', which='major', length=8, width=1.5, labelsize=30)
    a.tick_params(axis='both', which='minor', length=6, width=1, labelsize=30)
    a.grid()
    if how == 'mix_bands':
        if a != ax_XopP:
            a.set_xlabel(r't/t$_{\rm fb}$', fontsize=30)
            a.set_xlim(0.9, 2.3)
    else:
        a.set_xlim(0.9, 2.3)
axgray[0].legend(fontsize=16)
axgray[1].set_ylim(1, 50) 
axgray[1].set_yscale('log')
figPangle.tight_layout()
figPangle.savefig(f'{abspath}/Figs/3.paperPol/Pangle_evol.pdf', dpi=300)
figPgray.tight_layout()
figP.tight_layout()

#%% with moll
band = "Optical"
vmin, vmax = 0.1, 7

fig = plt.figure(figsize=(16, 15))

gs = fig.add_gridspec(
    3, 6,
    height_ratios=[1, 1.8, 1.5],
    hspace=0.25,
    wspace=0.35
)

axEvol = fig.add_subplot(gs[1, :])
axUV = fig.add_subplot(gs[2, :3], sharex=axEvol)
axXray = fig.add_subplot(gs[2, 3:], sharex=axEvol)

# ------------------------------------------------------------------
# Polarization evolution
# ------------------------------------------------------------------

axes_evol = {
    "Optical": axEvol,
    "UV": axUV,
    "X-ray": axXray
}

for band_evol, ax_band in axes_evol.items():

    for l, lab in enumerate(labels_sec):

        if lab == "South pole":
            continue

        P_line = 100 * P_evol[lab][f"group {band_evol}"]
        P_16 = 100 * P_evol[lab][f"P_16 group {band_evol}"]
        P_84 = 100 * P_evol[lab][f"P_84 group {band_evol}"]

        ax_band.plot(
            time_plot, P_line, "o-",
            color=color_obs[l],
            label=lab,
            markersize=8,
            linewidth=2
        )

        ax_band.fill_between(
            time_plot, P_16, P_84,
            color=color_obs[l],
            alpha=0.1
        )

    ax_band.set_title(band_evol, fontsize=25)
    ax_band.set_xlim(0.9, 2.3)
    ax_band.tick_params(labelsize=22)
    ax_band.grid(alpha=0.3)

axEvol.set_ylim(0, vmax)
axUV.set_ylim(0, vmax)
axXray.set_ylim(0, 18)

axEvol.set_ylabel(r"median $P$ (%)", fontsize=25)
axUV.set_ylabel(r"median $P$ (%)", fontsize=25)

for a in [axEvol, axUV, axXray]:
    a.set_xlabel(r"$t/t_{\rm fb}$", fontsize=25)

axEvol.legend(fontsize=16, loc="upper left")

# ------------------------------------------------------------------
# Mollweide projections
# ------------------------------------------------------------------

axes_moll = []

# Choose the angular sector from which the arrows originate
sector_arrow = "Eccentric flow side"

for i, snap in enumerate(snaps_moll):

    idx = snaps.index(snap)
    t_snap = time_plot[idx]

    axMoll = fig.add_subplot(
    gs[0, 2*i:2*i+2],
    projection="mollweide"
    )

    axes_moll.append(axMoll)

    img = plot_moll(
        axMoll, snap, band,
        vmin=vmin, vmax=vmax
    )

    axMoll.set_title(
        fr"$t={t_snap:.2f}\,t_{{\rm fb}}$",
        fontsize=20,
        pad=10
    )

    axEvol.axvline(
    t_snap,
    color="grey",
    linestyle="--",
    linewidth=1.2,
    alpha=0.6
    )

    arrow = ConnectionPatch(
        xyA=(t_snap, 1),
        coordsA=axEvol.get_xaxis_transform(),
        axesA=axEvol,

        xyB=(0.5, 0),
        coordsB="axes fraction",
        axesB=axMoll,

        arrowstyle="->",
        connectionstyle="arc3,rad=0",
        mutation_scale=20,
        linewidth=1.5,
        linestyle="-",
        color="k",
        shrinkA=0,
        shrinkB=5,
        clip_on=False,
        zorder=20
    )

    fig.add_artist(arrow)

fig.subplots_adjust(
left=0.08,
right=0.97,
top=0.88,
bottom=0.07,
hspace=0.30
)

cax = fig.add_axes([0.30, 0.94, 0.40, 0.012])

cbar = fig.colorbar(
    img,
    cax=cax,
    orientation="horizontal"
)

cbar.set_label(r"$P_{\rm opt}$ (%)", fontsize=22)
cbar.ax.tick_params(labelsize=18)
cbar.ax.xaxis.set_label_position("top")
cbar.ax.xaxis.set_ticks_position("top")

# fig.savefig(
#     f"{abspath}/Figs/3.paperPol/P_evol_moll_allbands.pdf",
#     dpi=300,
#     bbox_inches="tight"
# )

fig.tight_layout()
fig.savefig(f'{abspath}/Figs/3.paperPol/Pbands_evol_{how}.pdf', dpi=300)
