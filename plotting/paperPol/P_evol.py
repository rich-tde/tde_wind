#!/usr/bin/env python3
abspath = '/Users/paolamartire/shocks'
import sys

sys.path.append(abspath)
import numpy as np
import matplotlib.pyplot as plt
from math import radians
import Utilities.prelude as prel
from src import orbits as orb
from Utilities.operators import split_cells
from plotting.paperPol.P_moll import extract_poli
from Utilities.basic_units import radians
import Utilities.prelude as prel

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
lines_group = ['-', '--', ':']
choice = 'split_stream'
snr_thresh = 5
how = 'mix_bands' #'' or 'mix_bands'
if how == 'mix_bands':
    groups = np.arange(10)
elif how == '':
    groups = [2, 4, 6, 8]

folder = f'R{Rstar}M{mstar}BH{Mbh}beta{beta}S60n{n}{compton}{check}'
params = [Mbh, Rstar, mstar, beta]
things = orb.get_things_about(params)
tfallback = things['t_fb_days']
tfallback_cgs = tfallback * 24 * 3600

tfbs = np.zeros(len(snaps))
Pangle_tot = np.zeros(len(snaps))
P_evol = {}
P_gray_evol = []
snr_P_gray_evol = []
P_evol_arr = []
P_16_arr = []
P_84_arr = []
X_op_arr = []
snr_P_evol_arr = []
Pangle_evol = []
for s, snap in enumerate(snaps):  
    if check == 'MG':
        time = np.loadtxt(f'{abspath}/data/{folder}/snap_{snap}/Time_snap_{snap}.txt')
        tfbs[s] = time*prel.tsol_cgs/tfallback_cgs
        print(tfbs[s])
    if check == 'HiResNewAMR':
        folder_fld = f'R{Rstar}M{mstar}BH{Mbh}beta{beta}S60n{n}{compton}HiResNewAMR'
        data_fld = np.loadtxt(f'{abspath}/data/{folder_fld}/HiResNewAMR_red.csv', delimiter=',', dtype=float)
        snaps_fld, tfb_fld, Lum_fld = data_fld[:, 0], data_fld[:, 1], data_fld[:, 2]
        snaps_fld = snaps_fld.astype(int)
        idx_time_fld = np.argmin(np.abs(snaps_fld - snap))
        tfbs[s] = tfb_fld[idx_time_fld]

    if snap == 320:
        path_file =  f'{abspath}/TDE/{folder}/Polarization/{snap}/tde_10000polarization{snap}.vtk'
    else:
        path_file =  f'{abspath}/TDE/{folder}/Polarization/{snap}/tde_{generat}polarization{snap}.vtk'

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
    Pangle_tot[s] = np.median(Pangle[snr_P_gray > snr_thresh])
    P_med_idx = np.zeros(len(indices_sec))
    snr_P_med_idx = np.zeros(len(indices_sec))
    Pangle_med_idx = np.zeros(len(indices_sec))
    for i, indices in enumerate(indices_sec):
        P_sector = P_gray[indices]
        snr_P_sector = snr_P_gray[indices]
        Pangle_sector = Pangle[indices]
        P_tocare = P_sector[snr_P_sector > snr_thresh]
        snr_P_tocare = snr_P_sector[snr_P_sector > snr_thresh]
        Pangle_tocare = Pangle_sector[snr_P_sector > snr_thresh]
        P_med_idx[i] = np.median(P_tocare) if len(P_tocare) > 0 else np.nan
        snr_P_med_idx[i] = np.median(snr_P_tocare) if len(snr_P_tocare) > 0 else np.nan
        Pangle_med_idx[i] = np.median(Pangle_tocare) if len(Pangle_tocare) > 0 else np.nan
    P_gray_evol.append(P_med_idx)
    snr_P_gray_evol.append(snr_P_med_idx)
    Pangle_evol.append(Pangle_med_idx)

    P_group = []
    snr_P_group = []
    P_16_group = []
    P_84_group = []
    P_group_all = []
    P_16_group_all = []
    P_84_group_all = []
    L_group_all = []
    X_op_group = []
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
            idx_wrong = np.where(r_th/r_ph > 1)[0]
            print(f"Warning: r_th/r_ph > 1 for group {group} at indices {idx_wrong}")
            print(f"r_th/r_ph values: {r_th[idx_wrong] / r_ph[idx_wrong]}")
            
        if how == 'mix_bands':
            P[snr_P < snr_thresh] = np.nan
            P_group_all.append(P)
            # Lum[snr_P < snr_thresh] = np.nan
            L_group_all.append(Lum)

        elif how == '':
            P_med_idx = np.zeros(len(indices_sec))
            P_16_idx = np.zeros(len(indices_sec))
            P_84_idx = np.zeros(len(indices_sec))
            snr_P_med_idx = np.zeros(len(indices_sec))
            for i, indices in enumerate(indices_sec):
                P_sector = P[indices]
                snr_P_sector = snr_P[indices]
                P_tocare = P_sector[snr_P_sector > snr_thresh]
                snr_P_tocare = snr_P_sector[snr_P_sector > snr_thresh]
                P_med_idx[i] = np.median(P_tocare) if len(P_tocare) > 0 else np.nan
                P_16_idx[i] = np.percentile(P_tocare, 16) if len(P_tocare) > 0 else np.nan
                P_84_idx[i] =  np.percentile(P_tocare, 84) if len(P_tocare) > 0 else np.nan
                snr_P_med_idx[i] = np.median(snr_P_tocare) if len(snr_P_tocare) > 0 else np.nan
            
            P_group.append(P_med_idx) # at the end:shape: (len(groups), len(indices_sec))
            P_16_group.append(P_16_idx)
            P_84_group.append(P_84_idx)
            snr_P_group.append(snr_P_med_idx)
    if how == 'mix_bands':
        P_opt = np.nanmedian(P_group_all[1:3], axis=0) if not np.all(np.isnan(P_group_all[1:3])) else np.nan * np.ones(len(x))
        P_UV  = np.nanmedian(P_group_all[3:5], axis=0) if not np.all(np.isnan(P_group_all[3:5])) else np.nan * np.ones(len(x))
        P_X   = np.nanmedian(P_group_all[8:], axis=0) if not np.all(np.isnan(P_group_all[8:])) else np.nan * np.ones(len(x))
        Lum_opt = np.nansum(L_group_all[1:3], axis=0) if not np.all(np.isnan(L_group_all[1:3])) else np.nan * np.ones(len(x))
        # Lum_UV  = np.nansum(L_group_all[3:5], axis=0) if not np.all(np.isnan(L_group_all[3:5])) else np.nan * np.ones(len(x))
        Lum_X   = np.nansum(L_group_all[8:], axis=0) if not np.all(np.isnan(L_group_all[8:])) else np.nan * np.ones(len(x))
        Lum_X_op = Lum_opt #Lum_X / Lum_opt 
        P_label_list = ['Optical', 'UV', 'X-ray']
        P_mix_list = [P_opt, P_UV, P_X]
        X_op_med_idx = np.zeros(len(indices_sec))
        for i, indices in enumerate(indices_sec):
            X_op_sector = Lum_X_op[indices]
            # print(X_op_sector)
            X_op_med_idx[i] = np.nanmedian(X_op_sector)
        for P_band in P_mix_list:
            P_16_idx = np.zeros(len(indices_sec))
            P_84_idx = np.zeros(len(indices_sec))
            P_med_idx = np.zeros(len(indices_sec))
            for i, indices in enumerate(indices_sec):
                P_sector = P_band[indices]
                P_16_idx[i] = np.nanpercentile(P_sector, 16)
                P_84_idx[i] = np.nanpercentile(P_sector, 84)
                P_med_idx[i] = np.nanmedian(P_sector) 
            P_16_group.append(P_16_idx)
            P_84_group.append(P_84_idx)
            P_group.append(P_med_idx) # at the end:shape: (len(groups), len(indices_sec))
    else:
        snr_P_evol_arr.append(snr_P_group)

    P_evol_arr.append(P_group) # at the end:shape: (len(snaps), len(groups), len(indices_sec))
    P_16_arr.append(P_16_group)
    P_84_arr.append(P_84_group)

    if how == 'mix_bands':
        X_op_arr.append(X_op_med_idx)
        

P_evol['time']= tfbs
P_evol_arr = np.transpose(P_evol_arr) # (len(indices_sec), len(groups), len(snaps))
P_16_arr = np.transpose(P_16_arr)
P_84_arr = np.transpose(P_84_arr)
snr_P_evol_arr = np.transpose(snr_P_evol_arr)
P_gray_evol = np.transpose(P_gray_evol)
snr_P_gray_evol = np.transpose(snr_P_gray_evol)
Pangle_evol = np.transpose(Pangle_evol)

figPgray, axgray = plt.subplots(2, 1, figsize=(10, 16))
figPangle, axangle = plt.subplots(1, 1, figsize=(10, 8))
if how == '':
    figP, ax = plt.subplots(2, len(groups), figsize=(8*len(groups), 12))
    axes = ([axgray[0], axgray[1], axangle] + [ax[i][j] for i in range(2) for j in range(len(groups))])
    ax[0][0].set_ylabel(r'median $P$ (%)')
    for j in range(len(groups)):
        ax[0][j].set_ylim(0.5, 5)
        # ax[1][j].set_ylim(1, 80)
        # ax[1][j].set_yscale('log')
        ax[1][j].set_xlabel(r't/t$_{\rm fb}$')
    ax[0][j].legend(fontsize=16)
    ax[1][0].set_ylabel(r'median $S/N$')
else:
    X_op_arr = np.transpose(X_op_arr)
    groups = P_label_list
    figP, ax = plt.subplots(1, len(groups), figsize=(8*len(groups), 8))
    figXop, ax_Xop = plt.subplots(1, 1, figsize=(10, 8))
    axes = ([axgray[0], axgray[1], axangle, ax_Xop] + [ax[j] for j in range(len(groups))])
    ax[0].set_ylabel(r'median $P$ (%)')
    ax[0].set_ylim(0, 8)
    ax[1].set_ylim(0, 8)
    ax[2].set_ylim(0, 18)
    ax_Xop.set_ylabel(r'median $P$ (%)')
    ax_Xop.set_xlabel(r'median $L_{\rm opt}$') #$L_{\rm X}/L_{\rm opt}$')
    ax_Xop.set_xscale('log')
    # for j in range(len(groups)):
    #     ax[j].set_ylim(0.5, 5)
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
    if how == 'mix_bands':
        ax_Xop.plot(X_op_arr[l], P_evol[lab][f'group Optical']*100, 'o-', color=color_obs[l], label=lab)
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
            ax[0][g].set_title(f'Group {group}', fontsize = 20)
        else:
            ax[g].set_title(f'{group}', fontsize = 20)
            ax[g].plot(time_plot, P_line, 'o-', color=color_obs[l], label=lab, markersize=8)
            ax[g].fill_between(time_plot, P_16_line, P_84_line, color=color_obs[l], alpha=0.1)
            # ax[g].errorbar(time_plot, P_line, yerr=yerr, fmt='o', color=color_obs[l])
if how == 'mix_bands':
    ax[len(groups)-1].legend(fontsize=18)
axgray[1].set_ylabel(r'median $S/N$')
axgray[0].set_ylabel(r'median $P$ (%)')
axangle.set_ylabel(r'median $\chi$ (rad)')
axangle.set_ylim(-np.pi/2, np.pi/2)
for a in axes:
    a.tick_params(axis='both', which='major', length=8, width=1.5)
    a.tick_params(axis='both', which='minor', length=6, width=1)
    a.grid()
    if how == 'mix_bands':
        if a != ax_Xop:
            a.set_xlabel(r't/t$_{\rm fb}$')
            a.set_xlim(0.9, 2.3)
    else:
        a.set_xlim(0.9, 2.3)
axgray[0].legend(fontsize=16)
axgray[1].set_ylim(1, 50) 
axgray[1].set_yscale('log')
# figP.suptitle(f'Polarization evolution for {generat} GEN', fontsize = 20)
figP.tight_layout()
figP.savefig(f'{abspath}/Figs/3.paperPol/P_evol_{how}.pdf', dpi=300)
figPangle.tight_layout()
figPangle.savefig(f'{abspath}/Figs/3.paperPol/Pangle_evol.pdf', dpi=300)
figPgray.tight_layout()

