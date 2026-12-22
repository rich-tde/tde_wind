"""Plots for referee report."""
abspath = '/Users/paolamartire/shocks'
import sys
sys.path.append(abspath)

import numpy as np
import matplotlib.pyplot as plt
import healpy as hp
import matplotlib.gridspec as gridspec
import matplotlib.colors as colors
from matplotlib import lines as MdotMines
from scipy import integrate as sci
import Utilities.prelude as prel
from Utilities.operators import choose_observers
from src import orbits as orb
from plotting.paperEdd.IHopeIsTheLast import ratio_BigOverSmall, ratio_FirstOverSecond
#%%
m = 4
Mbh = 10**m
beta = 1
mstar = .5
Rstar = .47
n = 1.5
compton = 'Compton'
how = 'isot'
params = [Mbh, Rstar, mstar, beta]
things = orb.get_things_about(params)
t_fb_days = things['t_fb_days']
amin = things['a_mb']
Rt = things['Rt']
t_fall = things['t_fb_days']
t_fall_cgs = t_fall * 24 * 3600
r_chosen = 0.5*amin
which_r_title = '05amin'
add = '' # '' or '_Sec'
commonfold = f'R{Rstar}M{mstar}BH{Mbh}beta{beta}S60n{n}{compton}'
observers_xyz = hp.pix2vec(prel.NSIDE, range(prel.NPIX))
observers_xyz = np.array(observers_xyz)
indices_obs, label_obs, colors_obs, lines_obs, _, _ = choose_observers(observers_xyz, choice = 'split_stream')
Ledd_sol, Medd_sol = orb.Edd(Mbh, 1.44/(prel.Rsol_cgs**2/prel.Msol_cgs), 1, prel.csol_cgs, prel.G)
Ledd_cgs = Ledd_sol * prel.en_converter/prel.tsol_cgs
Medd_cgs = Medd_sol * prel.Msol_cgs/prel.tsol_cgs 

#%% Load dissipation (positive sign, which is the one of pericenter) data
dataDissL = np.loadtxt(f'{abspath}/data/{commonfold}LowResNewAMR/Rdiss_LowResNewAMR.csv', delimiter=',', dtype=float, skiprows=1)
tfbdissL, LDissL = dataDissL[:,1], dataDissL[:,3] *  prel.en_converter/prel.tsol_cgs
dataDiss = np.loadtxt(f'{abspath}/data/{commonfold}NewAMR/Rdiss_NewAMR.csv', delimiter=',', dtype=float, skiprows=1)
tfbdiss, LDiss = dataDiss[:,1], dataDiss[:,3] * prel.en_converter/prel.tsol_cgs
dataDissH = np.loadtxt(f'{abspath}/data/{commonfold}HiResNewAMR/1.paperEdd/Rdiss_HiResNewAMR.csv', delimiter=',', dtype=float, skiprows=1)
tfbdissH, LDissH = dataDissH[:,1], dataDissH[:,3] *  prel.en_converter/prel.tsol_cgs
# global energy budget
dataL = np.loadtxt(f'{abspath}/data/{commonfold}LowResNewAMR/convE_LowResNewAMR.csv', delimiter=',', dtype=float, skiprows=1)
tfb_oeL, col_ieL, col_orb_en_posL, col_orb_en_negL, col_radL = dataL[:, 1], dataL[:, 2], dataL[:, 3], dataL[:, 4], dataL[:, 5]
col_orb_enL = col_orb_en_posL + col_orb_en_negL
data = np.loadtxt(f'{abspath}/data/{commonfold}NewAMR/convE_NewAMR.csv', delimiter=',', dtype=float, skiprows=1)
tfb_oe, col_ie, col_orb_en_pos, col_orb_en_neg, col_rad = data[:, 1], data[:, 2], data[:, 3], data[:, 4], data[:, 5]
col_orb_en = col_orb_en_pos + col_orb_en_neg
dataH = np.loadtxt(f'{abspath}/data/{commonfold}HiResNewAMR/1.paperEdd/convE_HiResNewAMR.csv', delimiter=',', dtype=float, skiprows=1)
tfb_oeH, col_ieH, col_orb_en_posH, col_orb_en_negH, col_radH = dataH[:, 1], dataH[:, 2], dataH[:, 3], dataH[:, 4], dataH[:, 5]
col_orb_enH = col_orb_en_posH + col_orb_en_negH
# relative differences L-M
tfb_ratio_orbnegL, ratio_orbnegL, rel_err_orbnegL = ratio_BigOverSmall(tfb_oe, col_orb_en_neg, tfb_oeL, col_orb_en_negL)
_, ratio_orbposL, rel_err_orbposL = ratio_BigOverSmall(tfb_oe, col_orb_en_pos, tfb_oeL, col_orb_en_posL)
tfb_ratio_orbL, ratio_orbL, rel_err_orbL = ratio_BigOverSmall(tfb_oe, col_orb_en, tfb_oeL, col_orb_enL)
_, ratio_ieL, rel_err_ieL = ratio_BigOverSmall(tfb_oe, col_ie, tfb_oeL, col_ieL)
_, ratio_radL, rel_err_radL = ratio_BigOverSmall(tfb_oe, col_rad, tfb_oeL, col_radL)
# relative difference M-H
tfb_ratio_orbnegH, ratio_orbnegH, rel_err_orbnegH = ratio_BigOverSmall(tfb_oe, col_orb_en_neg, tfb_oeH, col_orb_en_negH)
_, ratio_orbposH, rel_err_orbposH = ratio_BigOverSmall(tfb_oe, col_orb_en_pos, tfb_oeH, col_orb_en_posH)
tfb_ratio_orbH, ratio_orbH, rel_err_orbH = ratio_BigOverSmall(tfb_oe, col_orb_en, tfb_oeH, col_orb_enH)
_, ratio_ieH, rel_err_ieH = ratio_BigOverSmall(tfb_oe, col_ie, tfb_oeH, col_ieH)
_, ratio_radH, rel_err_radH = ratio_BigOverSmall(tfb_oe, col_rad, tfb_oeH, col_radH)

folderH = f'R{Rstar}M{mstar}BH{Mbh}beta{beta}S60n{n}{compton}HiResNewAMR'
dataH = np.load(f'{abspath}/data/{commonfold}HiResNewAMR/wind/energies_keepDynUnb_split_stream.npy', allow_pickle=True).item()
tfbH = np.transpose(np.array([dataH[key]['tfb'] for key in dataH.keys()]))
Ekin_secH = prel.en_converter * np.transpose(np.array([dataH[key]['Ekin_sec'] for key in dataH.keys()]))
OE_secH = prel.en_converter * np.transpose(np.array([dataH[key]['OE_sec'] for key in dataH.keys()]))
bern_secH = prel.en_converter * np.transpose(np.array([dataH[key]['bern_sec'] for key in dataH.keys()]))
bern_sec_boundH = prel.en_converter * np.transpose(np.array([dataH[key]['bern_sec_bound'] for key in dataH.keys()]))
print('Excluding the Eccentric flow from the wind energy budget', flush = True)
Ekin_secH[0] = np.zeros(tfbH.shape)
OE_secH[0] = np.zeros(tfbH.shape)
bern_secH[0] = np.zeros(tfbH.shape)
IE_secH = prel.en_converter * np.transpose(np.array([dataH[key]['IE_sec_tot'] for key in dataH.keys()]))
Rad_secH = prel.en_converter * np.transpose(np.array([dataH[key]['Rad_sec_tot'] for key in dataH.keys()]))
Diss_secH = prel.en_converter/prel.tsol_cgs * np.transpose(np.array([dataH[key]['Diss_sec_tot'] for key in dataH.keys()]))

tfbH_cgs = tfbH * t_fall_cgs
en_dissH = sci.cumulative_trapezoid(Diss_secH, tfbH_cgs, axis = 1, initial = 0)

# total energies
all_IEH = np.sum(IE_secH, axis = 0)
all_RadH = np.sum(Rad_secH, axis = 0)
all_DissH = np.sum(en_dissH, axis = 0)
all_DissRateH = np.sum(Diss_secH, axis = 0)
all_EkinH = np.sum(Ekin_secH, axis = 0)
all_BernH = np.sum(bern_secH, axis = 0)
all_OEH = np.sum(OE_secH, axis = 0)

folderM = f'{commonfold}NewAMR'
dataM = np.load(f'{abspath}/data/{folderM}/wind/energies_keepDynUnb_split_stream.npy', allow_pickle=True).item()
tfbM = np.transpose(np.array([dataM[key]['tfb'] for key in dataM.keys()]))
Ekin_secM = prel.en_converter * np.transpose(np.array([dataM[key]['Ekin_sec'] for key in dataM.keys()]))
OE_secM = prel.en_converter * np.transpose(np.array([dataM[key]['OE_sec'] for key in dataM.keys()]))
bern_secM = prel.en_converter * np.transpose(np.array([dataM[key]['bern_sec'] for key in dataM.keys()]))
bern_sec_boundM = prel.en_converter * np.transpose(np.array([dataM[key]['bern_sec_bound'] for key in dataM.keys()]))
Ekin_secM[0] = np.zeros(tfbM.shape)
OE_secM[0] = np.zeros(tfbM.shape)
bern_secM[0] = np.zeros(tfbM.shape)
IE_secM = prel.en_converter * np.transpose(np.array([dataM[key]['IE_sec_tot'] for key in dataM.keys()]))
Rad_secM = prel.en_converter * np.transpose(np.array([dataM[key]['Rad_sec_tot'] for key in dataM.keys()]))
Diss_secM = prel.en_converter/prel.tsol_cgs  * np.transpose(np.array([dataM[key]['Diss_sec_tot'] for key in dataM.keys()]))

tfbM_cgs = tfbM * t_fall_cgs
en_dissM = sci.cumulative_trapezoid(Diss_secM, tfbM_cgs, axis = 1, initial = 0)
all_IEM = np.sum(IE_secM, axis = 0)
all_RadM = np.sum(Rad_secM, axis = 0)
all_DissM = np.sum(en_dissM, axis = 0)
all_DissRateM = np.sum(Diss_secM, axis = 0)
all_EkinM = np.sum(Ekin_secM, axis = 0)
all_BernM = np.sum(bern_secM, axis = 0)
all_OEM = np.sum(OE_secM, axis = 0)

# ratio
time_ratio, ratioIE, _ = ratio_FirstOverSecond(tfbM, all_IEM, tfbH, all_IEH)
_, ratioR, _ = ratio_FirstOverSecond(tfbM, all_RadM, tfbH, all_RadH)
_, ratioD, _ = ratio_FirstOverSecond(tfbM, all_DissM, tfbH, all_DissH)
_, ratioEkin, _ = ratio_FirstOverSecond(tfbM, all_EkinM, tfbH, all_EkinH)
_, ratioB, _ = ratio_FirstOverSecond(tfbM, all_BernM, tfbH, all_BernH)
_, ratioOE, _ = ratio_FirstOverSecond(tfbM, all_OEM, tfbH, all_OEH)

# Referee report
figRef, ((axTot, axW), (axErrT, axErrW)) = plt.subplots(2, 2, figsize=(25,18))
axTot.set_ylabel(r'Energy E (erg)', fontsize = 35)
axErrT.set_ylabel(r'E$_{\rm Middle}$/E$_{\rm High}$', fontsize = 38)
# High Res
axTot.plot(tfbH, all_IEH, label = 'Thermal energy', c = 'r')
axTot.plot(tfbH, all_RadH, label = 'Radiation energy', c = 'b')
axTot.plot(tfbH, all_DissH, label = 'Dissipation energy', c = 'g')
axW.plot(tfbH, all_EkinH, label = 'Wind kinetic energy', c = 'orange')
axW.plot(tfbH, all_BernH, label = 'Wind binding energy', c = 'purple')
# axW.plot(tfbH, all_OEH, label = 'Wind orbital energy', c = 'brown')
# Middle res
axTot.plot(tfbM, all_IEM, ls = '-.', c = 'r')
axTot.plot(tfbM, all_RadM, ls = '-.', c = 'b')
axTot.plot(tfbM, all_DissM, ls = '-.', c = 'g')
axW.plot(tfbM, all_EkinM, ls = '-.', c = 'orange')
axW.plot(tfbM, all_BernM, ls = '-.', c = 'purple')
# axW.plot(tfbM, all_OEM, ls = '-.', c = 'brown')
# ratios
axErrT.plot(time_ratio, ratioIE, c = 'r')
axErrT.plot(time_ratio, ratioR, c = 'b')
axErrT.plot(time_ratio, ratioD, c = 'g')
axErrW.plot(time_ratio, ratioEkin, c = 'orange')
axErrW.plot(time_ratio, ratioB, c = 'purple')
# axErrW.plot(time_ratio, ratioOE, c = 'brown')

# If you want to distinguish sectors
figE, ((axIE, axRad, axDiss), (ax_ratioIE, ax_ratioRad, ax_ratioDiss)) = plt.subplots(2, 3, figsize=(35,15))
figW, ((axB, axEkin), (ax_ratioB, ax_ratioEkin)) = plt.subplots(2, 2, figsize=(18,15))
axIE.set_ylabel(r'Energy E (erg)', fontsize = 35)
axB.set_ylabel(r'Energy E (erg)', fontsize = 35)
ax_ratioIE.set_ylabel(r'E$_{\rm Middle}$/E$_{\rm High}$', fontsize = 25)
ax_ratioB.set_ylabel(r'E$_{\rm Middle}$/E$_{\rm High}$', fontsize = 25)
axIE.plot(tfbH, all_IEH, c = 'k', label = 'Total')
axRad.plot(tfbH, all_RadH, c = 'k')
axDiss.plot(tfbH, all_DissH, c = 'k')
axEkin.plot(tfbH, all_EkinH, c = 'k')
axB.plot(tfbH, all_BernH, c = 'k', label = 'Total')
# Middle res
axIE.plot(tfbM, all_IEM, ls = '-.', c = 'k')
axRad.plot(tfbM, all_RadM, ls = '-.', c = 'k')
axDiss.plot(tfbM, all_DissM, ls = '-.', c = 'k') 
axEkin.plot(tfbM, all_EkinM, ls = '-.', c = 'k')
axB.plot(tfbM, all_BernM, ls = '-.', c = 'k')    
# ratios
ax_ratioIE.plot(time_ratio, ratioIE, c = 'k')
ax_ratioRad.plot(time_ratio, ratioR, c = 'k')
ax_ratioDiss.plot(time_ratio, ratioD, c = 'k')
ax_ratioEkin.plot(time_ratio, ratioEkin, c = 'k')
ax_ratioB.plot(time_ratio, ratioB, c = 'k')
for i, lab in enumerate(label_obs): 
    if lab in ['South pole']:
        continue
    axIE.plot(tfbH, IE_secH[i], c = colors_obs[i], label = label_obs[i])
    axRad.plot(tfbH, Rad_secH[i], c = colors_obs[i])
    axDiss.plot(tfbH, en_dissH[i], c = colors_obs[i])
    axEkin.plot(tfbH, Ekin_secH[i], c = colors_obs[i])
    axB.plot(tfbH, bern_secH[i], c = colors_obs[i], label = label_obs[i])
    axIE.plot(tfbM, IE_secM[i], c = colors_obs[i], ls = '-.')
    axRad.plot(tfbM, Rad_secM[i], c = colors_obs[i], ls = '-.')
    axDiss.plot(tfbM, en_dissM[i], c = colors_obs[i], ls = '-.')
    axEkin.plot(tfbM, Ekin_secM[i], c = colors_obs[i], ls = '-.')
    axB.plot(tfbM, bern_secM[i], c = colors_obs[i], ls = '-.')
    # ratios
    time_ratio, ratioIE, _ = ratio_FirstOverSecond(tfbM, IE_secM[i], tfbH, IE_secH[i])
    ax_ratioIE.plot(time_ratio, ratioIE, c = colors_obs[i], label = label_obs[i])
    time_ratio, ratioRad, _ = ratio_FirstOverSecond(tfbM, Rad_secM[i], tfbH, Rad_secH[i])
    ax_ratioRad.plot(time_ratio, ratioRad, c = colors_obs[i], label = label_obs[i])
    time_ratio, ratioDiss, _ = ratio_FirstOverSecond(tfbM, en_dissM[i], tfbH, en_dissH[i])
    ax_ratioDiss.plot(time_ratio, ratioDiss, c = colors_obs[i], label = label_obs[i])
    if lab in ['Eccentric flow side']:
        continue
    time_ratio, ratioEk, _ = ratio_FirstOverSecond(tfbM, Ekin_secM[i], tfbH, Ekin_secH[i])
    ax_ratioEkin.plot(time_ratio, ratioEk, c = colors_obs[i], label = label_obs[i])
    time_ratio, ratioB, _ = ratio_FirstOverSecond(tfbM, bern_secM[i], tfbH, bern_secH[i])
    ax_ratioB.plot(time_ratio, ratioB, c = colors_obs[i], label = label_obs[i])

for ax in (axIE, axRad, axDiss, axEkin, axB, ax_ratioIE, ax_ratioRad, ax_ratioDiss, ax_ratioEkin, ax_ratioB, axTot, axW, axErrT, axErrW):
    ax.tick_params(axis='both', which='major', width=1.2, length=7)
    ax.tick_params(axis='both', which='minor', width=0.9, length=5) 
    ax.grid()
    ax.tick_params(axis='both', which='major', length=12, width=1.2, labelsize=35)
    ax.tick_params(axis='both', which='minor', length=8, width=1)
    if ax not in [axW, axEkin, axB, axIE, axRad, axDiss, axEkin, axB, axTot]:
        ax.set_xlabel(r'$t/t_{\rm fb}$', fontsize = 35)
    if ax in [ax_ratioIE, ax_ratioRad, ax_ratioDiss, ax_ratioEkin, ax_ratioB, axErrT, axErrW]:
        ax.set_ylim(.8, 3)
    else:
        ax.set_yscale('log')
        ax.set_ylim(1e43, 9e48)
        if ax in [axEkin, axB]:
            ax.set_ylim(1e41, 9e48)
        elif ax == axTot:
            ax.set_ylim(1e45, 9e48)

# Legend 2: line-style explanation (solid vs dashed)
line_styles_parts = ['-', '-.']
labels_parts = [r'High Res', r'Middle Res']
for ax in [axTot, axW, axIE, axB]:
    legend1 = ax.legend(fontsize = 22, loc = 'upper left')
    ax.add_artist(legend1)
    if ax != axW:
        proxy_lines = []
        for l, line in enumerate(line_styles_parts):
            proxy_lines.append(
                MdotMines.Line2D([0], [0], color='k', ls=line, linewidth=2,
                            label=labels_parts[l]))
        ax.legend(handles = proxy_lines, fontsize = 22, loc='lower right')
axIE.set_title(r'Total thermal energy', fontsize = 28)
axRad.set_title(r'Total radiation energy', fontsize = 28)
axDiss.set_title(r'Total dissipation energy', fontsize = 28)
axEkin.set_title(r'Wind kinetic energy', fontsize = 28)
axB.set_title(r'Wind binding energy', fontsize = 28)
figE.tight_layout()
figW.tight_layout()
figRef.tight_layout()
figE.savefig(f'{abspath}/Figs/2.paperWind/referee/energies_tot_Sec.pdf', bbox_inches='tight', dpi = 350)
figW.savefig(f'{abspath}/Figs/2.paperWind/referee/energies_wind_Sec.pdf', bbox_inches='tight', dpi = 350)
figRef.savefig(f'{abspath}/Figs/2.paperWind/referee/energies.pdf', bbox_inches='tight', dpi = 350)

#%%
check = 'HiResNewAMR'
folder = f'{commonfold}{check}'
chosen_snaps = [76, 109, 151]
figR, axesR = plt.subplots(1, len(chosen_snaps), figsize=(8*len(chosen_snaps), 6))
figS, axesS = plt.subplots(1, len(chosen_snaps), figsize=(8*len(chosen_snaps), 6))
for s, snap in enumerate(chosen_snaps):
    tfb = np.loadtxt(f'{abspath}/TDE/{folder}/{snap}/tfb_{snap}.txt')
    box = np.load(f'{abspath}/TDE/{folder}/{snap}/box_{snap}.npy')
    print(f'Box: {box*prel.Rsol_cgs/1e14}', flush=True)
    photosphere = np.load(f'{abspath}/data/{folder}/photo/{check}_photo{snap}.npz')
    x_ph, y_ph, z_ph = photosphere['x'], photosphere['y'], photosphere['z']
    r_ph = np.sqrt(x_ph**2 + y_ph**2 + z_ph**2)
    print(snap, np.max(r_ph)*prel.Rsol_cgs/1e14)
    alpha_rossland_ph, alpha_scatter_ph, alpha_abs_ph = photosphere['alpha_rossland'], photosphere['alpha_scatter'], photosphere['alpha_abs']

    colorsphere = np.load(f'{abspath}/data/{folder}/spectra/{check}_Rcol{snap}.npz')
    x_th, y_th, z_th, den_th = colorsphere['x'], colorsphere['y'], colorsphere['z'], colorsphere['den']
    r_th = np.sqrt(x_th**2 + y_th**2 + z_th**2)
    alpha_rossland_th, alpha_scatter_th, alpha_abs_th = colorsphere['alpha_rossland'], colorsphere['alpha_scatter'], colorsphere['alpha_abs']

    axesR[s].set_title(f't = {tfb:.2f}' + r' $t_{\rm fb}$', fontsize=18)
    axesS[s].set_title(f't = {tfb:.2f}' + r' $t_{\rm fb}$', fontsize=18)
    for idx, index in enumerate(indices_obs):
        index = index[r_th[index] > Rt]
        axesR[s].scatter(r_th[index]/Rt, alpha_abs_th[index]/alpha_rossland_th[index], color = colors_obs[idx], label=label_obs[idx] if idx == 0 else "")
        axesS[s].scatter(r_th[index]/Rt, alpha_abs_th[index]/alpha_scatter_th[index], color = colors_obs[idx]) #, label=r'$\alpha_{\rm abs}$' if idx == 0 else "")

for ax in np.concatenate([axesR, axesS]):
    ax.set_xlabel(r'$r_{\rm th}/r_{\rm t}$')
    ax.tick_params(which='major', length = 7)
    ax.tick_params(which='minor', length = 5) 
    ax.loglog()
    ax.grid()
    if ax in axesS:
        ax.set_ylim(5e-1, 1e4)
axesS[0].set_ylabel(r'$\alpha_{\rm abs, Pl}/\sigma{\rm s}$')
axesR[0].legend()
axesR[0].set_ylabel(r'$\alpha_{\rm abs, Pl}/\alpha_{\rm Ross}$')
figS.savefig(f'{abspath}/Figs/2.paperWind/referee/alphas.pdf', dpi=350, bbox_inches='tight')

#%% Mollweide X-to-optical from Itamar
from scipy.interpolate import griddata
NSIDE_MG = 8
observers_xyz = hp.pix2vec(NSIDE_MG, range(hp.nside2npix(NSIDE_MG)))
observers_xyz = np.array(observers_xyz)
x, y, z = observers_xyz[0], observers_xyz[1], observers_xyz[2]
r = np.sqrt(x**2 + y**2 + z**2)   # Radius (should be 1 for unit vectors)
latitude_moll = np.arcsin(z / r)  
longitude_moll = np.arctan2(y, x)
# Regular grid in Mollweide coordinates
nlon = 720
nlat = 360
lon_grid = np.linspace(-np.pi, np.pi, nlon)
lat_grid = np.linspace(-np.pi/2, np.pi/2, nlat)
lon_mesh, lat_mesh = np.meshgrid(lon_grid, lat_grid)
# healpy uses theta = colatitude, phi = longitude in [0, 2pi)
theta = np.pi/2 - lat_mesh
phi = np.mod(lon_mesh, 2*np.pi)

freq_edges = np.loadtxt(f'{abspath}/src/Opacity/fromRICH/MG/frequency_edges.txt')
snaps_MG = [250, 320, 420]
figmesh = plt.figure(figsize=(40,15))
gs = gridspec.GridSpec(1, 3, wspace = 0.08) 
lat_ticks = np.array([-90, -70, -50, -20, 0, 20, 50, 70, 90])
lat_labels = 90 - lat_ticks
print(longitude_moll[x>0]*180/np.pi)
#%%
figmesh = plt.figure(figsize=(40, 15))
for i, snapMG in enumerate(snaps_MG):
    dataMG = np.loadtxt(f'{abspath}/data/R0.47M0.5BH10000beta1S60n1.5ComptonMG/snap_{snapMG}/L_snap_{snapMG}.txt')
    dataMG = np.transpose(dataMG)
    time = (np.loadtxt(f'{abspath}/data/R0.47M0.5BH10000beta1S60n1.5ComptonMG/snap_{snapMG}/Time_snap_{snapMG}.txt') * prel.tsol_cgs / t_fall_cgs)
    Lum_opt_tot = np.sum(dataMG[1:3], axis=0) #/len(dataMG[0])
    Lum_X_tot = np.sum(dataMG[8:], axis=0)#/len(dataMG[0])
    X_opt_ratio = Lum_X_tot / Lum_opt_tot 
    X_opt_ratio[Lum_opt_tot == 0] = 0

    # ratio_grid = hp.get_interp_val(
    #             X_opt_ratio,
    #             theta,
    #             phi)

    ratio_grid = griddata(
                points=(longitude_moll, latitude_moll),
                values=X_opt_ratio,
                xi=(lon_mesh, lat_mesh),
                method='linear')
    
    ax = figmesh.add_subplot(gs[0, i], projection='mollweide')
    ax.set_title(f't = {time:.2f} tfb', fontsize=24, y=1.15)
    ax.set_yticks(np.radians(lat_ticks))
    ax.set_yticklabels([fr'${x}^\circ$' for x in lat_labels])
    ax.grid()
    if i == 0:
        vmax = 80
        vmin = 5
    elif i == 1:
        vmax = 6e-2
        vmin = 1e-4
    else:
        vmax = 4e-2
        vmin = 1e-4
    img = ax.pcolormesh(lon_mesh, lat_mesh, ratio_grid, cmap='rainbow', norm=colors.LogNorm(vmin=vmin, vmax=vmax))
    cbar = plt.colorbar(img, orientation='horizontal', pad = 0.05)
    cbar.set_label(r'$L_{\rm X}/L_{\rm opt}$', fontsize=24)

    print('min Lx/Lopt', np.min(X_opt_ratio), 'at snap', snaps_MG, f' ({time} t_fb)')
figmesh.tight_layout()
figmesh.savefig(f'{abspath}/Figs/2.paperWind/referee/ratioXopt_MG.png', bbox_inches='tight', dpi=350)
# %%
