"""Plots for referee report."""
abspath = '/Users/paolamartire/shocks'
from secrets import choice
import sys

from scipy import io
sys.path.append(abspath)

import numpy as np
import matplotlib.pyplot as plt
import healpy as hp
import matplotlib.colors as colors
from matplotlib import lines as MdotMines
from scipy import integrate as sci
import Utilities.prelude as prel
from Utilities.operators import choose_observers
from src import orbits as orb
from plotting.paperEdd.IHopeIsTheLast import ratio_BigOverSmall, ratio_FirstOverSecond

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
commonfold = f'R{Rstar}M{mstar}BH{Mbh}beta{beta}S60n{n}{compton}'
observers_xyz = hp.pix2vec(prel.NSIDE, range(prel.NPIX))
observers_xyz = np.array(observers_xyz)
indices_obs, label_obs, colors_obs, lines_obs, _, _ = choose_observers(observers_xyz, choice = 'split_stream')
Ledd_sol, Medd_sol = orb.Edd(Mbh, 1.44/(prel.Rsol_cgs**2/prel.Msol_cgs), 1, prel.csol_cgs, prel.G)
Ledd_cgs = Ledd_sol * prel.en_converter/prel.tsol_cgs
Medd_cgs = Medd_sol * prel.Msol_cgs/prel.tsol_cgs 

# Load dissipation (positive sign, which is the one of pericenter) data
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

# Energy in different regions
figE, ((axIE, axRad, axDiss), (ax_ratioIE, ax_ratioRad, ax_ratioDiss)) = plt.subplots(2, 3, figsize=(30,15))
figW, ((axB, axEkin), (ax_ratioB, ax_ratioEkin)) = plt.subplots(2, 2, figsize=(18,15))
axIE.set_ylabel(r'Energy E (erg)', fontsize = 25)
axB.set_ylabel(r'Energy E (erg)', fontsize = 25)
ax_ratioIE.set_ylabel(r'E$_{\rm M}$/E$_{\rm H}$', fontsize = 25)
ax_ratioB.set_ylabel(r'E$_{\rm M}$/E$_{\rm H}$', fontsize = 25)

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
all_EkinH = np.sum(Ekin_secH, axis = 0)
all_BernH = np.sum(bern_secH, axis = 0)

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
all_EkinM = np.sum(Ekin_secM, axis = 0)
all_BernM = np.sum(bern_secM, axis = 0)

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

time_ratio, ratioD, _ = ratio_FirstOverSecond(tfbM, all_IEM, tfbH, all_IEH)
ax_ratioIE.plot(time_ratio, ratioD, c = 'k')
time_ratio, ratioR, _ = ratio_FirstOverSecond(tfbM, all_RadM, tfbH, all_RadH)
ax_ratioRad.plot(time_ratio, ratioR, c = 'k')
time_ratio, ratioD, _ = ratio_FirstOverSecond(tfbM, all_DissM, tfbH, all_DissH)
ax_ratioDiss.plot(time_ratio, ratioD, c = 'k')
time_ratio, ratioEkin, _ = ratio_FirstOverSecond(tfbM, all_EkinM, tfbH, all_EkinH)
ax_ratioEkin.plot(time_ratio, ratioEkin, c = 'k')
time_ratio, ratioB, _ = ratio_FirstOverSecond(tfbM, all_BernM, tfbH, all_BernH)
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

for ax in (axIE, axRad, axDiss, axEkin, axB, ax_ratioIE, ax_ratioRad, ax_ratioDiss, ax_ratioEkin, ax_ratioB):
    ax.tick_params(axis='both', which='major', width=1.2, length=7)
    ax.tick_params(axis='both', which='minor', width=0.9, length=5) 
    ax.grid()
    ax.set_xlabel(r'$t/t_{\rm fb}$')
    if ax in [ax_ratioIE, ax_ratioRad, ax_ratioDiss, ax_ratioEkin, ax_ratioB]:
        ax.set_ylim(.8, 4)
    else:
        ax.set_ylim(1e40, 9e48)
        ax.set_yscale('log')
        if ax in [axEkin, axB]:
            ax.set_ylim(1e41, 9e48)

legend1 = axIE.legend(fontsize = 16)
axIE.add_artist(legend1)
legend1 = axB.legend(fontsize = 16)
axB.add_artist(legend1)
# Legend 2: line-style explanation (solid vs dashed)
line_styles_parts = ['-', '-.']
labels_parts = [r'High Res', r'Middle Res']
proxy_lines = []
proxy_lines = []
for l, line in enumerate(line_styles_parts):
    proxy_lines.append(
        MdotMines.Line2D([0], [0], color='k', ls=line, linewidth=2,
                    label=labels_parts[l]))
axIE.legend(handles = proxy_lines, fontsize = 19, loc='upper right')
axB.legend(handles=proxy_lines, fontsize=19, loc='lower right')
axIE.set_title(r'Total thermal energy', fontsize = 20)
axRad.set_title(r'Total radiation energy', fontsize = 20)
axDiss.set_title(r'Total dissipation energy', fontsize = 20)
axEkin.set_title(r'Wind kinetic energy', fontsize = 20)
axB.set_title(r'Wind binding energy', fontsize = 20)
figE.tight_layout()
figW.tight_layout()
figE.savefig(f'{abspath}/Figs/2.paperWind/referee/energies_tot.png', bbox_inches='tight', dpi = 300)
figW.savefig(f'{abspath}/Figs/2.paperWind/referee/energies_wind.png', bbox_inches='tight', dpi = 300)