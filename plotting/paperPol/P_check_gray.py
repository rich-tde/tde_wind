#!/usr/bin/env python3
abspath = '/Users/paolamartire/shocks'
import sys

sys.path.append(abspath)
import numpy as np
import matplotlib.pyplot as plt
import Utilities.prelude as prel
from src import orbits as orb
from Utilities.operators import split_cells, sort_list
from plotting.paperPol.P_moll import extract_poli

m = 4
Mbh = 10**m
beta = 1
mstar = .5
Rstar = .47
n = 1.5
compton = 'Compton'
check = 'MG' # 'MG' or 'HiResNewAMR'
snap = 250
generat = 10000
choice = 'split_stream'

folder = f'R{Rstar}M{mstar}BH{Mbh}beta{beta}S60n{n}{compton}{check}'
params = [Mbh, Rstar, mstar, beta]
things = orb.get_things_about(params)
tfallback = things['t_fb_days']
Rt = things['Rt']
Rt_cgs = Rt * prel.Rsol_cgs 
tfallback_cgs = tfallback * 24 * 3600

path_file =  f'{abspath}/TDE/{folder}/Polarization/{snap}/tde_{generat}polarization{snap}.vtk'

if check == 'MG':
    import healpy as hp
    observers_xyz = hp.pix2vec(8, range(hp.nside2npix(8)))
    observers_xyz = np.array(observers_xyz)
    x_fld, y_fld, z_fld = observers_xyz[0], observers_xyz[1], observers_xyz[2]
    group = 2
    time = np.loadtxt(f'{abspath}/data/{folder}/snap_{snap}/Time_snap_{snap}.txt')
    time *= prel.tsol_cgs/tfallback_cgs
    photo = np.loadtxt(f'{abspath}/data/{folder}/snap_{snap}/Rphoto_snap_{snap}.txt')
    Lum_fld = np.loadtxt(f'{abspath}/data/{folder}/snap_{snap}/L_snap_{snap}.txt') 
    r_ph_fld = photo[:, group]
    Lum_fld /= len(x_fld) # because it is computed as isotropic eqivalent luminosity
    data = extract_poli(path_file,
            fields=[f"forward_group_{group}_luminosity",
                    f"photosphere_g{group}_radius_tau_total"])  
    r_ph = data[f"photosphere_g{group}_radius_tau_total"]
    Lum = data[f"forward_group_{group}_luminosity"]
     
else:
    folder_fld = f'R{Rstar}M{mstar}BH{Mbh}beta{beta}S60n{n}{compton}HiResNewAMR'
    data_fld = np.loadtxt(f'{abspath}/data/{folder_fld}/HiResNewAMR_red.csv', delimiter=',', dtype=float)
    snaps_fld, tfb_fld, Lum_fld = data_fld[:, 0], data_fld[:, 1], data_fld[:, 2]
    snaps_fld, tfb_fld, Lum_fld = sort_list([snaps_fld, tfb_fld, Lum_fld], tfb_fld, unique=True) 
    snaps_fld = snaps_fld.astype(int)
    idx_time_fld = np.argmin(np.abs(snaps_fld - snap))
    time = tfb_fld[idx_time_fld]
    photo = np.load(f'{abspath}/data/{folder_fld}/photo/HiResNewAMR_photo{snap}_absscatt.npz')
    # photo = np.load(f'{abspath}/data/{folder_fld}/photo/HiResNewAMR_photo{snap_fld}.npz')
    x_fld, y_fld, z_fld, Lum_iso_fld, tau_fld = photo['x'], photo['y'], photo['z'], photo['Lum'], photo['los']
    Lum_fld = Lum_iso_fld / 192 # because I compute it as isotropic eqivalent luminosity
    r_ph_fld = np.sqrt(x_fld**2 + y_fld**2 + z_fld**2)*prel.Rsol_cgs # MC will be in cm
    figtau, axtau = plt.subplots(1, 1, figsize=(10, 8))
    axtau.grid()
    axtau.legend(fontsize=18)
    axtau.set_ylabel(r'$\tau_{\rm ph}$')
    axtau.set_xlabel('Observer number')
    axtau.axhline(2/3, color='gray', ls='--', lw=1)

    data = extract_poli(path_file,
            fields=["forward_luminosity",
                    "photosphere_grey_radius_tau_total",
                    "grey_luminosity",
                    "photosphere_emission_surface_grey_radius", #Idk but worst than photosphere_grey_radius_tau_total
                    "photosphere_emission_surface_radius", #Idk but worst than photosphere_grey_radius_tau_total
                    "photosphere_integrated_radius_tau_total"]) #Idk but worst than photosphere_grey_radius_tau_total
    r_ph = data["photosphere_grey_radius_tau_total"]
    Lum = data["forward_luminosity"]
    Lum_grey = data["grey_luminosity"]

    
indices_sec, labels_sec, color_obs = split_cells(x_fld, y_fld, z_fld, choice=choice)
Lum_fld_med_idx = np.zeros(len(indices_sec))
r_ph_fld_med_idx = np.zeros(len(indices_sec))
for i, indices in enumerate(indices_sec):
    if check == 'HiResNewAMR':
        axtau.scatter(indices, tau_fld[indices], color=color_obs[i], s = 80, marker='o', label=f'{labels_sec[i]}')
    Lum_fld_med_idx[i] = np.median(Lum_fld[indices])
    r_ph_fld_med_idx[i] = np.median(r_ph_fld[indices])

x = data["x"]
y = data["y"]
z = data["z"]
theta = data["theta"] 
phi = data["phi"]
indices_sec, labels_sec, color_obs = split_cells(x, y, z, choice=choice)

rph_med_idx = np.zeros(len(indices_sec))
Lum_med_idx = np.zeros(len(indices_sec)) 
Lum_grey_med_idx = np.zeros(len(indices_sec))
for i, indices in enumerate(indices_sec):
    rph_med_idx[i] = np.median(r_ph[indices])
    Lum_med_idx[i] = np.median(Lum[indices])
    if check == 'HiResNewAMR':
        Lum_grey_med_idx[i] = np.median(Lum_grey[indices])

figc, (axR, axL) = plt.subplots(1, 2, figsize=(16, 8))
for i in range(len(indices_sec)):
    axR.scatter(i, rph_med_idx[i]/r_ph_fld_med_idx[i], color=color_obs[i], s = 120, marker='o', label=r'photosphere_radius_tau_total' if i == 0 else "")
    axL.scatter(i, Lum_med_idx[i]/Lum_fld_med_idx[i], color=color_obs[i], s = 120, marker='s', label=r'forward_luminosity' if i == 0 else "")
    if check == 'HiResNewAMR':
        axL.scatter(i, Lum_grey_med_idx[i]/Lum_fld_med_idx[i], color=color_obs[i], s = 250, marker='x', label=r'grey_luminosity' if i == 0 else "")
for ax in [axL, axR]:
    ax.grid()
    ax.axhline(1, color='gray', ls='--', lw=1)
    ax.legend(fontsize=18)
    ax.set_xticks(np.arange(len(indices_sec)))
    ax.set_xticklabels(labels_sec, fontsize=18, rotation=45)
axR.set_ylabel('MC/fld')
plt.suptitle(f'time = {time:.2f} t_fb, generations = {generat}', fontsize=20)
plt.tight_layout()
if check == 'HiResNewAMR':
    plt.savefig(f'{abspath}/Figs/3.paperPol/checkFLD_{snap}_gen{generat}.png', dpi=300)
if check == 'MG':
    plt.savefig(f'{abspath}/Figs/3.paperPol/checkMG_group{group}_{snap}_gen{generat}.png', dpi=300)
                                
