"""Optical depth along rays"""
import sys

from sympy import group
from tokenize import group
sys.path.append('/Users/paolamartire/shocks')

from Utilities.isalice import isalice
alice, plot = isalice()
if alice:
    abspath = '/home/martirep/data1/postprocess/tde'
else:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    abspath = '/Users/paolamartire/shocks'
    # mpl.rcParams['savefig.transparent'] = False 
    # mpl.rcParams['figure.facecolor'] = 'white'    # Figure when displayed
    # mpl.rcParams['axes.facecolor'] = 'white'  

import gc
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import healpy as hp
import scipy.integrate as sci
from sklearn.neighbors import KDTree
from src.Opacity.interpolator_vectorized import calc_planck_opacity_vectorized, calc_ross_opacity_vectorized, calc_scattering_opacity_vectorized

import Utilities.prelude as prel
from Utilities.sections import make_slices
from Utilities.operators import make_tree, choose_observers
from src import orbits as orb

m = 4
Mbh = 10**m
beta = 1
mstar = .5
Rstar = .47
n = 1.5
compton = 'Compton'
check = 'MG' 
choice = 'split_stream'
N_ray = 5_000
snap = 320
folder = f'R{Rstar}M{mstar}BH{Mbh}beta{beta}S60n{n}{compton}{check}'
pre_saving = f'{abspath}/data/{folder}'
params = [m, Rstar, mstar, beta]
things = orb.get_things_about(params)
tfallback = things['t_fb_days']
Rt = things['Rt']

#%% Load opacity tables
opac_path = f'{abspath}/src/Opacity/fromRICH'
if check == 'MG':
    NSIDE = 8
    opac_path = f'{abspath}/src/Opacity/fromRICH/MG'
    T_cool = np.loadtxt(f'{opac_path}/T.txt')
    T_cool *= prel.ev_toK
    Rho_cool = np.loadtxt(f'{opac_path}/rho.txt')
    Ng = 10
else:
    NSIDE = prel.NSIDE
    T_cool = np.loadtxt(f'{opac_path}/T.txt')
    Rho_cool = np.loadtxt(f'{opac_path}/rho.txt')
    rossland = np.loadtxt(f'{opac_path}/ross.txt')
    planck = np.loadtxt(f'{opac_path}/planck.txt')
    scattering = np.loadtxt(f'{opac_path}/scatter.txt') # 1/cm
    Ng = 1
loadpath = f'{abspath}/TDE/{folder}/{snap}'

observers_xyz = hp.pix2vec(NSIDE, range(hp.nside2npix(NSIDE)))
observers_xyz = np.array(observers_xyz)
indices_sec, labels_sec, colors_sec, _, _, _ = choose_observers(observers_xyz, choice=choice)
observers_xyz = observers_xyz.T # shape: (192, 3)
x, y, z = observers_xyz[0], observers_xyz[1], observers_xyz[2]

#%%
data = make_tree(loadpath, snap)
box = np.load(f'{loadpath}/box_{snap}.npy')
X, Y, Z, T, Den = data.X, data.Y, data.Z, data.Temp, data.Den
denmask = Den > 1e-19
X, Y, Z, T, Den = make_slices([X, Y, Z, T, Den], denmask)
xyz = np.array([X, Y, Z]).T
R = np.sqrt(X**2 + Y**2 + Z**2)

opt_dep = {}
for k, idx_list in enumerate(indices_sec):
    # create a subdictionary in opt_dep for each section, which is called with the corresponding label. 
    # each section contains the optical depth for each band g in Ng for eachobserver in that section.
    opt_dep[labels_sec[k]] = {f'g_{g}': {} for g in range(Ng)}
    for i_inside, i in enumerate(idx_list):
        # if i_inside != 0:
        #     continue
        mu_x = observers_xyz[i][0]
        mu_y = observers_xyz[i][1]
        mu_z = observers_xyz[i][2]

        # be sure is normalized, but it should be because it's a healpy vector
        norm_mu = np.sqrt(mu_x**2 + mu_y**2 + mu_z**2)
        if norm_mu != 1.:
            print('normalizing observers direction. norm:', norm_mu, flush=True)
            mu_x /= norm_mu
            mu_y /= norm_mu
            mu_z /= norm_mu

        if mu_x < 0:
            rmax = box[0] / mu_x
        else:
            rmax = box[3] / mu_x
        if mu_y < 0:
            rmax = min(rmax, box[1] / mu_y)
        else:
            rmax = min(rmax, box[4] / mu_y)
        if mu_z < 0:
            rmax = min(rmax, box[2] / mu_z)
        else:
            rmax = min(rmax, box[5] / mu_z)

        r = np.logspace(-0.25, np.log10(rmax), N_ray)

        x = r*mu_x
        y = r*mu_y
        z = r*mu_z
        xyz2 = np.array([x, y, z]).T
        del x, y, z
        # find the simulation cell corresponding to cells in the wanted ray
        tree = KDTree(xyz, leaf_size=50) 
        _, idx = tree.query(xyz2, k=1)
        idx = idx.ravel()
        # idx = np.unique(idx).astype(np.int64) #####
        # Quantity corresponding to the ray
        d = Den[idx] * prel.den_converter
        t = T[idx]
        ray_x = X[idx]
        ray_y = Y[idx]
        ray_z = Z[idx]
        # r = np.sqrt(ray_x**2 + ray_y**2 + ray_z**2) 
        r_fuT = np.flipud(r)

        for g in range(Ng):
            if check == 'MG':
                rossland_kappa_table = np.loadtxt(f'{opac_path}/sigma_rossland_{g+1}.txt').T # they are NOT in log, are in cm2/g
                planck_kappa_table = np.loadtxt(f'{opac_path}/sigma_absorption_rossland_{g+1}.txt').T
                scattering_kappa_table = np.loadtxt(f'{opac_path}/sigma_scattering_planck_{g+1}.txt').T
                # print(np.shape(rossland_kappa_table), np.shape(planck_kappa_table), np.shape(scattering_kappa_table), np.shape(Rho_cool_mg))
                rossland_table = rossland_kappa_table * Rho_cool[None, :]
                planck_table = planck_kappa_table * Rho_cool[None, :]
                scattering_table = scattering_kappa_table * Rho_cool[None, :]
                Rho_cool_log = np.log(Rho_cool)
                T_cool_log = np.log(T_cool)
                rossland_table = np.log(rossland_table)
                planck_table = np.log(planck_table)
                scattering_table = np.log(scattering_table)

                alpha_rossland = calc_ross_opacity_vectorized(
                                    T_cool_log,
                                    Rho_cool_log,
                                    rossland_table,
                                    scattering_table,
                                    np.log(t),
                                    np.log(d))

                alpha_scatter = calc_scattering_opacity_vectorized(
                                    T_cool_log,
                                    Rho_cool_log,
                                    scattering_table,
                                    np.log(t),
                                    np.log(d))

                alpha_planck = calc_planck_opacity_vectorized(
                                    T_cool_log,
                                    Rho_cool_log,
                                    planck_table,
                                    np.log(t),
                                    np.log(d))

            else:
                alpha_scatter = calc_scattering_opacity_vectorized(T_cool, Rho_cool, scattering, np.log(t), np.log(d))
                alpha_scatter = np.array(alpha_scatter)
                alpha_rossland = calc_ross_opacity_vectorized(T_cool, Rho_cool, rossland, scattering, np.log(t), np.log(d))
                alpha_rossland = np.array(alpha_rossland)
                alpha_planck = calc_planck_opacity_vectorized(T_cool, Rho_cool, planck, np.log(t), np.log(d))
                alpha_planck = np.array(alpha_planck)
                
            alpha_rossland = np.asarray(alpha_rossland)
            alpha_scatter = np.asarray(alpha_scatter)
            alpha_planck = np.asarray(alpha_planck)
            alpha_effective = np.sqrt(3.0 * np.minimum(alpha_planck, alpha_rossland) * alpha_rossland)
            
            tau_Ross = - np.flipud(sci.cumulative_trapezoid(np.flipud(alpha_rossland), r_fuT, initial = 0)) * prel.Rsol_cgs # this is the conversion for r
            tau_scatter = - np.flipud(sci.cumulative_trapezoid(np.flipud(alpha_scatter), r_fuT, initial = 0)) * prel.Rsol_cgs
            tau_effective = -np.flipud(sci.cumulative_trapezoid(np.flipud(alpha_effective), r_fuT, initial=0)) * prel.Rsol_cgs
            opt_dep[labels_sec[k]][f'g_{g}'][f'obs_{i}'] = {
                'tau_Ross': tau_Ross,
                'tau_scatter': tau_scatter,
                'tau_effective': tau_effective,
                'alpha_Ross': alpha_rossland,
                'alpha_scatter': alpha_scatter,
                'alpha_abs': alpha_planck,
                'alpha_effective': alpha_effective,
                'd': d,
                'r': r}
        
       
# save opt depth dictionary
np.savez(f"{pre_saving}/Opacity_{snap}_{choice}.npz", **opt_dep)

#%%
selected_groups = np.array([2, 4, 8])
photo = np.loadtxt(f'{abspath}/data/{folder}/snap_{snap}/Rphoto_snap_{snap}.txt')

figtau, axtau = plt.subplots(2, 3, figsize = (24, 16))
opt_dep = np.load(f"{pre_saving}/Opacity_{snap}_{choice}.npz", allow_pickle=True)
for s, sec in enumerate(opt_dep.keys()):
    if labels_sec[s]=='South pole':
        continue
    single_op = opt_dep[sec].item()
    for g_idx, g in enumerate(selected_groups):
        r_ph_fld = photo[:, g]
        # collect all the observers for this section and band g to do the mean in the end
        all_tau = []
        all_r = []
        all_tau_effective = []
        all_tau_scatter = []
        kappa_Ross = []
        kappa_abs = []
        kappa_scatter = []
        r_ph = []
        for obs_key in single_op[f'g_{g}'].keys():
            r = single_op[f'g_{g}'][obs_key]['r']
            tau = single_op[f'g_{g}'][obs_key]['tau_Ross']
            tau_eff = single_op[f'g_{g}'][obs_key]['tau_effective']
            tau_scatter = single_op[f'g_{g}'][obs_key]['tau_scatter']
            alpha_Ross = single_op[f'g_{g}'][obs_key]['alpha_Ross']
            alpha_abs = single_op[f'g_{g}'][obs_key]['alpha_abs']
            alpha_scatter = single_op[f'g_{g}'][obs_key]['alpha_scatter']
            d = single_op[f'g_{g}'][obs_key]['d']
            kappa_Ross.append(alpha_Ross / d)
            kappa_abs.append(alpha_abs / d)
            kappa_scatter.append(alpha_scatter / d)
            all_r.append(r)
            all_tau.append(tau)
            all_tau_effective.append(tau_eff)
            all_tau_scatter.append(tau_scatter)
            r_ph.append(r_ph_fld[int(obs_key.split('_')[1])])
        median_tau = np.median(all_tau, axis=0)
        median_r = np.median(all_r, axis=0)
        median_tau_eff = np.median(all_tau_effective, axis=0)
        median_tau_scatter = np.median(all_tau_scatter, axis=0)
        median_kappa_Ross = np.median(kappa_Ross, axis=0)
        median_kappa_abs = np.median(kappa_abs, axis=0)
        median_kappa_scatter = np.median(kappa_scatter, axis=0)
        median_r_ph = np.median(r_ph, axis=0)/prel.Rsol_cgs
        axtau[0][g_idx].plot(r/Rt, median_tau, label=f'{sec}', color=colors_sec[labels_sec.index(sec)])
        axtau[0][g_idx].set_title(f'Band g={g}')
        # axtau[0][g_idx].axhline(2/3, color='k', linestyle='--')
        axtau[1][g_idx].plot(r/Rt, median_tau_scatter, label=f'{sec}', color=colors_sec[labels_sec.index(sec)])
        axtau[1][g_idx].scatter(median_r_ph/Rt, 2/3*np.ones_like(median_r_ph), color=colors_sec[labels_sec.index(sec)], s =80)
        axtau[1][g_idx].set_xlabel(r'r $(r_{\rm t})$')
        # axtau[1][g_idx].axhline(5, color='k', linestyle='--')
        for j in range(2):
            axtau[j][g_idx].set_ylim([1e-4, 1e5])
            axtau[j][g_idx].grid()
            axtau[j][g_idx].loglog()
axtau[0][0].set_ylabel(r'$\tau$')
axtau[0][0].legend(fontsize=16)
axtau[1][0].set_ylabel(r'$\tau_{\text{scatt}}$')
# %%
