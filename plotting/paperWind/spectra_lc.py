"""Post-process and plot spectra produced by ``fld_curve.py``.
The script normalizes spectra to the FLD photospheric luminosity, 
performs a cosine-weighted angular average, integrates standard bands, 
compares with the MG calculation, 
and fits optical/UV blackbodies.
"""
import sys
sys.path.append('/Users/paolamartire/shocks')
abspath = '/Users/paolamartire/shocks'
import astropy.units as u
import numpy as np
import healpy as hp
import scipy.integrate as sci
from scipy.interpolate import griddata
import src.orbits as orb
from lmfit import Model
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import lines as mlines
import matplotlib.colors as colors
from astropy.cosmology import FlatLambdaCDM
import Utilities.prelude as prel
from Utilities.operators import choose_observers
from src.fld_curve import load_fld_data
from src.Paper1.predictions_for_obs import find_horizon
from plotting.paperEdd.IHopeIsTheLast import ratio_BigOverSmall, ratio_FirstOverSecond

f_edges_ev = np.loadtxt(f'{abspath}/src/Opacity/fromRICH/MG/frequency_edges.txt') # [Hz] frequency range for each group. shape: (10, 2)
f_edges = f_edges_ev * prel.ev_toHz

cosmo = FlatLambdaCDM(H0=70, Om0=0.3) # implies Omega_Lambda = 0.7
# Visible: 4.8e14-7.5e14 Hz  // UV: 7.5e14-3e15 // Xray: 3e15-3e19 Hz (tera:1e12, peta: 1e14, exa: 1e18)
BANDS = {
    "optical": (1.6767 * prel.ev_toHz, 3.358 * prel.ev_toHz), 
    "ZTF_g": (prel.c_cgs/ (prel.ztf_g_band[1] * 1e-8), prel.c_cgs/ (prel.ztf_g_band[0] * 1e-8)),
    "Rubin_g": (prel.c_cgs/ (prel.Rubin_g_band[1] * 1e-8), prel.c_cgs/ (prel.Rubin_g_band[0] * 1e-8)),
    # "ZTF_r": (prel.c_cgs/ (prel.ztf_g_band[1] * 1e-8), prel.c_cgs/ (prel.ztf_g_band[0] * 1e-8)),
    # "ZTF_i": (prel.c_cgs/ (prel.ztf_g_band[1] * 1e-8), prel.c_cgs/ (prel.ztf_g_band[0] * 1e-8)),
    "UV": (3.358 * prel.ev_toHz, 7.7488 * prel.ev_toHz),
    "ULTRASAT": (prel.c_cgs/ (prel.lam_ULTR_max * 1e-8), prel.c_cgs/ (prel.lam_ULTR_min * 1e-8)),
    "EUV": (7.7488 * prel.ev_toHz, 300 * prel.ev_toHz),
    "Xray": (300 * prel.ev_toHz, 2e4 * prel.ev_toHz), #from Itamar
    "EUVXray": (7.7488 * prel.ev_toHz, 2e4 * prel.ev_toHz),
    "eROSITA": (200 * prel.ev_toHz, 2300 * prel.ev_toHz),
} 

T_min, T_max = 1e3, 1e7
nu_min, nu_max = T_min /prel.Hz_toK, T_max/prel.Hz_toK

#%%
# print(prel.c_cgs/ (prel.ev_toHz * prel.ztf_g_band[1] * 1e-8), prel.c_cgs/ (prel.ev_toHz * prel.ztf_g_band[0] * 1e-8))
print(300 * prel.ev_toHz, 2e4 * prel.ev_toHz)
#%%
SURVEY_LIMITS = {
    "Einstein": 3.5e43,
    "eROSITA": 1e41,
    "Rubin": 1e39,
    "ZTF": 5.8e40,
    "ULTRASAT": 1.3e40,
}

# -----------------------------------------------------------------------------
# Data and numerical helpers
# -----------------------------------------------------------------------------

def magnitude_ab(Lnu):
    m_ab = -2.5 * np.log10(Lnu) + 51.60
    return m_ab

def planck_nu(nu, T):
    x = prel.h_cgs * nu / (prel.Kb_cgs * T)
    return 2 * prel.h_cgs * nu**3 / prel.c_cgs**2 / np.expm1(x)

def blackbody_lnu(nu, R, T):
    return 4 * np.pi**2 * R**2 * planck_nu(nu, T)

BB_MODEL = Model(blackbody_lnu, independent_vars=["nu"])

def fit_blackbody(freqs, luminosity, fit_indices):
    params = BB_MODEL.make_params(R=1e13, T=1e4)
    params["R"].min = 0.0
    params["T"].min = 0.0
    fit = BB_MODEL.fit(
        luminosity[fit_indices], nu=freqs[fit_indices], params=params
    )
    return fit.params["R"].value, fit.params["T"].value

def band_indices(freqs):
    return {
        name: np.flatnonzero((freqs > lower) & (freqs < upper))
        for name, (lower, upper) in BANDS.items()
    }

def wavelength_indices(freqs, wavelength_band):
    """Return frequency indices for a wavelength interval in Ångström."""
    wavelength_min, wavelength_max = wavelength_band

    # Since ν = c/λ, lambda_max gives nu_min and vice versa.
    nu_min = prel.c_cgs / (wavelength_max * 1e-8)
    nu_max = prel.c_cgs / (wavelength_min * 1e-8)
    return np.flatnonzero((freqs > nu_min) & (freqs < nu_max))

def blackbody_fit_indices(freqs):
    bands = (
        prel.ztf_r_band,
        prel.ztf_i_band,
        prel.swift_u_band,
        prel.swift_b_band,
        prel.swift_v_band,
        prel.swift_uvw1_band,
        prel.swift_uvm2_band,
        prel.swift_uvw2_band,
    )
    return np.unique(np.concatenate([wavelength_indices(freqs, b) for b in bands]))

def observer_geometry(choice, nside=None):
    nside = prel.NSIDE if nside is None else nside
    npix = hp.nside2npix(nside)
    xyz = np.asarray(hp.pix2vec(nside, np.arange(npix)))
    sector_indices, labels, colours, _, _, central_indices = choose_observers(xyz, choice=choice)
    cosine = np.clip(xyz.T @ xyz, 0.0, None) 
    return xyz, cosine, sector_indices, labels, colours, central_indices

def load_spectrum(folder, check, snap):
    ''' Load and normalize the spectrum for a given snapshot. '''
    pre_saving = f'{abspath}/data/{folder}'
    freqs = np.loadtxt(f'{pre_saving}/spectra/freqs.txt') 
    spectra = np.loadtxt(f'{pre_saving}/spectra/{check}_spectra{snap}.txt')
    if check != 'MG':
        photo = np.load(f'{abspath}/data/{folder}/photo/{check}_photo{snap}.npz')
        luminosity = photo["Lum"]
    else:
        data = np.load(f'{abspath}/data/{folder}/photo/{check}_photo{snap}.npz', allow_pickle=True)
        photo = data['photosphere'].item()
        luminosity_all = [photo[e_idx]["Lum"] for e_idx in range(len(photo))]
        luminosity = np.mean(luminosity_all, axis=0)
    integrals = np.trapezoid(spectra, freqs, axis=1)

    # if np.any(~np.isfinite(integrals)) or np.any(integrals == 0):
    #     raise ValueError(f"Invalid spectral integral in snapshot {snap}")
        # return 0

    valid = np.isfinite(integrals) & (integrals > 0)
    spectra_norm = np.zeros_like(spectra)

    # print("spectra:", spectra.shape)
    # print("integrals:", integrals.shape)
    # print("luminosity:", np.shape(luminosity))
    # print("valid:", valid.shape)
    spectra_norm[valid] = (
        spectra[valid]
        * (luminosity[valid] / integrals[valid])[:, None])

    # if np.any(~valid):
    #     print(
    #         f"Snapshot {snap}: spectra unavailable for observers "
    #         f"{np.where(~valid)[0]}")

    return spectra_norm, luminosity


def angular_average(spectra, cosine):
    weights = cosine / cosine.sum(axis=1, keepdims=True)
    return weights @ spectra

def integrate_bands(spectra, freqs, indices):
    return {
        name: np.trapezoid(spectra[:, idx], freqs[idx], axis=1)
        for name, idx in indices.items()
    }

def sector_average(values, sector_indices):
    return np.asarray([np.mean(values[idx]) for idx in sector_indices])

def load_mg_lightcurves(check, choice):
    pre_saving = f'{abspath}/data/R{Rstar}M{mstar}BH{Mbh}beta{beta}S60n{n}{compton}MG'
    _, cosine, sectors, _, _, central_indices = observer_geometry(choice, nside=8)
    table = np.loadtxt(f'{pre_saving}/{check}_timesMG.csv', delimiter=',', dtype=float)
    snaps, times = table[:, 0].astype(int), table[:, 1]

    curves = {name: [] for name in ("optical", "Rubin_g", "UV", "ULTRASAT", "Xray")}
    mean_all_Xray = np.zeros(len(snaps))

    curves_x = []
    for s, snap in enumerate(snaps):
        values = np.loadtxt(f'{pre_saving}/snap_{snap}/L_snap_{snap}.txt')
        bands = {
            "optical": values[:, 1:3].sum(axis=1),
            "UV": values[:, 3:5].sum(axis=1),
            "Xray": values[:, 8:].sum(axis=1),
        }
        curves_x.append(bands["Xray"])
        for name, luminosity in bands.items():
            luminosity = angular_average(luminosity, cosine)
            curves[name].append(sector_average(luminosity, sectors))
            if name == 'optical':
                # Convert optical to Rubin_g using the wavelength range
                luminosity = luminosity * (BANDS["Rubin_g"][1] - BANDS["Rubin_g"][0]) / (BANDS["optical"][1] - BANDS["optical"][0])
                curves["Rubin_g"].append(sector_average(luminosity, sectors))
            if name == 'UV':
                # Convert UV to ULTRASAT using the wavelength range
                luminosity = luminosity * (BANDS["ULTRASAT"][1] - BANDS["ULTRASAT"][0]) / (BANDS["UV"][1] - BANDS["UV"][0])
                curves["ULTRASAT"].append(sector_average(luminosity, sectors))
            # you can't do a similar thing with Xray because all the luminositiy is in the eROS band (see spectra)
            # so you would artificially reduce the Xray luminosity 
        mean_all_Xray[s] = np.mean(bands["Xray"])
    curves_x = np.asarray(curves_x).T
    curves = {name: np.asarray(value).T for name, value in curves.items()}
    return times, curves, curves_x, mean_all_Xray


# -----------------------------------------------------------------------------
# Plot helpers
# -----------------------------------------------------------------------------

def add_spectral_regions(ax, x_axis, text_band = False, corr_fact = 5, fontsize = 25):
    colours = {"optical": "bisque", "UV": "#ffc6ff", "EUV": "lightsteelblue", "Xray": "#c77dff"}
    for name, (lower, upper) in BANDS.items():
        if name in ["ZTF_g", "Rubin_g", "ULTRASAT", "eROSITA", "EUVXray"]:
            continue
        left, right = (lower * prel.Hz_toK, upper * prel.Hz_toK) if x_axis == "Temp" else (lower, upper)
        ax.axvspan(left, right, color=colours[name], alpha=0.2)
    if x_axis == "Temp":
        ax.set_xlabel("Temperature (K)", fontsize=30)
        ax.set_xlim(T_min, T_max)
        
    else:
        ax.set_xlabel("Frequency (Hz)", fontsize=30)
        ax.set_xlim(nu_min, nu_max)
    if text_band:
        for name, (lower, upper) in BANDS.items():
            if name in ["ZTF_g", "Rubin_g", "ULTRASAT", "eROSITA", "EUVXray"]:
                continue
            left, right = (lower * prel.Hz_toK, upper * prel.Hz_toK) if x_axis == "Temp" else (lower, upper)
            mid = 0.6 * right if name in ["optical", "UV"] else 1.2 * left 
            up_lim = ax.get_ylim()[1]
            ax.text(mid, up_lim/corr_fact, name, fontsize=fontsize, rotation = 90)

def format_time_axes(axes, original_ticks, ratio_axes=()):
    midpoints = (original_ticks[:-1] + original_ticks[1:]) / 2
    ticks = np.sort(np.concatenate([original_ticks, midpoints]))
    labels = [f"{x:.2f}" if x in original_ticks else "" for x in ticks]
    day_ticks = ticks * t_fb_days
    day_labels = [f"{d:.2f}" if x in original_ticks else "" for x, d in zip(ticks, day_ticks)]

    for ax in axes:
        ax.set_xticks(ticks, labels)
        ax.set_xlabel(r"$t/t_{\rm fb}$", fontsize=30)
        ax.set_xlim(tfb_min, tfb_max)
        ax.set_ylim((1, 20) if ax in ratio_axes else (L_min, L_max))
        ax.set_yscale("log")
        ax.tick_params(axis="both", which="major", width=1.2, length=10)
        ax.tick_params(axis="y", which="minor", width=1, length=6)
        ax.grid()
        ax_days = ax.twiny()
        ax_days.set_xticks(day_ticks, day_labels)
        ax_days.set_xlim(tfb_min * t_fb_days, tfb_max * t_fb_days)
        ax_days.set_xlabel(r"$t$ (days)", fontsize=30)

# -----------------------------------------------------------------------------
# Main plots
# -----------------------------------------------------------------------------
def plot_spectra(folder, check, snaps, x_axis, choice, in_moll=False):
    # base = data_path(folder)
    # freqs = np.loadtxt(base / "spectra" / "freqs.txt")
    pre_saving = f'{abspath}/data/{folder}'
    freqs = np.loadtxt(f'{pre_saving}/spectra/freqs.txt') 
    bands_idx = band_indices(freqs)
    fit_idx = blackbody_fit_indices(freqs)
    snaps_fld, tfb, _ = load_fld_data(folder, check)
    xyz, cosine, sectors, labels, colours, central_indices = observer_geometry(choice)
    longitude = np.arctan2(xyz[1], xyz[0])
    latitude = np.pi / 2 - np.arccos(xyz[2])

    axes_count = len(snaps)
    fig, axes = plt.subplots(1, axes_count, figsize=(8 * axes_count, 8))
    # axes = axes[0]
    colour_handles, colour_labels = [], []
    handles_T, labels_T = [], []

    if in_moll:
        observers_xyz = hp.pix2vec(prel.NSIDE, range(prel.NPIX))
        observers_xyz = np.array(observers_xyz)
        x, y, z = observers_xyz[0], observers_xyz[1], observers_xyz[2]
        theta = np.arcsin(z)  
        phi = np.arctan2(y, x)
        longitude_moll = phi
        latitude_moll = theta

        NSIDEmoll_mg = 8
        observers_xyz_mg = hp.pix2vec(NSIDEmoll_mg, range(hp.nside2npix(NSIDEmoll_mg)))
        observers_xyz_mg = np.array(observers_xyz_mg)
        x_mg, y_mg, z_mg = observers_xyz_mg[0], observers_xyz_mg[1], observers_xyz_mg[2]
        theta_mg = np.arcsin(z_mg)  
        phi_mg = np.arctan2(y_mg, x_mg)
        longitude_moll_mg = phi_mg
        latitude_moll_mg = theta_mg

        nlon = 360
        nlat = 180
        lon_grid = np.linspace(longitude_moll_mg.min(), longitude_moll_mg.max(), nlon)
        lat_grid = np.linspace(latitude_moll_mg.min(), latitude_moll_mg.max(), nlat)
        lon_mesh, lat_mesh = np.meshgrid(lon_grid, lat_grid)
        figmesh = plt.figure(figsize=(40,15))
        gs = gridspec.GridSpec(1, 3, wspace = 0.08) 

    for s, snap in enumerate(snaps):
        matches = np.flatnonzero(snaps_fld == snap)
        if not len(matches):
            raise ValueError(f"Snapshot {snap} is absent from the FLD table")
        time = tfb[matches[0]]
        spectra, _ = load_spectrum(folder, check, snap)
        spectra = angular_average(spectra, cosine)

        if in_moll:
            nlon = 720
            nlat = 360
            lon_grid = np.linspace(-np.pi, np.pi, nlon)
            lat_grid = np.linspace(-np.pi/2, np.pi/2, nlat)
            lon_mesh, lat_mesh = np.meshgrid(lon_grid, lat_grid)
            # healpy uses theta = colatitude, phi = longitude in [0, 2pi)
            theta = np.pi/2 - lat_mesh
            phi = np.mod(lon_mesh, 2*np.pi)
            integrated = integrate_bands(spectra, freqs, bands_idx)
            ax = figmesh.add_subplot(gs[0, s], projection='mollweide')
            if snap == 76:
                snap_MG = 250
            if snap == 109:
                snap_MG = 320
            if snap == 151:
                snap_MG = 420
            dataMG = np.loadtxt(f'{abspath}/data/R0.47M0.5BH10000beta1S60n1.5ComptonMG/snap_{snap_MG}/L_snap_{snap_MG}.txt')
            dataMG = np.transpose(dataMG)
            # Lum_opt_tot = np.sum(dataMG[1:3], axis=0)/len(dataMG[0])
            Lum_X_tot = np.sum(dataMG[8:], axis=0) #/len(dataMG[0]) it's isotropic
            _, cosine_mg, _, _, _, central_indices = observer_geometry(choice, nside=8)
            # Lum_X_tot = angular_average(Lum_X_tot, cosine_mg)
            Lum_opt_tot = integrated['optical'] #/len(integrated['optical'])
            # Lum_X_tot = integrated['Xray']

            X_grid = griddata(
                    points=(longitude_moll_mg, latitude_moll_mg),
                    values=Lum_X_tot,
                    xi=(lon_mesh, lat_mesh),
                    method='linear')

            opt_grid = griddata(
                    points=(longitude_moll, latitude_moll),
                    values=Lum_opt_tot,
                    xi=(lon_mesh, lat_mesh),
                    method='linear')

            ratio_grid = X_grid / opt_grid 

            if s == 0:
                vmax = 80
                vmin = 5
            elif s == 1:
                vmax = 6e-2
                vmin = 1e-4
            else:
                vmax = 4e-2
                vmin = 1e-4
            img = ax.pcolormesh(lon_mesh, lat_mesh, ratio_grid, cmap='rainbow', norm=colors.LogNorm(vmin=vmin, vmax=vmax))
            cbar = plt.colorbar(img, orientation='horizontal', pad = 0.05)
            cbar.set_label(r'$L_{\rm X}/L_{\rm optical}$', fontsize = 30)
            cbar.ax.tick_params(which='major', length=10, width=1.2, labelsize=30)
            cbar.ax.tick_params(which='minor', length=8, width=1)
            ax.set_title(rf"${time:.1f}\,t_{{\rm fb}}$", fontsize=30, y=1.05)
            ax.grid()
        
        x_values = freqs * prel.Hz_toK if x_axis == "Temp" else freqs

        fitted = []
        for k, idx in enumerate(sectors):
            if labels[k] in {"South pole"}:
                continue
            luminosity = np.mean(spectra[idx], axis=0)
            observer_index = central_indices[k]
            # luminosity = spectra[observer_index]
            if np.any(~np.isfinite(luminosity)):
                print(f"Skipping non-finite sector {labels[k]} at snapshot {snap}")
                continue
            radius, temperature = fit_blackbody(freqs, luminosity, fit_idx)
            fitted.append((k, radius, temperature))
            print(
                f"At t={time:.1f} t_fb, observer {labels[k]}: "
                f"Tfit={temperature:.2e} K, Rfit={radius/prel.Rsol_cgs:.2e} Rsol"
            )
            line = axes[s].plot(x_values, freqs * luminosity, color=colours[k])[0]
            if s == 0:
                colour_handles.append(line)
                colour_labels.append(labels[k])

        for k, radius, temperature in fitted:
            bb = blackbody_lnu(freqs, radius, temperature)
            lineB = axes[s].plot(x_values, freqs * bb, color=colours[k], ls="-.", label = f'T={temperature*1e-4:.1f}' + r' $\times 10^4$ K')[0] # if s < 2 else f'T={temperature*1e-3:.1f}' + r' $\times 10^3$ K')[0]
            if s == 0: 
                handles_T.append(lineB)
                labels_T.append(f'T={temperature*1e-4:.1f}' + r' $\times 10^4$ K' )
            
        axes[s].set_title(rf"$t={time:.1f}\,t_{{\rm fb}}$", fontsize=30, y=1.17)
        axes[s].set_ylim(L_min, L_max)
        add_spectral_regions(axes[s], x_axis, text_band=True if s == 0 else False)
        axes[s].loglog()
        # axes[s].axvline(BANDS["Rubin_g"][0] * prel.Hz_toK if x_axis == "Temp" else BANDS["Rubin_g"][0], color='gray', ls='--', lw=1.5)
        # axes[s].axvline(BANDS["Rubin_g"][1] * prel.Hz_toK if x_axis == "Temp" else BANDS["Rubin_g"][1], color='gray', ls='--', lw=1.5)
        # axes[s].axvline(BANDS["ULTRASAT"][0] * prel.Hz_toK if x_axis == "Temp" else BANDS["ULTRASAT"][0], color='r', ls='--', lw=1.5)
        # axes[s].axvline(BANDS["ULTRASAT"][1] * prel.Hz_toK if x_axis == "Temp" else BANDS["ULTRASAT"][1], color='r', ls='--', lw=1.5)
        axes[s].tick_params(axis='both', which='major', length=9, width=1.2)
        axes[s].tick_params(axis='both', which='minor', length=5, width=1)
        # for freq in f_edges:
        #     axes[s].axvline(freq * prel.Hz_toK, color='gray')
                
        axes[s].legend(fontsize=15, loc = 'upper right' if s == 2 else 'upper left')

        top = axes[s].twiny()
        primary_ticks = np.logspace(np.log10(T_min if x_axis == "Temp" else nu_min), np.log10(T_max if x_axis == "Temp" else nu_max), 5)
        frequencies = primary_ticks / prel.Hz_toK if x_axis == "Temp" else primary_ticks
        wavelengths = prel.c_cgs * 1e8 / frequencies
        top.set_xticks(wavelengths, [f"{x:.2f}" for x in wavelengths])
        top.set_xlim(wavelengths.max(), wavelengths.min())
        top.set_xscale("log")
        top.tick_params(axis='x', which='major', length=9, width=1.2)
        top.tick_params(axis='x', which='minor', length=5, width=1)
        top.set_xlabel(r"$\lambda\;(\AA)$", fontsize=30)

    axes[0].set_ylabel(r"$\nu L_\nu$ (erg/s)", fontsize=30)
    fig.legend(colour_handles, colour_labels, loc="lower center", bbox_to_anchor=(0.525, -0.09), ncol=len(colour_labels), fontsize=20)
    fig.tight_layout()
    if in_moll:
        figmesh.savefig(f'{abspath}/Figs/2.paperWind/referee/ratioXopt.png', dpi=300, bbox_inches='tight')
    if m == 4:
        fig.savefig(f'{abspath}/Figs/2.paperWind/spectra_{choice}.pdf', dpi=300, bbox_inches='tight')
    else:
        fig.savefig(f'{abspath}/Figs/{folder}/spectra_{choice}.png', dpi=300, bbox_inches='tight')

def distance_telescope(folder, check, choice):
    pre_saving = f'{abspath}/data/{folder}'
    freqs = np.loadtxt(f'{pre_saving}/spectra/freqs.txt')
    bands_idx = band_indices(freqs)
    snaps, tfb, luminosity_fld = load_fld_data(folder, check)
    idx_maxL = np.argmax(luminosity_fld)
    snap_maxL = snaps[idx_maxL]
    _, mg, curves_x, _ = load_mg_lightcurves(check, choice)
    _, _, sectors, labels, colours, central_indices = observer_geometry(choice)
    n_sectors, n_times = len(sectors), len(snaps)
    fld_sector = np.zeros((n_sectors, n_times))
    curves = {name: np.zeros((n_sectors, n_times)) for name in ("ZTF_g", "Rubin_g", "ULTRASAT", "eROSITA")}

    for s, snap in enumerate(snaps):
        spectra, luminosity_photo = load_spectrum(folder, check, snap)
        integrated = integrate_bands(spectra, freqs, bands_idx)
        # fld_sector[:, s] = luminosity_photo[central_indices]
        for band in curves:
            if band != "eROSITA":
                curves[band][:, s] = sector_average(integrated[band], sectors)
                # curves[band][:, s] = integrated[band][central_indices]
            else:
                curves[band][:, s] = mg["Xray"][:, s]

    plotted = [k for k, label in enumerate(labels) if label not in {"South pole", r"-$\hat{z}$"}]
    for k in plotted:
        # z_horizon_ZTF = find_horizon(np.max(curves["ZTF_g"][k]), -1, -1, prel.mg_lim_ZTF, which_L = 'band', nu_min=BANDS["ZTF_g"][0], nu_max=BANDS["ZTF_g"][1])
        # print(f'#######\nZTF g-band horizon for {labels[k]}: Lum = {np.max(curves["ZTF_g"][k]):.2e}, z = {z_horizon_ZTF:.3f}, in Mpc = {cosmo.luminosity_distance(z_horizon_ZTF).to(u.Mpc).value:.1f}')
        z_horizon_Rubin = find_horizon(np.max(curves["Rubin_g"][k]), -1, -1, prel.mg_lim_Rubin, which_L = 'band', nu_min=BANDS["Rubin_g"][0], nu_max=BANDS["Rubin_g"][1])
        print(f'#######\nRubin g-band horizon for {labels[k]}: Lum = {np.max(curves["Rubin_g"][k]):.2e}, z = {z_horizon_Rubin:.3f}, in Mpc = {cosmo.luminosity_distance(z_horizon_Rubin).to(u.Mpc).value:.1f}')
        # z_horizon_ULTRASAT = find_horizon(np.max(curves["ULTRASAT"][k]), -1, -1, prel.m_lim_ULTRASAT, which_L = 'band', nu_min=BANDS["ULTRASAT"][0], nu_max=BANDS["ULTRASAT"][1])
        # print(f'#######\nULTRASAT horizon for {labels[k]}: z = {z_horizon_ULTRASAT:.3f}, in Mpc = {cosmo.luminosity_distance(z_horizon_ULTRASAT).to(u.Mpc).value:.1f}') 
        # flux_eROS = 1e-13 # erg/s/cm^2
        # distance_eROS_Mpc = np.sqrt(np.max(curves["eROSITA"][k]) / (4 * np.pi * flux_eROS)) / 3.086e24  # in Mpc (https://en.wikipedia.org/wiki/Parsec 1pc = 3.086e16 m)
        # print(f"#######\neROSITA horizon for {labels[k]}: {distance_eROS_Mpc:.1f} Mpc")
        
def plot_light_curves(folder, m, check, choice, group="bands"):
    if group not in {"sections", "bands", "bandsMG"}:
        raise ValueError("group must be 'sections', 'bands', or 'bandsMG'")

    pre_saving = f'{abspath}/data/{folder}'
    freqs = np.loadtxt(f'{pre_saving}/spectra/freqs.txt')
    bands_idx = band_indices(freqs)
    snaps, tfb, luminosity_fld = load_fld_data(folder, check)
    idx_maxL = np.argmax(luminosity_fld)
    
    _, cosine, sectors, labels, colours, _ = observer_geometry(choice)
    if m == 4:
        _, _, sectors_mg, _, _, _ = observer_geometry(choice, nside=8)
        data_kin = np.load(f'{abspath}/data/{folder}/wind/energies_{choice}.npy', allow_pickle=True).item()
        tfb_kin = np.array([data_kin[key]['tfb'] for key in data_kin.keys()])
        tfb_kin_cgs = tfb_kin * tfallback_cgs
        Ekin = np.array([data_kin[key]['Ekin_sec'] for key in data_kin.keys()]).T
        Ekin_cgs = Ekin * prel.en_converter
    n_sectors, n_times = len(sectors), len(snaps)
    fld_sector = np.zeros((n_sectors, n_times))
    curves = {name: np.zeros((n_sectors, n_times)) for name in ("optical", "Rubin_g", "UV", "ULTRASAT", "Xray")}
    curves_fld, curves_op, curves_uv, curves_x = [], [], [], []
    curves_Rub, curves_UL = [], []

    for s, snap in enumerate(snaps):
        # if snap < 90:
        #     continue
        spectra, luminosity_photo = load_spectrum(folder, check, snap)
        spectra, _ = load_spectrum(folder, check, snap)
        spectra = angular_average(spectra, cosine)
        integrated = integrate_bands(spectra, freqs, bands_idx)
        luminosity_photo = angular_average(luminosity_photo, cosine)
        # fld_sector[:, s] = luminosity_photo[central_indices]
        curves_fld.append(luminosity_photo)
        curves_op.append(integrated["optical"])
        curves_Rub.append(integrated["Rubin_g"])
        curves_uv.append(integrated["UV"]) 
        curves_UL.append(integrated["ULTRASAT"])
        if m != 4:
            curves_x.append(integrated["Xray"])
        fld_sector[:, s] = sector_average(luminosity_photo, sectors)
        for band in curves: 
            curves[band][:, s] = sector_average(integrated[band], sectors)
            # curves[band][:, s] = integrated[band][central_indices]
    curves_fld, curves_op, curves_uv = np.asarray(curves_fld).T, np.asarray(curves_op).T, np.asarray(curves_uv).T
    curves_Rub, curves_UL = np.asarray(curves_Rub).T, np.asarray(curves_UL).T
    if m != 4:
        curves_x = np.asarray(curves_x).T

    if m == 4:
        time_mg, mg, curves_x, all_xray_mg = load_mg_lightcurves(check, choice)
        # curves_x = []
        # curves_x.append(mg["Xray"]) 
        # curves_x = np.asarray(curves_x).T
        for target in (1.00, 1.54, 2.23):
            i_fld, i_mg = np.argmin(abs(tfb-target)), np.argmin(abs(time_mg-target))
            print(f"For t={tfb[i_fld]:.2f} t_fb, MG time is {time_mg[i_mg]:.2f} t_fb")
            for k, label in enumerate(labels):
                optical_print = mg["optical"][k, i_mg] if group == "bandsMG" else curves["optical"][k, i_fld]
                uv_print = mg["UV"][k, i_mg] if group == "bandsMG" else curves["UV"][k, i_fld]
                print(label, "|| log10(Xray/opt):", np.log10(mg["Xray"][k, i_mg]/optical_print), "log10(opt/UV):", np.log10(optical_print/uv_print))

    plotted = [k for k, label in enumerate(labels) if label not in {"South pole", r"-$\hat{z}$"}]
    if group == "sections":
        fig, axes = plt.subplots(1, len(plotted), figsize=(9*len(plotted), 7), squeeze=False)
        axes = list(axes[0])
        for ax, k in zip(axes, plotted): 
            ax.plot(tfb, curves["Rubin_g"][k], color=colours[k], label="optical g")
            ax.plot(tfb, curves["ULTRASAT"][k], color=colours[k], ls="--", label="UV")
            ax.plot(time_mg, mg["Xray"][k], color=colours[k], ls=":", label="X-ray")
            ax.text(0.1, L_max/5, labels[k], fontsize=24)
        axes[0].legend(fontsize=20)
        axes[0].set_ylabel(r"$L_{\rm band}$ (erg s$^{-1}$)", fontsize=30)
        ratio_axes = ()
    elif group == "bands":
        fig, (ax_bol, ax_opt, ax_uv) = plt.subplots(1, 3, figsize=(24, 7))
        fig_Ruv, ax_Ruv = plt.subplots(figsize=(9, 7))
        fig_Xop, ax_Xop = plt.subplots(figsize=(9, 7))
        fig_x, ax_x = plt.subplots(figsize=(9, 7))
        axes = [ax_bol, ax_opt, ax_uv, ax_x]
        for k in plotted:
            time_ratio, ratio, _ = ratio_FirstOverSecond(time_mg, mg["Xray"][k], tfb, curves["optical"][k])
            ax_Xop.plot(time_ratio, ratio, color=colours[k], label=labels[k])
            print('time for min ratio Xray/optical for', labels[k], 'is', np.min(ratio), 'at t/t_fb =', time_ratio[np.argmin(ratio)])
            if m == 4:
                Lkin = np.diff(Ekin_cgs[k]) / np.diff(tfb_kin_cgs)
                ax_Ruv.plot(tfb[2:], curves["optical"][k][2:]/Lkin, color=colours[k], label=labels[k])
            for sec in sectors[k]:
                # Ekin_sec
                ax_bol.plot(tfb, curves_fld[sec], color=colours[k], alpha = 0.1, lw = 1)
                ax_opt.plot(tfb, curves_Rub[sec], color=colours[k], alpha = 0.1, lw = 1) 
                # ax_opt.plot(tfb, curves_op[sec], color=colours[k], alpha = 0.1, lw = 1)
                # ax_uv.plot(tfb, curves_uv[sec], color=colours[k], alpha = 0.1, lw = 1)
                ax_uv.plot(tfb, curves_UL[sec], color=colours[k], alpha = 0.1, lw = 1)
                if m != 4:
                    ax_x.plot(tfb, curves_x[sec], color=colours[k], alpha = 0.05, lw = 2)
            if m == 4:
                for sec in sectors_mg[k]:
                    ax_x.plot(time_mg, curves_x[sec], color=colours[k], alpha = 0.05, lw = 1)
            # ax_opt.plot(tfb, np.mean(curves_op[sectors[k]], axis = 0), color='k', ls = '--')
            ax_bol.plot(tfb, fld_sector[k], color=colours[k], label=labels[k], lw = 3,  zorder = 4)
            ax_bol.scatter(tfb[np.argmax(fld_sector[k])], np.max(fld_sector[k]), c = colours[k], s = 250, marker = '*', edgecolors='k', zorder = 5)
            # ax_opt.plot(tfb, curves["optical"][k], color=colours[k], lw = 2, zorder = 4) 
            ax_opt.plot(tfb, curves["Rubin_g"][k], color=colours[k], lw = 3, zorder = 4)
            ax_opt.scatter(tfb[np.argmax(curves["Rubin_g"][k])], np.max(curves["Rubin_g"][k]), c = colours[k], s = 250, marker = '*', edgecolors='k', zorder = 5)
            ax_uv.plot(tfb, curves["ULTRASAT"][k], color=colours[k], lw = 3, zorder = 4)
            ax_uv.scatter(tfb[np.argmax(curves["ULTRASAT"][k])], np.max(curves["ULTRASAT"][k]), c = colours[k], s = 250, marker = '*', edgecolors='k', zorder = 5)
            if m == 4:
                ax_x.plot(time_mg, mg["Xray"][k], color=colours[k], lw = 2, zorder = 4)
                ax_x.scatter(time_mg[np.argmax(mg["Xray"][k])], np.max(mg["Xray"][k]), c = colours[k], s = 250, marker = '*', edgecolors='k', zorder = 5)
            else:
                ax_x.plot(tfb, curves["Xray"][k], color=colours[k], lw = 2, zorder = 4)
                ax_x.scatter(tfb[np.argmax(curves["Xray"][k])], np.max(curves["Xray"][k]), c = colours[k], s = 250, marker = '*', edgecolors='k', zorder = 5)
        ax_bol.axhline(Ledd_cgs, color="gray", ls="-.")
        ax_opt.text(0.05, L_max/3, r'Optical (g-Rubin)', fontsize = 26)
        ax_uv.text(0.05, L_max/3, r'UV (ULTRASAT)', fontsize = 26)
        ax_bol.text(0.05, L_max/3, r'Bolometric L$_{\rm FLD}$', fontsize = 26)
        if m == 4:
            ax_x.text(0.05, L_max/3, 'X-ray (eROSITA)', fontsize = 26)
            ax_x.text(0.05, L_max/6, '(Giron+26)', fontsize = 22, color = 'gray')
            ax_opt.axhline(SURVEY_LIMITS["ZTF"], color="gray", ls = "-.")
            ax_opt.text(0, 0.6*SURVEY_LIMITS["ZTF"], 'g-ZTF', fontsize = 16, color = 'gray')
            ax_opt.axhline(SURVEY_LIMITS["Rubin"], color="gray", ls="-.")
            ax_opt.text(0, 0.6*SURVEY_LIMITS["Rubin"], ' g-Rubin', fontsize = 16, color = 'gray')
            ax_uv.axhline(SURVEY_LIMITS["ULTRASAT"], color="gray", ls="-.")
            ax_uv.text(0, 0.6*SURVEY_LIMITS["ULTRASAT"], 'ULTRASAT', fontsize = 16, color = 'gray')
            ax_x.axhline(SURVEY_LIMITS["eROSITA"], color="gray", ls="-.")
            ax_x.text(1.75, 0.6*SURVEY_LIMITS["eROSITA"], 'eROSITA', fontsize = 16, color = 'gray')
            ax_x.axhline(SURVEY_LIMITS["Einstein"], color="gray", ls="-.")
        ax_bol.text(0.08, 1.2*Ledd_cgs, r'$L_{\rm Edd} (\kappa_{\rm p})$', color = 'gray', fontsize = 20)
        for ax in (ax_bol, ax_opt, ax_uv):
            ax.plot(tfb, luminosity_fld, "k--", label="All")
            ax.scatter(tfb[idx_maxL], luminosity_fld[idx_maxL], c = 'k', s = 250, marker = '*')
        ax_bol.set_ylabel(r"$L$ (erg/s)", fontsize=30)
        ax_x.set_ylabel(r"$\nu L_\nu$ (erg/s)", fontsize=30)
        ax_bol.legend(fontsize=15)
        ax_x.legend(fontsize=15)
        ratio_axes = ()
        ax_Ruv.set_ylabel(r"optical/radio", fontsize=30)
        ax_Ruv.set_ylim(1e-2, 1e6)
        ax_Ruv.set_yscale("log")
        ax_Ruv.set_xlabel(r"$t/t_{\rm fb}$", fontsize=30)
        ax_Ruv.grid(True)
        ax_Ruv.legend(fontsize=15)

        ax_Xop.set_ylabel(r"X/optical", fontsize=30)
        ax_Xop.set_ylim(1e-4, 1e2)
        ax_Xop.set_yscale("log")
        ax_Xop.set_xlabel(r"$t/t_{\rm fb}$", fontsize=30)
        ax_Xop.grid(True)
        ax_Xop.legend(fontsize=15)
    else:
        fig, (ax_opt, ax_uv, ax_x) = plt.subplots(1, 3, figsize=(24, 7))
        fig_ratio, (ratio_opt, ratio_uv, ratio_x) = plt.subplots(1, 3, figsize=(24, 7))
        axes = [ax_opt, ax_uv, ax_x, ratio_opt, ratio_uv, ratio_x]
        handles_color, labels_color = [], []
        for k in plotted:
            for ax, band in zip((ax_opt, ax_uv, ax_x), ("optical", "UV", "Xray")):
                line = ax.plot(tfb, curves[band][k], color=colours[k], label=labels[k])[0]
                if ax == ax_opt:
                    handles_color.append(line)
                    labels_color.append(labels[k])
                ax.plot(time_mg, mg[band][k], color=colours[k], ls=":")
            for ax, band in zip((ratio_opt, ratio_uv, ratio_x), ("optical", "UV", "Xray")):
                time_ratio, ratio, _ = ratio_BigOverSmall(tfb, curves[band][k], time_mg, mg[band][k])
                ax.plot(time_ratio, ratio, color=colours[k])
                if band != "Xray":
                    print('Median ratio for ', labels[k], 'in', band, 'band =', np.median(ratio[np.argmin(np.abs(time_ratio-1)):]))
        ratio_opt.set_ylabel("This work / Giron+26", fontsize=25)
        ratio_axes = (ratio_opt, ratio_uv, ratio_x)
        ax_opt.text(1.76, L_max/5, r'Optical', fontsize = 26)
        ax_uv.text(1.8, L_max/5, r'UV', fontsize = 26)
        ax_x.text(1.76, L_max/5, 'X-ray', fontsize = 26)
        ax_opt.set_ylabel(r"$\nu L_\nu$ (erg/s)", fontsize=30)

        legend1 = ax_opt.legend(
                    handles=handles_color,
                    labels=labels_color,
                    fontsize=20,
                    loc='upper left')
        ax_opt.add_artist(legend1)  # Add the first legend to the axes
        method_legend = [mlines.Line2D([0], [0], color="k", ls=ls, label=lab) for ls, lab in zip(("-", ":"), ("This work", "Giron+26"))]
        ax_opt.legend(handles=method_legend, fontsize=18, loc='lower right')

    original_ticks = axes[0].get_xticks()
    format_time_axes(axes, original_ticks, ratio_axes)
    fig.tight_layout()
    if m == 4:
        fig.savefig(f'{abspath}/Figs/2.paperWind/LCs_{choice}_{group}.pdf', dpi=300, bbox_inches="tight")
        if group == "bands":
            fig_x.tight_layout()
            fig_x.savefig(f'{abspath}/Figs/2.paperWind/LCsXray_{choice}_{group}.pdf', dpi=200)
        if group == "bandsMG":
            fig_ratio.tight_layout()
            fig_ratio.savefig(f'{abspath}/Figs/2.paperWind/LCratios_{choice}_{group}.pdf', dpi=300)
    else:
        fig.savefig(f'{abspath}/Figs/{folder}/LCs_{choice}_{group}.pdf', dpi=300, bbox_inches="tight")
        fig_x.tight_layout()
        fig_x.savefig(f'{abspath}/Figs/{folder}/LCsXray_{choice}_{group}.pdf', dpi=200)


def TRfit_in_time(folder, check, choice):
    pre_saving = f'{abspath}/data/{folder}'
    freqs = np.loadtxt(f'{pre_saving}/spectra/freqs.txt') 
    fit_idx = blackbody_fit_indices(freqs)
    snaps, tfb, _ = load_fld_data(folder, check)
    _, cosine, sectors, labels, colours = observer_geometry(choice)
    shape = (len(snaps), len(sectors))
    lbol, radii, temperatures, fitted_luminosity = (np.zeros(shape) for _ in range(4))

    for s, snap in enumerate(snaps):
        spectra, luminosity_photo = load_spectrum(folder, check, snap)
        spectra = angular_average(spectra, cosine)
        for k, idx in enumerate(sectors):
            luminosity = np.mean(spectra[idx], axis=0)
            radii[s, k], temperatures[s, k] = fit_blackbody(freqs, luminosity, fit_idx)
            bb = blackbody_lnu(freqs, radii[s, k], temperatures[s, k])
            fitted_luminosity[s, k] = np.trapezoid(bb, freqs)
            lbol[s, k] = np.mean(luminosity_photo[idx])

    header = ",".join(["t_fb"] + [f"Tfit_sec {x}" for x in labels] + [f"Rfit_sec {x}" for x in labels])
    np.savetxt(f'{abspath}/data/{folder}/wind/Tfit_intime_{choice}.txt', np.column_stack((tfb, temperatures, radii)), delimiter=",", header=header)

    fig, (ax_t, ax_r, ax_l) = plt.subplots(1, 3, figsize=(28, 8))
    for k, label in enumerate(labels):
        if label in {"South pole", r"-$\hat{z}$"}:
            continue
        ax_t.plot(tfb, temperatures[:, k], color=colours[k], label=label)
        ax_r.plot(tfb, radii[:, k], color=colours[k])
        ax_l.plot(tfb, fitted_luminosity[:, k] / lbol[:, k], color=colours[k])
    ax_t.set_ylabel(r"$T_{\rm BB}$ (K)", fontsize=30)
    ax_r.set_ylabel(r"$R_{\rm BB}$ (cm)", fontsize=30)
    ax_l.set_ylabel(r"$L_{\rm BB}/L_{\rm bol}$", fontsize=30)
    ax_t.set_ylim(4e3, 8e4)
    ax_r.set_ylim(1e11, 1e14)
    ax_l.set_ylim(1e-2, 1)
    ax_t.legend(fontsize=18)
    for ax in (ax_t, ax_r, ax_l):
        ax.set_xlabel(r"$t/t_{\rm fb}$", fontsize=30)
        ax.set_yscale("log")
        ax.grid()
    fig.tight_layout()
    plt.savefig(f'{abspath}/Figs/{folder}/Wind/Tfit_intime_{choice}.png', dpi=300)

    
if __name__ == '__main__':
    m = 4
    Mbh = 10**m
    beta = 1
    mstar = .5
    Rstar = .47
    n = 1.5
    compton = 'Compton'
    check = 'HiResNewAMR' 
    choice = 'split_stream' #
    x_axis = 'Temp'  # 'Freq' or 'Temp'
    if check == 'MG':
        snaps_spectra = [250, 320, 420]
    elif check == 'HiResNewAMR':
        if m == 4:
            snaps_spectra = [76, 109, 151]
            L_min, L_max = 1e38, 6e42
        if m == 5:
            snaps_spectra = [170, 201, 259]
            L_min, L_max = 1e39, 1e43

    if m == 4:   
        tfb_min, tfb_max = -0.05, 2.24
        Ledd_sol, _ = orb.Edd(Mbh, 1.44/(prel.Rsol_cgs**2/prel.Msol_cgs), 1, prel.csol_cgs, prel.G)
    else:
        tfb_min, tfb_max = -0.05, 1.5
        Ledd_sol, _ = orb.Edd(Mbh, 1.5/(prel.Rsol_cgs**2/prel.Msol_cgs), 1, prel.csol_cgs, prel.G)
    Ledd_cgs = Ledd_sol * prel.en_converter / prel.tsol_cgs

    params = [Mbh, Rstar, mstar, beta]
    things = orb.get_things_about(params)
    t_fb_days = things['t_fb_days']
    Rt = things['Rt']
    tfallback = things['t_fb_days']
    tfallback_cgs = tfallback * 24 * 3600
    folder = f'R{Rstar}M{mstar}BH{Mbh}beta{beta}S60n{n}{compton}{check}'

    # plot_spectra(folder, check, snaps_spectra, x_axis, choice)
    # plot_spectra(folder, check, snaps_spectra, x_axis, choice, in_moll=True)
    # TRfit_in_time(folder, check, choice)
    plot_light_curves(folder, m, check, choice, group = 'bands')
    # plot_light_curves(folder, m, check, choice, group = 'sections')
    # plot_light_curves(folder, m, check, choice, group = 'bandsMG')
    # distance_telescope(folder, check, choice)

    def lumtest(n, T):
        const = 2*prel.h_cgs/prel.c_cgs**2 
        planck = const * n**3 / (np.exp(prel.h_cgs*n/(prel.Kb_cgs*T))-1)
        return planck

    # x = prel.freqs
    # print(f'Min: {np.min(x):.2e}, Max: {np.max(x):.2e}')
    # plt.figure()
    # plt.plot(x*prel.Hz_toK, x*lumtest(x, 1e4), label = '1e4K')
    # plt.plot(x*prel.Hz_toK, x*lumtest(x, 4e4),  label = '4e4K')
    # plt.axvline(13.6*prel.ev_toHz*prel.Hz_toK, c = 'k', ls = '--')
    # plt.loglog()
    # plt.ylim(1e5, 1e15)
    # plt.xlim(1e3, 1e7)
    # plt.legend(fontsize = 15)
