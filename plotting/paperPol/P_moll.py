#!/usr/bin/env python3
abspath = '/Users/paolamartire/shocks'
import sys

sys.path.append(abspath)
import numpy as np
import pyvista as pv
from matplotlib import lines as MdotMines
import matplotlib.gridspec as gridspec
from scipy.interpolate import griddata
import matplotlib.colors as colors
import matplotlib.pyplot as plt
import Utilities.prelude as prel
from src import orbits as orb
from Utilities.operators import split_cells, sort_list
from plotting.paperWind.spectra_lc import add_spectral_regions

def extract_poli(
    vtk_file,
    fields=["polarization_degree"]):
    """
    Extract observer positions and a polarization-related field
    from a RICH post-processing VTK file.

    Parameters
    ----------
    vtk_file : str
        Path to the VTK file.

    fields : list of str
        Names of the fields to extract.
        For example:
            "polarization_degree"
            "polarization_angle"
            "stokes_q"
            "stokes_u"

    Returns
    -------
    data : dict
        Dictionary containing:
            x, y, z
            r
            theta
            phi
            field
    """

    mesh = pv.read(vtk_file)

    # Observer positions
    xyz = np.asarray(mesh.points)

    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]

    r = np.sqrt(x**2 + y**2 + z**2)

    # Spherical coordinates
    theta = np.arccos(np.clip(z / r, -1.0, 1.0))
    phi = np.arctan2(y, x)

    # Extract requested quantity
    data = {}
    for f in fields:
        if f in mesh.point_data:
            values = np.asarray(mesh.point_data[f])
        elif f in mesh.cell_data:
            values = np.asarray(mesh.cell_data[f])
        else:
            raise KeyError(
                f"Field '{f}' not found.\n"
                f"Available point fields: {list(mesh.point_data.keys())}\n"
                f"Available cell fields: {list(mesh.cell_data.keys())}")

        data[f] = values

    return {
            "x": x,
            "y": y,
            "z": z,
            "r": r,
            "theta": theta,
            "phi": phi,
            **data
            }

if __name__ == "__main__":
    m = 4
    Mbh = 10**m
    beta = 1
    mstar = .5
    Rstar = .47
    n = 1.5
    compton = 'Compton'
    check = 'MG' # 'MG' or 'HiResNewAMR'
    snaps = [250, 383, 429]
    generat = 7500
    choice = 'split_stream'
    snr_thresh = 5

    folder = f'R{Rstar}M{mstar}BH{Mbh}beta{beta}S60n{n}{compton}{check}'
    params = [Mbh, Rstar, mstar, beta]
    things = orb.get_things_about(params)
    tfallback = things['t_fb_days']
    Rt = things['Rt']
    Rt_cgs = Rt * prel.Rsol_cgs
    tfallback_cgs = tfallback * 24 * 3600
    groups = np.arange(10)
    f_edges_ev = np.loadtxt(f'{abspath}/src/Opacity/fromRICH/MG/frequency_edges.txt') # [Hz] frequency range for each group. shape: (10, 2)
    f_edges = f_edges_ev * prel.ev_toHz
    f_mid_points = (f_edges[:-1] + f_edges[1:]) / 2
    folder_fld = f'R{Rstar}M{mstar}BH{Mbh}beta{beta}S60n{n}{compton}HiResNewAMR'
    data_fld = np.loadtxt(f'{abspath}/data/{folder_fld}/HiResNewAMR_red.csv', delimiter=',', dtype=float)
    snaps_fld, tfb_fld, Lum_fld = data_fld[:, 0], data_fld[:, 1], data_fld[:, 2]
    snaps_fld, tfb_fld, Lum_fld = sort_list([snaps_fld, tfb_fld, Lum_fld], tfb_fld, unique=True) 
    snaps_fld = snaps_fld.astype(int)

    if len(snaps) == 1:
        snap = snaps[0]
        path_file =  f'{abspath}/TDE/{folder}/Polarization/{snap}/tde_{generat}polarization{snap}.vtk'
        if check == 'MG':
            time = np.loadtxt(f'{abspath}/data/{folder}/snap_{snap}/Time_snap_{snap}.txt')
            time = time*prel.tsol_cgs/tfallback_cgs
            print('time for snap', snap, 'is', time, 't_fb')
        if check == 'HiResNewAMR':
            folder_fld = f'R{Rstar}M{mstar}BH{Mbh}beta{beta}S60n{n}{compton}HiResNewAMR'
            data_fld = np.loadtxt(f'{abspath}/data/{folder_fld}/HiResNewAMR_red.csv', delimiter=',', dtype=float)
            snaps_fld, tfb_fld, Lum_fld = data_fld[:, 0], data_fld[:, 1], data_fld[:, 2]
            snaps_fld = snaps_fld.astype(int)
            idx_time_fld = np.argmin(np.abs(snaps_fld - snap))
            time = tfb_fld[idx_time_fld]
        # print(time)
        idx_time_fld = np.argmin(np.abs(tfb_fld - time))
        snap_fld = snaps_fld[idx_time_fld]
        photo = np.load(f'{abspath}/data/{folder_fld}/photo/HiResNewAMR_photo{snap_fld}.npz')
        x_fld, y_fld, z_fld, Lum_fld = photo['x'], photo['y'], photo['z'], photo['Lum']
        r_ph_fld = np.sqrt(x_fld**2 + y_fld**2 + z_fld**2)
        indices_sec, labels_sec, color_obs = split_cells(x_fld, y_fld, z_fld, choice=choice)
        Lum_fld_med_idx = np.zeros(len(indices_sec))
        r_ph_fld_med_idx = np.zeros(len(indices_sec))

        for i, indices in enumerate(indices_sec):
            Lum_fld_med_idx[i] = np.median(Lum_fld[indices])
            r_ph_fld_med_idx[i] = np.median(r_ph_fld[indices])

        data = extract_poli(
                    path_file,
                    fields=[f"forward_polarization_degree",
                            f"forward_polarization_snr",
                            "forward_polarization_angle",
                            "forward_luminosity",
                            "photosphere_grey_radius_tau_total"])   
        x = data["x"]
        y = data["y"]
        z = data["z"]
        theta = data["theta"]
        phi = data["phi"]
        indices_sec, labels_sec, color_obs = split_cells(x, y, z, choice=choice)
        Lum = data["forward_luminosity"]
        r_ph = data["photosphere_grey_radius_tau_total"]
        P_gray = data["forward_polarization_degree"]
        snr_P_gray = data["forward_polarization_snr"] 
        P_angle = data["forward_polarization_angle"]
        P_gray_med_idx = np.zeros(len(indices_sec))
        snr_P_gray_med_idx = np.zeros(len(indices_sec))
        Lum_med_idx = np.zeros(len(indices_sec)) 
        rph_med_idx = np.zeros(len(indices_sec))
        for i, indices in enumerate(indices_sec):
            P_gray_med_idx[i] = np.median(P_gray[indices])
            snr_P_gray_med_idx[i] = np.median(snr_P_gray[indices])
            Lum_med_idx[i] = np.median(Lum[indices])
            rph_med_idx[i] = np.median(r_ph[indices])

        if check == 'HiResNewAMR':
            figc, axC = plt.subplots(1, 1, figsize=(10, 7))
            for i in range(len(indices_sec)):
                axC.scatter(i, rph_med_idx[i]/prel.Rsol_cgs/r_ph_fld_med_idx[i], color=color_obs[i], s = 80, marker='o', label=r'r$_{\rm ph}$' if i == 1 else "")
                axC.scatter(i, len(Lum) * Lum_med_idx[i]/Lum_fld_med_idx[i], color=color_obs[i], s = 80, marker='x', label=f'Lum' if i == 1 else "")
            # axC.loglog()
            axC.grid()
            axC.set_ylabel('MC/fld')
            axC.legend(fontsize=18)

        P_lat_pos, P_lat_neg, lat_centres = np.load(f'{abspath}/data/{folder}/Polarization/P_lat{snap}.npz', allow_pickle=True).values()
        P_all = []
        Lum_all = []  
        R_ph_all = []   
        snr_P_all = []                     
        P_wave = []
        snr_P_wave = []
        Lum_wave = []
        ratioR_wave = []
        rth_wave = []
        rph_wave = []
        rph16_wave = []
        rph84_wave = []
        figP = plt.figure(figsize=(25,8))
        gs1 = gridspec.GridSpec(1, 2, wspace = 0.15) 
        figL = plt.figure(figsize=(25, 18)) 
        gs = gridspec.GridSpec(2, 2, wspace = 0.15) 
        figSNR, axSNR = plt.subplots(1, 1, figsize=(10, 8))
        axP = figP.add_subplot(gs1[0, 0])
        axR = figL.add_subplot(gs[0, 0])
        axLum = figL.add_subplot(gs[0, 1])
        for group in groups:
            data = extract_poli(
                path_file,
                fields=[f"photosphere_g{group}_radius_thermalization", 
                        f"photosphere_g{group}_radius_tau_total",
                        f"forward_polarization_degree_group_{group:03d}",
                        f"forward_polarization_snr_group_{group:03d}",
                        f'forward_group_{group}_luminosity'])         
            
            r_th = data[f"photosphere_g{group}_radius_thermalization"]
            r_tau = data[f"photosphere_g{group}_radius_tau_total"]
            # check if any ratio r_th/r_tau > 1
            if np.any(r_th/r_tau > 1):
                idx_wrong = np.where(r_th/r_tau > 1)[0]
                print(f"Warning: r_th/r_tau > 1 for group {group} at indices {idx_wrong}")
                print(f"r_th/r_tau values: {r_th[idx_wrong] / r_tau[idx_wrong]}")
            P = data[f"forward_polarization_degree_group_{group:03d}"]
            snr_P = data[f"forward_polarization_snr_group_{group:03d}"]
            Lum = data[f'forward_group_{group}_luminosity']
            r_th = data[f"photosphere_g{group}_radius_thermalization"]
            r_ph = data[f"photosphere_g{group}_radius_tau_total"]
            snr_P_all.append(snr_P)
            P_all.append(P)
            Lum_all.append(Lum)
            R_ph_all.append(r_ph)
            ratioR = r_th/r_ph

            P_med_idx = np.zeros(len(indices_sec))
            snr_P_med_idx = np.zeros(len(indices_sec))
            Lum_med_idx = np.zeros(len(indices_sec))
            rth_med_idx = np.zeros(len(indices_sec))
            rph_med_idx = np.zeros(len(indices_sec))
            rph16_idx = np.zeros(len(indices_sec))
            rph84_idx = np.zeros(len(indices_sec))
            ratioR_med_idx = np.zeros(len(indices_sec))
            
            for i, indices in enumerate(indices_sec):
                P_sector = P[indices]
                snr_P_sector = snr_P[indices]
                valid = snr_P_sector > snr_thresh
                P_to_care = P_sector[valid]
                snr_P_to_care = snr_P_sector[valid]
                P_med_idx[i] = np.nanmedian(P_to_care) if len(P_to_care) > 0 else np.nan
                snr_P_med_idx[i] = np.nanmedian(snr_P_to_care) if len(snr_P_to_care) > 0 else np.nan
                Lum_med_idx[i] = np.median(Lum[indices]) if len(Lum[indices]) > 0 else np.nan
                rth_med_idx[i] = np.median(r_th[indices])
                rph_med_idx[i] = np.median(r_ph[indices])
                rph16_idx[i] = np.percentile(r_ph[indices], 16)  if len(r_ph[indices]) > 0 else np.nan
                rph84_idx[i] = np.percentile(r_ph[indices], 84) if len(r_ph[indices]) > 0 else np.nan
                ratioR_med_idx[i] = np.median(ratioR[indices])
            P_wave.append(P_med_idx)
            rth_wave.append(rth_med_idx)
            rph16_wave.append(rph16_idx)
            rph84_wave.append(rph84_idx)
            snr_P_wave.append(snr_P_med_idx)
            Lum_wave.append(Lum_med_idx)
            rph_wave.append(rph_med_idx)
            ratioR_wave.append(ratioR_med_idx)
            
        # Optical luminosity for each observer, summing it over the optical groups (1, 2)
        Lum_opt = np.sum(Lum_all[1:3], axis=0)
        r_ph_opt = np.median(R_ph_all[1:3], axis=0)
        P_opt = np.median(P_all[1:3], axis=0)
        snr_P_opt = np.max(snr_P_all[1:3], axis=0)
        print('Total luminosity for Optical: ', np.sum(Lum_opt))
        longitude_moll = phi 
        latitude_moll = np.pi/2 - theta
        nlon = 360
        nlat = 180
        lon_grid = np.linspace(longitude_moll.min(), longitude_moll.max(), nlon)
        lat_grid = np.linspace(latitude_moll.min(), latitude_moll.max(), nlat)
        lon_mesh, lat_mesh = np.meshgrid(lon_grid, lat_grid)
        P_grid = griddata(
            points=(longitude_moll, latitude_moll),
            values=P_opt,
            xi=(lon_mesh, lat_mesh),
            method='linear')

        L_grid = griddata(
                points=(longitude_moll, latitude_moll),
                values=Lum_opt,
                xi=(lon_mesh, lat_mesh),
                method='linear')

        snr_P_grid = griddata(
                        points=(longitude_moll, latitude_moll),
                        values=snr_P_opt,
                        xi=(lon_mesh, lat_mesh),
                        method='linear')

        R_grid = griddata(
                        points=(longitude_moll, latitude_moll),
                        values=r_ph_opt,
                        xi=(lon_mesh, lat_mesh),
                        method='linear')
        
        # gs = gridspec.GridSpec(1, 3, wspace = 0.08) 
        axPmesh = figP.add_subplot(gs1[0, 1], projection='mollweide')
        img = axPmesh.pcolormesh(lon_mesh, lat_mesh, P_grid*100, cmap='plasma', vmin = 0.1, vmax = 8)
        snr_contour = axPmesh.contour(
            lon_mesh, lat_mesh, np.ma.masked_invalid(snr_P_grid),
            levels=[snr_thresh], colors='white', linewidths=4)
        lab_moll = axPmesh.clabel(
            snr_contour, fmt={snr_thresh: f'S/N $\geq$ {snr_thresh}'},
            inline=True, inline_spacing=0, fontsize=24, manual=[(np.radians(55), np.radians(-30))], use_clabeltext=True)

        # import matplotlib.patheffects as pe
        # for label in lab_moll:
        #     label.set_path_effects([
        #         pe.Stroke(linewidth=6, foreground="black"),
        #         pe.Normal()
        #     ])
        axPmesh.grid()
        # cbar_ax = figP.add_subplot(gs[1, 0]) 
        cbar = figP.colorbar(img, orientation='horizontal', label =r'P$_{\rm opt}$ (%)', pad = 0.01)
        cbar.ax.tick_params(which='major',length = 10, width = 1.2, labelsize=30)
        cbar.ax.tick_params(which='minor',length = 7, width = 1)
        
        axRmesh = figL.add_subplot(gs[1, 0], projection='mollweide')
        img = axRmesh.pcolormesh(lon_mesh, lat_mesh, R_grid, cmap='plasma', norm = colors.LogNorm(vmin=6e12, vmax=5e14))#1.1*np.nanmax(R_grid)))
        axRmesh.grid()
        # cbar_ax = figP.add_subplot(gs[1, 2])
        cbar = figP.colorbar(img, orientation='horizontal', label =r'r$_{\rm ph, opt}$ (cm)', pad = 0.01)
        cbar.ax.tick_params(which='major',length = 11, width = 1.2, labelsize=30)
        cbar.ax.tick_params(which='minor',length = 7, width = 1)

        axLmesh = figL.add_subplot(gs[1, 1], projection='mollweide')
        img = axLmesh.pcolormesh(lon_mesh, lat_mesh, L_grid, cmap='plasma', norm = colors.LogNorm(vmin=6e36, vmax=7e37))#1.1*np.nanmax(L_grid)))
        axLmesh.grid()
        # cbar_ax = figP.add_subplot(gs[1, 1]) 
        cbar = figP.colorbar(img, orientation='horizontal', label =r'Lum$_{\rm opt}$ (erg/s)', pad = 0.01)
        cbar.ax.tick_params(which='major',length = 10, width = 1.2, labelsize=30)
        cbar.ax.tick_params(which='minor',length = 7, width = 1)

        lat_ticks = np.arange(-60, 61, 30)  # actual Mollweide coordinates
        lat_labels = 90 - lat_ticks          # angle measured from north pole
        # set longitude every 45 degrees
        long_ticks = np.arange(-180, 181, 45)
        long_labels = ['', r'$-135^\circ$', r'$-90^\circ$', r'$-45^\circ$', r'$0^\circ$', r'$45^\circ$', r'$90^\circ$', r'$135^\circ$', '']

        for ax in [axPmesh, axLmesh, axRmesh]:
            ax.set_yticks(np.radians(lat_ticks))
            ax.set_yticklabels([fr'${x}^\circ$' for x in lat_labels])
            ax.set_xticks(np.radians(long_ticks))
            ax.set_xticklabels(long_labels, color='white')
        P_wave = np.transpose(P_wave)# shape: (len(groups), len(indices_sec))
        snr_P_wave = np.transpose(snr_P_wave)
        Lum_wave = np.transpose(Lum_wave)
        rth_wave = np.transpose(rth_wave)
        rph_wave = np.transpose(rph_wave)
        rph16_wave = np.transpose(rph16_wave)
        rph84_wave = np.transpose(rph84_wave)
        ratioR_wave = np.transpose(ratioR_wave)
        for i, indices in enumerate(indices_sec):
            if labels_sec[i] == 'South pole':
                continue
            axP.plot(f_mid_points, P_wave[i]*100, '-o', label=f'{labels_sec[i]}', color=color_obs[i])
            axSNR.plot(f_mid_points, snr_P_wave[i],  '-o', color=color_obs[i])
            axLum.plot(f_mid_points, Lum_wave[i], '-o', label=f'{labels_sec[i]}', color=color_obs[i])
            axR.plot(f_mid_points, rth_wave[i]/Rt_cgs, '--o', color=color_obs[i])
            axR.plot(f_mid_points, rph_wave[i]/Rt_cgs, '-o', label=f'{labels_sec[i]}', color=color_obs[i])
            # axR.plot(f_mid_points, rph16_wave[i]/Rt_cgs, '--', color=color_obs[i])
            # axR.plot(f_mid_points, rph84_wave[i]/Rt_cgs, '--', color=color_obs[i])
            # axP.axhline(P_gray_med_idx[i], ls = '--', color=color_obs[i])
            # axSNR.axhline(snr_P_gray_med_idx[i], ls = '--', color=color_obs[i])
        axP.legend(fontsize=18)
        proxy_lines = []
        proxy_lines = []
        lines_sec = ['-', '-', '-', '-', '-', '-']
        for l, line in enumerate(lines_sec):
            if labels_sec[l] == 'South pole':
                continue
            proxy_lines.append(
                MdotMines.Line2D([0], [0], color=color_obs[l], ls=line, linewidth=2,
                            label=labels_sec[l]))
        legend1 = axR.legend(handles=proxy_lines, fontsize=18, 
                                        loc='upper left')
        axR.add_artist(legend1)

        proxy_lines = []
        proxy_lines = []
        line_styles_parts = ['-', '--']
        labels_parts = [r'r$_{\rm ph}$', r'r$_{\rm th}$']
        for l, line in enumerate(line_styles_parts):
            proxy_lines.append(
                MdotMines.Line2D([0], [0], color='k', ls=line, linewidth=2,
                            label=labels_parts[l])
            )
        axR.legend(handles=proxy_lines, fontsize=22, 
                                        loc='lower left')

        axP.set_ylabel(r'median $P$ (%)', fontsize=30)
        axSNR.set_ylabel(r'median $S/N$ for $P_{\rm S/N>' + str(snr_thresh) + '}$')
        axLum.set_ylabel(r'$L$ (erg/s)', fontsize=30)
        axR.set_ylabel(r'median $(r/r_{\rm t})$', fontsize=30)
        axP.set_ylim(0.5, 9)
        # axR.set_ylim(0.25, 1.1)
        axSNR.set_ylim(9e-1, 40)
        # axLum.set_ylim(1e38, 1e42)
        f_maxX = 1e18
        for ax in [axP, axSNR, axLum, axR]:
            add_spectral_regions(ax, x_axis = 'wavelength', corr_fact = 1.22 if ax == axP else 1.16, fontsize = 25 if ax == axP else 18, text_band=True if ax in [axP, axR] else False)
            ax.tick_params(axis='both', which='major', length=10, width=1.5, labelsize=30)
            ax.tick_params(axis='both', which='minor', length=8, width=1, labelsize=30)
            if ax in [axP, axR]:
                ax.set_xscale('log')
            else:
                ax.loglog()
            ax.grid() 
            ax.set_xlim(f_edges[0], f_maxX)
            top = ax.twiny() 
            frequencies = np.logspace(np.log10(f_edges[0]), np.log10(f_maxX), 5)
            wavelengths = prel.c_cgs * 1e8 / frequencies
            top.set_xticks(wavelengths, [f"{x:.2f}" for x in wavelengths])
            top.set_xlim(wavelengths.max(), wavelengths.min())
            top.tick_params(axis='x', which='major', length=11, width=1.5, labelsize=30)
            top.tick_params(axis='x', which='minor', length=8, width=1, labelsize=30)
            top.set_xscale("log")
            top.set_xlabel(r"$\lambda\;(\AA)$", fontsize=30) 
        figL.suptitle(f't={time:.1f}' + r't$_{\rm fb}$', fontsize = 30, y = 0.95)
        figL.tight_layout()
        figL.savefig(f'{abspath}/Figs/3.paperPol/LumR_{snap}.png', dpi=300, bbox_inches='tight')

        # Latitude plot of polarization degree for x < 0 and x >= 0
        dlat = 5
        lat_edges = np.arange(0, 180 + dlat, dlat)
        lat_centres = 0.5 * (lat_edges[:-1] + lat_edges[1:])

        # axPlat = figP.add_subplot(gs1[0, 2])
        # theta_plot = np.deg2rad(lat_centres)
        # fig, ax = plt.subplots(1, 3, figsize=(27, 8), sharex=True)
        # P_lat_pos = P_lat_pos.item()
        # P_lat_neg = P_lat_neg.item()
        # P_med_pos = 100 * P_lat_pos["Optical"]['P_median']
        # P_16_pos  = 100 * P_lat_pos["Optical"]['P_p16']
        # P_84_pos  = 100 * P_lat_pos["Optical"]['P_p84']

        # P_med_neg = 100 * P_lat_neg["Optical"]['P_median']
        # P_16_neg  = 100 * P_lat_neg["Optical"]['P_p16']
        # P_84_neg  = 100 * P_lat_neg["Optical"]['P_p84']

        # axPlat.plot(theta_plot, P_med_neg, 'o-', markersize=8, color='navy', label='x < 0')
        # axPlat.fill_between(theta_plot, P_16_neg, P_84_neg, alpha=0.2, color='navy')

        # axPlat.plot(theta_plot, P_med_pos, 'o-', markersize=8, label=r'x $\geq$ 0')
        # axPlat.fill_between(theta_plot, P_16_pos, P_84_pos, alpha=0.2)

        # axPlat.set_xlabel(r'$\theta$ (rad)')
        # axPlat.set_xlim(0, np.pi)

        # axPlat.set_xticks([
        #     0,
        #     np.pi/6,
        #     np.pi/3,
        #     np.pi/2,
        #     2*np.pi/3,
        #     5*np.pi/6,
        #     np.pi])

        # axPlat.set_xticklabels([
        #     r'$0$',
        #     r'$\pi/6$',
        #     r'$\pi/3$',
        #     r'$\pi/2$',
        #     r'$2\pi/3$',
        #     r'$5\pi/6$',
        #     r'$\pi$'])

        # axPlat.tick_params(
        #     axis='both',
        #     which='major',
        #     length=8,
        #     width=1.5)

        # axPlat.tick_params(
        #     axis='both',
        #     which='minor',
        #     length=6,
        #     width=1)

        # axPlat.grid()

        # axPlat.set_ylabel(r'median $P$ (%)', fontsize=30)
        # axPlat.legend(fontsize=20)
        # axPlat.tick_params(axis='both', labelsize=30)

        figP.suptitle(f't={time:.1f}' + r' t$_{{\rm fb}}$', fontsize = 30, y = 0.99)
        figP.tight_layout()
        figP.savefig(f'{abspath}/Figs/3.paperPol/P_{snap}.png', dpi=300, bbox_inches='tight')

    else:
        figL = plt.figure(figsize=(25, len(snaps) * 8)) 
        gs = gridspec.GridSpec(len(snaps), 2, wspace = 0.15) 
        figLmoll = plt.figure(figsize=(25, len(snaps) * 8)) 
        gsmoll = gridspec.GridSpec(len(snaps), 2, wspace = 0.15, hspace = 0.1) 
        figP = plt.figure(figsize=(25, len(snaps) * 8))
        gsP = gridspec.GridSpec(len(snaps), 2, wspace = 0.15) 
        for s, snap in enumerate(snaps):
            axR = figL.add_subplot(gs[s, 0])
            axLum = figL.add_subplot(gs[s, 1])
            axRmesh = figLmoll.add_subplot(gs[s, 0], projection='mollweide')
            axLmesh = figLmoll.add_subplot(gs[s, 1], projection='mollweide')
            axP = figP.add_subplot(gsP[s, 0])
            axPmesh = figP.add_subplot(gsP[s, 1], projection='mollweide')
            path_file =  f'{abspath}/TDE/{folder}/Polarization/{snap}/tde_{generat}polarization{snap}.vtk'
            time = np.loadtxt(f'{abspath}/data/{folder}/snap_{snap}/Time_snap_{snap}.txt')
            time = time*prel.tsol_cgs/tfallback_cgs
            print('time for snap', snap, 'is', time, 't_fb')

            # print(time)
            idx_time_fld = np.argmin(np.abs(tfb_fld - time))
            snap_fld = snaps_fld[idx_time_fld]
            photo = np.load(f'{abspath}/data/{folder_fld}/photo/HiResNewAMR_photo{snap_fld}.npz')
            x_fld, y_fld, z_fld, Lum_fld = photo['x'], photo['y'], photo['z'], photo['Lum']
            r_ph_fld = np.sqrt(x_fld**2 + y_fld**2 + z_fld**2)
            indices_sec, labels_sec, color_obs = split_cells(x_fld, y_fld, z_fld, choice=choice)
            Lum_fld_med_idx = np.zeros(len(indices_sec))
            r_ph_fld_med_idx = np.zeros(len(indices_sec))
    
            for i, indices in enumerate(indices_sec):
                Lum_fld_med_idx[i] = np.median(Lum_fld[indices])
                r_ph_fld_med_idx[i] = np.median(r_ph_fld[indices])
    
            data = extract_poli(
                        path_file,
                        fields=[f"forward_polarization_degree",
                                f"forward_polarization_snr",
                                "forward_polarization_angle",
                                "forward_luminosity",
                                "photosphere_grey_radius_tau_total"])   
            x = data["x"]
            y = data["y"]
            z = data["z"]
            theta = data["theta"]
            phi = data["phi"]
            indices_sec, labels_sec, color_obs = split_cells(x, y, z, choice=choice)
            Lum = data["forward_luminosity"]
            r_ph = data["photosphere_grey_radius_tau_total"]
            P_gray = data["forward_polarization_degree"]
            snr_P_gray = data["forward_polarization_snr"] 
            P_angle = data["forward_polarization_angle"]
            P_gray_med_idx = np.zeros(len(indices_sec))
            snr_P_gray_med_idx = np.zeros(len(indices_sec))
            Lum_sum_idx = np.zeros(len(indices_sec)) 
            rph_med_idx = np.zeros(len(indices_sec))
            for i, indices in enumerate(indices_sec):
                P_gray_med_idx[i] = np.median(P_gray[indices])
                snr_P_gray_med_idx[i] = np.median(snr_P_gray[indices])
                Lum_sum_idx[i] = np.median(Lum[indices])
                rph_med_idx[i] = np.median(r_ph[indices])
    
            P_lat_pos, P_lat_neg, lat_centres = np.load(f'{abspath}/data/{folder}/Polarization/P_lat{snap}.npz', allow_pickle=True).values()
            P_all = []
            Lum_all = []  
            R_ph_all = []   
            snr_P_all = []                     
            P_wave = []
            snr_P_wave = []
            Lum_wave = []
            ratioR_wave = []
            rth_wave = []
            rph_wave = []
            rph16_wave = []
            rph84_wave = []
            for group in groups:
                data = extract_poli(
                    path_file,
                    fields=[f"photosphere_g{group}_radius_thermalization", 
                            f"photosphere_g{group}_radius_tau_total",
                            f"forward_polarization_degree_group_{group:03d}",
                            f"forward_polarization_snr_group_{group:03d}",
                            f'forward_group_{group}_luminosity'])         
                
                r_th = data[f"photosphere_g{group}_radius_thermalization"]
                r_tau = data[f"photosphere_g{group}_radius_tau_total"]
                # check if any ratio r_th/r_tau > 1
                if np.any(r_th/r_tau > 1):
                    idx_wrong = np.where(r_th/r_tau > 1)[0]
                    print(f"Warning: r_th/r_tau > 1 for group {group} at indices {idx_wrong}")
                    print(f"r_th/r_tau values: {r_th[idx_wrong] / r_tau[idx_wrong]}")
                P = data[f"forward_polarization_degree_group_{group:03d}"]
                snr_P = data[f"forward_polarization_snr_group_{group:03d}"]
                Lum = data[f'forward_group_{group}_luminosity']
                r_th = data[f"photosphere_g{group}_radius_thermalization"]
                r_ph = data[f"photosphere_g{group}_radius_tau_total"]
                snr_P_all.append(snr_P)
                P_all.append(P)
                Lum_all.append(Lum)
                R_ph_all.append(r_ph)
                ratioR = r_th/r_ph
    
                P_med_idx = np.zeros(len(indices_sec))
                snr_P_med_idx = np.zeros(len(indices_sec))
                Lum_med_idx = np.zeros(len(indices_sec))
                rth_med_idx = np.zeros(len(indices_sec))
                rph_med_idx = np.zeros(len(indices_sec))
                rph16_idx = np.zeros(len(indices_sec))
                rph84_idx = np.zeros(len(indices_sec))
                ratioR_med_idx = np.zeros(len(indices_sec))
                
                for i, indices in enumerate(indices_sec):
                    P_sector = P[indices]
                    snr_P_sector = snr_P[indices]
                    valid = snr_P_sector > snr_thresh
                    P_to_care = P_sector[valid]
                    snr_P_to_care = snr_P_sector[valid]
                    P_med_idx[i] = np.nanmedian(P_to_care) if len(P_to_care) > 0 else np.nan
                    snr_P_med_idx[i] = np.nanmedian(snr_P_to_care) if len(snr_P_to_care) > 0 else np.nan
                    Lum_med_idx[i] = np.median(Lum[indices]) if len(Lum[indices]) > 0 else np.nan
                    rth_med_idx[i] = np.median(r_th[indices])
                    rph_med_idx[i] = np.median(r_ph[indices])
                    rph16_idx[i] = np.percentile(r_ph[indices], 16)  if len(r_ph[indices]) > 0 else np.nan
                    rph84_idx[i] = np.percentile(r_ph[indices], 84) if len(r_ph[indices]) > 0 else np.nan
                    ratioR_med_idx[i] = np.median(ratioR[indices])
                P_wave.append(P_med_idx)
                rth_wave.append(rth_med_idx)
                rph16_wave.append(rph16_idx)
                rph84_wave.append(rph84_idx)
                snr_P_wave.append(snr_P_med_idx)
                Lum_wave.append(Lum_med_idx)
                rph_wave.append(rph_med_idx)
                ratioR_wave.append(ratioR_med_idx)
                
            # Optical luminosity for each observer, summing it over the optical groups (1, 2)
            Lum_opt = np.sum(Lum_all[1:3], axis=0)
            r_ph_opt = np.median(R_ph_all[1:3], axis=0)
            P_opt = np.median(P_all[1:3], axis=0)
            snr_P_opt = np.max(snr_P_all[1:3], axis=0)
            print('Total luminosity for Optical: ', np.sum(Lum_opt))
            longitude_moll = phi 
            latitude_moll = np.pi/2 - theta
            nlon = 360
            nlat = 180
            lon_grid = np.linspace(longitude_moll.min(), longitude_moll.max(), nlon)
            lat_grid = np.linspace(latitude_moll.min(), latitude_moll.max(), nlat)
            lon_mesh, lat_mesh = np.meshgrid(lon_grid, lat_grid)
            P_grid = griddata(
                points=(longitude_moll, latitude_moll),
                values=P_opt,
                xi=(lon_mesh, lat_mesh),
                method='linear')
    
            L_grid = griddata(
                    points=(longitude_moll, latitude_moll),
                    values=Lum_opt,
                    xi=(lon_mesh, lat_mesh),
                    method='linear')
    
            snr_P_grid = griddata(
                            points=(longitude_moll, latitude_moll),
                            values=snr_P_opt,
                            xi=(lon_mesh, lat_mesh),
                            method='linear')
    
            R_grid = griddata(
                            points=(longitude_moll, latitude_moll),
                            values=r_ph_opt,
                            xi=(lon_mesh, lat_mesh),
                            method='linear')
            
            # gs = gridspec.GridSpec(1, 3, wspace = 0.08) 
           
            img = axPmesh.pcolormesh(lon_mesh, lat_mesh, P_grid*100, cmap='plasma', vmin = 0.1, vmax = 8)
            snr_contour = axPmesh.contour(
                lon_mesh, lat_mesh, np.ma.masked_invalid(snr_P_grid),
                levels=[snr_thresh], colors='white', linewidths=4)
            lab_moll = axPmesh.clabel(
                snr_contour, fmt={snr_thresh: f'S/N $\geq$ {snr_thresh}'},
                inline=True, inline_spacing=0, fontsize=24, manual=[(np.radians(55), np.radians(-30))], use_clabeltext=True)
    
            axPmesh.grid()
            if s == 2:
                cbar = figP.colorbar(img, orientation='horizontal', label =r'P$_{\rm opt}$ (%)', pad = 0.01)
                cbar.ax.tick_params(which='major',length = 10, width = 1.2, labelsize=30)
                cbar.ax.tick_params(which='minor',length = 7, width = 1)
            
            img = axRmesh.pcolormesh(lon_mesh, lat_mesh, R_grid, cmap='plasma', norm = colors.LogNorm(vmin=2e12, vmax=5e14))#1.1*np.nanmax(R_grid)))
            axRmesh.grid()
            if s == 2:
                cbar = figP.colorbar(img, orientation='horizontal', label =r'r$_{\rm ph, opt}$ (cm)', pad = 0.02)
                cbar.ax.tick_params(which='major',length = 11, width = 1.2, labelsize=30)
                cbar.ax.tick_params(which='minor',length = 7, width = 1)
    
            img = axLmesh.pcolormesh(lon_mesh, lat_mesh, L_grid, cmap='plasma', norm = colors.LogNorm(vmin=6e36, vmax=7e37))#1.1*np.nanmax(L_grid)))
            axLmesh.grid()
            if s == 2:
                cbar = figP.colorbar(img, orientation='horizontal', label =r'Lum$_{\rm opt}$ (erg/s)', pad = 0.01)
                cbar.ax.tick_params(which='major',length = 10, width = 1.2, labelsize=30)
                cbar.ax.tick_params(which='minor',length = 7, width = 1)
        
            lat_ticks = np.arange(-60, 61, 30)  # actual Mollweide coordinates
            lat_labels = 90 - lat_ticks          # angle measured from north pole
            # set longitude every 45 degrees
            long_ticks = np.arange(-180, 181, 45)
            long_labels = ['', r'$-135^\circ$', r'$-90^\circ$', r'$-45^\circ$', r'$0^\circ$', r'$45^\circ$', r'$90^\circ$', r'$135^\circ$', '']
    
            for ax in [axPmesh, axLmesh, axRmesh]:
                ax.set_yticks(np.radians(lat_ticks))
                ax.set_yticklabels([fr'${x}^\circ$' for x in lat_labels])
                ax.set_xticks(np.radians(long_ticks))
                ax.set_xticklabels(long_labels, color='white')
            P_wave = np.transpose(P_wave)# shape: (len(groups), len(indices_sec))
            snr_P_wave = np.transpose(snr_P_wave)
            Lum_wave = np.transpose(Lum_wave)
            rth_wave = np.transpose(rth_wave)
            rph_wave = np.transpose(rph_wave)
            rph16_wave = np.transpose(rph16_wave)
            rph84_wave = np.transpose(rph84_wave)
            ratioR_wave = np.transpose(ratioR_wave)
            for i, indices in enumerate(indices_sec):
                if labels_sec[i] == 'South pole':
                    continue
                axP.plot(f_mid_points, P_wave[i]*100, '-o', label=f'{labels_sec[i]}', color=color_obs[i])
                axLum.plot(f_mid_points, Lum_wave[i], '-o', label=f'{labels_sec[i]}', color=color_obs[i])
                axR.plot(f_mid_points, rth_wave[i]/Rt_cgs, '--o', color=color_obs[i])
                axR.plot(f_mid_points, rph_wave[i]/Rt_cgs, '-o', label=f'{labels_sec[i]}', color=color_obs[i])
                # axR.plot(f_mid_points, rph16_wave[i]/Rt_cgs, '--', color=color_obs[i])
                # axR.plot(f_mid_points, rph84_wave[i]/Rt_cgs, '--', color=color_obs[i])
                # axP.axhline(P_gray_med_idx[i], ls = '--', color=color_obs[i])
                # axSNR.axhline(snr_P_gray_med_idx[i], ls = '--', color=color_obs[i])
            if s == 0:
                axP.legend(fontsize=18)
                proxy_lines = []
                proxy_lines = []
                lines_sec = ['-', '-', '-', '-', '-', '-']
                for l, line in enumerate(lines_sec):
                    if labels_sec[l] == 'South pole':
                        continue
                    proxy_lines.append(
                        MdotMines.Line2D([0], [0], color=color_obs[l], ls=line, linewidth=2,
                                    label=labels_sec[l]))
                legend1 = axR.legend(handles=proxy_lines, fontsize=18, 
                                                loc='upper left')
                axR.add_artist(legend1)
        
                proxy_lines = []
                proxy_lines = []
                line_styles_parts = ['-', '--']
                labels_parts = [r'r$_{\rm ph}$', r'r$_{\rm th}$']
                for l, line in enumerate(line_styles_parts):
                    proxy_lines.append(
                        MdotMines.Line2D([0], [0], color='k', ls=line, linewidth=2,
                                    label=labels_parts[l])
                    )
                axR.legend(handles=proxy_lines, fontsize=22, 
                                                loc='lower left')
        
            axP.set_ylabel(r'median $P$ (%)', fontsize=30)
            axLum.set_ylabel(r'$L$ (erg/s)', fontsize=30)
            axR.set_ylabel(r'median $(r/r_{\rm t})$', fontsize=30)
            axP.set_ylim(0.5, 9)
            # axR.set_ylim(0.25, 1.1)
            axLum.set_ylim(1e36, 5e39)
            f_maxX = 1e18
            for ax in [axP, axLum, axR]:
                add_spectral_regions(ax, x_axis = 'wavelength', corr_fact = 1.22 if ax == axP else 1.6, fontsize = 26 if ax == axP else 18, text_band=True if np.logical_and(s==0, ax in [axP, axR]) else False)
                ax.tick_params(axis='both', which='major', length=10, width=1.5, labelsize=30)
                ax.tick_params(axis='both', which='minor', length=8, width=1, labelsize=30)
                if ax in [axP, axR]:
                    ax.set_xscale('log')
                else:
                    ax.loglog()
                ax.grid() 
                ax.set_xlim(f_edges[0], f_maxX)
                if s == 0:
                    top = ax.twiny() 
                    frequencies = np.logspace(np.log10(f_edges[0]), np.log10(f_maxX), 5)
                    wavelengths = prel.c_cgs * 1e8 / frequencies
                    top.set_xticks(wavelengths, [f"{x:.2f}" for x in wavelengths])
                    top.set_xlim(wavelengths.max(), wavelengths.min())
                    top.tick_params(axis='x', which='major', length=11, width=1.5, labelsize=30)
                    top.tick_params(axis='x', which='minor', length=8, width=1, labelsize=30)
                    top.set_xscale("log")
                    top.set_xlabel(r"$\lambda\;(\AA)$", fontsize=30) 
            # figL.suptitle(f't={time:.1f}' + r't$_{\rm fb}$', fontsize = 30, y = 0.95)
            figL.tight_layout()
            figL.savefig(f'{abspath}/Figs/3.paperPol/LumR_more.png', dpi=300, bbox_inches='tight')
    
           
            # figP.suptitle(f't={time:.1f}' + r' t$_{{\rm fb}}$', fontsize = 30, y = 0.99)
            figP.tight_layout()
            figP.savefig(f'{abspath}/Figs/3.paperPol/P_more.png', dpi=300, bbox_inches='tight')
                    
        
        
        
        
            
        


