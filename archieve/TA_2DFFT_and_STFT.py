# # Import
import numpy as np
import matplotlib.pyplot as plt
from hytools import (
    hy_basic as hyb,
    hy_FD as hyf,
    hy_configclass as hyconfig,
    hy_plot as hyp,
    hy_fit as hyfit
)
import pandas as pd
from TA_class import TA, load_SVD_t, even_time_interp, best_even_t_small_dt, remove_exp_bg_1D
from datetime import datetime
import os
from glob import glob as glob 
from scipy.interpolate import RegularGridInterpolator

# %% Paramsp
source = "svd"  # allows 'wl' and 'svd'.
source = source.lower()
wllim0 = 500
wllim1 = 800
svd_comps = np.array([0, 1, 2])   # which svd components to use if source is 'svd'. allows either an int or a numpy array, or 'all' to load all components.

tlim0 = -3    
tlim1 = 70       # Use None to skip.
t_even_mode = "long"     # mode to handle uneven time. Allow: "short" (cut to the section with smallest dt) 
                        # and "long" (interpolate to keep a reasonable data points)
t_interp_dt_mode = 'median'   # how to select dt when using interpolate mode. Allow 'median', 'max', and 'mean'          
trig_remove_bg = False
wl_of_interest = np.array([590, 650])    # only used in wl mode. Only fit the STFT at given wl. 

# FFT params
fft_plot_max_wn = 100    # max wn to plot to

# STFT params
stft_window_t = 6    # window length in time
stft_hop_t = 0.25 * stft_window_t         # hop length in time

# STFT fit params
fit_wl_sm_range = 10   # in nm. Set a very large value to do all wavelength averaged.
fit_svd_comp_of_interest = np.array([1])    # only used in svd mode. Only fit the STFT at given svd component.
fit_wn_guess = np.array([17, 28, 40, 75])   # NOTE: there is no argmax find and initial must be accurate.
fit_p0 = [1, 20, 0]    # initial guess for fitting parameters [A, tau, c]
fit_lb = [0, 0, 0]    # lower bound for fitting parameters
fit_hb = [np.inf, np.inf, np.inf]    # upper bound for fitting parameters
fit_end_buffer = 0     # number of STFT windows to skip at both ends.Should NOT be necessary since the window is strictly within the t.

params_read = hyconfig.code_section({
    "source": source,
    "svd_comps": svd_comps,
    "tlim0": tlim0,
    "tlim1": tlim1,
    "t_even_mode": t_even_mode,
    "t_interp_dt_mode": t_interp_dt_mode,
    "trig_remove_bg": trig_remove_bg
}, name = "params_read")

params_FFT = hyconfig.code_section({
    "fft_plot_max_wn": fft_plot_max_wn
}, name = "params_FFT")

params_STFT = hyconfig.code_section({
    "stft_window_t": stft_window_t,
    "stft_hop_t": stft_hop_t
}, name = "params_STFT")

params_STFT_fit = hyconfig.code_section({
    "fit_wn_guess": fit_wn_guess,
    "fit_p0": fit_p0,
    "fit_lb": fit_lb,
    "fit_hb": fit_hb,
    "fit_end_buffer": fit_end_buffer,
    "fit_wl_of_interest": wl_of_interest,
    "fit_wl_sm_range": fit_wl_sm_range,
    "fit_svd_comp_of_interest": fit_svd_comp_of_interest
}, name = "params_STFT_fit")

params_all = hyconfig.config_class([params_read, params_FFT, params_STFT, params_STFT_fit])

#%% Read
dir_in = hyb.GUI_qt_get_dir(remember=True, prompt="Select processed TA data directory")
f_in = glob(f"{dir_in}\\*_t_wl.csv")
dir_out = hyb.check_make_dir(f"{dir_in}\\FD", auto_rename=True)   # save to original directory
params_all.to_json(f"{dir_out}\\FD_configs.json")
date = datetime.now().strftime('%y%m%d')

# basics
print(f"Input directory: {dir_in}")
# dir_out = hyb.check_make_dir(dir_in + f'\\Frequency_domain_{date}', auto_rename=True)
# load data. They shouldbe aranged in t, data, xtraces (wavelength or svd comps) and names these 4 variables.
if source == "wl":
    f_in = f_in[0]
    fname = os.path.basename(f_in).split('.')[0]
    ta = TA.from_csv(f_in, fname, 't_wl')
    t = ta.t
    data = ta.data
    xtraces = ta.wl
    names = [f'#{i} - {wl:.1f} nm' for i, wl in enumerate(xtraces)]
    # cut by wl
    wli0_id = hyb.numpy_nearest(xtraces, wllim0, 'id')
    wli1_id = hyb.numpy_nearest(xtraces, wllim1, 'id')
    xtraces = xtraces[wli0_id: wli1_id]
    data = data[:, wli0_id: wli1_id]

elif source == "svd":
    t, data = load_SVD_t(dir_in, svd_comps)
    fname = 'svd'
    xtraces = np.arange(data.shape[1])
    names = [f'#{i} - SVD {comp}' for i, comp in enumerate(xtraces)]
n_traces = xtraces.size
# get the freq time
if tlim0 is not None:
    tid0 = hyb.numpy_nearest(t, tlim0, 'id')
    t = t[tid0:]
    data = data[tid0:, :]

if tlim1 is not None:
    tid1 = hyb.numpy_nearest(t, tlim1, 'id')
    t = t[:tid1]
    data = data[:tid1, :]
# check if t is evenly spaced
if t_even_mode in ["short"]:
    t_old = t
    t, data = best_even_t_small_dt(t, data)
elif t_even_mode in ["long"]:
    t_old = t
    t, data = even_time_interp(t, data, dt_method = t_interp_dt_mode)
if not np.array_equal(t, t_old):
    print(f"Time is not evenly spaced. Original time range: {t_old[0]:.2f} to {t_old[-1]:.2f} ps, n_points = {t_old.size}. Max dt = {np.max(np.diff(t_old)):.2f} ps, min dt = {np.min(np.diff(t_old)):.2f} ps.")
    print(f"After making time evenly spaced by {t_even_mode} mode, time range: {t[0]:.2f} to {t[-1]:.2f} ps, n_points = {t.size}. dt = {t[1] - t[0]:.2f} ps.")
dt = np.diff(t)
nt = t.size
# must make sure no nan
data[np.isnan(data)] = 0   
# remove bg
if trig_remove_bg:
    for i in range(xtraces.size):
        data[:, i], _ = remove_exp_bg_1D(t, data[:, i])
    print("Exponential background removed from all traces.")
# %% FFT
from matplotlib.ticker import AutoMinorLocator
fft_complex, fft_freqs = hyf.fft_2d(data, t)
# get normalized amp
fft_amp = np.abs(fft_complex)   # shape in [freq, trace]
# get wavenumber
fft_wn = fft_freqs * 33.3   # unit in cm-1
# get phase
fft_phase = np.angle(fft_complex)   # unit in radian
# wavelength_averaged amp
fft_wn_avg_amp = np.nanmean(fft_amp, axis=1)

# plot
xlabel = "Wavelength (nm)" if source == "wl" else "SVD Component"
fft_wn_plot_idx = hyb.numpy_nearest(fft_wn, fft_plot_max_wn, 'id')
fft_wn_plot = fft_wn[:fft_wn_plot_idx]
TRACE, WN = np.meshgrid(xtraces, fft_wn_plot[0:], indexing='ij')

fig_fft, axes_fft = plt.subplots(2,2, dpi=150, figsize = (8,8))
fig_fft.suptitle(f"{fname}\nTime_range = {np.min(t)}, {np.max(t)} ps")
axes_fft = axes_fft.flatten()
fft_img_amp = axes_fft[0].pcolormesh(TRACE, WN, fft_amp[0:fft_wn_plot_idx,:].T, shading='nearest')
hyp.colorbar_magic(fft_img_amp)
axes_fft[0].set_xlabel(xlabel)
axes_fft[0].set_ylabel("Wavenumber (cm-1)")
axes_fft[0].set_title("Amplitude map")
axes_fft[0].xaxis.set_minor_locator(AutoMinorLocator(5))

fft_img_phase = axes_fft[1].pcolormesh(TRACE, WN, fft_phase[0:fft_wn_plot_idx,:].T, shading='nearest', vmin = -np.pi, vmax = np.pi, cmap = 'twilight_shifted')
hyp.colorbar_magic(fft_img_phase)
axes_fft[1].set_xlabel(xlabel)
axes_fft[1].set_ylabel("Wavenumber (cm-1)")
axes_fft[1].set_title("Phase map")
axes_fft[1].xaxis.set_minor_locator(AutoMinorLocator(5))

if source == "wl":
    axes_fft[2].plot(fft_wn_plot, fft_wn_avg_amp[0:fft_wn_plot_idx], '-o')
    axes_fft[2].set_title("Averaged Amplitude")

else:
    axes_fft[2].plot(fft_wn_plot, fft_amp[0:fft_wn_plot_idx, 0], '-o')   # in svd mode, only plot the 0th component since other components are usually very noisy.
    axes_fft[2].set_title("SVD 0th Component Amplitude")

axes_fft[2].set_xlabel("Wavenumber (cm-1)")
axes_fft[2].set_ylabel("Average Amplitude")
axes_fft[2].xaxis.set_minor_locator(AutoMinorLocator(5))

# wl-of-interest
if source == "wl":
    for i in range(wl_of_interest.size):
        axes_fft[3].plot(fft_wn, fft_amp[:, hyb.numpy_nearest(xtraces, wl_of_interest[i], 'id')], label = f"{wl_of_interest[i]:.1f} nm", alpha = 0.75)
    axes_fft[3].set_xlabel("Wavenumber (cm-1)")
    axes_fft[3].set_ylabel("Amplitude")
    axes_fft[3].set_title("Wavelengths of Interest")
    axes_fft[3].legend()
else:
    for i in range(svd_comps.size):
        axes_fft[3].plot(fft_wn, fft_amp[:, i], label = f"SVD {svd_comps[i]}", alpha = 0.75)
    axes_fft[3].set_xlabel("Wavenumber (cm-1)")
    axes_fft[3].set_ylabel("Amplitude")
    axes_fft[3].set_title("SVD Components")
    axes_fft[3].legend()
plt.tight_layout()
# save figure
dir_FFT = hyb.check_make_dir(f"{dir_out}\\FD_FFT_data", auto_rename=False)
fig_fft.savefig(f"{dir_FFT}\\{fname}_FFT_amp_phase_map.png", dpi=300)

# export data
hyb.save_combined_matrix(fft_amp, fft_wn, xtraces, f"{dir_FFT}\\{fname}_FFT_amp_wn_wl.csv", delimiter=',')
# hyb.save_combined_matrix(fft_amp.T, xtraces, fft_wn, f"{dir_FFT}\\{fname}_FFT_amp_wl_wn.csv", delimiter=',')  # very rarely useful.

# hyb.save_combined_matrix(fft_phase, fft_wn, xtraces, f"{dir_FFT}\\{fname}_FFT_phase_wn_wl.csv", delimiter=',') # very rarely useful.
# hyb.save_combined_matrix(fft_phase.T, xtraces, fft_wn, f"{dir_FFT}\\{fname}_FFT_phase_wl_wn.csv", delimiter=',')

plt.close('all')
# %% STFT
# TODO: it is more reasonable to break 2D and 1D STFT; Only use 2D STFT for visualization, and 1D STFT for quantification.
print("Calculating STFT...")
stft_complex, stft_f, window_centers, act_t_win, w  = hyf.stft_2d_new(data, t, stft_window_t, stft_hop_t)
stft_amp = np.abs(stft_complex)         # indexing: [window, freq, wl]
stft_phase = np.angle(stft_complex)
stft_wn = stft_f * 33.4   # in cm-1
stft_n_windows = window_centers.size
# Visualize STFT results
dir_stft = hyb.check_make_dir(f"{dir_out}\\FD_STFT", auto_rename=False)
# get global yamx for plot #2 and #3 to make figures comparable. ymin can be 0 for all.
# p2, wl: vmax = avg_amps global max, = np.max(avg_amps)
# p3, wl: vmax = avg_amps at each wl-of-interest, = np.max(stft_amp_combined_of_all_wloi) for each wl_id
# p2, svd: vmax = np.max(stft_amp[:, :, 0]) .
# p3, svd: vmax = np.max(stft_amp_combined_of_all_svd#).
if source == "wl":
    avg_amps = np.mean(stft_amp, axis = 2)  # average over wl, shape in [window, freq]
    p2max = np.max(avg_amps)
    amp_oi = np.zeros((stft_n_windows, stft_wn.size, wl_of_interest.size))  # shape in [window, freq, wl-of-interest]
    for j in range(wl_of_interest.size):
        wl_id = hyb.numpy_nearest(xtraces, wl_of_interest[j], 'id')
        amp_oi[:, :, j] = stft_amp[:, :, wl_id]   # shape in [window, freq]
    p3max = np.max(amp_oi)  # global max for each wl-of-interest across all windows and freqs
elif source == "svd":
    p2max = np.max(stft_amp[:, :, 0])   # global max for the 0th component across all windows and freqs
    amp_oi = np.zeros((stft_n_windows, stft_wn.size, fit_svd_comp_of_interest.size))  # shape in [window, freq, svd-comp-of-interest]
    for j in range(fit_svd_comp_of_interest.size):
        comp_id = fit_svd_comp_of_interest[j]
        amp_oi[:, :, j] = stft_amp[:, :, comp_id]   # shape in [window, freq]
    p3max = np.max(amp_oi)  # global max for each svd-comp-of-interest across all windows and freqs
for i in range(stft_n_windows):
    stft_fig, stft_axes = plt.subplots(2,2, dpi=150, figsize = (10,8))
    stft_axes = stft_axes.flatten()
    WN, TRACE = np.meshgrid(stft_wn, xtraces, indexing='ij')
    # 2d map amp
    im_amp = stft_axes[0].pcolormesh(WN, TRACE, stft_amp[i, :, :], shading='nearest')
    stft_axes[0].set_title(f"STFT Amplitude Map\nWindow center = {window_centers[i]:.2f} ps, width = {act_t_win:.2e} ps")
    stft_axes[0].set_xlabel("Wavenumber (cm-1)")
    stft_axes[0].set_ylabel(xlabel)
    hyp.colorbar_magic(im_amp)
    # TD section. Plot wloi and svd-coi
    if source == "wl":
        for j in range(wl_of_interest.size):
            stft_axes[1].plot(t, data[:, hyb.numpy_nearest(xtraces, wl_of_interest[j], 'id')], label = f"{xlabel} = {wl_of_interest[j]:.1f} nm", alpha = 0.75)
        stft_axes[1].set_title("Traces of Wavelengths of Interest")

    elif source == "svd":
        for j in range(fit_svd_comp_of_interest.size):
            stft_axes[1].plot(t, data[:, fit_svd_comp_of_interest[j]], label = f"{xlabel} = SVD {fit_svd_comp_of_interest[j]}", alpha = 0.75)
        stft_axes[1].set_title("Traces of SVD Components of Interest")
    # add vline for the window range
    stft_axes[1].axvline(window_centers[i] - act_t_win/2, color = 'r', linestyle='--', alpha = 0.5)
    stft_axes[1].axvline(window_centers[i] + act_t_win/2, color = 'r', linestyle='--', alpha = 0.5)
    stft_axes[1].set_xlabel("Time (ps)")
    stft_axes[1].set_ylabel("Intensity (a.u.)")
    stft_axes[1].legend()
    
    # wl/svd averaged plot
    if source == "wl":
        wl_avg_amps = np.mean(stft_amp[i, :, :], axis = 1)   # average over wl, shape in [window] 
        stft_axes[2].plot(stft_wn, wl_avg_amps, label = "Wavelength-averaged STFT Amplitude")
        stft_axes[2].scatter(stft_wn, wl_avg_amps, alpha = 0.75, c = 'k')
        stft_axes[2].set_title(f"Wavelength-averaged STFT Amplitude\nWindow center = {window_centers[i]:.2f} ps, width = {act_t_win:.2e} ps")
    # 0th component for svd mode
    elif source == "svd":
        stft_axes[2].plot(stft_wn,  stft_amp[i, :, 0], label = f"SVD 0th component")
        stft_axes[2].scatter(stft_wn,  stft_amp[i, :, 0], alpha = 0.75, c = 'k')
        stft_axes[2].set_title(f"0th Component STFT Amplitude\nWindow center = {window_centers[i]:.2f} ps, width = {act_t_win:.2e} ps")
    fft_scaled = fft_wn_avg_amp if source == "wl" else fft_amp[:, 0]
    fft_scaled = fft_scaled / np.max(fft_scaled) * p2max   # scale the FFT curve to make it comparable to the STFT curves.
    stft_axes[2].plot(fft_wn, fft_scaled, '-', color = 'k', label = "FFT", alpha = 0.5)
    stft_axes[2].set_ylim(-p2max * 0.1, p2max * 1.1)   # set global y limit for wl-of-interest plot to make different windows comparable.
    stft_axes[2].set_xlabel("Wavenumber (cm-1)")
    stft_axes[2].set_ylabel("Amplitude")
    stft_axes[2].legend()

    # all wl/svd comps
    if source == "wl":
        for j in range(wl_of_interest.size):
            stft_axes[3].plot(stft_wn, stft_amp[i, :, hyb.numpy_nearest(xtraces, wl_of_interest[j], 'id')], label = f"{wl_of_interest[j]:.1f} nm", alpha = 0.75)
        stft_axes[3].set_xlabel("Wavenumber (cm-1)")
        stft_axes[3].set_ylabel("Amplitude")
        stft_axes[3].set_title("Wavelengths of Interest")
        stft_axes[3].legend()
    else:
        for j in range(fit_svd_comp_of_interest.size):
            stft_axes[3].plot(stft_wn, stft_amp[i, :, fit_svd_comp_of_interest[j]], label = f"SVD {fit_svd_comp_of_interest[j]}", alpha = 0.75)
        stft_axes[3].set_xlabel("Wavenumber (cm-1)")
        stft_axes[3].set_ylabel("Amplitude")
        stft_axes[3].set_title("SVD Components")
        stft_axes[3].legend()
    stft_axes[3].set_ylim(-p3max * 0.1, p3max * 1.1)   # set global y limit for svd-of-interest plot to make different windows comparable.
    stft_axes[3].set_xlabel("Wavenumber (cm-1)")
    stft_axes[3].set_ylabel("Amplitude")


    plt.tight_layout()
    stft_fig.savefig(f"{dir_stft}\\#{i:02d}_{fname}_STFT_{window_centers[i]:.2f} ps.png", dpi=300)
    plt.close(stft_fig)

# save txt
dir_stft_txt = hyb.check_make_dir(f"{dir_out}\\FD_STFT_txt", auto_rename=False)
for i in range(stft_n_windows):
    hyb.save_combined_matrix(stft_amp[i, :, :], stft_wn, xtraces, f"{dir_stft_txt}\\#{i:02d}_{fname}_STFT_amp_wn_wl_t{window_centers[i]:.2f}.csv", delimiter=',')
    # hyb.save_combined_matrix(stft_phase[i, :, :], stft_wn, xtraces, f"{dir_stft_txt}\\#{i:02d}_{fname}_STFT_phase_wn_wl.csv", delimiter=',')

print("STFT calculation and visualization completed.")
#%% STFT fit
# initialize 
n_fit_wns = fit_wn_guess.size
FIT_N_PARAMS = 3    # hard coded for now

if source == "wl":
    n_fit_traces = wl_of_interest.size
    fit_amps = np.zeros((window_centers.size, stft_wn.size, n_fit_traces))
    for i, wl in enumerate(wl_of_interest):
        wl_id = hyb.numpy_nearest(xtraces, wl, 'id')
        wl_sm_id0 = np.max([hyb.numpy_nearest(xtraces, wl - fit_wl_sm_range/2, 'id'), 0])   # in case the sm range goes beyond the data range
        wl_sm_id1 = np.min([hyb.numpy_nearest(xtraces, wl + fit_wl_sm_range/2, 'id'), xtraces.size])   # in case the sm range goes beyond the data range
        fit_amps[:, :, i] = np.mean(stft_amp[:, :, wl_sm_id0: wl_sm_id1], axis=2)     # index in [window, wn]
# in svd mode, take the component of interest
elif source == "svd":
    n_fit_traces = fit_svd_comp_of_interest.size
    fit_amps = np.zeros((window_centers.size, stft_wn.size, n_fit_traces))
    for i, comp in enumerate(fit_svd_comp_of_interest):
        fit_amps[:, :, i] = stft_amp[:, :, fit_svd_comp_of_interest[i]]

# make name for fit output
if source == "wl":
    name_suffix = [f"{wl:.1f}nm" for wl in wl_of_interest]
elif source == "svd":
    name_suffix = [f"svd#{comp}" for comp in fit_svd_comp_of_interest]
# loop through each trace_to_fit
for i in range(n_fit_traces):
    # grab data for fitting. Shape in [window, n_fit_wns]
    wn_idx = np.zeros(n_fit_wns, dtype=int)
    act_wn_fit = np.zeros(n_fit_wns, dtype=float)
    for j in range(n_fit_wns):
        wn_idx[j] = hyb.numpy_nearest(stft_wn, fit_wn_guess[j], 'id')
        act_wn_fit[j] = stft_wn[wn_idx[j]]
    
    y_original = fit_amps[:, wn_idx, i]    # in shape [window, n_fit_wns]
    y_fitted = np.zeros_like(y_original)
    dir_stft_fit = hyb.check_make_dir(f"{dir_out}\\FD_STFT_fit#{i}_{name_suffix[i]}", auto_rename=False)
    # loop through each wn.
    for j in range(n_fit_wns):
        # get actual wn center
        # get t-y
        t_fit = window_centers[fit_end_buffer : len(y_fitted)-fit_end_buffer]
        y_fit = y_original[fit_end_buffer : len(y_fitted)-fit_end_buffer, j] * 1e9    # HACK: scale up to avoid underflow.
        # make fitter
        fitter = hyfit.fitter_1D(f'wn {act_wn_fit[j]:.1f} cm-1', hyfit.func_class_exp, t_fit, y_fit, p0 = fit_p0, lb = fit_lb, hb = fit_hb)
        fitter.fit()
        y_fitted[fit_end_buffer : len(y_fitted)-fit_end_buffer, j] = fitter.y_fit / 1e9 # scale back
        # make figure
        fig_fit, ax_fit = plt.subplots(dpi=150, figsize=(6,4))
        ax_fit.plot(window_centers, y_original[:, j], 'ko', label = "Original")
        ax_fit.plot(fitter.x, y_fitted[fit_end_buffer : len(y_fitted)-fit_end_buffer, j], 'r-', linewidth=4, label = "fitted", alpha = 0.5)
        ax_fit.set_xlabel("Time (ps)")
        ax_fit.set_ylabel("Amplitude (a.u.)")
        ax_fit.set_title(f"STFT Fit for WN = {act_wn_fit[j]:.1f} cm-1\nTime_constant = {fitter.params['value'].iloc[1]:.3f} ps")
        ax_fit.legend()
        fig_fit.tight_layout()
        fig_fit.savefig(f"{dir_stft_fit}\\#{j:02d}_{fname}_STFT_fit_wn{act_wn_fit[j]:.1f}cm-1.png", dpi=150)
        plt.close(fig_fit)
        # save txt
        fitter.save_params(f"{dir_stft_fit}\\#{j:02d}_{fname}_STFT_fit_wn{act_wn_fit[j]:.1f}cm-1_params.csv")
        # save data
        fitter.save_data(f"{dir_stft_fit}\\#{j:02d}_{fname}_STFT_fit_wn{act_wn_fit[j]:.1f}cm-1_data.csv")
print("STFT fit completed.")
# %%
# print(window)


