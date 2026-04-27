'''
Made by HY on 2026-02-19
This code perform 1D continuous wavelet transform (CWT) on given 2D time domain TA data.
for now it will analyze wavelength-by-wavelength. But it is also possible to analyze the SVD result.
TODO:
    1. add option to analyze SVD result
'''

#%% import
import numpy as np
import pywt
from matplotlib import pyplot as plt
import matplotlib
from hytools import (
    hy_basic as hyb,
    hy_fit as hyf,
    hy_configclass as hyconfig
)
from glob import glob 
from TA_class import TA, best_even_t_small_dt, even_time_interp, remove_exp_bg_1D
#%% defs
def find_first_t_even_lim(t: np.ndarray, tolerance: float=0.01) -> int:
    '''
    Find the shortest evenly spaced section in time array t.
    Arguments:
    - t: 1D numpy array of time points
    - tolerance: float, allowable relative difference to consider spacing equal (e.g., 0.01 for 1%)
    Returns:
    - idx: int, length of the shortest evenly spaced section
    '''
    dt = np.diff(t)
    mask = np.abs(dt - dt[0]) <= tolerance * np.abs(dt[0])
    if np.all(mask):
        return t.size
    idx = np.argmin(mask)
    return idx

#%% params
# data params
source = 'wl'   # source of the time trace to analyze. Allow 'wl' for wavelength-specific analysis and 'svd' for SVD component analysis. 
wls = np.array([585, 650])      # wavelengths to analyze. Should be a numpy array. Will be ignored if source is 'svd'.
svd_comp = np.array([0], dtype=int)      # SVD components to analyze. Should be a numpy array. Will be ignored if source is 'wl'.
t_even_mode = 'long'    # mode to handle uneven time. Allow: "short" (cut to the section with smallest dt) and "long" (interpolate to keep a reasonable data points)
guess_wns = np.array([17, 30, 43, 73])  # guess wavenumbers of the oscillations to analyze, in cm^-1. Local maxima will be searched. Should be a numpy array.
tlim0 = 3         # lower bound of time for wavelet analysis
tlim1 = 70          # upper bound of time for wavelet analysis. Will still check if time is evenly spaced and will cut
wl_sm_window = 10    # window size for smoothing, unit in nm. None to skip.
trig_remove_bg = False     # whether to remove exponential background before CWT. Because of the high noise level, it is probably better to remove bg before CWT.
# CWT params
##### wavelet selection is the MOST important params here. Be VERY cautious #####
wavelet = 'cmor1.0-1.0'  # wavelet to use for CWT. Currently only support cmor. 
# For a cmorB-C wavelet, larger B: better freq reso, worse time reso. Larger C: better freq reso, wose time reso. C should be >= 0.75. B should be ~1.0
#####
freq_avoid_DC_factor = 1    # factor to avoid DC. 1 means the lowest frequency must be at least 1 nyquist frequency higher than DC.
n_scales = 128  # number of frequency to analyze. Should be large enough to have a good COI fit.
trig_filter_COI = True   # avoid data within COI when doing fitting
# fitting params
peak_find_range_wn = 3      # wavenumber range in cm^-1 to search for local max around the guess wavenumber. This is somewhat arbitrary but should be larger than the expected linewidth of the oscillation.
trig_fit_fix_bg0 = False     # whether to fix the bg to 0. Because of the high noise level, it is probably better to NOT fix the bg to 0.
params = hyconfig.code_section({
    'source': source,
    'wls': wls,
    'svd_comp': svd_comp,
    'guess_wns': guess_wns,
    'tlim0': tlim0,
    'tlim1': tlim1,
    't_even_mode': t_even_mode,
    'wavelet': wavelet,
    'freq_avoid_DC_factor': freq_avoid_DC_factor,
    'wl_sm_window': wl_sm_window,
    'trig_remove_bg': trig_remove_bg,
    'n_scales': n_scales,
    "trig_filter_COI": trig_filter_COI,
    "peak_find_range_wn": peak_find_range_wn,
    "trig_fit_fix_bg0": trig_fit_fix_bg0
})
cfg = hyconfig.config_class([params])
#%% load data
dir_in = hyb.GUI_qt_get_dir(prompt='Select directory containing processed TA data in WL mode, or the SVD folder in SVD mode.', remember= True)
# dir_in = r'F:/Git/TA_analysis/test_data/08-MMBA-ex2-3_5um-v1_260219'    # debug only
# put data in t, data, n_traces.
if source in ['wl', 'WL']:
    f_in = glob(dir_in + '/*_t_wl.csv')
elif source in ['svd', 'SVD']:
    f_in = glob(dir_in + '/SVD_t.csv')
if len(f_in) == 0:
    raise FileNotFoundError('No processed TA data found in the selected directory.')
elif len(f_in) > 1:
    print(f'Warning: Multiple processed TA data files found. Using the first one: {f_in[0]}')
f_in = f_in[0]  
dir_out = hyb.check_make_dir(dir_in + '/CWT', auto_rename=True)
cfg.to_json(dir_out + '/CWT_params.json')
if source in ['wl', 'WL']:
    n_traces = len(wls)
    ta = TA.from_csv(f_in, 'input', 't_wl')
    t = ta.t
    data = ta.data
    # find wavelength
    id_wls = hyb.numpy_nearest(ta.wl, wls, 'id')
    data = data[:, id_wls]   # cut data to the selected wavelengths. Now data is in [t, wl] shape.
elif source in ['svd', 'SVD']:
    n_traces = len(svd_comp)
    data = np.loadtxt(f_in, delimiter=',', dtype = 'float', skiprows=2)     # 0 row is title. 1-row is component #
    t = data[:, 0]
    data = data[:, svd_comp+1]   # cut data to the selected SVD components. Now data is in [t, component] shape.
# cut by time
tid0 = np.argmin(np.abs(t - tlim0))
tid1 = np.argmin(np.abs(t - tlim1))
t = t[tid0: tid1]
data = data[tid0:tid1, :]
# evenly space
if t_even_mode in ["short"]:
    t_old = t
    t, data = best_even_t_small_dt(t, data)
elif t_even_mode in ["long"]:
    t_old = t
    t, data = even_time_interp(t, data, dt_method = 'median')
if not np.array_equal(t, t_old):
    print(f"Time is not evenly spaced. Original time range: {t_old[0]:.2f} to {t_old[-1]:.2f} ps, n_points = {t_old.size}. Max dt = {np.max(np.diff(t_old)):.2f} ps, min dt = {np.min(np.diff(t_old)):.2f} ps.")
    print(f"After making time evenly spaced by interpolation, time range: {t[0]:.2f} to {t[-1]:.2f} ps, n_points = {t.size}. dt = {t[1] - t[0]:.2f} ps.")
else:
    print("Time is already evenly spaced. No need to interpolate.")
# remove bg
if trig_remove_bg:
    for i in range(n_traces):
        data[:, i], bg = remove_exp_bg_1D(t, data[:, i])
    print("Exponential background removed from all traces.")

# plot preview t for debug purpose
fig, ax = plt.subplots()
ax.plot(t, data)
ax.set_xlabel('Time (ps)')
ax.set_ylabel('Signal')
ax.set_title('Preview of TA data')
fig.tight_layout()
fig.savefig(f'{dir_out}/CWT_data_preview.png')
plt.close('all')

dt = np.median(np.diff(t))
print(f"Time cut to {t[0]:.2f} - {t[-1]:.2f} ps with {t.size} points, dt = {(t[1]-t[0]):.3f} ps.")
# convenience processing
n_t = t.size
n_wnpeak = guess_wns.size
if source in ['wl', 'WL']:
    names = [f"#{i} - WL_{wls[i]:.1f}nm" for i in range(n_traces)]
    suffix = [f"_{wls[i]:.1f}nm" for i in range(n_traces)]
elif source in ['svd', 'SVD']:
    names = [f"#{i} - SVD_comp_{svd_comp[i]}" for i in range(n_traces)]
    suffix = [f"_SVD_#{svd_comp[i]}" for i in range(n_traces)]
#%% CWT
# make scales
fNq = 0.5 / dt  # Nyquist frequency, upper bound
fft_freqs = np.fft.fftfreq(n_t, d=dt)
d_fft_freq = fft_freqs[1] - fft_freqs[0]
f_lowerbound = freq_avoid_DC_factor * d_fft_freq

if np.max(guess_wns) / 33.33 > fNq:
    raise ValueError(f'Max guess wavenumber {np.max(guess_wns)} cm^-1 exceeds Nyquist frequency {fNq} Hz.')
if np.min(guess_wns) / 33.33 < f_lowerbound:
    raise ValueError(f'Min guess wavenumber {np.min(guess_wns)} cm^-1 is below the lower bound {f_lowerbound} Hz set by DC buffer.')
max_wn = np.min([np.max(guess_wns)*1.5, fNq*33.33])
min_wn = np.max([np.min(guess_wns)*0.5, f_lowerbound*33.33])
min_freq, max_freq = min_wn / 33.33, max_wn / 33.33  # convert wavenumber in cm^-1 to frequency in THz (1 cm^-1 = 33.3 GHz)
print(f"Target wavenumber range: {min_wn:.1f} - {max_wn:.1f} cm^-1, corresponding to frequency range: {min_freq:.3f} - {max_freq:.3f} THz.")
scales = pywt.frequency2scale(wavelet, np.linspace(min_freq, max_freq, n_scales)*dt) # for cmor wavelets, the normalized frequency 1 = 1/sampling_period.

# NOTE: don't do padding, it makes the result actually worse.
# make data container
coeffs = np.zeros((n_traces, n_scales, n_t), dtype=complex)  # in [WL, freq, time] indexing.
power = np.zeros((n_traces, n_scales, n_t))  
amp = np.zeros((n_traces, n_scales, n_t))
tavg_power = np.zeros((n_traces, n_scales))  

# do CWT
for i in range(n_traces):
    coeffs[i,:,:], freqs = pywt.cwt(data[:, i], scales, wavelet, dt)   # freqs should be identical for all wavelengths.
    power[i,:,:] = np.abs(coeffs[i,:,:])**2
    tavg_power[i,:] = np.sum(power[i,:,:], axis=1) / n_t  # average power over time for each scale. This is equivalent to the FFT amplitude at that frequency
    amp[i,:,:] = np.abs(coeffs[i,:,:])
wns = freqs * 33.33  # convert freq in THz back to wavenumber in cm^-1 for plotting

# add a pulse CWT to estimate COI
pulse = np.zeros_like(t)
pulse[0] = 1
pulse[-1] = 1
coeffs_pulse, _ = pywt.cwt(pulse, scales, wavelet, dt)
# estimate COI by pulse decay to 1/e
coi_time_offset = np.zeros(len(freqs))
out_of_coi_mask = np.zeros((len(freqs), len(t)), dtype=bool) 
for i, s in enumerate(scales):
    # Analyze only the first half of the pulse response to find the decay from the left edge
    half_idx = len(t) // 2
    pulse_cwt_half = np.abs(coeffs_pulse[i, :half_idx])
    
    max_val = pulse_cwt_half[0] # The peak is at the boundary (t=0)
    threshold = max_val / np.exp(1)
    
    # Find the last index where the amplitude is still above 1/e
    # This distance from the edge is the COI 'radius' at this scale
    above_threshold = np.where(pulse_cwt_half >= threshold)[0]
    
    if len(above_threshold) > 0:
        idx_limit = above_threshold[-1]
        coi_time_offset[i] = t[idx_limit]
    else:
        coi_time_offset[i] = 0
    left_bound = t.min() + coi_time_offset[i]
    right_bound = t.max() - coi_time_offset[i]
    out_of_coi_mask[i, :] = (t >= left_bound) & (t <= right_bound)

coeffs_legit = coeffs.copy()
coeffs_legit[:, ~out_of_coi_mask] = 0  # set coeffs within COI to 0 for later fitting. This is a bit of a hack but should work.
amp_legit = np.abs(coeffs_legit)
tavg_power_legit = np.sum(np.abs(coeffs_legit)**2, axis=2) / n_t  # average power over time.

# find peaks at guess wavenumber.
wn_reso = np.median(np.diff(wns))  # wavenumber resolution in cm^-1
peak_find_range_idx = peak_find_range_wn // wn_reso  # currently allow to search with in 3 cm-1.
peak_id = np.zeros((n_traces, n_wnpeak), dtype=int)  # preallocate for peak indices

for i in range(n_traces):
    # peak in wn dimension
    for j, _wn in enumerate(guess_wns):
        guess_pid = np.argmin(np.abs(wns - guess_wns[j]))
        peak_search_id0 = int(max(0, guess_pid - peak_find_range_idx))
        peak_search_id1 = int(min(guess_pid + peak_find_range_idx + 1, tavg_power.shape[1]))
        peak_id[i, j] = np.argmax(tavg_power_legit[i, peak_search_id0:peak_search_id1]) + peak_search_id0
wn_peak_ids = np.round(np.mean(peak_id, axis=0)).astype(int)  # median peak id across wavelengths for each guess wavenumber
wn_peaks_real = wns[wn_peak_ids]  # real wavenumber of the peaks
print(f'Identified peak wavenumbers: {wn_peaks_real} cm^-1, corresponding to frequencies: {wn_peaks_real/33.33} THz.')

#%% plot
for i in range(n_traces):
    # draw amplitude plot
    T, F = np.meshgrid(t, wns)  # convert freq in THz back to wavenumber in cm^-1 for plotting
    plt.figure(figsize=(10, 6))
    plt.contourf(T, F, amp[i,:,:], levels=500, cmap='viridis')
    for j in range(n_wnpeak):
        plt.axhline(wn_peaks_real[j], color=matplotlib.colormaps['tab10'].colors[j], linestyle='--', label=names[i])
    # plot COI boundary
    coi_left_bound = t.min() + coi_time_offset
    coi_right_bound = t.max() - coi_time_offset
    plt.plot(coi_left_bound, wns, color='w', linestyle='--', label='COI boundary', alpha = 0.5)
    plt.plot(coi_right_bound, wns, color='w', linestyle='--', alpha = 0.5)
    plt.xlabel('Time (s)')
    plt.ylabel('Wavenumber (cm$^{-1}$)')
    plt.title(names[i])
    plt.colorbar(label='Amplitude')
    plt.savefig(f'{dir_out}/{names[i]}_CWT_amplitude.png')
    plt.close('all')
    # draw average power plot
    plt.figure(figsize=(6, 4))
    plt.plot(wns, tavg_power_legit[i,:])
    for j in range(n_wnpeak):
        plt.axvline(wn_peaks_real[j], color=matplotlib.colormaps['tab10'].colors[j], linestyle='--', label=f'{names[i]}')
    plt.xlabel('Wavenumber (cm$^{-1}$)')
    plt.ylabel('Average Power')
    plt.title(names[i])
    plt.savefig(f'{dir_out}/{names[i]}_CWT_time_averaged_power.png')
    plt.close('all')
#%% fit
dir_fit = hyb.check_make_dir(dir_out + '/fit', auto_rename=False)
p0_guess = np.array([np.max(amp)*1e9, 10, 0])  # HACK: a 1e9 factor is used to scale the result.
params = np.zeros((n_wnpeak, 3))  # preallocate for fitting parameters. Columns are [A, tau, c]
stds = np.zeros((n_wnpeak, 3))  # preallocate for fitting parameter stds
for i in range(n_wnpeak):
    # get data to fit
    y_orig = np.mean(amp[:, wn_peak_ids[i], :], axis=0)*1e9  # average amplitude across wavelengths at the peak wavenumber. Scale to prevent amp underflow.
    # cut to within COI if trig_filter_COI is True
    if trig_filter_COI:
        COI_SM_RANGE = 1    # smooth the COI boundary within 1 cm-1  window.
        coi_sm_idx = int(COI_SM_RANGE // wn_reso)
        coi_sm_id0 = np.max([0, wn_peak_ids[i] - coi_sm_idx])
        coi_sm_id1 = np.min([wns.size, wn_peak_ids[i] + coi_sm_idx + 1])
        coi_dt = np.mean(coi_time_offset[coi_sm_id0:coi_sm_id1])  # average COI time offset within the smoothed window
        coi_left_bound_id = np.argmin(np.abs(t - (t.min() + coi_dt)))
        coi_right_bound_id = np.argmin(np.abs(t - (t.max() - coi_dt)))
        y_cut = y_orig[coi_left_bound_id:coi_right_bound_id]
        t_cut = t[coi_left_bound_id:coi_right_bound_id]
    else:
        y_cut = y_orig
        t_cut = t
    # make fitter
    if trig_fit_fix_bg0 == True:
        fitter = hyf.fitter_1D(f'wn#{i}', hyf.func_class_exp, t_cut, y_cut, p0 = p0_guess, lb = [0, 0, -1e-5], hb = [np.inf, np.inf, 1e-5])     # the 1e-5 bg is an episilon to set to 0.
    else:
        fitter = hyf.fitter_1D(f'wn#{i}', hyf.func_class_exp, t_cut, y_cut, p0 = p0_guess, lb = [0, 0, 0], hb = [np.inf, np.inf, np.inf])     
    fitter.fit()

    # save result
    y_fit = fitter.y_fit
    params[i, :] = fitter.params['value']
    stds[i, :] = fitter.params['std']
    # HACK: revert the 1e9 hack
    y_fit = y_fit / 1e9
    y_orig = y_orig / 1e9
    params[i, 0] = params[i, 0] / 1e9
    stds[i, 0] = stds[i, 0] / 1e9
    params[i, 2] = params[i, 2] / 1e9
    stds[i, 2] = stds[i, 2] / 1e9
    # plot fitting result
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(t_cut, y_fit, 'r-', linewidth = 4, alpha = 0.5, label='Fit')
    ax.plot(t, y_orig, 'k-', label='Data')
    ax.axvline(t[coi_left_bound_id], color='b', linestyle='--', alpha=0.5, label='COI boundary')
    ax.axvline(t[coi_right_bound_id], color='b', linestyle='--', alpha=0.5)
    ax.set_title(f'Fitting CWT Power at {wn_peaks_real[i]:.1f} cm^-1\ntau = {params[i, 1]:.2f} ± {stds[i, 1]:.2f} ps')
    ax.set_xlabel('Time (s)')   
    ax.set_ylabel('Power')
    ax.legend()
    fig.savefig(f'{dir_fit}/#{i}_fitting_plot{wn_peaks_real[i]:.1f}cm-1.png')
    plt.close('all')
    # save fitting result
    fitter.save_params(f'{dir_fit}/#{i}_fitting_params_{wn_peaks_real[i]:.1f}cm-1.csv')
# plot params
fig, axes = plt.subplots(1,3, figsize=(15, 4))
param_names = ['A', 'τ', 'c']
for j in range(3):
    axes[j].errorbar(wn_peaks_real, params[:, j], yerr=stds[:, j], fmt='o-')
    axes[j].set_xlabel('Wavenumber (cm$^{-1}$)')
    axes[j].set_title(f'Fitted {param_names[j]} vs Wavenumber')
plt.tight_layout()
fig.savefig(f'{dir_fit}/#fitting_params.png')
plt.close('all')

#%% save text result
dir_txt = hyb.check_make_dir(dir_out + '/txt', auto_rename=False)
# save coeff, power, amp, and time-averaged power as .csv
for i in range(n_traces):
    # hyb.save_combined_matrix(coeffs[i,:,:], freqs, t, f'{dir_txt}/#{i}_CWT_coeffs_{wls[i]}nm.csv', delimiter = ',')
    # cant use save_combined_matrix because doesn't support complex number.
    combined_coeffs_mat = np.zeros((coeffs[i,:,:].shape[0] + 1, coeffs[i,:,:].shape[1] + 1), dtype=np.complex128)
    combined_coeffs_mat[1:, 1:] = coeffs[i,:,:]           # Place the data matrix
    combined_coeffs_mat[1:, 0] = wns              # Place xx as the first row (excluding first cell)
    combined_coeffs_mat[0, 1:] = t              # Place xy as the first column (excluding first cell)
    combined_coeffs_mat[0, 0] = 0           # Placeholder for top-left corner (optional)
    np.savetxt(f'{dir_txt}/#{i}_CWT_coeffs_{wls[i]}nm.csv', combined_coeffs_mat,  delimiter=',')
    hyb.save_combined_matrix(power[i,:,:], wns, t, f'{dir_txt}/#{i}_CWT_power_{wls[i]}nm.csv', delimiter = ',')
    hyb.save_combined_matrix(amp[i,:,:], wns, t, f'{dir_txt}/#{i}_CWT_amp_{wls[i]}nm.csv', delimiter = ',')
    tavg_out = np.column_stack((wns, tavg_power[i,:]))
    np.savetxt(f'{dir_txt}/#{i}_CWT_tavg_power_{wls[i]}nm.csv', tavg_out, delimiter = ',')
# save COI
pass
# save fitting results
pass
#%% end
print("Job done.")