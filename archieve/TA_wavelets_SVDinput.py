'''
Made by HY on 2026-02-19
This code perform 1D continuous wavelet transform (CWT) on given 2D time domain TA data.
Use SVD amp as input
Expected file structure:
row1 is left as comment
row2 is # of SVD components, 1st element being header, the rest start from 0 to ~10 (depending on the number of SVD components)
col1 is time, with time0 already corrected.
The rest of matrix is SVD amplitude of given component at given time, in [t, component] indexing.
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
from TA_class import TA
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
target_component = 0  # which SVD component to analyze. 0 is the largest component, usually most signficant.
guess_wns = np.array([25.8, 36.5, 50.1])  # guess wavenumbers of the oscillations to analyze, in cm^-1. Local maxima will be searched. Should be a numpy array.
tlim0 = 0.3         # lower bound of time for wavelet analysis
tlim1 = 20          # upper bound of time for wavelet analysis. Will still check if time is evenly spaced and will cut
wl_sm_window = 8    # window size for smoothing, unit in nm. None to skip.

##### wavelet selection is the MOST important params here. Be VERY cautious #####
wavelet = 'cmor1.75-1.5'  # wavelet to use for CWT. Currently only support cmor. 
# For a cmorB-C wavelet, larger B: better freq reso, worse time reso. Larger C: better freq reso, wose time reso. C should be >= 0.75
#####

n_scales = 32  # number of frequency to analyze. Most of our data doesn't need that many.
fit_DC_buffer_n = 2     # arbitary. Buffer 3 data point to avoid DC component

params = hyconfig.code_section({
    'target_component': target_component,
    'guess_wns': guess_wns,
    'tlim0': tlim0,
    'tlim1': tlim1,
    'wavelet': wavelet,
    'fit_DC_buffer_n': fit_DC_buffer_n,
    'n_scales': n_scales,
    'wl_sm_window': wl_sm_window
})
cfg = hyconfig.config_class([params])
#%% load data
f_in, dir_in = hyb.GUI_qt_get_file("Select SVD time data (CSV) for CWT analysis", remember=True, return_dir=True)
f_in = f_in[0]  
dir_out = hyb.check_make_dir(dir_in + '/CWT', auto_rename=False)
cfg.to_json(dir_out + '/CWT_params.json')

with open(f_in, 'r') as f:
    data_in = np.loadtxt(f, delimiter=',', skiprows=1)  # skip header
t = data_in[1:, 0]  # time in first column
component = data_in[0, 1:]
data = data_in[1:, 1:]  # SVD amplitude in the rest of the matrix
# get the freq time
tid0 = hyb.numpy_nearest(t, tlim0, 'id')
tid1 = hyb.numpy_nearest(t, tlim1, 'id')
t = t[tid0: tid1]
data = data[tid0:tid1, int(target_component)]
# check time evenly spaced
tid_even = find_first_t_even_lim(t, 0.1)
print(f'Found {tid_even} evenly spaced time points out of {t.size} total points. Using the first {tid_even} points for wavelet analysis.')
t = t[:tid_even]
data = data[:tid_even]
n_t = t.size
dt = np.diff(t).mean()  # sampling period
#%% CWL
# make scales
fNq = 0.5 / dt  # Nyquist frequency, upper bound
fft_freqs = np.fft.fftfreq(n_t, d=dt)
d_fft_freq = fft_freqs[1] - fft_freqs[0]
f_lowerbound = fit_DC_buffer_n * d_fft_freq
# calculate frequency range
if np.max(guess_wns) / 33.33 > fNq:
    raise ValueError(f'Max guess wavenumber {np.max(guess_wns)} cm^-1 exceeds Nyquist frequency {fNq} Hz.')
if np.min(guess_wns) / 33.33 < f_lowerbound:
    raise ValueError(f'Min guess wavenumber {np.min(guess_wns)} cm^-1 is below the lower bound {f_lowerbound} Hz set by DC buffer.')
max_wn = np.min([np.max(guess_wns)*1.5, fNq*33.33])
min_wn = np.max([np.min(guess_wns)*0.5, f_lowerbound*33.33])
min_freq, max_freq = min_wn / 33.33, max_wn / 33.33  # convert wavenumber in cm^-1 to frequency in THz (1 cm^-1 = 33.3 GHz)
print(f"Target wavenumber range: {min_wn:.1f} - {max_wn:.1f} cm^-1, corresponding to frequency range: {min_freq:.3f} - {max_freq:.3f} THz.")
scales = pywt.frequency2scale(wavelet, np.linspace(min_freq, max_freq, n_scales)*dt) # for cmor wavelets, the normalized frequency 1 = 1/sampling_period.
# Note padding make result actually worse.
# make data container
coeffs = np.zeros((n_scales, n_t), dtype=complex)  # in [freq, time] indexing.
power = np.zeros((n_scales, n_t))  
amp = np.zeros((n_scales, n_t))
tavg_power = np.zeros((n_scales))  
# CWT
coeffs, freqs = pywt.cwt(data, scales, wavelet, dt)   # freqs should be identical for all wavelengths.
power = np.abs(coeffs)**2
tavg_power = np.sum(power, axis=1) / n_t  # average power over time for each scale. This is equivalent to the FFT amplitude at that frequency
amp = np.abs(coeffs)
wns = freqs * 33.33  # convert freq in THz back to wavenumber in cm^-1 for plotting

# find peaks at guess wavenumber.
peak_find_range = 3 # wavenumber range in cm^-1 to search for local max around the guess wavenumber. This is somewhat arbitrary but should be larger than the expected linewidth of the oscillation.
n_wnpeak = guess_wns.size
peak_id = np.zeros((n_wnpeak), dtype=int)  # preallocate for peak indices
for j, _wn in enumerate(guess_wns):
    guess_pid = np.argmin(np.abs(wns - _wn))
    peak_search_id0 = max(0, guess_pid - peak_find_range)
    peak_search_id1 = min(guess_pid + peak_find_range + 1, tavg_power.size)
    peak_id[j] = np.argmax(tavg_power[peak_search_id0:peak_search_id1]) + peak_search_id0
wn_peaks_real = wns[peak_id]  # real wavenumber of the peaks
print(f'Identified peak wavenumbers: {wn_peaks_real} cm^-1, corresponding to frequencies: {wn_peaks_real/33.33} THz.')

#%% plot
# draw power plot
T, F = np.meshgrid(t, wns)  # convert freq in THz back to wavenumber in cm^-1 for plotting
plt.figure(figsize=(10, 6))
plt.contourf(T, F, amp, levels=100, cmap='viridis')
for j in range(n_wnpeak):
    plt.axhline(wn_peaks_real[j], color=matplotlib.colormaps['tab10'].colors[j], linestyle='--', label=f'Peak {j}: {wn_peaks_real[j]:.1f} cm^-1')
plt.xlabel('Time (s)')
plt.ylabel('Wavenumber (cm$^{-1}$)')
plt.title(f'Continuous Wavelet Transform')
plt.colorbar(label='Amplitude')
plt.savefig(f'{dir_out}/SVD_CWT_amplitude.png')
plt.close('all')
# draw average power plot
plt.figure(figsize=(6, 4))
plt.plot(wns, tavg_power)
for j in range(n_wnpeak):
    plt.axvline(wn_peaks_real[j], color=matplotlib.colormaps['tab10'].colors[j], linestyle='--', label=f'Peak {j}: {wn_peaks_real[j]:.1f} cm^-1')
plt.xlabel('Wavenumber (cm$^{-1}$)')
plt.ylabel('Average Power')
plt.title(f'Average Power of SVD')
plt.savefig(f'{dir_out}/SVD_CWT_AvgPower.png')
plt.close('all')
#%% fit
dir_fit = hyb.check_make_dir(dir_out + '/fit', auto_rename=False)
# for now, I will do spectrally averaged fitting without normalization. WL-specific fitting will also be added for debugging purpose.
p0_guess = np.array([np.max(amp), 10, 0])*1e9  # use the max power
params = np.zeros((n_wnpeak, 3))  # preallocate for fitting parameters. Columns are [A, tau, c]
stds = np.zeros((n_wnpeak, 3))  # preallocate for fitting parameter stds
for i in range(n_wnpeak):
    # use si# find t0
    y_orig = amp[peak_id[i], :]
    # CWT cause a rising edge because of cone-of-influence. Roughly guess the cone-of-influence by the max t.
    t0max = np.argmax(y_orig)
    t_cut = t[t0max:-t0max]  # cut the rising edge and falling edge caused by cone-of-influence. This is somewhat arbitrary but should be larger than the expected oscillation period.
    y_cut = y_orig[t0max:-t0max]
    # simple exp fitting function. params are [A, tau, c]. the -1e-12 for c is a EPSILON value.
    fitter = hyf.fitter_1D(f'wn #{i}', hyf.func_class_exp, t_cut, y_cut, p0 = p0_guess, lb = [0, 0, -1e-5], hb = [np.inf, np.inf, 1e-5])
    fitter.fit()
    y_fit = fitter.y_fit
    params[i, :] = fitter.params['value']
    stds[i, :] = fitter.params['std']
    # plot fitting result
    fig, ax = plt.subplots(figsize=(6, 4))
    hyf.fitter_1D_plot_xy(fitter, ax)
    ax.set_title(f'Fitting CWT Power at {wn_peaks_real[i]:.1f} cm^-1')
    ax.set_xlabel('Time (s)')   
    ax.set_ylabel('Power')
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
# hyb.save_combined_matrix(coeffs[i,:,:], freqs, t, f'{dir_txt}/#{i}_CWT_coeffs_{wls[i]}nm.csv', delimiter = ',')
# cant use save_combined_matrix because doesn't support complex number.
combined_coeffs_mat = np.zeros((coeffs.shape[0] + 1, coeffs.shape[1] + 1), dtype=np.complex128)
combined_coeffs_mat[1:, 1:] = coeffs           # Place the data matrix
combined_coeffs_mat[1:, 0] = wns              # Place xx as the first row (excluding first cell)
combined_coeffs_mat[0, 1:] = t              # Place xy as the first column (excluding first cell)
combined_coeffs_mat[0, 0] = 0           # Placeholder for top-left corner (optional)
np.savetxt(f'{dir_txt}/#CWT_coeffs_SVD.csv', combined_coeffs_mat,  delimiter=',')
hyb.save_combined_matrix(power, wns, t, f'{dir_txt}/CWT_power_SVD.csv', delimiter = ',')
hyb.save_combined_matrix(amp, wns, t, f'{dir_txt}/CWT_amp_SVD.csv', delimiter = ',')
tavg_out = np.column_stack((wns, tavg_power))
np.savetxt(f'{dir_txt}/#CWT_tavg_power_SVD.csv', tavg_out, delimiter = ',')
# save fitting results

#%% end
print("Job done.")