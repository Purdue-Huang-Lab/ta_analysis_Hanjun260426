import numpy as np
from TA_class import load_SVD_t, even_time_interp, best_even_t_small_dt
from scipy import linalg
from hytools.hy_basic import GUI_qt_get_dir, check_make_dir
import hytools.hy_configclass as hycfg
from glob import glob
from matplotlib import pyplot as plt
from tqdm import tqdm
import pandas as pd
import matplotlib
from scipy.stats import circmean, circstd   # used to calculate mean and std for phase.

#%% func
def matrix_pencil_reconstruct(t, y, num_oscillators, has_background=False, L=None):
    """
    Modified from version 1 to include background handling and reconstruction.
    
    num_oscillators : int - Number of damped sine waves (e.g. 3)
    has_background  : bool - Set to True if you have a growing/decaying background
    """
    N = len(y)
    dt = t[1] - t[0]
    
    # 1. Calculate Total Model Order (M)
    # Each sine is 2 complex poles; background is 1 real pole.
    M = (num_oscillators * 2) + (1 if has_background else 0)
    
    if L is None:
        L = N // 3

    # 2. Build Hankel Matrix & Get Signal Subspace (Same as version 1)
    H = linalg.hankel(y[:N-L], y[N-L-1:])
    U, s, Vh = linalg.svd(H, full_matrices=False)
    V = Vh.conj().T
    Vm = V[:, :M]
    
    # 3. Solve for the Poles (z)
    V1 = Vm[:-1, :]
    V2 = Vm[1:, :]
    poles_mat = linalg.lstsq(V1, V2)[0]
    z = linalg.eigvals(poles_mat)
    
    # 4. Solve for Amplitudes (The Reconstruction Step)
    # Build the Vandermonde matrix: V[n, m] = z_m^n
    van_mat = np.zeros((N, M), dtype=complex)
    for m in range(M):
        van_mat[:, m] = z[m] ** np.arange(N)
    
    # Solve y = van_mat * R (Linear Least Squares)
    R, _, _, _ = linalg.lstsq(van_mat, y)
    
    # 5. Reconstruct the Signal
    y_fit = np.real(van_mat @ R)
    
    # 6. Extract Physical Parameters (Fixed to include 0Hz)
    extracted_params = []
    for i in range(M):
        log_z = np.log(z[i]) / dt
        freq = np.abs(np.imag(log_z) / (2 * np.pi))
        rate = np.real(log_z) # 1/tau
        t0 = t[0]
        res_at_t0 = R[i]
        res_corrected = res_at_t0 * np.exp(-log_z * t0)
        phase = np.angle(res_corrected)
        # We only keep the background pole and one of each +/- freq pair
        # This keeps the results list clean
        if np.imag(log_z) >= -1e-6: # Include 0Hz and positive frequencies
            extracted_params.append({
                'freq_hz': freq,
                'damping_rate': rate,
                'amplitude': np.abs(R[i]) * (2 if freq > 0.01 else 1),
                'phase': phase
            })
    extracted_params = sorted(extracted_params, key=lambda x: x['freq_hz']) # Sort by frequency to keep the bootstrap stability.
    return y_fit, extracted_params, s, z, R     # z and R are necessary for reconstructing individual components later.

# Example Usage with your parameters:
# y_fit, params, singular_values = matrix_pencil_full(t, y_noisy, model_order=7)

# helper func to save parameter stats
def save_parameter_stats(values, stds, param_names, file_path):
    """
    Combines parameter values and stds into an interleaved DataFrame and saves to CSV.
    
    Args:
        values (np.ndarray): Matrix of shape [n, m] for parameter values.
        stds (np.ndarray): Matrix of shape [n, m] for parameter std deviations.
        param_names (list): List of m parameter names.
        file_path (str): Destination path for the CSV file.
    """
    n, m = values.shape
    
    # 1. Create interleaved column names
    # Results in: ['param0 value', 'param0 std', 'param1 value', 'param1 std'...]
    columns = []
    for name in param_names:
        columns.append(f"{name} value")
        columns.append(f"{name} std")
    
    # 2. Interleave the data
    # We create an empty array of shape [n, 2*m] and fill every other column
    combined_data = np.empty((n, 2 * m))
    combined_data[:, 0::2] = values
    combined_data[:, 1::2] = stds
    
    # 3. Build the DataFrame
    df = pd.DataFrame(combined_data, columns=columns)
    
    # 4. Add the "data counts" column (0, 1, 2...) as the first column
    # If you want it as a named column rather than just the index:
    df.insert(0, 'dataset_index', range(n))
    
    # 5. Save to CSV
    # index=False prevents pandas from writing the default index twice
    df.to_csv(file_path, index=False)
    print(f"File successfully saved to {file_path}")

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

def get_r2(y, yfit):
    ss_res = np.sum((y - yfit) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return 1 - (ss_res / ss_tot)
#%% params
########################################################
# data params
WL_of_interest =  600 # float or string. wavelength of interest (nm). Type "svd" to use SVD result instead.
SVD_component = 0 # which SVD component to use. Almost always should use 0. Will be ignored if WL_of_interest is not "SVD". Can be an int or an numpy array with dtype int.
WL_sm_range = 10 # smoothing window for WL (nm).
tlims = (3, 35) # time limits for analysis (ps)   Should be roughly evenly spaced.
t_even_mode = "long"     # mode to handle uneven time. Allow: "short" (cut to the section with smallest dt)
                                # and "long" (interpolate to keep a reasonable data points)
# FD params
trig_include_bg = True  # whether to include bg INSIDE the GPOF part. Usually True gives better result.
# TODO: split and handle multiple DC component.
n_WNs = 2  # number of expected real sine waves (e.g., 3)
########################################################

param_code_section = hycfg.code_section({
    "WL_of_interest": WL_of_interest,
    "WL_sm_range": WL_sm_range,
    "tlims": tlims,
    "t_even_mode": t_even_mode,
    "trig_include_bg": trig_include_bg,
    "n_WNs": n_WNs
})
param_config = hycfg.config_class([param_code_section])
#%% import
dir_in = GUI_qt_get_dir(True, "select directory containing processed TA data.")
if WL_of_interest != "svd":
    dir_out = check_make_dir(dir_in + f"/GPOF_{int(WL_of_interest)}nm", auto_rename=True)    # need rename because I might run this multiple times with different WLs.
else:
    dir_out = check_make_dir(dir_in + f"/GPOF_SVD", auto_rename=True)    # need rename because I might run this multiple times with different WLs.

param_config.to_json(f"{dir_out}/TA_GPOF_params.json")  # save params for record keeping. You can also load this json to get the params back if needed.
if WL_of_interest != "svd":
    f_in = glob(dir_in + "/*_t_wl.csv")[0]
    print(f"Data loaded: {f_in}")
    # load
    data = np.loadtxt(f_in, delimiter=',', dtype = 'float')
    t = data[1:,0]
    wl = data[0, 1:]
    data = data[1:, 1:]     # data in [t, wl] indexing

    # cut by WL
    idwl0, idwl1 = np.argmin(np.abs(wl - (WL_of_interest - WL_sm_range/2))), np.argmin(np.abs(wl - (WL_of_interest + WL_sm_range/2)))
    y = data[:, idwl0:idwl1+1].mean(axis=1)

else:
    t, y = load_SVD_t(dir_in, SVD_component)
# cut by time
idt0, idt1 = np.argmin(np.abs(t - tlims[0])), np.argmin(np.abs(t - tlims[1]))
t = t[idt0:idt1+1]
y = y[idt0:idt1+1]
# double check time evenness
if t_even_mode in ["short"]:
    t_old = t
    t, y = best_even_t_small_dt(t, y)
elif t_even_mode in ["long"]:
    t_old = t
    t, y = even_time_interp(t, y, dt_method = 'median')
if not np.array_equal(t, t_old):
    print(f"Time is not evenly spaced. Original time range: {t_old[0]:.2f} to {t_old[-1]:.2f} ps, n_points = {t_old.size}. Max dt = {np.max(np.diff(t_old)):.2f} ps, min dt = {np.min(np.diff(t_old)):.2f} ps.")
    print(f"After making time evenly spaced by {t_even_mode} mode, time range: {t[0]:.2f} to {t[-1]:.2f} ps, n_points = {t.size}. dt = {t[1] - t[0]:.2f} ps.")
# do a differential to remove slow background
if trig_include_bg == False:
    y = np.diff(y) / np.diff(t)
    t = (t[:-1] + t[1:]) / 2  # time points for the diff signal
# even the time points are not perfectly even.
nt = t.size
dt = np.median(np.diff(t))  # median time step
t_new = np.arange(t[0], t[0] + nt*dt, dt)  # new evenly spaced time vector.
y = np.interp(t_new, t, y)  # interpolate y to the new time vector
t = t_new  # update t to the new evenly spaced time vector
y[np.isnan(y)] = 0  # replace any remaining nans with 0, just in case.
# GPOF
y_fit, params, singular_values, z, R = matrix_pencil_reconstruct(t, y, num_oscillators=n_WNs, has_background=trig_include_bg) 
n_params = len(params)
# organize params into a np matrix. Should be indexed into [component, param]
params_mat = np.zeros((len(params), 4), dtype=np.float64)
for i, p in enumerate(params):
    # print(f"WNs: {p['freq_hz']*33.4:.3g} cm-1, Tau: {-1/p['damping_rate']:.3g} ps, Amp: {p['amplitude']:.2g}")
    params_mat[i, 0] = p['freq_hz'] * 33.4  # convert freq from THz to cm-1
    params_mat[i, 1] = -1 / p['damping_rate']  # convert damping rate to tau in ps
    params_mat[i, 2] = p['amplitude']
    params_mat[i, 3] = p['phase']
error = y - y_fit
# get r2
r2 = get_r2(y, y_fit)
# review result
fig, axes = plt.subplots(2, 1, figsize=(5, 5), sharex=True)
axes[0].plot(t, y, c='k', alpha = 0.5, linewidth=1.5, label='Data')
axes[0].plot(t, y_fit, c='r', linewidth=1)
axes[0].set_xlabel("Time (ps)")
axes[0].set_ylabel("Amplitude (a.u.)")
axes[0].legend(["Data", "GPOF Fit"])
axes[1].plot(t, error, c='k', alpha=0.5)
axes[1].set_xlabel("Time (ps)")
axes[1].set_ylabel("Amplitude (a.u.)")
axes[1].legend(["Error"])
if WL_of_interest != "svd":
    fig.suptitle(f"TA Signal at {WL_of_interest:.2f}±{WL_sm_range/2:.2f} nm, R²={r2:.4g}")
else:
    fig.suptitle(f"TA Signal of SVD component {SVD_component}, R²={r2:.4g}")
plt.tight_layout()
fig.savefig(dir_out + "/signal_preview.png", dpi=300)
plt.close('all')

# review singular values, skip second half which is mostly noise
fig, ax = plt.subplots(figsize=(4, 3))
ax.semilogy(singular_values[:len(singular_values)//2], 'o-')
cutoff = (n_params * 2) + (1 if trig_include_bg else 0)
ax.axvline(x=cutoff - 0.5, color='red', linestyle='--', label=f'Model Order (M={cutoff})')
ax.set_xlabel("Index")
ax.set_ylabel("Singular Value")
plt.tight_layout()
fig.savefig(dir_out + "/singular_values.png", dpi=300)
plt.close('all')

# save result

#%% Error analysis by parametric bootstrap method
dir_error = check_make_dir(dir_out + "/error_analysis")
# Salt noise: estimate noise level. Add random noise at similar level. Calculate GPOF parameter distribution.
noise_level = np.std(error)
N_ERROR_TRIALS = 500    # # of repeated trials for error analysis
y_salted = np.tile(y_fit, (N_ERROR_TRIALS, 1)).T + np.random.normal(0, noise_level, size=(t.size, N_ERROR_TRIALS))
# # debug only: test the salt noise level
# salted_noise = np.std(y_salted - np.tile(y_fit, (N_ERROR_TRIALS, 1)).T, axis=0)
# print(f"Estimated noise level: {noise_level:.3g}, Salted noise level (should be close): {salted_noise.mean():.3g}±{salted_noise.std():.3g}")
# if trig_include_bg == False:
#     params_salted_array = np.zeros((N_ERROR_TRIALS, n_actual_params, 4), dtype=np.float64)  # to store params for each trial. Each component should have (freq, rate, amp)
# else:
params_salted_array = np.zeros((N_ERROR_TRIALS, n_params, 4), dtype=np.float64)  
for i in tqdm(range(N_ERROR_TRIALS)):
    param_temp = matrix_pencil_reconstruct(t, y_salted[:, i], num_oscillators=n_params, has_background=trig_include_bg)[1]
    for j in range(n_params):
            params_salted_array[i, j, 0] = param_temp[j]['freq_hz']
            params_salted_array[i, j, 1] = param_temp[j]['damping_rate']
            params_salted_array[i, j, 2] = param_temp[j]['amplitude']
            params_salted_array[i, j, 3] = param_temp[j]['phase']
params_salted_array[:,:,0] = params_salted_array[:,:,0] * 33.4  # convert freq from THz to cm-1
params_salted_array[:,:,1] = -1 / params_salted_array[:,:,1]  # convert damping rate to tau in ps
# calculate mean and std for each parameter
params_mean = np.mean(params_salted_array, axis=0) # indexing in [component, param]
params_std = np.std(params_salted_array, axis=0)
params_mean[:, 3] = circmean(params_salted_array[:,:,3], axis=0)    # phase
params_std[:, 3] = circstd(params_salted_array[:,:,3], axis=0)

# print results
for j in range(n_params):
    print(f"WNs: {params_mean[j, 0]:.3g}±{params_std[j, 0]:.3g} cm-1, Tau: {params_mean[j, 1]:.3g}±{(params_std[j, 1]):.3g} ps, Amp: {params_mean[j, 2]:.2g}±{params_std[j, 2]:.2g}, Phase: {params_mean[j, 3]:.3g}±{params_std[j, 3]:.3g} rad")
# plot distribution
for idparam in range(4):
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.violinplot(params_salted_array[:,:,idparam], showmeans=True, showmedians=False, showextrema=False)
    for j in range(n_params):
        ax.scatter(np.random.normal(j+1, 0.02, size=N_ERROR_TRIALS), params_salted_array[:, j, idparam], alpha=0.1, s=6, c = 'b')
    ax.set_xlabel("Component Index")  
    ax.set_title(f"Distribution of {'WNs' if idparam == 0 else ('Tau' if idparam == 1 else ('Amplitude' if idparam == 2 else 'Phase'))}")
    plt.tight_layout()
    fig.savefig(dir_error + f"/{idparam}_distribution.png", dpi=200)
# save csv
param_name = ["WNs (cm-1)", "Tau (ps)", "Amplitude (a.u.)", "Phase (rad)"]
save_parameter_stats(params_mean, params_std, param_name, dir_error + "/parameter_stats_bootstrap_error_analysis.csv")
save_parameter_stats(params_mat, params_std, param_name, dir_out + "/parameter_stats.csv")
#%% better reconstruct
y_reconstruct = np.zeros([len(t), n_params])    # indexing in [time, component]
# dir_reconstruct = check_make_dir(dir_out + "/reconstructed_components")

for i, p in enumerate(params):
    freq = p['freq_hz']
    # Create the time-trace for this component
    # We find which pole(s) in 'z' match this frequency
    component_trace = np.zeros_like(t)
    
    for j in range(len(z)):
        # Calculate frequency of this specific complex pole
        z_freq = np.abs(np.imag(np.log(z[j]) / (t[1]-t[0])) / (2 * np.pi))
        
        if np.isclose(z_freq, freq, atol=1e-5):
            # Reconstruct: Real part of (Residue * Pole^k)
            component_trace += np.real(R[j] * (z[j] ** np.arange(len(t))))
            
    y_reconstruct[:, i] = component_trace
# save component to csv
df_component = pd.DataFrame(y_reconstruct, columns=[f"Component_{i} wn = {params[i]['freq_hz']*33.4:.3g} cm-1" for i in range(n_params)])
df_component.insert(0, 'Time (ps)', t)
df_component.insert(1, 'y_original', y)

df_component.to_csv(dir_out + "/reconstructed_components.csv", index=False)
    
fig, ax = plt.subplots(figsize=(6, 5))
ax.set_xlabel("Time (ps)")
ax.set_ylabel("Amplitude (a.u.)")
for i in range(n_params):
    c = matplotlib.cm.tab10(i)  # Get a distinct color for each component
    ax.plot(t, y_reconstruct[:, i], '--', c=c, alpha = 0.3, linewidth=1, label = f"WNs: {params[i]['freq_hz']*33.4:.3g} cm-1")
ax.plot(t, y, c='k', label='Data', alpha=0.5, linewidth=1.5)
fig.legend()
plt.tight_layout()
fig.savefig(dir_out + "/component_reconstruction.png", dpi=200)
#%% finish
print("Job done!")
