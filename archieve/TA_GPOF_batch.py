'''
Made by Hanjun on Feb 2026. 
Run generalized pencil of function (GPOF) analysis on TA data.
Input:
    Directory containing processed TA data in the format of "*t_wl.csv".
    A list of wavelengths of interest.
Output:
    GPOF parameters (WNs, Tau, Amplitude, Phase) for each component, saved in a csv file.
    Error analysis by bootstrapping method.
'''
import os

import numpy as np
from scipy import linalg
from hytools.hy_basic import GUI_qt_get_dir, check_make_dir
import hytools.hy_configclass as hycfg
from glob import glob
from matplotlib import pyplot as plt
from tqdm import tqdm
import pandas as pd
import matplotlib
from scipy.stats import circmean, circstd   # used to calculate mean and std for phase.
matplotlib.use('Agg')  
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

def df_weighted_avg_row(df):
    """
    Calculate weighted averaged and error propagation for parameters across runs.
    DF must be paired value-errors
    """
    weighted_results = {}
    EPISLON = 1e-12  # small number to prevent division by zero
    # Iterate through pairs: 0, 2, 4...
    for i in range(0, len(df.columns), 2):
        param_col = df.columns[i]
        error_col = df.columns[i+1]
        temp_err = df[error_col].copy()
        temp_err[temp_err.abs() < EPISLON] = EPISLON        # 1. Calculate weights (inverse variance)
        weights = 1 / (temp_err**2)
        
        # 2. Weighted Average
        avg = np.sum(weights * df[param_col]) / np.sum(weights)
        
        # 3. Propagated Error
        err = np.sqrt(1 / np.sum(weights))
        
        weighted_results[param_col] = avg
        weighted_results[error_col] = err
        
    # Append as a new row labeled 'weighted_avg'
    df.loc['weighted_avg'] = pd.Series(weighted_results)
    return df
#%% params
########################################################
# data params
WLs_of_interest = np.array([540, 575, 600], dtype=np.float64)  # wavelength of interest (nm). Should be an array
WL_sm_range = 5 # smoothing window for WL (nm).
tlims0 = 2     # time start for analysis (ps)
tlims1 = 77      # time limits for analysis (ps)   Currently only support all data sharing the same time axis.
if isinstance(tlims0, (int, float)):
    tlims0 = np.full_like(WLs_of_interest, tlims0, dtype=np.float64)
if isinstance(tlims1, (int, float)):
    tlims1 = np.full_like(WLs_of_interest, tlims1, dtype=np.float64)
assert WLs_of_interest.size == tlims0.size == tlims1.size, "WLs_of_interest, tlims0, and tlims1 should have the same size."

trig_include_SVD = False                     # whether to include SVD primary component. NOTE: Not currently implemented.
SVD_idx = 0                                 # which SVD component to include if trig_include_SVD is True. Currently only support one SVD component. 
# depending on excitation form, using IR should use idx=0. Un-clear for electronic excitation.

# FD params
trig_include_bg = True  # whether to include bg INSIDE the GPOF part. Usually True gives better result.
n_WNs = 1  # number of expected real sine waves (e.g., 3)
########################################################

data_code_section = hycfg.code_section({
    "WLs_of_interest": WLs_of_interest,
    "WL_sm_range": WL_sm_range,
    "tlims0": tlims0,
    "tlims1": tlims1,
}, name = "data_params")

GPOF_code_section = hycfg.code_section({
    "trig_include_bg": trig_include_bg,
    "n_WNs": n_WNs
}, name = "GPOF_params")

param_config = hycfg.config_class([data_code_section, GPOF_code_section])
#%% import
dir_in = GUI_qt_get_dir(True, "select directory containing processed TA data.")
# dir_in = r'F:\Git\TA_analysis\test_data\08-MMBA-ex2-3_5um-v1_260224'    # DEBUG only
dir_out = check_make_dir(dir_in + f"/GPOF_combined", auto_rename=True)    # need rename because I might run this multiple times with different WLs.
param_config.to_json(f"{dir_out}/TA_GPOF_params.json")  # save params for record keeping. You can also load this json to get the params back if needed.

f_in = glob(dir_in + "/*_t_wl.csv")[0]
print(f"Data loaded: {f_in}")
# load
data = np.loadtxt(f_in, delimiter=',', dtype = 'float')
t_mat = data[1:,0]
wl_mat = data[0, 1:]
data_mat = data[1:, 1:]     # data in [t, wl] indexing

n_comps = n_WNs + (1 if trig_include_bg else 0)   
n_runs = WLs_of_interest.size + (1 if trig_include_SVD else 0)  # number of total GPOF runs.

# prepare data container
ts = [None] * n_runs
ys = [None] * n_runs    # ts and ys are list of np arrays.

# prepare data by cutting wavelength
for i, wl in enumerate(WLs_of_interest):
    # cut by wl
    idwl0, idwl1 = np.argmin(np.abs(wl_mat - (wl - WL_sm_range/2))), np.argmin(np.abs(wl_mat - (wl + WL_sm_range/2)))
    y = data_mat[:, idwl0:idwl1+1].mean(axis=1)
    # cut by time
    idt0, idt1 = np.argmin(np.abs(t_mat - tlims0[i])), np.argmin(np.abs(t_mat - tlims1[i]))
    t = t_mat[idt0:idt1+1]
    y = y[idt0:idt1+1]
    # do a differential to remove slow background
    if trig_include_bg == False:
        y = np.diff(y) / np.diff(t)
        t = (t[:-1] + t[1:]) / 2  # time points for the diff signal
    # double check time evenness
    idt_even = find_first_t_even_lim(t, 0.1)
    if idt_even < t.size:
        print(f"Warning: Time points are not perfectly even. Only the first {idt_even} out of {t.size} points are used for GPOF.")
    t = t[:idt_even]
    y = y[:idt_even]
    # even the time points are not perfectly even.
    dt = np.median(np.diff(t))  # median time step
    # NOTE: by current algorirhm, the ts of all wl runs shouold be identical. Not super sure about SVD.
    t_new = np.arange(t[0], t[0] + t.size*dt, dt)  # new evenly spaced time vector.
    ys[i] = np.interp(t_new, t, y)  # interpolate y to the new time vector
    ts[i] = t_new  # update t to the new evenly spaced time vector

# prepare data from SVD.
if trig_include_SVD:
    f_svd = glob(os.path.join(dir_in, "**", "*_SVD_t.csv"))   # search in all subfolders for SVD result. Should be only one.
    assert len(f_svd) == 1, f"Should have exactly one SVD result file. Actual SVD files found: {len(f_svd)}."
    f_svd = f_svd[0]
    # load
    data_svd = np.loadtxt(f_svd, delimiter=',', dtype = 'float', skiprows=2)
    t_svd = data_svd[:, 0]
    y_svd = data_svd[:, SVD_idx+1]  
    # cut by time
    idt0, idt1 = np.argmin(np.abs(t_svd - tlims0[i])), np.argmin(np.abs(t_svd - tlims1[i]))
    t_svd = t_svd[idt0:idt1+1]
    y_svd = y_svd[idt0:idt1+1]
    # do a differential to remove slow background
    if trig_include_bg == False:
        y_svd = np.diff(y_svd) / np.diff(t_svd)
        t_svd = (t_svd[:-1] + t_svd[1:]) / 2  # time points for the diff signal
    # double check time evenness
    idt_even = find_first_t_even_lim(t_svd, 0.1)
    if idt_even < t_svd.size:
        print(f"Warning: Time points are not perfectly even. Only the first {idt_even} out of {t_svd.size} points are used for GPOF.")
    t_svd = t_svd[:idt_even]
    y_svd = y_svd[:idt_even]
    # even the time points are not perfectly even.
    dt = np.median(np.diff(t_svd))  # median time step
    t_new = np.arange(t_svd[0], t_svd[0] + t_svd.size*dt, dt)  # new evenly spaced time vector.
    ys[-1] = np.interp(t_new, t_svd, y_svd)  # interpolate y to the new time vector
    ts[-1] = t_new  # update t to the new evenly spaced time vector

# prepare data container
# initialize empty DFs and loop through runs to fill them in. Need to use DF because potentially different t.
batch_tys = pd.DataFrame()  # store t, y, and y_fit for each run. Columns will be like "t_#0", "y_#0", "yfit_#0" for run 0, and so on.
batch_reconstruct = [None]*n_runs      # store reconstructed data in a list. Each element is a numpy matrix in shape of [t, comp+2] (t, y, yfit, comp0, comp1..) 
param_list = []     # temp store params.
# Example columns: wn0, wn0error, amp0, amp0error, tau0, tau0error, phase0, phase0error...
#%% GPOF main function
def run_GPOF_from_ty(t, y, n_WNs, trig_include_bg, dir_out, naming_prefix):
    '''
    Run GPOF
    Arguments:
    - t: 1D numpy array of time points. Must be evenly spaced.
    - y: 1D numpy array of TA amplitude at the corresponding time points
    - n_WNs: int, number of expected oscillatory components (without counting background)
    - trig_include_bg: bool, whether to include background in the GPOF model.  
    - dir_out: str, directory to save output files.
    - naming_prefix: str, prefix for naming output files (e.g., "wl=542nm_"). Should end with "_" for better formatting.
    Returns:
    - tys: an numpy matrix in shape of [t, y, y_fit] for the input data and GPOF fit.
    - params_mat: a pd.DataFrame in shape of [1, component * 8]. Columns shaped like wn_0, wn_0_error...
    - tys_reconstruct: a numpy matrix in shape of [t, y, y_fit, comp0, comp1...]. The first 3 columns are t, y, and y_fit. The rest are the reconstructed component traces.
    '''
    y_fit, params, singular_values, z, R = matrix_pencil_reconstruct(t, y, num_oscillators=n_WNs, has_background=trig_include_bg) 
    # organize params into a np matrix. Should be indexed into [component, param]
    params_mat = np.zeros((len(params), 4), dtype=np.float64)
    for i, p in enumerate(params):
        print(f"WNs: {p['freq_hz']*33.4:.3g} cm-1, Tau: {-1/p['damping_rate']:.3g} ps, Amp: {p['amplitude']:.2g}")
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

    fig.suptitle(f"{naming_prefix}TA Signal, R²={r2:.4g}")
    plt.tight_layout()
    fig.savefig(dir_out + f"/{naming_prefix}signal.png", dpi=300)
    plt.close('all')

    # review singular values, skip second half which is mostly noise
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.semilogy(singular_values[:len(singular_values)//2], 'o-')
    cutoff = (n_WNs * 2) + (1 if trig_include_bg else 0)
    ax.axvline(x=cutoff - 0.5, color='red', linestyle='--', label=f'Model Order (M={cutoff})')
    ax.set_xlabel("Index")
    ax.set_ylabel("Singular Value")
    fig.suptitle(f"{naming_prefix}Singular Values")
    plt.tight_layout()
    fig.savefig(dir_out + f"/{naming_prefix}singular_values.png", dpi=300)
    plt.close('all')
    # format to output
    tys = np.column_stack((t, y, y_fit))
    #%% Error analysis by parametric bootstrap method
    dir_error = check_make_dir(dir_out + "/error_analysis")
    # Salt noise: estimate noise level. Add random noise at similar level. Calculate GPOF parameter distribution.
    noise_level = np.std(error)
    N_ERROR_TRIALS = 500    # # of repeated trials for error analysis
    y_salted = np.tile(y_fit, (N_ERROR_TRIALS, 1)).T + np.random.normal(0, noise_level, size=(t.size, N_ERROR_TRIALS))
    if trig_include_bg == False:
        params_salted_array = np.zeros((N_ERROR_TRIALS, n_WNs, 4), dtype=np.float64)  # to store params for each trial. Each component should have (freq, rate, amp, phase)
        # shape in [trial, component, param]
    else:
        params_salted_array = np.zeros((N_ERROR_TRIALS, n_WNs+1, 4), dtype=np.float64)  
    for i in range(N_ERROR_TRIALS):
        param_temp = matrix_pencil_reconstruct(t, y_salted[:, i], num_oscillators=n_WNs, has_background=trig_include_bg)[1]
        for j in range(n_WNs if trig_include_bg == False else n_WNs+1):
                params_salted_array[i, j, 0] = param_temp[j]['freq_hz']
                params_salted_array[i, j, 1] = param_temp[j]['damping_rate']
                params_salted_array[i, j, 2] = param_temp[j]['amplitude']
                params_salted_array[i, j, 3] = param_temp[j]['phase']
    params_salted_array[:,:,0] = params_salted_array[:,:,0] * 33.4  # convert freq from THz to cm-1
    params_salted_array[:,:,1] = -1 / params_salted_array[:,:,1]  # convert damping rate to tau in ps
    # calculate mean and std for each parameter
    params_mean = np.mean(params_salted_array, axis=0) # indexing in [component, param]
    params_std = np.std(params_salted_array, axis=0)
    # recalculate mean and std for phase using circular statistics
    params_mean[:, 3] = circmean(params_salted_array[:,:,3], axis=0)
    params_std[:, 3] = circstd(params_salted_array[:,:,3], axis=0)
    # print results
    for i in range(n_WNs if trig_include_bg == False else n_WNs+1):
        print(f"WNs: {params_mean[i, 0]:.3g}±{params_std[i, 0]:.3g} cm-1, Tau: {params_mean[i, 1]:.3g}±{(params_std[i, 1]):.3g} ps, Amp: {params_mean[i, 2]:.2g}±{params_std[i, 2]:.2g}, Phase: {params_mean[i, 3]:.3g}±{params_std[i, 3]:.3g} rad")
    # plot distribution
    for idparam in range(4):
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.violinplot(params_salted_array[:,:,idparam], showmeans=True, showmedians=False, showextrema=False)
        for j in range(n_WNs if trig_include_bg == False else n_WNs+1):
            ax.scatter(np.random.normal(j+1, 0.02, size=N_ERROR_TRIALS), params_salted_array[:, j, idparam], alpha=0.1, s=6, c = 'b')
        ax.set_xlabel("WN component Index")  
        fig.suptitle(f"{naming_prefix}Distribution of {'WNs' if idparam == 0 else ('Tau' if idparam == 1 else ('Amplitude' if idparam == 2 else 'Phase'))}")
        plt.tight_layout()
        fig.savefig(dir_error + f"/{naming_prefix}-Param{idparam}_distribution.png", dpi=200)
    # save csv
    # param_name = ["WNs (cm-1)", "Tau (ps)", "Amplitude (a.u.)", "Phase (rad)"]
    # save_parameter_stats(params_mean, params_std, param_name, dir_error + f"/{naming_prefix}parameter_stats_bootstrap_error_analysis.csv")
    # save_parameter_stats(params_mat, params_std, param_name, dir_out + f"/{naming_prefix}parameter_stats.csv")
    param_cols = []
    for i in range(n_WNs if trig_include_bg == False else n_WNs+1):
        param_cols += [f"wn_{i}", f"wn_{i}_error", f"tau_{i}", f"tau_{i}_error", f"amp_{i}", f"amp_{i}_error", f"phase_{i}", f"phase_{i}_error"]
    params_df = pd.DataFrame(columns=param_cols)
    for i in range(n_WNs if trig_include_bg == False else n_WNs+1):
        params_df[f"wn_{i}"] = [params_mean[i, 0]]
        params_df[f"wn_{i}_error"] = [params_std[i, 0]]
        params_df[f"tau_{i}"] = [params_mean[i, 1]]
        params_df[f"tau_{i}_error"] = [params_std[i, 1]]
        params_df[f"amp_{i}"] = [params_mean[i, 2]]
        params_df[f"amp_{i}_error"] = [params_std[i, 2]]
        params_df[f"phase_{i}"] = [params_mean[i, 3]]
        params_df[f"phase_{i}_error"] = [params_std[i, 3]]
    #%% Reconstruct
    n_params = len(params)
    y_reconstruct = np.zeros([len(t), n_params])    # indexing in [time, component]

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
    # df_component = pd.DataFrame(y_reconstruct, columns=[f"Component_{i} wn = {params[i]['freq_hz']*33.4:.3g} cm-1" for i in range(n_params)])
    # df_component.insert(0, 'Time (ps)', t)
    # df_component.to_csv(dir_out + f"/{naming_prefix}reconstructed_components.csv", index=False)
        
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_xlabel("Time (ps)")
    ax.set_ylabel("Amplitude (a.u.)")
    for i in range(n_params):
        c = matplotlib.cm.tab10(i)  # Get a distinct color for each component
        ax.plot(t, y_reconstruct[:, i], '--', c=c, alpha = 0.4, linewidth=1, label = f"WNs: {params[i]['freq_hz']*33.4:.3g} cm-1")
    ax.plot(t, y, c='k', label='Data', alpha=0.5, linewidth=1.5)
    fig.suptitle(f"{naming_prefix}Component Reconstruction")
    fig.legend()
    plt.tight_layout()
    fig.savefig(dir_out + f"/{naming_prefix}component_reconstruction.png", dpi=200)
    # make output numpy matrix
    tys_reconstruct = np.column_stack((t, y, y_fit, y_reconstruct))
    #%% per wl run finish
    return tys, params_df, tys_reconstruct
naming_prefix = [None] * n_runs
# loop through runs
for i in tqdm(range(n_runs)):
    naming_prefix[i] = f"#{i}_wl={WLs_of_interest[i]}_" if i < WLs_of_interest.size else f"#{i}_SVD_"  
    tys_temp, paras_df_temp, tys_reconstruct_temp = run_GPOF_from_ty(ts[i], ys[i], n_WNs, trig_include_bg, dir_out, naming_prefix[i])
    # populate batch data container
#     batch_tys = pd.DataFrame()  # store t, y, and y_fit for each run. Columns will be like "t_#0", "y_#0", "yfit_#0" for run 0, and so on.
# batch_reconstruct = [None]*n_runs      # store reconstructed data in a list. Each element is a numpy matrix in shape of [t, comp+2] (t, y, yfit, comp0, comp1..) 
# batch_params = pd.DataFrame() # store GPOF parameters. Each column is a param, and each row is a run. 

    batch_tys = pd.concat([batch_tys, pd.DataFrame(tys_temp, columns=[f"t_#{i}", f"y_#{i}", f"yfit_#{i}"])], axis=1)
    batch_reconstruct[i] = tys_reconstruct_temp
    param_list.append(paras_df_temp)
# format batch_params columns to have run index
batch_params = pd.concat(param_list, ignore_index=True)# add a median
batch_params = df_weighted_avg_row(batch_params)
# save batch text results
batch_tys.to_csv(dir_out + "/batch_tys.csv", index=False)
batch_params.to_csv(dir_out + "/batch_params.csv", index=True)
for i in range(n_runs):
    batch_reconstruct_header = ["Time (ps)", "Data (a.u.)", "GPOF Fit (a.u.)"] + [f"Component_{j} (a.u.)" for j in range(n_comps)]
    np.savetxt(dir_out + f"/{naming_prefix[i]}batch_reconstruct.csv", batch_reconstruct[i], delimiter=",", header=",".join(batch_reconstruct_header), comments="")
print("Job done!")
