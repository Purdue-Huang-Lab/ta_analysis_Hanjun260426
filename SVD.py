# do SVD at given time and wavelength cut. 
# global fitting will be handled in a separate script.
''' 
NOTE: refactored on 260318 to give different output format. 
This new version will NOT be compatable with old scripts. 
Use legacy260317 branch for compatability with old scripts.
'''
import numpy as np
from tqdm import tqdm
import TA_class
from hytools.hy_basic import check_make_dir, GUI_qt_get_dir, save_combined_matrix
from hytools.hy_configclass import code_section, config_class
from hytools.hy_plot import norm_include_zero, cmap_blue_white_red, norm_include_zero_pct, magic_colorbar_v2
from glob import glob
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('agg')
#%% defs
def remove_nans(data, t, wl, t_pref_factor=3):
    '''
    Trim data to remove NaN values for SVD.
    data shape: (n_time, n_wavelength)
    t_pref_factor: How many wavelengths are you willing to sacrifice 
                   to save 1 time point? (Higher = protect time)
    '''
    data = data.copy()
    t = t.copy()
    wl = wl.copy()

    while np.isnan(data).any():
        # Sum NaNs along each axis
        # nans_per_row is the count of NaN wavelengths for each time point
        nans_per_row = np.isnan(data).sum(axis=1)
        # nans_per_col is the count of NaN time points for each wavelength
        nans_per_col = np.isnan(data).sum(axis=0)

        # Get the "worst" offenders
        worst_row_idx = np.argmax(nans_per_row)
        worst_col_idx = np.argmax(nans_per_col)
        
        max_nan_row = nans_per_row[worst_row_idx]
        max_nan_col = nans_per_col[worst_col_idx]

        # DECISION LOGIC: 
        # We only remove a row (time point) if its NaN count is 
        # significantly higher than the column's NaN count, weighted by factor.
        if max_nan_row > (max_nan_col * t_pref_factor):
            data = np.delete(data, worst_row_idx, axis=0)
            t = np.delete(t, worst_row_idx)
        else:
            data = np.delete(data, worst_col_idx, axis=1)
            wl = np.delete(wl, worst_col_idx)
    return data, t, wl

def TA_svd(data, cutoff_mode = 'number', cutoff_param = 5, flip_sign = None):        
    '''
    Perform SVD on the input data and cut off excess components based on the specified mode.
    
    Arguments:
    data -- 2D numpy array, input data for SVD
    cutoff_mode -- str, 'number' or 'ratio', mode for cutoff
    cutoff_param -- int or float, parameter for cutoff (number of components or ratio)
    flip_sign -- None or str, '+' or '-', what the time trace should be. '+' means the time_trace should generally increase. '-' means the time trace should generally decrease. None will ignore
    '''
    # note that wl_T is transposed
    t, S_all, wl_T = np.linalg.svd(data)
    # cut excess component; 
    if cutoff_mode in ['number', 'n', 'N']:
        # Count how many component is over the cutoff threshold
        svd_n = np.min([cutoff_param, S_all.size])
    elif cutoff_mode in ['ratio', 'r', 'R']:
        # Count how many component to keep based on ratio
        svd_n = np.count_nonzero(S_all >= S_all[0] * cutoff_param)
    else:
        raise ValueError("cutoff_mode must be 'number' or 'ratio'")
    S_cut = np.zeros_like(S_all)
    S_cut[0 : svd_n] = S_all[0 : svd_n]
    # make S matrix
    sigma = np.zeros((t.shape[1], wl_T.shape[0]))  # Create a rectangular matrix
    np.fill_diagonal(sigma, S_cut)  # Place the singular values on the diagonal
    # flip sign if needed
    if flip_sign is not None:
        if flip_sign in ['positive', 'pos', 'increase', '+']:
            # Flip sign of components where the area is negative.
            for i in range(svd_n):
                if np.sum(t[:, i]) < 0:
                    t[:, i] *= -1
                    wl_T[i, :] *= -1
        elif flip_sign in ['negative', 'neg', 'decrease', '-']:
            # Flip sign of components where the area is positive.
            for i in range(svd_n):
                if np.sum(t[:, i]) > 0:
                    t[:, i] *= -1
                    wl_T[i, :] *= -1
        else:
            raise ValueError("flip_sign must be '+', '-', or None")

    # reconstruct DA
    svd_data = np.dot(t, np.dot(sigma, wl_T))
    contributions = np.einsum('ti, i, iw -> twi', t[:, :svd_n], S_all[:svd_n], wl_T[:svd_n, :])

    return t, S_all, wl_T, svd_n, svd_data, contributions
#%% input dirs
dir_in = GUI_qt_get_dir(True, "Select the directory containing the TA data files.")
f_in = glob(dir_in + "/*_t_wl.csv")
if len(f_in) == 0:
    raise FileNotFoundError("No files ending with '_t_wl.csv' found in the selected directory.")
if len(f_in) > 1:
    print(f"Warning: Multiple files found. Using the first one: {f_in[0]}")
f_in = f_in[0]
dir_out = check_make_dir(dir_in + "/SVD_output", auto_rename=True)
#%% params
##### Data params #####
tlims = (-3, 85)     # time limits for analysis (ps)
wllims = (525, 700) # wavelength limits for analysis (nm). NOTE: these 2 are VERY import to avoid poisoning.
code_section_data = code_section({
    "tlims": tlims,
    "wllims": wllims,}, name="data_params")
##### SVD params #####
t_short = 10  # short range time for zoomed-in temporal plot (ps)
t_pref_factor = 3  # How many wavelengths are you willing to sacrifice to save 1 time point? (Higher = protect time)
cutoff_mode = ('N', 5)    # ('number', N) or ('ratio', R). N is the number of singular values to keep, R is the ratio of singular values to keep. N should be an integer, R should be a float between 0 and 1.
flip_sign_method = '+'  # None, '+' or '-'. '+' means the time trace should generally increase. '-' means the time trace should generally decrease. None will ignore.
trig_fft = True         # NOT IMPLEMENTED YET. 
code_section_svd = code_section({
    "t_pref_factor": t_pref_factor,
    "cutoff_mode": cutoff_mode,
    "flip_sign_method": flip_sign_method,
    "trig_fft": trig_fft,
    }, 
    name="svd_params")
cfgs = config_class([code_section_data, code_section_svd])
cfgs.to_json(dir_out + "/SVD_params.json")
#%% load
ta = TA_class.TA.from_csv(f_in, name = "raw")
# cut in time and wavelength
ta.crop_t(tlims)
ta.crop_wl(wllims)
data =ta.data
t = ta.t
wl = ta.wl
#%% SVDs
# remove nans
origin_data_shape = data.shape
original_t_range = (t[0], t[-1])
original_wl_range = (wl[0], wl[-1])
data, t, wl = remove_nans(data, t, wl, 3)
if origin_data_shape != data.shape:
    print(f"data trimmed: from {origin_data_shape} to {data.shape}")
    print(f"Original time range: {original_t_range[0]} to {original_t_range[1]} ps")
    print(f"New time range: {t[0]} to {t[-1]} ps")
    print(f"Original wavelength range: {original_wl_range[0]} to {original_wl_range[1]} nm")
    print(f"New wavelength range: {wl[0]} to {wl[-1]} nm")
else:
    print(" No trimming needed.")
svd_t, svd_S, svd_wl_T, svd_n, svd_data, svd_contributions = TA_svd(data, cutoff_mode=cutoff_mode[0], cutoff_param=cutoff_mode[1], flip_sign=flip_sign_method)
# svd_contributions shape: (n_time, svd_n, n_wavelength)
#%% visualize
WL, T = np.meshgrid(wl, t)
norm0 = norm_include_zero_pct(data, 0.5)
norm1 = norm_include_zero_pct(svd_data, 0.5)
fig, axes =  plt.subplots(1, 2, figsize=(7, 3))
cmap_bwr = cmap_blue_white_red()
im0 = axes[0].contourf(WL, T, data, levels=np.linspace(np.percentile(data, 0.5), np.percentile(data, 99.5), 100), cmap=cmap_bwr, norm = norm0, extend='both')
im1 = axes[1].contourf(WL, T, svd_data, levels=np.linspace(np.percentile(svd_data, 0.5), np.percentile(svd_data, 99.5), 100), cmap=cmap_bwr, norm = norm1, extend='both')
axes[0].set_title("Original data")
axes[0].set_xlabel("Wavelength (nm)")
axes[0].set_ylabel("Time (ps)")
axes[1].set_title(f"SVD reconstructed data\n(mode={cutoff_mode[0]}, param={cutoff_mode[1]})")
axes[1].set_xlabel("Wavelength (nm)")
axes[1].set_ylabel("Time (ps)")
cb0 = magic_colorbar_v2(im0,format = '%.1e')
cb0.ax.set_ylim(np.percentile(data, 0.5), np.percentile(data, 99.5))
cb1 = magic_colorbar_v2(im1,format = '%.1e')
cb1.ax.set_ylim(np.percentile(svd_data, 0.5), np.percentile(svd_data, 99.5))
plt.tight_layout()
plt.savefig(dir_out + "/SVD_reconstruction.png", dpi=150)
# plot each component
print("Start plotting")
for i in tqdm(range(svd_n)):
    fig_svd, axes_svd = plt.subplots(2, 2, figsize=(9, 9), dpi=150)
    # order: long range t, short range t, S, wl
    axes_svd = axes_svd.flatten()  # flatten the 2D array of axes to 1D for easier indexing
    # temporal
    axes_svd[0].plot(t, svd_t[:, i])
    axes_svd[0].set_xlabel('Time (ps)')
    axes_svd[0].set_ylabel('Intensity')
    axes_svd[0].set_title(f'SVD Component {i} - Temporal')
    # temporal short
    tid1 = np.argmin(np.abs(t - (t[0] + t_short)))  # find the index corresponding to t[0] + t_short ps
    axes_svd[1].plot(t[:tid1], svd_t[:tid1, i])
    axes_svd[1].set_xlabel('Time (ps)')
    axes_svd[1].set_ylabel('Intensity')
    axes_svd[1].set_title(f'SVD Component {i} - Temporal (Short Range)')
    # S value
    axes_svd[2].semilogy(svd_S[:10] / svd_S[0], 'o-', label = "S")
    axes_svd[2].set_ylim([0.015, 1.5])
    axes_svd[2].scatter(i, svd_S[i] / svd_S[0], color='red', s=100, label='Current component')
    axes_svd[2].set_xlabel('Component index')
    axes_svd[2].set_ylabel('Normalized amplitude')
    axes_svd[2].legend()
    axes_svd[2].set_title('SVD singular values')
    # spectral
    axes_svd[3].plot(wl, svd_wl_T[i, :])
    axes_svd[3].set_xlabel('Wavelength (nm)')
    axes_svd[3].set_ylabel('Intensity')
    axes_svd[3].set_title(f'SVD Component {i} - Spectral')
    plt.tight_layout()
    fig_svd.savefig(f"{dir_out}\\#{i}_component.png", dpi=150)
    plt.close(fig_svd)
#%% plot contributions of each component
dir_cont = check_make_dir(dir_out + "/contributions", auto_rename=False)
for i in tqdm(range(svd_n)):
    fig_cont, axes_cont = plt.subplots(1,2, figsize=(8, 4), dpi=150)
    cont = svd_contributions[:, :, i]
    im_raw = axes_cont[0].contourf(WL, T, data, levels=np.linspace(np.percentile(data, 1), np.percentile(data, 99), 100), cmap=cmap_bwr, norm=norm_include_zero_pct(data,1),extend='both')
    im_cont = axes_cont[1].contourf(WL, T, cont, levels=np.linspace(np.percentile(data, 1), np.percentile(data, 99), 100), cmap=cmap_bwr, norm=norm_include_zero_pct(data,1),extend='both') # use old norm
    axes_cont[0].set_title(f"raw data")
    axes_cont[0].set_xlabel("Wavelength (nm)")
    axes_cont[0].set_ylabel("Time (ps)")
    axes_cont[1].set_title(f"SVD Component {i} Contribution")
    axes_cont[1].set_xlabel("Wavelength (nm)")
    axes_cont[1].set_ylabel("Time (ps)")
    cb_raw = magic_colorbar_v2(im_raw)
    cb_raw.ax.set_ylim(np.percentile(data, 1), np.percentile(data, 99))
    plt.tight_layout()
    fig_cont.savefig(f"{dir_cont}/#{i}-component_contribution.png", dpi=150)
    plt.close(fig_cont)
# export in csv
# save trimmed svd data
save_combined_matrix(data, t, wl, f"{dir_out}\\SVD_data_input.csv", delimiter=',')
# save reconstructed svd data
save_combined_matrix(svd_data, t, wl, f"{dir_out}\\SVD_reconstructed_data.csv", delimiter=',')
# save svd_t. Only keep first svd_n components
save_combined_matrix(svd_t[:, :svd_n], t, np.arange(svd_n), f"{dir_out}\\SVD_t.csv", delimiter=',')
# save S
with open(f"{dir_out}\\SVD_S.csv", 'w') as f_svd_S:
    for i in range(svd_S.size):
        f_svd_S.write(f"{i},{svd_S[i]}\n")
# save svd_wl_T. Only keep first svd_n components
save_combined_matrix(svd_wl_T[:svd_n, :].T, wl, np.arange(svd_n), f"{dir_out}\\SVD_wl.csv", delimiter=',')
#%% SVD FFT
if trig_fft:
    pass

