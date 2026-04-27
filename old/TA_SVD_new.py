# -*- coding: utf-8 -*-
"""
Task:
    Import: Read, smooth, output of TA data
    
    Read: SurfaceXplorer fitted data
    Write: save in numpy and txt format

    v1: code made
"""
#%% Import
from tqdm import tqdm as tqdm
from datetime import datetime
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import glob
import hy_basic as hyb
import pickle 

import TA_class
from TA_class import TA
#%% functions
def trim_np_nan(mat, axis):
    # Create mask: True if the slice has no NaNs along the axis
    mask = ~np.isnan(mat).any(axis=tuple(i for i in range(mat.ndim) if i != axis))

    # Use np.compress to apply mask along the correct axis
    trimmed = np.compress(mask, mat, axis=axis)

    return trimmed, mask

def TA_class_svd(DA_cut, S_cumul_var_min = 0.95, S_range = (2, 5), user_choose_component = False):        

    # note that wl_T is transposed
    t, S_all, wl_T = np.linalg.svd(DA_cut)
    # cut excess component; 
    if user_choose_component == False:
        # Count how many component is over the cutoff threshold
        var = S_all**2
        total_var = np.sum(var)
        cumul_ratio = np.cumsum(var) / total_var
        threshold = min(S_cumul_var_min, 1.0)   # prevent when user use a S_cumul_var_min>1
        idx = np.searchsorted(cumul_ratio, threshold)
        svd_n = min(max(idx + 1, min(S_range)), max(S_range))  # +1 because index is 0-based

    else:
        S_vis = S_all[:10]
        x_values = np.arange(1, len(S_vis) + 1)
        plt.plot(x_values, S_vis,'bo-')
        for i, value in enumerate(S_vis):
            plt.text(x_values[i], S_vis[i], f'{value:.3f}', fontsize=12, ha='right')
        plt.show(block=True)
        svd_n = int(input("\nInput the number of component you want:\n"))
    S_cut = np.zeros_like(S_all)
    S_cut[0 : svd_n] = S_all[0 : svd_n]
    # make S matrix
    sigma = np.zeros((t.shape[1], wl_T.shape[0]))  # Create a rectangular matrix
    np.fill_diagonal(sigma, S_cut)  # Place the singular values on the diagonal
    # # reconstruct DA
    # svd_DA = np.dot(t, np.dot(sigma, wl_T))
    # assign
    # TA_var.svd_t = t
    # TA_var.svd_S = S_all
    # TA_var.svd_wl_T = wl_T
    # TA_var.svd_n = svd_n
    # TA_var.svd_DA = svd_DA
    return t, S_all, wl_T, svd_n, sigma

def load_state(pkl_file):
    with open(pkl_file, "rb") as file:
        loaded_object = pickle.load(file)
    print("Load complete!")    
    sm = loaded_object['smoothed']
    fitted = loaded_object['fitted']
    residue = loaded_object['residue']
    fft = loaded_object['fft']

    return sm, fitted, residue, fft
#%% parameters
svd_min_var = 0.90
svd_comp_range = (2, 4)
signature_time_range = (2, 30)  # this is used to determin sign
trig_svd_manual_component = False
svd_visualization = True
#%% Main
if __name__ == '__main__':
    #%% read
    f_pickle = hyb.GUI_qt_get_file_with_types('pkl')[0]
    sm, fitted, residue, _ = load_state(f_pickle)
    n_file = len(sm)
    #%% SVD
    # prep
    svd_folder = os.path.dirname(f_pickle)
    svd_folder += '\\svd'
    hyb.check_make_dir(svd_folder)
    plt.close('all')
    matplotlib.use('agg')
    cmap = hyb.cmap_blue_white_red()
    
    svd = [None] * n_file
    for i, ta_obj in tqdm(enumerate(sm)):
        # trim
        trimmed = TA_class.copy_with_new_data(ta_obj)
        trimmed.data, mask = trim_np_nan(trimmed.data, 1)
        trimmed.t = trimmed.t[mask]
        trimmed.nt = trimmed.t.size
        # svd
        trimmed.svd_t, trimmed.svd_S_all, trimmed.svd_wl_T, trimmed.svd_n, trimmed.svd_sigma= TA_class_svd(trimmed.data.T, svd_min_var, svd_comp_range, trig_svd_manual_component)
        # adjust sign
        for j in range(trimmed.svd_n):
            # get signature time range
            t0id = hyb.numpy_nearest(trimmed.t, signature_time_range[0], 'id')
            t1id = hyb.numpy_nearest(trimmed.t, signature_time_range[1], 'id')
            # get time integration in signature time range
            sig_inte = np.trapezoid(trimmed.svd_t[t0id:t1id, j])
            svd_posneg = np.sign(sig_inte) if np.abs(sig_inte) > 1e-10 else 1     # guard against 0
            trimmed.svd_t[:,j] = trimmed.svd_t[:,j] * svd_posneg
            trimmed.svd_wl_T[j,:] = trimmed.svd_wl_T[j,:] * svd_posneg
        # fine, I still need the significance...
        significance = trimmed.svd_S_all**2
        significance = significance / np.sum(significance)
        trimmed.svg_S_sig = significance
        # reconstruct data
        trimmed.svd_reconstructed_data = np.dot(trimmed.svd_t, np.dot(trimmed.svd_sigma, trimmed.svd_wl_T)).T
        # visualize
        if svd_visualization == True:
            svd_fig, svd_ax = plt.subplots(2, 2, num=1, dpi = 150, figsize=[8, 6])
            # 2d image
            norm = hyb.norm_include_zero_pct(trimmed.data, 1)
            svd_ax[0,0].contourf(trimmed.wl, trimmed.t, trimmed.data.T, 256, cmap = cmap, norm = norm)
            svd_ax[0,0].set_title("Raw")
            norm = hyb.norm_include_zero_pct(trimmed.svd_reconstructed_data, 1)
            svd_ax[0,1].contourf(trimmed.wl, trimmed.t, trimmed.svd_reconstructed_data.T, 256, cmap = cmap, norm = norm)
            svd_ax[0,1].set_title("SVD_reconstructed")
            # 1d wl component
            for j in range(trimmed.svd_n):
                svd_ax[1,1].plot(trimmed.t, trimmed.svd_t[:,j], label = f"{trimmed.svg_S_sig[j]:.3f}", alpha = 0.5)
                svd_ax[1,0].plot(trimmed.wl, trimmed.svd_wl_T[j,:], label = f"{trimmed.svg_S_sig[j]:.3f}", alpha = 0.5)
                     
            svd_ax[1,0].legend()
            svd_ax[1,0].set_title("wavelength component")
            svd_ax[1,1].legend()
            svd_ax[1,1].set_title("Time component")
            
            svd_fig.suptitle(f"{trimmed.name}, SVD reconstruct\nsvd_n = {trimmed.svd_n}")
            svd_fig.tight_layout()
            # plt.show(block=True)
            svd_fig.savefig(f"{svd_folder}//{trimmed.name}_SVD reconstruct.png")
            # svd_fig.clf()   # TODO: why not use close fig?
            plt.close(svd_fig)
        # save
        # t
        svd_t = np.zeros([trimmed.nt, trimmed.t.shape[0]+1])
        svd_t[:,0] = trimmed.t
        svd_t[:,1:] = trimmed.svd_t
        np.savetxt(f"{svd_folder}//{trimmed.name}_t.txt", svd_t)
        # S and sig
        Ssig = np.stack((np.arange(0, trimmed.svd_S_all.size, 1), trimmed.svd_S_all, trimmed.svg_S_sig), axis = 1)
        np.savetxt(f"{svd_folder}//{trimmed.name}_S.txt", Ssig)
        
        svd_wl_out = np.zeros([trimmed.nwl, trimmed.nwl+1])
        svd_wl_out[:,0] = trimmed.wl
        svd_wl_out[:,1:] = trimmed.svd_wl_T.T
        np.savetxt(f"{svd_folder}//{trimmed.name}_wl.txt", svd_wl_out)
        
        hyb.save_combined_matrix(trimmed.svd_reconstructed_data, trimmed.wl, trimmed.t, f'{svd_folder}\\{trimmed.name}_reconstruct.txt', False)
        
        svd[i] = trimmed
    print("SVD complete")

    #%% Pickle
    with open(f"{svd_folder}\\svd_input.pkl", "wb") as file:
    # Use pickle.dump() to serialize and save the object to the file
        pickle.dump(sm, file)
    with open(f"{svd_folder}\\svd_output.pkl", "wb") as file:
    # Use pickle.dump() to serialize and save the object to the file
        pickle.dump(svd, file)
    print("Pickle complete")

    #%% End
    print("Job done!")
