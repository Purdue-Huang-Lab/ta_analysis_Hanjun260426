# -*- coding: utf-8 -*-
"""
Task:
    Import: Read, smooth, output of TA data
    
    Read: SurfaceXplorer fitted data
    Write: save in numpy and txt format

    v1: code made
"""
#%% Import
import sys
sys.path.append(r'F:\OneDrive - purdue.edu\Pycharm Repository\TAM-code') 
from tqdm import tqdm as tqdm
from datetime import datetime
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import glob
import os
import hy_basic as hyb
import pickle 
from scipy.ndimage import uniform_filter

#%% define TA class
class TA_data:

    def __init__(self, filename, t, wl, DA):
        self.filename = filename
        self.t = t
        self.wl = wl
        self.DA = DA
        self.n_t = len(t)
        self.n_wl = len(wl)
        # Check if dA is a numpy array and is 2-dimensional
        if not isinstance(DA, np.ndarray):
            raise TypeError("DA must be a numpy array.")
        if DA.ndim != 2:
            raise ValueError("DA must be a 2D array.")

        # Check if dA has the correct shape
        if DA.shape != (self.n_t, self.n_wl):
            raise ValueError(f"DA shape must be ({self.n_t}, {self.n_wl}), but got {DA.shape}.")
        # Current issue: the class is not viewable by Spyder variable explorer            
        self.cut_nan_from_t()
        
    def smooth(self, sm_point = 9):
        # make another TA_data_class instance, where the DA is smoothed.
        smoothed = np.zeros_like(self.DA)
        for i in tqdm(range(self.n_t)):
            smoothed[i,:] = smooth_1D_nan(self.DA[i,:], sm_point)
        TA_smoothed =  TA_data(self.filename, self.t, self.wl, smoothed)
        return TA_smoothed
    
    def pack_TA(self):
        # pack the TA data into a 2D numpy matrix. Return this matrix.
        packed_data = np.zeros([self.n_t+1, self.n_wl+1])
        packed_data[0,1:] = self.wl
        packed_data[1:,0] = self.t
        packed_data[1:,1:] = self.DA
        return packed_data
    
    def cut_nan_from_t(self):
        # remove all time that contain at least 1 nan.
        self.DA_cut = self.DA[~np.isnan(self.DA).any(axis=1)]
        self.t_cut = self.t[~np.isnan(self.DA).any(axis=1)]
        self.n_t_cut = self.t_cut.shape

#%% define functions
def read_TA(dir_file):
    # read file into lines
    with open(dir_file, 'r') as f:
        lines = f.readlines()
    # filter out ending comments
    lines_filtered = [line for line in lines if len(line) >= 300]   # 300 might be needed to change if time range is very small
    
    # initialize
    length = len(lines_filtered)
    wl_list = []
    DA_list = []
    for i in range(length):
        line_temp = lines_filtered[i].strip('\n')
        line_temp = line_temp.split(',')
        line_temp = [float(l) for l in line_temp]
        if i == 0:
            time_array = np.array(line_temp[1:], dtype=float)
        else:
            DA_list.append(line_temp[1:])
            wl_list.append(line_temp[0])
    wl_array = np.array(wl_list, dtype = float)
    DA_array = np.array(DA_list, dtype = float)
    DA_array = DA_array.T
    # get file name
    _, file_name_with_extension = os.path.split(dir_file)
    file_name, _ = os.path.splitext(file_name_with_extension)
    
    # write TA class
    TA_temp = TA_data(file_name, time_array, wl_array, DA_array)
    return TA_temp

def smooth_1D_nan(data, sm_n_point):
    # pad
    data_reflected = np.pad(data, pad_width=sm_n_point//2, mode='reflect')
    # initialize
    smoothed_array = np.full_like(data, np.nan)
    # loop
    for i in range(len(data)):
        if np.isnan(data[i]):
            continue
        window = data_reflected[i:i + sm_n_point]  # Get the window
        smoothed_array[i] = np.nanmean(window)  # Compute mean, ignoring NaN
    return smoothed_array

def TA_class_svd(DA_cut, S_cutoff_ratio = 0.1, S_max_component = 3, user_choose_component = False):        
    """
    Perform Singular Value Decomposition (SVD) on a TA (Time-Resolved Absorption) data array.
    
    This function takes the input TA data (`DA_cut`) and applies SVD to it. The SVD decomposition splits 
    the data into three matrices: t, S_all, and wl_T, where t represents the time-dependent components, 
    S_all holds the singular values (which represent the strength of the corresponding components), 
    and wl_T corresponds to the wavelength-dependent components (transposed).
    
    The function allows the user to choose how many components to retain based on the singular values 
    (`S_all`). Either the number of components is automatically determined by a cutoff threshold 
    (`S_cutoff_ratio`) and a maximum number of components (`S_max_component`), or the user is prompted 
    to choose the number of components interactively.
    
    Parameters:
    ----------
    DA_cut : numpy.ndarray
        2D array of the TA data that needs to be decomposed, where each row typically corresponds 
        to a time delay, and each column corresponds to a wavelength or energy.
    
    S_cutoff_ratio : float, optional, default=0.1
        The ratio of the maximum singular value used as a threshold to decide how many singular values 
        (components) to retain. Singular values below this threshold are discarded.
    
    S_max_component : int, optional, default=3
        The maximum number of components to retain after SVD. This limits the number of components 
        regardless of the singular value threshold.
    
    user_choose_component : bool, optional, default=False
        If True, the function will display the first 10 singular values and prompt the user to 
        manually input the number of components to retain. If False, the number of components 
        is automatically determined based on `S_cutoff_ratio` and `S_max_component`.
    
    Returns:
    -------
    t : numpy.ndarray
        The time-dependent component matrix from the SVD decomposition.
    
    S_all : numpy.ndarray
        Array of singular values from the SVD decomposition, representing the strength of each 
        corresponding component.
    
    wl_T : numpy.ndarray
        The transposed wavelength-dependent component matrix from the SVD decomposition.
    
    svd_n : int
        The number of components retained based on either the automatic thresholding or 
        the user's choice.
    
    sigma : numpy.ndarray
        Diagonal matrix of singular values after applying the component cutoff.
    
    Notes:
    -----
    - The SVD is performed using `np.linalg.svd`, and `wl_T` is returned transposed.
    - The function supports interactive component selection via plotting and manual input.
    """
    # note that wl_T is transposed
    t, S_all, wl_T = np.linalg.svd(DA_cut)
    # cut excess component; 
    # Count how many component is over the cutoff threshold
    if user_choose_component == False:
        n_cutoff = np.count_nonzero(S_all > S_cutoff_ratio * np.max(S_all))
        svd_n = np.min([n_cutoff, S_max_component])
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

def func_pack_TA(t, wl, DA):
    # pack the TA data into a 2D numpy matrix. Return this matrix.
    packed_data = np.zeros([t.shape[0]+1, wl.shape[0]+1])
    packed_data[0,1:] = wl
    packed_data[1:,0] = t
    packed_data[1:,1:] = DA
    return packed_data   
#%% parameters
sm_n = 5
svd_cutoff = 0.1
svd_max_component = 3
svd_manual_component = False
svd_visualization = True
#%% Main
if __name__ == '__main__':
    #%% Read
    
    dir_folder = hyb.GUI_qt_get_dir()
    # dir_folder = r'F:/OneDrive - purdue.edu/Data/Optical Spectra/TA/240921 Yuanhao/treat'
    dir_output = dir_folder + r"/py_processed/test_SVD" 
    hyb.check_make_dir(dir_output)
    data_list = glob.glob(dir_folder + "/*.csv")
    n_file = len(data_list)
    raw_data = []
    for i in tqdm(range(n_file)):
        raw_data.append(read_TA(data_list[i]))
    # smooth
    print("Start smoothing:")
    sm_data = [x.smooth(sm_n) for x in raw_data]
    #%% SVD
    #TODO: I will move this to a new script later. I keep this here for testing purpose
    svd_folder = dir_output + '//svd_3component'
    hyb.check_make_dir(svd_folder)
    plt.close('all')
    matplotlib.use('agg')
    for i in tqdm(range(n_file)):
        sm_data[i].svd_t, sm_data[i].svd_S_all, sm_data[i].svd_wl_T, sm_data[i].svd_n, sm_data[i].svd_sigma= TA_class_svd(sm_data[i].DA_cut,svd_cutoff,svd_max_component,svd_manual_component)
        sm_data[i].svd_DA = np.dot(sm_data[i].svd_t, np.dot(sm_data[i].svd_sigma, sm_data[i].svd_wl_T))
        # visualize
        if svd_visualization == True:
            svd_fig, svd_ax = plt.subplots(2, 2, num=1, dpi = 150, figsize=[1600/150, 1200/150])
            # 2d image
            svd_ax[0,0].contourf(sm_data[i].wl, sm_data[i].t_cut, sm_data[i].DA_cut, 256)
            svd_ax[0,0].set_title("Raw")
            svd_ax[0,1].contourf(sm_data[i].wl, sm_data[i].t_cut, sm_data[i].svd_DA, 256)

            svd_ax[0,1].set_title("SVD_reconstructed")
            # 1d wl component
            for j in range(sm_data[i].svd_n):
                temp_n_t0 = hyb.numpy_nearest(sm_data[i].t_cut, 0, 'id')
                if np.mean(sm_data[i].svd_t[temp_n_t0+2 : ,j]) < 0:
                    svd_posneg = -1 
                else:
                    svd_posneg = 1
                svd_ax[1,1].plot(sm_data[i].t_cut, sm_data[i].svd_t[:,j] * svd_posneg, label = f"{sm_data[i].svd_S_all[j]:.3f}")
                svd_ax[1,0].plot(sm_data[i].wl, sm_data[i].svd_wl_T[j,:] * svd_posneg, label = f"{sm_data[i].svd_S_all[j]:.3f}")
                     
            svd_ax[1,0].legend()
            svd_ax[1,0].set_title("wavelength component")
            svd_ax[1,1].legend()
            svd_ax[1,1].set_title("Time component")
            
            svd_fig.suptitle(f"{sm_data[i].filename}, SVD reconstruct\nsvd_n = {sm_data[i].svd_n}")
            svd_fig.tight_layout()
            # plt.show(block=True)
            svd_fig.savefig(f"{svd_folder}//{sm_data[i].filename}_SVD reconstruct.png")
            svd_fig.clf()
        # save
        svd_t_out = np.zeros([sm_data[i].t_cut.shape[0], sm_data[i].t_cut.shape[0]+1])
        svd_t_out[:,0] = sm_data[i].t_cut
        svd_t_out[:,1:] = sm_data[i].svd_t
        np.savetxt(f"{svd_folder}//{sm_data[i].filename}_t.txt", svd_t_out)

        np.savetxt(f"{svd_folder}//{sm_data[i].filename}_S.txt", sm_data[i].svd_S_all)
        
        svd_wl_out = np.zeros([sm_data[i].n_wl, sm_data[i].n_wl+1])
        svd_wl_out[:,0] = sm_data[i].wl
        svd_wl_out[:,1:] = sm_data[i].svd_wl_T.T
        np.savetxt(f"{svd_folder}//{sm_data[i].filename}_wl.txt", svd_wl_out)
        svd_rc_DA = func_pack_TA(sm_data[i].t_cut, sm_data[i].wl, sm_data[i].DA_cut)
        np.savetxt(f"{svd_folder}//{sm_data[i].filename}_reconstruct.txt", svd_rc_DA)

    #%% save to txt
    print("\nSaving")
    for i in tqdm(range(n_file)):
        temp_write = raw_data[i].pack_TA()
        np.savetxt(f"{dir_output}//{raw_data[i].filename}.txt", temp_write)
        np.savetxt(f"{dir_output}//{raw_data[i].filename}_transposed.txt", temp_write.T)
        temp_write = sm_data[i].pack_TA()
        np.savetxt(f"{dir_output}//{raw_data[i].filename}.txt", temp_write)
        np.savetxt(f"{dir_output}//{raw_data[i].filename}_transposed.txt", temp_write.T)
    #%% Pickle
    with open(f"{dir_output}\\raw_data.pkl", "wb") as file:
    # Use pickle.dump() to serialize and save the object to the file
        pickle.dump(raw_data, file)
    with open(f"{dir_output}\\sm_data.pkl", "wb") as file:
    # Use pickle.dump() to serialize and save the object to the file
        pickle.dump(sm_data, file)
    #%% End
    print("Job done!")
