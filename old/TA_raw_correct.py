# -*- coding: utf-8 -*-
"""
Created on Fri Oct  4 17:11:42 2024

@author: YangH
Scan raw TA csv by the funny godzilla program, detect and delete all inverted data 
write clean TA file
"""
#%% import
import sys
sys.path.append(r'F:\OneDrive - purdue.edu\Pycharm Repository\TAM-code') 
from tqdm import tqdm as tqdm
import glob
import os
import hy_basic as hyb
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

#%% define class
class rawTA:
    def __init__(self, filename, matrix):
        self.name = str(filename)
        self.data = matrix[1:,1:].T
        self.t = matrix[0,1:]
        self.wl = matrix[1:,0]
        self.n_t = self.t.shape[0]
        self.n_wl = self.wl.shape[0]

#%% function


def find_jump(array, tol = 3, window = 7):
    # need hyb
    # use a rolling window, figure out elements larger than tol * MAD
    l_a = array.shape[0]
    
    def MAD(array):
        median = np.median(array)
        return np.median(np.abs(array - median))
    list_result = []
    
    for i in tqdm(range(l_a - (window-1))):
        ar_wd = hyb.windowed_array_bounce(array, window, i)
        wd_MAD = MAD(ar_wd)
        if array[i] / wd_MAD >= tol:
            list_result.append(i)
            
    return np.array([list_result])
#%% main
if __name__ == '__main__':
    #%% parameters
    wl_range = [500, 700]   # wavelength cut range
    
    #%% read
    # dir_folder = hyb.GUI_tk_get_dir()
    dir_folder = r'F:/OneDrive - purdue.edu/Data/Optical Spectra/TA/230414 3Tn2 and MSBT/raw'
    data_list = glob.glob(dir_folder + "/*.csv")
    n_file = len(data_list)
    raw_data = []
    for i in tqdm(range(n_file)):
        _, file_name_temp_with_extension = os.path.split(data_list[i])
        file_name_temp, _ = os.path.splitext(file_name_temp_with_extension)

        temp_mat = np.genfromtxt(data_list[i], delimiter=',')
        raw_data.append(rawTA(file_name_temp, temp_mat))
    #%% cut
    for irawTA in raw_data:
        id1 = hyb.numpy_nearest(irawTA.wl, wl_range[0],'id')
        id2 = hyb.numpy_nearest(irawTA.wl, wl_range[1],'id')
        irawTA.wl = irawTA.wl[id1: id2]
        irawTA.data = irawTA.data[:, id1: id2]
        irawTA.n_wl = irawTA.data.shape[1]
        #%% check sync errors
        # identify wl with strongest intensity
        wl_abs_int = np.sum(np.abs(irawTA.data), axis = 0)
        wl_int_max_id = np.argmax(wl_abs_int)
        outlier = find_jump(irawTA.data[:,wl_int_max_id],1,13)