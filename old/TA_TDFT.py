# -*- coding: utf-8 -*-
"""
Created on Mon Mar 31 17:32:46 2025

@author: YangH

Do TDFT based on 2D TA matrice
Input:
    a sinlge TA object, representing the fitting residue. 
    a list of wavelengths that need to run TDFT.
Output:
    in a folder with the same name of original file, write 1 .txt file for each wavelength
"""

#%% import
import numpy as np
import sys
import os
from scipy.interpolate import interp1d
from scipy.signal import stft

import matplotlib
import matplotlib.pyplot as plt

import hy_basic as hyb
from TA_class import TA

#%% functions
def find_short_t_id(t, early_t_threhold = 1.5, t0_threhold = 1):
    t0id = hyb.numpy_nearest(t, t0_threhold, 'id', 1)
    dt = np.diff(t)
    t1id = np.where(dt > early_t_threhold)[0][0]+1
    return t0id, t1id
#%% read
def main(filelist = None, wl_list = None, windows = 8, ovlp = 0.5):
    '''
    Arguments:
        filelist: a list of files, representing NOT transposed residue files
        wl_list: a .txt file containing wavelength-of-interest for each file. Should have exactly n rows, each rows with a few wavelengths, delimited by ','. 
            If wl_list is None, the scirpt will search for a file named 'wl_list' in the current folder; 
        windows:    unit in ps
        hops:       unit in ps
    '''
    # prerun checks
    if filelist is None:
        raise ValueError("Filelist is None")
    nfile = len(filelist)
    filenames = [None] * nfile
    raw = [None] * nfile
    # read file
    for i in range(nfile):
        filenames[i], _ = os.path.splitext(os.path.basename(filelist[i]))   # get name
        data = np.genfromtxt(filelist[i], delimiter='\t', filling_values=np.nan)
  # load
        t = data[0,1:]
        wl = data[1:,0]
        data = data[1:,1:]
        raw[i] = TA(filenames[i], t, wl, data)  # make TA object
    # read wavelength
    if wl_list is None:
        dir_in = os.path.dirname(filelist[0])
        f_wl_list = f'{dir_in}\\wl_list.txt'
    else:
        f_wl_list = wl_list
    with open(f_wl_list, 'r') as wlfile:
        for i in range(nfile):
            temp_timetext = wlfile.readline()
            wls = np.array([float(item.strip()) for item in temp_timetext.split(',') if item.strip()])
            raw[i].wloi = wls
    #%% TDFT
    plt.close('all')
    for i in range(nfile):
        # get t range

        t0id, t1id = find_short_t_id(raw[i].t, 1.5, 1)
        t = raw[i].t[t0id : t1id]
        # get wavelength and traces
        n_traces = raw[i].wloi.size
        wl_ids = [None] * n_traces
        traces = [None] * n_traces
        for j in range(n_traces):
            wl_ids[j] = hyb.numpy_nearest(raw[i].wl, raw[i].wloi[j], 'id')
            traces[j] = raw[i].data[wl_ids[j], t0id : t1id]
        # interpolation
        dt = np.diff(t)
        t_step = np.median(dt)
        fs = 1 / t_step
        # get window and hop in indice
        win_id = int(windows * fs)
        tdft_t = np.arange(min(t), max(t), t_step)     # new t
        
        # interpolate and spectrogram
        tdft_traces = [None] * n_traces
        raw[i].tdft_spec = [None] * n_traces 
        raw[i].tdft_f = [None] * n_traces 
        raw[i].tdft_t = [None] * n_traces 
        for j in range(n_traces):
            interp_func = interp1d(t, traces[j], kind='linear',bounds_error=False, fill_value='extrapolate')
            tdft_traces[j] = interp_func(tdft_t)  
            # test save
            raw[i].traces = tdft_traces
            raw[i].t_interp = tdft_t

            # spectrogram
            raw[i].tdft_f[j], raw[i].tdft_t[j], raw[i].tdft_spec[j] = stft(tdft_traces[j], fs = fs, window = 'hann', nperseg = win_id, noverlap = int(np.round(ovlp * win_id)), boundary = None, padded = False)
    #%% save
    dir_out =              
#%% test
    i=0
    plt.plot(raw[i].t_interp, raw[i].traces[0])
    fig, ax = plt.subplots()
    ax.pcolormesh(raw[i].tdft_t[j], raw[i].tdft_f[j], np.abs(raw[i].tdft_spec[j]), shading='nearest')
    plt.show()
    
#%% main
if __name__ == '__main__':
    # main param
    manual_filelist = hyb.GUI_qt_get_file_with_types('Select NOT transposed residue files')
    manual_windows = 16
    manual_ovlp = 0.5
    main_params = {
        'filelist':     manual_filelist,
        'windows':      manual_windows,
        'ovlp':         manual_ovlp
        }
    main(**main_params)
    sys.exit()