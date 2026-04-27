'''
This is adapted from an ealier matlab code
1. Smooth
2. Expotential fitting wavelength-by-wavelength
3. FFT on the residue
In the future we should combine the SVD and TDFFT here as well
'''

import sys
import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
import datetime

import os
from hytools import hy_basic as hyb
from hytools import hy_fit as hyf
from hytools import hy_plot as hyp
from glob import glob as glob
from tqdm import tqdm as tqdm
import pickle

import matplotlib
import matplotlib.pyplot as plt
import TA_class  
from TA_class import TA
#%% functions
def check_filelist(dir_in, extension):
    flist = glob(f'{dir_in}\\*.{extension}')
    flist = hyb.sort_by_leading_number(flist)
    nfile = len(flist)
    filenames = [None] * nfile
    for i in range(nfile):
        filenames[i], _ = os.path.splitext(os.path.basename(flist[i]))
    return flist, filenames

def load_csv_with_trailing_garbage(filepath, delimiter=','):
    with open(filepath, 'r') as f:
        lines = []
        expected_ncols = None
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            split_line = stripped.split(delimiter)
            if expected_ncols is None:
                expected_ncols = len(split_line)
            if len(split_line) != expected_ncols:
                break  # Stop at first malformed line
            lines.append(line)

    from io import StringIO
    return np.genfromtxt(StringIO(''.join(lines)), delimiter=delimiter)

def nan_gaussian_filter1d(arr, sigma, axis):
    '''
    gaussian filter that ignore Nan

    Parameters
    ----------
    arr : TYPE
        DESCRIPTION.
    sigma : TYPE
        DESCRIPTION.
    axis : TYPE
        DESCRIPTION.

    Returns
    -------
    result : TYPE
        DESCRIPTION.

    '''
    # Create a mask of valid (non-NaN) values
    valid = ~np.isnan(arr)

    # Replace NaNs with 0
    arr_filled = np.where(valid, arr, 0)

    # Apply Gaussian filter to the filled data and the mask
    smoothed = gaussian_filter1d(arr_filled, sigma=sigma, axis=axis, mode='reflect')
    weights = gaussian_filter1d(valid.astype(float), sigma=sigma, axis=axis, mode='reflect')

    # Normalize the result to account for missing data
    with np.errstate(invalid='ignore', divide='ignore'):
        result = smoothed / weights
    result[weights == 0] = np.nan  # retain NaNs where all inputs were NaN
    return result

#%% main
if __name__ == '__main__':
    plt.close('all')
    matplotlib.use('qtagg')
    #%% parameter
    dir_in = hyb.GUI_qt_get_dir(prompt="Select input directory", remember = True)
    # dir_in = 'test'    # temp for testing
    sm_sigma = 5.6        # sigma for smooth. Note that roughly window = sigma*2.4, wl = window*0.37 wl = sigma * 0.89
    fit_t0 = 1.5
    fit_t1 = None
    fitfunc = hyf.exp_ne_wrapper(3)
    # get some params from fitfunc
    n_param = fitfunc.n_param
    fit_p0 = np.array([0.005, 5, 0.001, 100, 1e-4, 500, 0])
    # fit_p0 = None

    # FFT params
    flag_fft = True
    early_time_threshold = 1.5     # threshold to determine time step jump. First interval larger than threshold is determined as the jump
    fft_t0 = 1.5
    
    dir_out = f'{dir_in}\\py_output_sig5_6_250518'
    #%% read
    flist, fname = check_filelist(dir_in, "csv")    # read all csv files
    nfile = len(flist)
    raw = [None] * nfile
    for i in range(nfile):
        tempmat = load_csv_with_trailing_garbage(flist[i])
        tempt = tempmat[0,1:]
        tempwl = tempmat[1:,0]
        tempmat = tempmat[1:,1:]
        raw[i] = TA(fname[i], tempt, tempwl, tempmat)
        # check if time is ascending
        dt = np.diff(raw[i].t)
        desc_id = np.where(dt <= 0)
        if len(desc_id[0])>0:
            raise ValueError(f"T not in ascending order. filename = {fname[i]}.")
    #%% smooth
    sm = [None] * nfile
    for i, original in enumerate(raw):
        smoothed_data = nan_gaussian_filter1d(original.data, sigma=sm_sigma, axis = 0)
        sm[i] = TA_class.copy_with_new_data(original, smoothed_data)

    #%% fitting
    fitted = [None] * nfile
    residue = [None] * nfile
    r2 = [None] * nfile
    for i in tqdm(range(nfile)):
        last_p0 = fit_p0
        r2[i] = np.zeros(sm[i].nwl)
        if fit_t0 is not None:
            fit_t0id = hyb.numpy_nearest(sm[i].t, fit_t0, 'id')
        else:
            fit_t0id = 0
        if fit_t1 is not None: 
            fit_t1id = hyb.numpy_nearest(sm[i].t, fit_t1, 'id')
        else:
            fit_t1id = sm[i].nt
        data_to_fit = sm[i].data[:,fit_t0id : fit_t1id]
        fitted[i] = TA_class.copy_with_new_data(sm[i], np.full_like(sm[i].data, np.nan))
        residue[i] = TA_class.copy_with_new_data(sm[i], np.full_like(sm[i].data, np.nan))
        fitted[i].params = np.zeros((fitted[i].nwl, n_param))
        fitted[i].stds = np.zeros((fitted[i].nwl, n_param))

        for j in range(sm[i].nwl):
            fit_obj = hyf.fitter_1D(sm[i].name, fitfunc, sm[i].t[fit_t0id : fit_t1id], data_to_fit[j,:], p0 = last_p0, lb=None, hb = None) 
            fit_obj.fit()  
            
            # copy to fit obj
            if fit_obj.status == 1:
                last_p0 = fit_obj.params['value'].to_numpy() # this is used to make fitting faster, because the parameters should not change very dramatically
                # save params
                fitted[i].params[j,:] = fit_obj.params['value'].to_numpy()
                fitted[i].stds[j,:] = fit_obj.params['std'].to_numpy()
                fitted[i].data[j,:] = fitfunc.func(sm[i].t, *fit_obj.params['value'].to_list())
                r2[i][j] = fit_obj.r2
            else:
                # it is possible that param inherency cause problem. So if that failed, will try again with default p0                
                print(f"Parameter inherency failed; Revert to default p0. File #{i}, wavelength {sm[i].wl[j]}\n")
                fit_obj = hyf.fitter_1D(sm[i].name, fitfunc, sm[i].t[fit_t0id : fit_t1id], data_to_fit[j,:], p0 = fit_p0, lb=None, hb = None)
                fit_obj.fit()  

                if fit_obj.status == 1:
                    last_p0 = fit_obj.params['value'].to_numpy() # this is used to make fitting faster, because the parameters should not change very dramatically
                    # save params
                    fitted[i].data[j,:] = fitfunc.func(sm[i].t, *fit_obj.params['value'].to_list())
                    fitted[i].params[j,:] = fit_obj.params['value'].to_numpy()
                    fitted[i].stds[j,:] = fit_obj.params['std'].to_numpy()
                    r2[i][j] = fit_obj.r2
                else:
                    print(f"Fitting failed; File #{i}, wavelength {sm[i].wl[j]}")

        #calculate residue
        residue[i].data = sm[i].data - fitted[i].data
    print('Fitting complete')
    #%% FFT
    fft = [None] * nfile

    if flag_fft is True:
        
        from scipy.stats import mode
        from scipy.interpolate import interp1d
        
        for i in tqdm(range(nfile)):
            # get short time range
            dt = np.diff(sm[i].t)
            t1id = int(np.where(dt > early_time_threshold)[0][0]+1)
            # user defined t0
            t0id = hyb.numpy_nearest(sm[i].t, fft_t0, 'id', direction=1)
            fft_t = sm[i].t[t0id : t1id]
            
            fft_data = residue[i].data[:, t0id : t1id]
            # get t for interpolate
            t_step = np.median(dt[0:t1id])
            fft_t_interp = np.arange(min(fft_t), max(fft_t), t_step)     # try to get the original step
            fft_nt = fft_t_interp.size
            # interpolate
            interp_func = interp1d(fft_t, fft_data, kind='linear', axis=1, bounds_error=False, fill_value='extrapolate')
            fft_data_interp = interp_func(fft_t_interp)  
            # finally, fft time...
            fft_f = np.fft.fftfreq(fft_nt, d=t_step)   # unit in THz
            pos_mask = fft_f >= 0   # ignore negative frequencies
            fft_f = fft_f[pos_mask]   # unit in THz

            fft_wn = fft_f * 33.3   # unit in cm-1

            fft_comp = np.fft.fft(fft_data_interp, axis=1)
            fft_comp = fft_comp[:, pos_mask]
            fft_amp = np.abs(fft_comp)
            fft_phase = np.angle(fft_comp)
            
            # fft[i] = {
            #     'name': sm[i].name,
            #     'amp':  fft_amp,
            #     'phase':fft_phase,
            #     'f':    fft_f[pos_mask],
            #     'wn':   fft_wn[pos_mask],
            #     'nf':   fft_f.size
            #     }
            fft[i] = TA(sm[i].name, fft_wn, sm[i].wl, fft_amp)  # note that in fft object, .t attribute actually point to wavenumber
            fft[i].time_id_range = (t0id, t1id)
            fft[i].phase = fft_phase
            del pos_mask
        print("FFT complete")
    #%% output
    hyb.check_make_dir(dir_out)
    # pickle
    combined_result = {
        'smoothed': sm,
        'fitted': fitted,
        'residue': residue,
        'fft': fft}
    with open(f'{dir_out}\\pickle.pkl', "wb") as file:
        pickle.dump(combined_result, file)
    # save txt
    dir_txt = f'{dir_out}\\txt'
    hyb.check_make_dir(dir_txt)

    for i in tqdm(range(nfile)):
        # save smoothed, fitted, and residue
        hyb.save_combined_matrix(sm[i].data.T, sm[i].t, sm[i].wl, f'{dir_txt}\\#{i:02d}-{fname[i]}_smoothed_T.txt', False)
        hyb.save_combined_matrix(sm[i].data, sm[i].wl, sm[i].t,f'{dir_txt}\\#{i:02d}-{fname[i]}_smoothed.txt', False)
        hyb.save_combined_matrix(fitted[i].data.T, fitted[i].t, fitted[i].wl,f'{dir_txt}\\#{i:02d}-{fname[i]}_fitted_T.txt', False)
        hyb.save_combined_matrix(fitted[i].data, fitted[i].wl, fitted[i].t,f'{dir_txt}\\#{i:02d}-{fname[i]}_fitted.txt', False)
        hyb.save_combined_matrix(residue[i].data.T, residue[i].t, residue[i].wl,f'{dir_txt}\\#{i:02d}-{fname[i]}_residue_T.txt', False)
        hyb.save_combined_matrix(residue[i].data, residue[i].wl, residue[i].t,f'{dir_txt}\\#{i:02d}-{fname[i]}_residue.txt', False)
        # save params
        params_to_txt = np.zeros((fitted[i].nwl, n_param+1))
        params_to_txt[:,0] = fitted[i].wl
        params_to_txt[:,1:] = fitted[i].params
        np.savetxt(f'{dir_txt}\\#{i:02d}-{fname[i]}_params.txt', params_to_txt, header = ",".join(fitfunc.param_name), comments='time,')
        params_to_txt[:,1:] = fitted[i].stds
        np.savetxt(f'{dir_txt}\\#{i:02d}-{fname[i]}_param_stds.txt', params_to_txt, header = ",".join(fitfunc.param_name), comments= 'time,')

        if flag_fft is True:
            hyb.save_combined_matrix(fft[i].data, sm[i].wl, fft[i].t, f'{dir_txt}\\#{i:02d}-{fname[i]}_fftamp.txt', False)
            hyb.save_combined_matrix(fft[i].data.T, fft[i].t, sm[i].wl, f'{dir_txt}\\#{i:02d}-{fname[i]}_fftamp_T.txt', False)
    
    # write comment
    with open(f"{dir_out}\\fitting_condition.txt", 'w') as f:
        lines = f.writelines(
f"""Executed on {datetime.datetime.now().strftime("%Y/%m/%d %H:%M")}
Data file in {dir_in}
method = {fitfunc.__module__}.{fitfunc.__class__}
fit_t_range = {fit_t0} to {fit_t1}
fft_t0 = {fft_t0}""")
                             
    print("Text save complete")
    #%% plot
    for i in tqdm(range(nfile)):
        dir_fig = f'{dir_out}\\fig'
        hyp.prep_drawing(dir_fig)
        fig, axes = plt.subplots(2,3, dpi = 150, figsize = (9,6))
        axes_flat = axes.flatten()
        fig.suptitle(f'{fname[i]}')
        plot_short_range = (sm[i].t[fft[i].time_id_range[0]], sm[i].t[fft[i].time_id_range[1]])

        TA_class.plot(sm[i], fig, axes[0, 0])
        TA_class.plot(sm[i], fig, axes[1, 0], tlimit = plot_short_range)
        TA_class.plot(fitted[i], fig, axes[0, 1])
        TA_class.plot(residue[i], fig, axes[1, 1])

        # axes[1, 1].set_ylim(0, max(fft[i].t)/2)
        # get the time range back... I should probably rework this
        # TA_class.plot(fft[i], fig, axes[1, 2])
        # add title...
        axes[0, 0].set_title('smoothed')
        axes[1, 0].set_title('smoothed, short range')
        axes[0, 1].set_title('fitted')
        axes[1, 1].set_title('residue')

        if flag_fft is True:
            plot_fft, _ = TA_class.plot(fft[i], fig, axes[0, 2])
            plot_fft.set_cmap('viridis')
            axes[0, 2].set_ylabel('Wavenumber (cm-1)')
            axes[0, 2].set_title(f'fft\n Time range = {plot_short_range[0]} to {plot_short_range[1]} ps')
            
            WL, WN = np.meshgrid(fft[i].wl, fft[i].t)
            phase_image = axes[1, 2].pcolormesh(WL, WN, fft[i].phase.T / np.pi * 180, vmin = -180, vmax = 180 , cmap = 'twilight', shading='nearest')
            fig.colorbar(phase_image, extend='both', fraction=0.046, pad=0.04)
            axes[1, 2].set_ylabel('Phase (degree)')
            axes[1, 2].set_title(f'fft\n Time range = {plot_short_range[0]} to {plot_short_range[1]} ps')

        plt.tight_layout()
        fig.savefig(f'{dir_fig}\\#{i:02d}-{fname[i]}_preview.png')
        plt.close('all')
    print("Figure save complete")
    # #%% test
    # dt = [None]*nfile
    # for i in range(nfile):
    #     dt[i] = np.diff(sm[i].t)
    #     error = np.where(dt[i]<0)
    #     print(error)
    # sys.exit()

    #%% finish
    print('Job done!')
#%% load state
def load_state(pkl_file):
    with open(pkl_file, "rb") as file:
        loaded_object = pickle.load(file)
    print("Load complete!")    
    sm = loaded_object['smoothed']
    fitted = loaded_object['fitted']
    residue = loaded_object['residue']
    fft = loaded_object['fft']

    return sm, fitted, residue, fft
    