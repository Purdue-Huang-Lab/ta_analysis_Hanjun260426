'''
This code read direct output from "godzila" and process the data

## WORKFLOW ##
1. read
2. crop to wl
3. flip detection and subtraction
4. bg subtraction
5. t0 determination (manual)
6. Chirp correction
7. 2D smooth
8. Preview
9. Output

Note:
    this code will work based on a 'TA' class. It will contain some basic informations including:
        1. Name
        2. WL
        3. Time (WL and Time are 1D np arrays)
        4. Data
        5. Comment
    I should learn from previous problem with TAM class that I shouldn't put too much methods into this class.
    Only pack the MOST relevant methods, like I/O and plot.
Output: 2D matrix; Each column is a wavelength, each row is a time
'''

#%% import
import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import median_filter
from scipy.ndimage import uniform_filter1d

import os
from hytools import hy_basic as hyb
from hytools import hy_fit
from glob import glob as glob

import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('qtagg')

#%% define TA class
class TA:
    def __init__(self, name, t, wl, data):
        # check size
        if wl.size != data.shape[0]:
            raise ValueError(f"wl size {wl.size} not equal to data size {data.shape[0]}")
        if t.size != data.shape[1]:
            raise ValueError(f"t size {t.size} not equal to data size {data.shape[1]}")
        self.name = name
        self.t = t
        self.wl = wl
        self.data = data
        self.comment = ''
        self.nt = t.size
        self.nwl = wl.size
        
    def t_crop(self, t_range:tuple) -> None:
        '''
        Crop current object to certain time range. Argument t_range must be a 2-element tuple
        '''
        if not (isinstance(t_range, tuple) and len(t_range) == 2):
            raise ValueError('t_range argument should be a tuple with 2 element')
        id0 = hyb.numpy_nearest(self.t, t_range[0], 'id')
        id1 = hyb.numpy_nearest(self.t, t_range[1], 'id')
        t0 = self.t[id0]
        t1 = self.t[id1]
        self.t = self.t[id0:id1]
        self.data = self.data[:,id0:id1]
        self.nt = self.t.size
        self.comment += f'Time cropped: from {t0} to {t1}\n'
        
    def wl_crop(self, wl_range:tuple) -> None:
        '''
        Crop current object to certain wavelength range. Argument wl_range must be a 2-element tuple
        '''
        if not (isinstance(wl_range, tuple) and len(wl_range) == 2):
            raise ValueError('wl_range argument should be a tuple with 2 element')
        id0 = hyb.numpy_nearest(self.wl, wl_range[0], 'id')
        id1 = hyb.numpy_nearest(self.wl, wl_range[1], 'id')
        wl0 = self.wl[id0]
        wl1 = self.wl[id1]
        self.wl = self.wl[id0:id1]
        self.data = self.data[id0:id1,:]
        self.nwl = self.wl.size
        self.comment += f'Wavelength cropped: from {wl0} to {wl1}\n'
        
def get_representative_wl(TAobj: TA, n:int = 3, prominence: float = 0, distance: int = 5):
    # find the n-most important wavelengths, ordered by their prominence
    # collapse 2D matrix to wl axis
    spec = np.sum(np.abs(TAobj.data), 1) / TAobj.nt
    wl = TAobj.wl
    # positive peak
    peak_idx, properties  = find_peaks(spec, height = (None, None), prominence=prominence, distance=distance)
    if len(peak_idx) == 0:
        return [], {}
    # Get prominences and sort by them
    prominences = properties['prominences']
    sorted_indices = prominences.argsort()[::-1]  # Descending order

    # Select top n
    top_n = sorted_indices[:n]
    top_peaks = peak_idx[top_n]

    # Also return the corresponding properties
    top_properties = {key: val[top_n] for key, val in properties.items()}

    return top_peaks, top_properties

def get_representative_kinetic(TAobj:TA):
    peaks, properties = get_representative_wl(TAobj)
    return TAobj.wl[peaks], TAobj.data[peaks,:]

def flip_signal_detection(TAobj: TA, tolerance: float, neighbors: int) -> None:
    pass
         
#%% some functions
def check_filelist(dir_in, extension):
    flist = glob(f'{dir_in}\\*.{extension}')
    nfile = len(flist)
    filenames = [None] * nfile
    for i in range(nfile):
        filenames[i], _ = os.path.splitext(os.path.basename(flist[i]))
    return flist, filenames
#%% params
if __name__ == '__main__':
    matplotlib.use('qtagg')
    dir_in = hyb.GUI_qt_get_dir()
    # dir_in = 'test'    # temp for testing
    t_crop_range = None           # range for time crop; must be a 2 element tuple; None to skip
    wl_crop_range = (500, 700)  # range for wavelength crop; must be a 2 element tuple; None to skip
    #%% load
    # get file list
    flist, fnames = check_filelist(dir_in, 'csv')
    nfiles = len(fnames)
    # make TA object
    TA_raw = [None] * nfiles
    for i in range(nfiles):
        # load from np
        tempmat = np.loadtxt(flist[i], delimiter=',', dtype = 'float')
        tempt = tempmat[0,1:]
        tempwl = tempmat[1:,0]
        tempmat = tempmat[1:,1:]
        TA_raw[i] = TA(fnames[i],tempt, tempwl, tempmat)
    #%% crop
    for i in range(nfiles):
        # might manage it later to do data by data change
        if t_crop_range is not None:
            TA_raw[i].t_crop(t_crop_range)
        if wl_crop_range is not None:
            TA_raw[i].wl_crop(wl_crop_range)
    print("Crop complete.")
    #%% flip detection
    # get kinetic
    flip_sensitivity = 3    # factor determining sensitivity for flip detection
    flag_user_confirm = True    # plot the result out and ask user to confirm
    def update_error_lines(vlines, new_x, ax):
        # stupid mpl doesn't have a built-in function to update vlines......
        ymin, ymax = ax.get_ylim()
        segments = [[(x, ymin), (x, ymax)] for x in new_x]
        vlines.set_segments(segments)
        

    plt.close('all')
    for i in range(nfiles):
        key_wl, key_data = get_representative_kinetic(TA_raw[i])
        n_rep = key_data.shape[0]   # number of representative traces
        expected_med = median_filter(key_data, size=11, axes=1)     # expected value
        diff = key_data - expected_med  # deviation
        # get local std
        sq_diff = (key_data - expected_med) ** 2
        local_var = uniform_filter1d(sq_diff, size=11, axis=1, mode='reflect')
        local_std = np.sqrt(local_var)
        
        # Identify local outliner for traces
        is_outlier = np.abs(diff) > flip_sensitivity * local_std  # shape: (n_traces, n_timepoints)
        flagged_count = np.sum(is_outlier, axis=0)
        error_idx = np.where(flagged_count >= (n_rep // 2))[0]
        # we know the 2nd point is always wrong...
        error_idx = np.append(error_idx,1)
        n_error = len(error_idx)
        if flag_user_confirm == True:
            plt.ioff()
            matplotlib.use('qtagg')
            
            fig, ax = plt.subplots(figsize = (8,6))
            ax.set_xlabel("Time (ps)")
            ax.set_ylabel("Intensity (mOD)")
            kinetics = [None] * n_rep
            for j in range(n_rep):
                kinetics[j], = ax.plot(TA_raw[i].t, key_data[j], marker='o', markersize = 3, zorder=2)
            ymin, ymax = plt.ylim()
            error_lines = ax.vlines(TA_raw[i].t[error_idx], ymin, ymax, zorder=3, color = [1,0,0,0.5])
            fig.suptitle(f'Total error frame counts = {n_error}\n Leftclick to add pts, rightclick to remove.Close after finish.')
            
            # handle clicks
            def on_click(event):
                global n_error, errorlines, error_idx
                if event.canvas.toolbar.mode != '': # Ignore click if using zoom/pan
                    return  

                if event.inaxes == ax:                        
                    if event.button == 1:  # Left-click: Select point
                        # Get data from the highlighted line
                        x_data = kinetics[0].get_xdata()
                        # Find the closest x-data point to the clicked x position
                        dist = np.abs(x_data - event.xdata)
                        nearest_idx = np.argmin(dist)
                        # add the x to the error list
                        n_error += 1
                        error_idx=np.append(error_idx, nearest_idx)
                        # reset errorlines
                        update_error_lines(error_lines, TA_raw[i].t[error_idx], ax)           
                        print(f"Added: {TA_raw[i].t[nearest_idx]}. {n_error} total")
                        
                    elif event.button == 3:  # Right-click: Remove nearest point
                        if n_error > 0:
                            dist = np.abs(TA_raw[i].t[error_idx] - event.xdata)
                            nearest_idx = np.argmin(dist)

                            n_error -= 1  # Move back in the array
                            print(f"Deleted: {TA_raw[i].t[error_idx[nearest_idx]]}. {n_error} total")
                            error_idx = np.delete(error_idx, nearest_idx)
                            update_error_lines(error_lines, TA_raw[i].t[error_idx], ax)           

                        else:
                            print('No lines to be deleted')
                    plt.draw()
            fig.canvas.mpl_connect("button_press_event", on_click)
            plt.show(block=True)
            plt.close('all')
        TA_raw[i].t = np.delete(TA_raw[i].t, error_idx)
        TA_raw[i].nt -= n_error

    #%% rough t0 estimation
    #TODO: I have no fucking idea how to do this.
