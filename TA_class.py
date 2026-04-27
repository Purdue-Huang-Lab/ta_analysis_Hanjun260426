# -*- coding: utf-8 -*-
"""
Created on Sat Mar 29 20:07:36 2025

@author: YangH
"""
from hytools import (
    hy_basic as hyb,
    hy_plot as hyp
)
import numpy as np
import copy
import matplotlib.pyplot as plt
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator, interp1d
from glob import glob

#%% TA class
class TA:
    # data in [time, wavelength] format

    def __init__(self, name, t, wl, data):
        
        # check size
        if wl.size != data.shape[1]:
            raise ValueError(f"wl size {wl.size} not equal to data size {data.shape[1]}")
        if t.size != data.shape[0]:
            raise ValueError(f"t size {t.size} not equal to data size {data.shape[0]}")
        self.name = name
        self.t = t     
        self.wl = wl
        self.data = data
        self.comment = ''
        
    # IO operations
    @classmethod
    def from_csv(cls, fdir, name='unnamed', index = 't_wl'):
        tempmat = np.loadtxt(fdir, delimiter=',', dtype = 'float')
        if index in ['t_wl', 'twl']:
            tempt = tempmat[1:,0]
            tempwl = tempmat[0,1:]
            tempmat = tempmat[1:,1:]
        elif index in ['wl_t', 'wlt']:
            tempwl = tempmat[1:,0]
            tempt = tempmat[0,1:]
            tempmat = tempmat[1:,1:].T
        else:
            raise ValueError(f"index type {index} not recognized")
        result = TA(name, tempt, tempwl, tempmat)
        return result
        
    def to_csv(self, fdir, indexing = 't_wl'):
        # save the TA data to a csv file
        if indexing in ['t_wl', 'twl']:
            hyb.save_combined_matrix(self.data, self.t, self.wl, fdir, delimiter=',')   # note that must not use '\t' because of nan
        elif indexing in['wl_t', 'wlt']:
            hyb.save_combined_matrix(self.data.T, self.wl, self.t, fdir, delimiter=',')

    @classmethod
    def average_multiple_csv(cls, fdir_list, name, index = 't_wl'):
        # for now I will assume all data have exactly the same t and wl grids.
        nfile = len(fdir_list)
        temp_TAs = [None] * nfile
        
        for i, fdir in enumerate(fdir_list):
            temp_TAs[i] = cls.from_csv(fdir, name = f'Temp_{i}', index = index)
        
        nt = temp_TAs[0].t.size
        nwl = temp_TAs[0].wl.size
        
        # average
        datas = np.zeros((nt, nwl, nfile))
        for i in range(nfile):
            datas[:,:,i] = temp_TAs[i].data
        avg_data = np.nanmean(datas, axis=2)

        result = cls(name, temp_TAs[0].t, temp_TAs[0].wl, avg_data)
        result.comment = f'Averaged from {nfile} files\n'
        return result

    @classmethod
    def combine_and_average_multiple_csv(cls, fdir_list, name, index='t_wl', t_close_threshold=0.05, wl_close_threshold=0.2):
        from scipy.interpolate import RegularGridInterpolator
        
        def get_unique_nearby(arr, threshold):
            if arr.size == 0: return arr
            arr_s = np.sort(arr)
            # Find gaps larger than threshold
            breaks = np.where(np.diff(arr_s) > threshold)[0] + 1
            # Use the SMALLER value (min) of each cluster as the grid point
            return np.array([g.min() for g in np.split(arr_s, breaks)])

        # 1. Load all files
        nfile = len(fdir_list)
        temp_TAs = [cls.from_csv(f, name=f'Temp_{i}', index=index) for i, f in enumerate(fdir_list)]

        # 2. Create the master "Stitched" grid
        all_t = np.concatenate([ta.t for ta in temp_TAs])
        all_wl = np.concatenate([ta.wl for ta in temp_TAs])
        
        t_unique = get_unique_nearby(all_t, t_close_threshold)
        wl_unique = get_unique_nearby(all_wl, wl_close_threshold)
        
        nt, nwl = t_unique.size, wl_unique.size
        interpolated_stack = np.full((nt, nwl, nfile), np.nan)

        # Pre-calculate target points for interpolation
        t_grid, wl_grid = np.meshgrid(t_unique, wl_unique, indexing='ij')
        target_points = np.stack([t_grid.ravel(), wl_grid.ravel()], axis=-1)

        # 3. Process each file
        for i, ta in enumerate(temp_TAs):
            # We use fill_value=None to allow tiny extrapolations (0.01ps gaps) 
            # so the stitch points don't turn into NaN lines.
            interp_func = RegularGridInterpolator(
                (ta.t, ta.wl), 
                ta.data, 
                bounds_error=False, 
                fill_value=None 
            )
            
            # Interpolate and reshape
            vals = interp_func(target_points).reshape(nt, nwl)
            
            # IMPORTANT: Mask out values that are actually far away from this specific file's range
            # This prevents a file that ends at 100ps from "extrapolating" all the way to 1000ps.
            t_min, t_max = ta.t.min(), ta.t.max()
            wl_min, wl_max = ta.wl.min(), ta.wl.max()
            
            # Keep data only if it's within a tiny margin of the original file's boundaries
            out_of_bounds = (t_unique < t_min - t_close_threshold) | (t_unique > t_max + t_close_threshold)
            vals[out_of_bounds, :] = np.nan
            
            out_of_bounds_wl = (wl_unique < wl_min - wl_close_threshold) | (wl_unique > wl_max + wl_close_threshold)
            vals[:, out_of_bounds_wl] = np.nan

            interpolated_stack[:, :, i] = vals

        # 4. Average/Stitch
        # nanmean ignores the NaNs from files that don't cover a specific time/wl
        avg_data = np.nanmean(interpolated_stack, axis=2)

        # 5. Build final object
        result = cls(name, t_unique, wl_unique, avg_data)
        result.comment = f'Stitched from {nfile} files.\n'
        return result

    # basic data processing
    def crop_t(self, t_range:tuple) -> None:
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
        self.data = self.data[id0:id1,:]
        self.comment += f'Time cropped: from {t0} to {t1}\n'
        
    def crop_wl(self, wl_range:tuple) -> None:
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
        self.data = self.data[:,id0:id1]
        self.comment += f'Wavelength cropped: from {wl0} to {wl1}\n'
    
    # visualization
    def plot(self, tlimit = None):
        '''
        plot the TA data using matplotlib
        tlimit: tuple of (t0, t1) to limit the time axis
        '''
        fig, ax = plt.subplots()
        img, cb = plot_at_fig_ax(self, fig, ax, tlimit)
        ax.set_title(self.name)
        plt.show()
        return fig, ax, img, cb
    
def remove_exp_bg_1D(t, data, lb = None, hb = None, p0 = None):
    from hytools import hy_fit
    if lb is None:
        lb = np.array([-np.inf, 0, -1e-12])
    if hb is None:
        hb = np.array([np.inf, np.inf, np.inf])
    if p0 is None:
        p0 = np.array([data.max(), 5, 0])
    fit = hy_fit.fitter_1D("exp_bg", hy_fit.func_class_exp, t, data, p0 = p0, lb = lb, hb = hb)
    fit.fit()
    y_fit = fit.y_fit
    residue = data - y_fit
    return residue, y_fit
#%% chirp corrector
class TA_chirp_corrector:
    def __init__(self, wl:np.ndarray, time:np.ndarray, polycoeff:np.ndarray):
        self.wl = wl
        self.time = time
        self.polycoeff = polycoeff
        self.fitted_chirp = np.polyval(polycoeff, wl)
    
    @classmethod
    def from_manual_points(cls, wl_points:np.ndarray, time_points:np.ndarray, polyorder = 5):
        '''
        manually define the chirp profile by providing wavelength and time points, and fit a polynomial to it.
        Arguments:
            wl_points: wavelength points for defining the chirp profile
            time_points: corresponding time points for the wavelength points
            polyorder: polynomial order for fitting the chirp profile
        '''
        assert wl_points.size == time_points.size, "wl_points and time_points should have the same size"
        assert polyorder >= 3, "polyorder should be at least 3"

        pcoeff = np.polyfit(wl_points, time_points, polyorder)
        return cls(wl = wl_points, time = time_points, polycoeff = pcoeff)

    @classmethod
    def from_TA_grad(cls, taobj: TA, tmax = 10, polyorder = 5, wl_lims = None):
        '''
        automatically do chirp correction on the given TA object
        Chirp peak is defined at the gradient max before tmax ps for each wavelength
        A polynomial fit is used to smooth the chirp profile
        Arguments:
            taobj: TA object to be corrected
            tmax: maximum time (in ps) to search for chirp peak
            polyorder: polynomial order for fitting the chirp profile
            wl_lims (Optional): wavelength range (tuple) to do the fitting. If None, use the full range
        '''
        assert polyorder >= 3, "polyorder should be at least 3"

        data = taobj.data
        t = taobj.t
        wl = taobj.wl
        grad = np.gradient(data, t, axis=0)            
        maxids = np.argmax(np.abs(grad[t <= tmax,:]), axis=0)
        assert maxids.size == wl.size, "maxids size not equal to wl size"
        # fit
        if wl_lims is None:
            fitwl = wl
        else:
            id0 = hyb.numpy_nearest(wl, wl_lims[0], 'id')
            id1 = hyb.numpy_nearest(wl, wl_lims[1], 'id')
            fitwl = wl[id0:id1]
            maxids = maxids[id0:id1]
        pcoeff = np.polyfit(fitwl, t[maxids], polyorder)   # fit the maxids vs wl

        return cls(wl = fitwl, time = t[maxids], polycoeff = pcoeff)
    
    @classmethod
    def from_TA_threshold(cls, taobj: TA, tmax = 10, polyorder = 5, wl_lims = None, threshold = 0.05, topn = 5):
        '''
        automatically do chirp correction on the given TA object
        Chirp peaks are defined where the abs of data exceed top pct % in all data.
        A polynomial fit is used to smooth the chirp profile
        Arguments:
            taobj: TA object to be corrected
            tmax: maximum time (in ps) to search for chirp peak
            polyorder: polynomial order for fitting the chirp profile
            wl_lims (Optional): wavelength range (tuple) to do the fitting. If None, use the full range
            threshold: threshold (0-1) to define the chirp peak. Default is 0.05.
            topn: number of top points to consider at each wavelength. Default is 5.
        '''
        assert polyorder >= 3, "polyorder should be at least 3"
        assert 0 < threshold < 1, "threshold should be between 0 and 1"

        data = taobj.data
        t = taobj.t
        wl = taobj.wl
        # trim
        data = data[t <= tmax,:]
        t = t[t <= tmax]
        if wl_lims is not None:
            id0 = hyb.numpy_nearest(wl, wl_lims[0], 'id')
            id1 = hyb.numpy_nearest(wl, wl_lims[1], 'id')
            data = data[:,id0:id1]
            wl = wl[id0:id1]

        # define peak by top threshold % at each wavelength
        wl_max = np.nanmax(np.abs(data), axis=0)
        threshold_vals = wl_max * threshold
        mask_threshold = np.abs(data) >= threshold_vals
        top_n_idx = np.argpartition(-np.abs(data), topn, axis=0)[:topn, :]
        mask_topn = np.zeros_like(data, dtype=bool)
        for col in range(data.shape[1]):
            mask_topn[top_n_idx[:, col], col] = True
        final_mask = mask_threshold & mask_topn
        
        t_ids, wl_ids = np.where(final_mask)
        fitt = t[t_ids]
        fitwl = wl[wl_ids]
        # fit
        pcoeff = np.polyfit(fitwl, fitt, polyorder)   # fit the maxids vs wl

        return cls(wl = fitwl, time = fitt, polycoeff = pcoeff)

    def evaluate_at_wls(self, wl_val:np.ndarray) -> np.ndarray:
        '''
        Evaluate the fitted chirp profile at given wavelength values
        :param wl_val: Wavelength values to evaluate at
        :type wl_val: np.ndarray
        :return: Fitted time values at the given wavelengths
        :rtype: np.ndarray
        '''
        return np.polyval(self.polycoeff, wl_val)

    def apply(self, taobj: TA, default_value = np.nan, n_shortt = 10) -> TA:
        '''
        Docstring for apply
        
        :param self: Description
        :param taobj: Description
        :type taobj: TA
        :return: Description
        :rtype: TA
        '''
        t = taobj.t
        wl = taobj.wl
        data = taobj.data
        nt = t.size
        nwl = taobj.wl.size
        chirp = self.evaluate_at_wls(wl)

        # make new time axis
        # note: a major difficulty is that original t could be unevenly spaced. I will add a short additional time range at the original short spacing (defined by averged of first 10 
        # points), range = max chirp

        # find short spacing
        dt_short = np.mean(np.diff(t[:n_shortt]))
        t_add = np.arange(t.min() - chirp.max(), t.min(), dt_short)
        t_new = np.concatenate((t_add, t))
        nt_new = t_new.size
        data_new = np.full((nt_new, nwl), default_value)
        # most of the times, data will apply chirp correction based on its only fitted chirp, so this definition is ok. For the sake of external chirp, an interpolation is needed.

        # linear interpolate
        # NOTE: linear interpolation might not be best. A cubic spline method is added as backup but commented out for now.
        for i in range(nwl):
            t_spec = t - chirp[i]
            # interpolate to new time axis
            data_old = data[:,i]
            data_interp = np.interp(t_new, t_spec, data_old, left=default_value, right=default_value)
            # spline method
            # cs = CubicSpline(t_spec, data_old, extrapolate=False)
            # data_interp = cs(t_new)
            data_new[:,i] = data_interp
            # FIXME: applying will discard the data from last row. Need to find a way to keep it.
        
        # make new TA object
        newTA = TA(name = taobj.name,
                   t = t_new,
                   wl = wl,
                   data = data_new,
                   )
        newTA.comment = taobj.comment + f'Chirp correction applied'

        return newTA

#%% Other IO functions
def load_SVD_t(dir_svd, svd_comp="all"):
    ''' 
    Load the time series from SVD.
    svd_comp: int, 1D array-like of indices, or "all" to load all components.
    Returns:
        t: 1D numpy array (time).
        svd: 1D or 2D numpy array (SVD components).
    '''
    f_in = glob(dir_svd + "/SVD_t.csv")
    
    if not f_in:
        raise FileNotFoundError("No SVD_t.csv file found in the expected directory.")
    
    f_path = f_in[0]
    data = np.loadtxt(f_path, delimiter=',', dtype='float', skiprows=1)

    # Logic to handle "all" components
    if isinstance(svd_comp, str) and svd_comp.lower() == "all":
        # Returns everything from index 1 to the end
        return data[:, 0], data[:, 1:]
    
    # Handle single integer or array-like indices
    max_idx = np.max(svd_comp)
    if max_idx > data.shape[1]-2:  # -2 because index 0 is time and indexing starts from 0 for components. So a table from 0~4 will have 6 columns.
        raise IndexError(f"Component index {max_idx} is out of bounds for data with {data.shape[1]} columns.")
    # svd_comp = np.atleast_1d(svd_comp)  # Ensure svd_comp is array-like
    svd_comp = svd_comp + 1
    return data[:, 0], data[:, svd_comp]

def even_time_cut(t, data, threhold = 0.1):
    ''' Take the 1st section of evenly spaced time, cut the remaining.'''
    dt = np.diff(t)
    mask = np.abs(dt - dt[0]) <= threhold * np.abs(dt[0])
    if np.all(mask):
        return t.size
    idx = np.argmin(mask)
    t_new = t[:idx+1]
    data_new = data[:idx+1,:]
    return t_new, data_new

def even_time_interp(t, data, dt_method = 'median'):
    ''' Interpolate the data to the original range, but with evenly spaced time.
    dt_method allows 'median', 'mean' and 'max. '''

    # Calculate spacing
    diffs = np.diff(t)
    if dt_method == 'median':
        dt_interp = np.median(diffs)
    elif dt_method == 'max':
        dt_interp = np.max(diffs)
    elif dt_method == 'mean':
        dt_interp = np.mean(diffs)
    else:
        raise ValueError("dt_method must be 'median', 'max', or 'mean'")

    # Create the new time vector
    # Using np.linspace or a controlled np.arange to ensure we stay within bounds
    new_t = np.arange(t[0], t[-1], dt_interp) 
    
    # Interpolate along axis 0 (the time axis)
    # kind='linear' is standard, but you can use 'cubic' if the data is smooth
    f = interp1d(t, data, axis=0, kind='linear', fill_value="extrapolate")
    new_data = f(new_t)
    
    return new_t, new_data

def best_even_t_small_dt(t, data, dt_threshold=2, lstsq_max_drops=3, lstsq_max_drops_factor=3, verbose=False):
    """
    Find the best even time axis for a given time vector t, which may have jitter and occasional jumps.
    """
    # 1. Handle Permanent Shifts (Truncate at the first 'broken' section)
    dt_raw = np.diff(t)
    dt_med = np.median(dt_raw)
    if verbose:
        ref_t_simple = t[0] + np.arange(len(t)) * dt_med
        initial_residuals = t - ref_t_simple
        rmse_init = np.sqrt(np.mean(initial_residuals**2))
        print(f"Original time range: {t[0]:.2f} to {t[-1]:.2f} ps, n_points = {t.size}, median dt = {np.median(np.diff(t)):.2f} ps, initial RMSE = {rmse_init:.2f} ps.")

    # Logic: find where two consecutive steps are much larger than the median
    dt_is_huge = dt_raw > (dt_med * dt_threshold)
    long_section_starts = np.where(dt_is_huge[:-1] & dt_is_huge[1:])[0]
    
    if len(long_section_starts) > 0:
        # Keep only the data before the timing breaks down
        cutoff_idx = long_section_starts[0] + 1
        t_active = t[:cutoff_idx]
    else:
        t_active = t.copy()

    # 2. Iterative Least Squares Fit to handle jitter and occasional jumps
    N_orig = np.arange(len(t_active))
    current_mask = np.ones(len(t_active), dtype=bool)
    
    # We loop to allow the fit to 'settle' after removing outliers
    for _ in range(3): # Usually converges in 2 iterations
        N_fit = N_orig[current_mask]
        t_fit_data = t_active[current_mask]
        
        # Linear Regression: t = dt*N + t0
        A = np.vstack([N_fit, np.ones(len(N_fit))]).T
        dt_ideal, t0_ideal = np.linalg.lstsq(A, t_fit_data, rcond=None)[0]
        
        # Calculate residuals for ALL points in the active segment
        t_model = t0_ideal + dt_ideal * N_orig
        errors = np.abs(t_active - t_model)
        
        # Identify outliers based on your factor logic
        # Using Median Absolute Deviation (MAD) for stability
        err_threshold = lstsq_max_drops_factor * np.median(errors)
        outliers = errors > err_threshold
        num_outliers = np.sum(outliers)
        
        if 0 < num_outliers <= lstsq_max_drops:
            # Update mask: remove the outliers and re-fit
            current_mask = ~outliers
        else:
            # No outliers found, or too many (don't want to destroy the dataset)
            break
            
    # 3. Generate the new even axis using the best-fit parameters
    t_new = t0_ideal + dt_ideal * np.arange(len(t_active))
    if verbose:
        print(f"Best even time range: {t_new[0]:.2f} to {t_new[-1]:.2f} ps, n_points = {t_new.size}, dt = {dt_ideal:.2f} ps.")

    f = interp1d(t, data, axis=0, kind='linear', fill_value="extrapolate")
    data_new = f(t_new)

    return t_new, data_new

#%% utility functions
def copy_with_new_data(taobj, newdata = None) -> TA:
    # generate a new TA object with everything identical, except for the data
    newTA = copy.deepcopy(taobj)
    if newdata is not None:
        newTA.data = newdata
    return newTA


def load_from_csv_TF(fdir, name) -> TA:
    tempmat = np.loadtxt(fdir, delimiter=',', dtype = 'float')
    tempwl = tempmat[0,1:]
    tempt = tempmat[1:,0]
    tempmat = tempmat[1:,1:]
    result = TA(name, tempt, tempwl, tempmat)
    return result

def plot_at_fig_ax(taobj, fig, ax, tlimit = None):
    cmap = hyp.cmap_blue_white_red()
    
    if tlimit is not None:
        if tlimit[0] >= tlimit[1]:
            raise ValueError(f"tlimit is not in ascending order: t0 = {tlimit[0]}, t1 = {tlimit[1]}")
        t0id = hyb.numpy_nearest(taobj.t, tlimit[0], 'id')
        t1id = hyb.numpy_nearest(taobj.t, tlimit[1], 'id')
        if t0id >= t1id:
            raise ValueError(f"tid is not in ascending order: t0id = {t0id}, t1id = {t1id}")
        data = taobj.data[:,t0id:t1id]
        t = taobj.t[t0id:t1id]
    else:
        data = taobj.data
        t = taobj.t
    wl = taobj.wl
    
    norm = hyp.norm_include_zero_pct(data, 0.1)

    WL, T = np.meshgrid(wl, t)
    image = ax.pcolormesh(WL, T, data.T, norm = norm, cmap = cmap, shading='nearest')
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('Time (ps)')
    cb = hyp.colorbar_magic(image)
    return image, cb

#%% debug
if __name__ == "__main__":
    t_ideal = np.arange(0, 20, 0.5)
    t_jumped = np.arange(20.26, 100, 0.5)
    t_long = np.arange(52, 200, 10)
    t_combined = np.concatenate((t_ideal, t_jumped, t_long))

    noise = np.random.normal(0, 0.05, size=t_combined.shape)  # Small jitter
    t_exp = t_combined + noise
    t_new = best_even_t_small_dt(t_exp, dt_threshold=2, lstsq_max_drops=3, lstsq_max_drops_factor=3, verbose=True)
    # visualize
    fig, ax = plt.subplots()
    ax.plot(t_exp, 'o-', label='Original (with jitter and jumps)')
    ax.plot(t_new, 'x-', label='Best Even Time')
    plt.legend()
    plt.show()