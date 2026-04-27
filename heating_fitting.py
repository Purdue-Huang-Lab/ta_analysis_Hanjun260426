'''
This script fit the long-time range TA traces based on heat transfer model

'''
#%% import
import numpy as np
import pandas as pd
from glob import glob

from hytools.hy_basic import GUI_qt_get_dir, check_make_dir
from hytools.hy_fit import (
    func_class as hyfit_func_class,
    fitter_1D as fitter_1D,
    fitter_1D_plot_xy as fitter_1D_plot_xy,
)
import hytools.hy_configclass as hycfg
from TA_class import load_SVD_t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
#%% defs
def save_params_and_std(values, stds, param_names, file_path):
    """
    Combines parameter values and stds into an interleaved DataFrame and saves to CSV.
    
    Args:
        values (np.ndarray): 2D array of shape [n, m] containing parameter values.
        stds (np.ndarray): 2D array of shape [n, m] containing parameter stds.
        param_names (list of str): List of parameter names of length m.
        file_path (str): Path to save the CSV file.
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

#%% define fitting function and fitter group
def exp_heat(t, I0, Ifinal, tau):
    return Ifinal + (I0 - Ifinal) * np.exp(-t / tau)

func_class_exp_heat = hyfit_func_class(exp_heat, 
                                       funcname= 'func_class_exp_heat',
                                       param_name = ['I0', 'Ifinal', 'tau'],
                                       p0 = np.array([0,        +0.005,     50]),
                                       lb = np.array([-np.inf,  -np.inf,    0]),
                                       hb = np.array([np.inf,   np.inf,     np.inf])
                                       )
#%% main
def main(cfg: hycfg.config_class):
    #%% get params
    source = cfg.sections[0].source
    if source == "wl":
        wls = cfg.sections[0].wls
    elif source == "svd":
        svd_comp = cfg.sections[0].svd_comp
    tlim0 = cfg.sections[0].tlim0
    tlim1 = cfg.sections[0].tlim1
    dir_in = cfg.sections[0].dir_in

    sigma_mode = cfg.sections[1].sigma_mode
    #%% load data
    if source == "wl":
        f_in = glob(dir_in + "/*_t_wl.csv")
        if len(f_in) == 0:
            raise FileNotFoundError("No WL output files found in the expected directory.")
        elif len(f_in) > 1:
            print(f"Warning: Multiple WL output files found. Using the first one: {f_in[0]}")
        f_in = f_in[0]
        print(f"WL data loaded: {f_in}")
        data = np.loadtxt(f_in, delimiter=',', dtype = 'float', skiprows=0)     
        wl = data[0, 1:]   # first row is wavelength, first column is time
        t = data[1:, 0]    # first column is time
        n_data = len(wls)
        datas = np.zeros((t.size, n_data))
        for i in range(n_data):
            idwl = np.argmin(np.abs(wl - wls[i]))
            datas[:, i] = data[1:, idwl+1]   # +1 because the first column is time
        names = [f"#{i} - WL_{wls[i]:.1f}nm" for i in range(n_data)]

    elif source == "svd":
        t, datas = load_SVD_t(dir_in, svd_comp)
        n_data = svd_comp.size
        names = [f"#{i} - SVD_comp_{svd_comp[i]}" for i in range(n_data)]
    # datas is shaped [t, data_traces]
    # cut by time
    if tlim0 is not None:
        idt0 = np.argmin(np.abs(t - tlim0))
        t = t[idt0:]
        datas = datas[idt0:, :]
    if tlim1 is not None:
        idt1 = np.argmin(np.abs(t - tlim1))
        t = t[:idt1]
        datas = datas[:idt1, :]
    #%% fit
    fitters = [None] * n_data
    datas_fitted = np.zeros_like(datas)
    fit_params = np.zeros((n_data, func_class_exp_heat.n_param))
    fit_stds = np.zeros_like(fit_params)
    fit_r2 = np.zeros(n_data)
    # for now, I will use dt as sigma.
    for i in range(n_data):
        if fix_I0:
            fitters[i] = fitter_1D(f"#{i}", func_class_exp_heat, t, datas[:, i], 
                                   p0 = np.array([0,        -0.005,     50]), 
                                   lb = np.array([-1e-12,        -np.inf,    0]),
                                   hb = np.array([+1e12,        np.inf,     np.inf])
            )
                                      
        else:
            fitters[i] = fitter_1D(f"#{i}", func_class_exp_heat, t, datas[:, i])

        if sigma_mode in ["none", "None", None]:
            sigma = np.ones_like(t)
        elif sigma_mode in ["dt", "Dt", "DT"]:
            dt = np.diff(t)
            dt = np.append(dt, dt[-1])   # assume the last point has the same dt as the second last point
            sigma = np.sqrt(1.0 / dt)
        else:
            raise ValueError(f"Invalid sigma_mode: {sigma_mode}")
        fitters[i].fit(sigma = sigma)
        datas_fitted[:, i] = fitters[i].y_fit
        fit_params[i, :] = fitters[i].params['value']
        fit_stds[i, :] = fitters[i].params['std']
        fit_r2[i] = fitters[i].r2
    #%% plot
    dir_out = check_make_dir(dir_in + "\\heating_fitting_output", auto_rename=True)
    for i in range(n_data):
        fig, ax = plt.subplots(figsize=(5, 4), dpi = 200)
        fig.suptitle(names[i] + f"tau = {fit_params[i, 2]:.2f} ± {fit_stds[i, 2]:.2f} ps")
        fitter_1D_plot_xy(fitters[i], ax = ax)
        ax.set_xlabel("Time (ps)")
        ax.set_ylabel("Intensity (a.u.)")
        plt.tight_layout()
        fig.savefig(dir_out + f"/Plot - #{i} - {names[i]}.png")
        plt.close(fig)
    #%% txt output
    save_params_and_std(fit_params, fit_stds, fitters[0].params['name'], dir_out + f"/Params.csv")
    # make yfit output for all data
    data_out = np.zeros((t.size, 1 + n_data * 2))
    data_out_header = ["Time (ps)"]
    for i in range(n_data):
        data_out[:, 0] = t
        data_out[:, 1 + i*2] = datas[:, i]
        data_out[:, 1 + i*2 + 1] = datas_fitted[:, i]
        data_out_header.append(f"{names[i]}")
        data_out_header.append(f"{names[i]}_fit")
    np.savetxt(dir_out + "/data_fit.csv", data_out, delimiter=",", header=",".join(data_out_header))
    #%% save config file
    cfg.to_json(dir_out + "/config.json")
#%% run
if __name__ == '__main__':
    #%% config
    # NOTE: suggested setting: use as close to t=0 as possible, fix I0 to 0, use dt as sigma. Do not go too long (>>1500 ps) 
    source = "svd"  # allow either "wl" or "svd"
    source = source.lower()
    wls = np.array([541, 559, 581, 605])    # if using WL, which wavelengths to use for fitting. No effect in SVD mode.
    svd_comp = np.array([0], dtype=int)    # if using SVD, which components to use for fitting. No effect in WL mode.    
    tlim0 = 1.00     # time limit lower bound
    tlim1 = 1500    # time limit upper bound. Either bounds can be None.
    dir_in = GUI_qt_get_dir(True, "Select the folder containing processed TA data.")
    
    sigma_mode = 'dt'     # allow "none", "dt"
    fix_I0 = True        # whether to fix I0 to 0. 
    param_data = hycfg.code_section({
        "source": source,
        "wls": wls,
        "svd_comp": svd_comp,
        "tlim0": tlim0,
        "tlim1": tlim1,
        "dir_in": dir_in,
    }, name = "data parameters")
    param_fit = hycfg.code_section({
        "sigma_mode": sigma_mode,
        "fix_I0": fix_I0,
    }, name = "fitting parameters")

    cfg = hycfg.config_class([param_data, param_fit])

    #%% run
    main(cfg)
    print("Job done!")