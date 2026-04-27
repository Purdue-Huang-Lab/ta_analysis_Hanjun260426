#%% import
import numpy as np
from TA_class import load_SVD_t, remove_exp_bg_1D, TA
from hytools.hy_basic import GUI_qt_get_dir, check_make_dir, numpy_nearest, save_combined_matrix
from hytools import hy_fit as hyf
from glob import glob
from matplotlib import pyplot as plt

def exp_heat(t, I0, Ifinal, tau):
    return Ifinal + (I0 - Ifinal) * np.exp(-t / tau)

func_class_exp_heat = hyf.func_class(exp_heat, 
                                       funcname= 'func_class_exp_heat',
                                       param_name = ['I0', 'Ifinal', 'tau'],
                                       p0 = np.array([0,        -0.005,     20]),
                                       lb = np.array([-np.inf,  -np.inf,    0]),
                                       hb = np.array([np.inf,   np.inf,     np.inf])
                                       )

#%% params
source_type = 'svd'  # 'wl' or 'svd'
wl_oi = np.array([530, 545, 558, 588])
svd_comp_oi = np.array([0])
tlims = (1, 100)         # lower and upper bound of time for fitting
trig_remove_bg = True
# 'I_ph', 't_osc', 't_dampen', 'phase0', 'c'
lb = (-np.inf, 0.1, 0, 0, -np.inf)           
hb = (np.inf, 8, np.inf, np.pi, np.inf)  
p0 = (1, 4, 20, np.pi/4, 0)   


#%% load
dir_in = GUI_qt_get_dir("Select the directory containing the SVD results or WL traces for fitting.")
if source_type == 'wl':
    f_in = glob(dir_in + "/*_t_wl.csv")
    if len(f_in) == 0:
        raise FileNotFoundError("No files ending with '_t_wl.csv' found in the selected directory.")
    elif len(f_in) > 1:
        print(f"Warning: Multiple files found. Using the first one: {f_in[0]}")
    ta = TA.from_csv(f_in[0])
    t = ta.t
    data = ta.data
    wl = ta.wl
    wlids = numpy_nearest(wl, wl_oi, 'id')
    data = data[:, wlids]
    n_traces = wlids.size
    names = [f"WL_{wl[wid]:.1f}nm" for wid in wlids]
    xtraces = wl[wlids]

elif source_type == 'svd':
    t, data = load_SVD_t(dir_in, svd_comp_oi)
    n_traces = svd_comp_oi.size
    names = [f"SVD_comp_{svd_comp_oi[i]}" for i in range(n_traces)]
    xtraces = svd_comp_oi
# cut to tlims
if tlims[0] is not None:
    idt0 = numpy_nearest(t, tlims[0], 'id')
    t = t[idt0:]
    data = data[idt0:, :]
if tlims[1] is not None:
    idt1 = numpy_nearest(t, tlims[1], 'id')
    t = t[:idt1]
    data = data[:idt1, :]
#%% remove bg
# remove bg
exp_bg = np.zeros_like(data)
data_bg = np.zeros_like(data)
if trig_remove_bg:
    for i in range(xtraces.size):
        # data_bg[:, i], exp_bg[:, i] = remove_exp_bg_1D(t, data[:, i], lb = [-np.inf, 0, -np.inf], hb = [np.inf, np.inf, np.inf]) # amp, tau, c
        fitter_heat = hyf.fitter_1D(f"exp_bg_{names[i]}", func_class_exp_heat, t, data[:, i])
        fitter_heat.fit()
        exp_bg[:, i] = fitter_heat.y_fit
        data_bg[:, i] = data[:, i] - exp_bg[:, i]
    print("Exponential background removed from all traces.")

#%% make fitter
fitters = [None] * n_traces
data_fit = np.zeros_like(data)
params = np.zeros((n_traces, 5))
stds = np.zeros((n_traces, 5))
for i in range(n_traces):
    fitter = hyf.fitter_1D(names[i], hyf.func_class_cp_dampened, t, data_bg[:, i], p0 = p0, lb = lb, hb = hb)
    fitter.fit()
    fitters[i] = fitter
    data_fit[:, i] = fitter.y_fit
    params[i, :] = fitter.params['value']
    stds[i, :] = fitter.params['std']

#%% plot
dir_out = check_make_dir(dir_in + "/TD_fit_results", auto_rename=True)
for i in range(n_traces):
    fig, ax = plt.subplots()
    ax.plot(t, data[:, i], '-', color = 'k', alpha = 1, label='data')
    ax.plot(t, exp_bg[:, i], '-', color = 'b', alpha = 0.5, label='exp bg')
    ax.plot(t, data_fit[:, i] + exp_bg[:, i], '-', color = 'r', alpha = 0.5, linewidth=4, label='fit with bg')
    ax.set_title(f"{names[i]}")
    ax.legend()
    ax.set_xlabel("Time")
    ax.set_ylabel("Intensity (a.u.)")
    fig.savefig(dir_out + f"/{names[i]}_fit.png", dpi=300)
    result_matrix = np.zeros((t.size, 3))
    result_matrix[:, 0] = t
    result_matrix[:, 1] = data[:, i]
    result_matrix[:, 2] = data_fit[:, i]
    np.savetxt(dir_out + f"/{names[i]}_fit_data.csv", result_matrix, delimiter=",", header="time,data,data_fit", comments='')
params_combined = hyf.combine_params_and_stds(fitters)
params_combined.to_csv(dir_out + "/fit_params.csv", index=False)

#%% finish
print("Job done!")