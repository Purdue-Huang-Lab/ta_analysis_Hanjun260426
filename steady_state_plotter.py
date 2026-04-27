'''
This script visualize steady state results.
'''
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from hytools.hy_basic import GUI_qt_get_file_with_types, GUI_qt_get_dir, check_make_dir
# plot steady state result as a 1D plot
# flatten [t, wl] results into only wl axis
def plot_steady_state_result(wl, results, ax):
    '''
    plot steady state result as a 1D plot by averaging over time axis
    Arguments:
        wl: wavelength array
        results: 2D array of shape [t, wl]
        ax: matplotlib axis object

    '''
    # flatten results into 1D array
    results_flat = np.mean(results, axis=0)
    lb = np.percentile(results, 5, axis=0)
    ub = np.percentile(results, 95, axis=0)
    ax.plot(wl, results_flat)
    ax.fill_between(wl, lb, ub, alpha=0.3)
    return ax

def plot_steady_state_result_batch(wls, results, names, dir_out):
    '''
    batch plot steady state results for multiple datasets
    Arguments:
        wls: list of wavelength arrays, each of shape [wl]
        results: list of 2D arrays of shape [t, wl]
        names: list of names for each dataset
        dir_out: output directory
    '''
    assert len(wls) == len(results), "Number of wavelength arrays must match number of result arrays"
    assert len(wls) == len(names), "Number of wavelength arrays must match number of names"
    n = len(wls)
    for i in range(n):
        wl = wls[i]
        res = results[i]
        name = names[i]
        fig, ax = plt.subplots(dpi=150)
        ax = plot_steady_state_result(wl, res, ax)
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Probe (counts)")
        ax.set_title(f"Steady State - {name}")
        # NOTE: I skipped tight_layout. See if this works.
        plt.savefig(f"{dir_out}/{name}_steady_state.png", dpi=150)
        plt.close(fig)

# manual batch plotting
if __name__ == "__main__":
    #%% params
    source_type = "TA"  # allow "TA" and "THz"
    load_prompt = "Please select all TA probe .csv files, like 'XXX_probe.csv'" if source_type == "TA" else "Please select all THz .csv files, like 'XXX_probe_d.csv'"
    # TA will load
    file_in, dir_in = GUI_qt_get_file_with_types(load_prompt, True, True)
    dir_out = dir_in + "/probes"
    dir_out = check_make_dir(dir_out)
    #%% load data
    nf = len(file_in)
    datas = [None] * nf
    wls = [None] * nf
    fnames = [None] * nf
    for i in range(nf):
        fname = file_in[i].split("_probe")[0]
        fname = fname.split("/")[-1].split(".")[0]
        loaded_data = np.loadtxt(file_in[i], delimiter=",", skiprows=0)
        datas[i] = loaded_data[1:, 1:]
        datas[i] = datas[i].T   # transpose to [t, wl] indexing
        wls[i] = loaded_data[1:, 0]  # wavelength array
        fnames[i] = fname
    #%% plot
    matplotlib.use('agg')
    plot_steady_state_result_batch(wls, datas, fnames, dir_out)
    print("Job done!")