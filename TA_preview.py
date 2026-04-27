import matplotlib.pyplot as plt
import numpy as np
from TA_class import TA
from hytools.hy_plot import colorbar_magic, cmap_blue_white_red, norm_include_zero_pct
from hytools.hy_basic import GUI_qt_get_dir, numpy_nearest

def plot_ta_preview(ta: TA, wl_range: tuple, t_range: tuple, wl_of_interest: np.ndarray):
    ''' Plot a preview of the TA data. 
    Note: wl_of_interest can be a single value or an array of values. If it's an array, vertical dashed lines will be plotted for each wavelength of interest.
    Return: fig, axes'''
    wl_of_interest = np.atleast_1d(wl_of_interest)  # Ensure it's an array even if a single value is provided
    t = ta.t
    wl = ta.wl
    data = ta.data
    # cut by wl and t
    tid0 = numpy_nearest(t, t_range[0], 'id')
    tid1 = numpy_nearest(t, t_range[1], 'id')
    wl_id0 = numpy_nearest(wl, wl_range[0], 'id')
    wl_id1 = numpy_nearest(wl, wl_range[1], 'id')
    wl_of_interest_id = numpy_nearest(wl, wl_of_interest, 'id')
    
    t = t[tid0:tid1+1]
    wl = wl[wl_id0:wl_id1+1]
    data = data[tid0:tid1+1, wl_id0:wl_id1+1]

    T, WL = np.meshgrid(t, wl, indexing='ij')

    fig, axes = plt.subplots(1,2, figsize = (9, 4), dpi=150)
    map = axes[0].pcolormesh(WL, T, data, shading='nearest', cmap=cmap_blue_white_red(), norm=norm_include_zero_pct(data, 0.5))
    colorbar_magic(map, format='%.1e')
    for wl_id in wl_of_interest_id:
        axes[0].axvline(wl[wl_id], color='k', linestyle='--', alpha = 0.5)
    axes[0].set_xlabel('wavelength (nm)')
    axes[0].set_ylabel('time (ps)')
    axes[0].set_title('TA map')
    

    axes[1].plot(t, data[:, wl_of_interest_id], label = [fr"{wl[wl_id]:.1f} nm" for wl_id in wl_of_interest_id], alpha = 0.5)
    axes[1].set_xlabel('time (ps)')
    axes[1].set_ylabel('ΔA')
    axes[1].legend()
    axes[1].set_title('TA traces at wavelengths of interest')
    fig.tight_layout()
    return fig, axes

if __name__ == "__main__":
    from glob import glob
    toi = (-3, 5)  # time range of interest for preview
    wloi = np.array([605, 650])  # wavelengths of interest for preview
    # debug purpose
    dir_in = GUI_qt_get_dir("Select the directory containing the TA data")
    fin = glob(dir_in + "/*_t_wl.csv")
    if len(fin) == 0:
        raise FileNotFoundError("No file named '_t_wl.csv' found in the selected directory.")
    elif len(fin) > 1:
        print("Multiple files named '_t_wl.csv' found. Using the first one:", fin[0])
    fin = fin[0]
    ta = TA.from_csv(fin, name="TA_preview")
    fig, axes = plot_ta_preview(ta, wl_range=(500, 700), t_range=toi, wl_of_interest=wloi)
    dir_out = dir_in
    fig.savefig(dir_out + "/TA_preview.png")
    print("Preview saved!")
