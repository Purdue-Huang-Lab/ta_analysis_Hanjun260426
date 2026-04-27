# Imports
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from glob import glob

from hytools import hy_basic as hyb, hy_FD as hyf, hy_configclass as hyconfig, hy_plot as hyp, hy_fit as hyfit
from TA_class import TA, load_SVD_t, even_time_interp, best_even_t_small_dt, remove_exp_bg_1D

# ── Parameters ─────────────────────────────────────────────────────────────────

# Data source
source = "wl"           # 'wl' or 'svd'
source = source.lower()
wllim0 = 525
wllim1 = 700
svd_comps = np.array([0, 1])  # SVD components to use when source='svd'

# Time range
tlim0 = 3
tlim1 = 85              # Use None to skip
t_even_mode = "long"    # 'short' (cut to smallest-dt section) or 'long' (interpolate)
t_interp_dt_mode = 'median'  # 'median', 'max', or 'mean'
trig_remove_bg = False
wl_of_interest = np.array([550, 585])  # wavelengths for STFT fit (wl mode only)

# FFT
fft_plot_max_wn = 100   # max wavenumber to plot (cm-1)

# STFT
stft_window_t = 16
stft_hop_t = 0.25 * stft_window_t

# STFT fit
fit_wl_sm_range = 10                          # smoothing range in nm
fit_svd_comp_of_interest = np.array([0, 1])      # SVD components to fit (svd mode only)
fit_wn_guess = np.array([6, 50 ])     # initial wavenumber guesses (must be accurate)
fit_p0 = [1, 5, 1e-5]                           # [A, tau, t0, c] initial guess
fit_lb = [0,  0, 0]                           # lower bounds
fit_hb = [np.inf, np.inf, np.inf]             # upper bounds
fit_end_buffer = 0                            # STFT windows to skip at each end

# ── Config objects ─────────────────────────────────────────────────────────────

params_read = hyconfig.code_section({
    "source": source, "svd_comps": svd_comps,
    "tlim0": tlim0, "tlim1": tlim1,
    "t_even_mode": t_even_mode, "t_interp_dt_mode": t_interp_dt_mode,
    "trig_remove_bg": trig_remove_bg,
}, name="params_read")

params_FFT = hyconfig.code_section({"fft_plot_max_wn": fft_plot_max_wn}, name="params_FFT")

params_STFT = hyconfig.code_section({
    "stft_window_t": stft_window_t, "stft_hop_t": stft_hop_t,
}, name="params_STFT")

params_STFT_fit = hyconfig.code_section({
    "fit_wn_guess": fit_wn_guess,
    "fit_p0": fit_p0, "fit_lb": fit_lb, "fit_hb": fit_hb,
    "fit_end_buffer": fit_end_buffer,
    "fit_wl_of_interest": wl_of_interest,
    "fit_wl_sm_range": fit_wl_sm_range,
    "fit_svd_comp_of_interest": fit_svd_comp_of_interest,
}, name="params_STFT_fit")

params_all = hyconfig.config_class([params_read, params_FFT, params_STFT, params_STFT_fit])

# ── Data loading ───────────────────────────────────────────────────────────────

def load_data(source, dir_in, svd_comps, wllim0, wllim1):
    """Load TA data. Returns (t, data, xtraces, names, fname)."""
    f_in = glob(f"{dir_in}\\*_t_wl.csv")
    if source == "wl":
        f_in = f_in[0]
        fname = os.path.basename(f_in).split('.')[0]
        ta = TA.from_csv(f_in, fname, 't_wl')
        t, data, xtraces = ta.t, ta.data, ta.wl
        names = [f'#{i} - {wl:.1f} nm' for i, wl in enumerate(xtraces)]
        wli0 = hyb.numpy_nearest(xtraces, wllim0, 'id')
        wli1 = hyb.numpy_nearest(xtraces, wllim1, 'id')
        xtraces = xtraces[wli0:wli1]
        data = data[:, wli0:wli1]
    elif source == "svd":
        t, data = load_SVD_t(dir_in, svd_comps)
        fname = 'svd'
        xtraces = np.arange(data.shape[1])
        names = [f'#{i} - SVD {comp}' for i, comp in enumerate(xtraces)]
    return t, data, xtraces, names, fname


def trim_and_even_time(t, data, tlim0, tlim1, t_even_mode, t_interp_dt_mode):
    """Trim time range and resample to an even time axis."""
    if tlim0 is not None:
        tid0 = hyb.numpy_nearest(t, tlim0, 'id')
        t, data = t[tid0:], data[tid0:, :]
    if tlim1 is not None:
        tid1 = hyb.numpy_nearest(t, tlim1, 'id')
        t, data = t[:tid1], data[:tid1, :]

    t_old = t.copy()
    if t_even_mode == "short":
        t, data = best_even_t_small_dt(t, data)
    elif t_even_mode == "long":
        t, data = even_time_interp(t, data, dt_method=t_interp_dt_mode)

    if not np.array_equal(t, t_old):
        print(
            f"Time unevenly spaced. Original: {t_old[0]:.2f}–{t_old[-1]:.2f} ps, "
            f"n={t_old.size}, dt range [{np.min(np.diff(t_old)):.2f}, {np.max(np.diff(t_old)):.2f}] ps.\n"
            f"After '{t_even_mode}' resampling: {t[0]:.2f}–{t[-1]:.2f} ps, "
            f"n={t.size}, dt={t[1] - t[0]:.2f} ps."
        )
    return t, data

# ── FFT ────────────────────────────────────────────────────────────────────────

def run_fft(data, t):
    """Compute 2D FFT. Returns (fft_amp, fft_wn, fft_phase, fft_wn_avg_amp)."""
    fft_complex, fft_freqs = hyf.fft_2d(data, t)
    fft_amp = np.abs(fft_complex)           # shape: [freq, trace]
    fft_wn = fft_freqs * 33.3               # convert THz → cm-1
    fft_phase = np.angle(fft_complex)
    fft_wn_avg_amp = np.nanmean(fft_amp, axis=1)
    return fft_amp, fft_wn, fft_phase, fft_wn_avg_amp


def plot_fft(fft_amp, fft_wn, fft_phase, fft_wn_avg_amp,
             xtraces, source, fname, t,
             fft_plot_max_wn, wl_of_interest, svd_comps, dir_FFT):
    xlabel = "Wavelength (nm)" if source == "wl" else "SVD Component"
    idx = hyb.numpy_nearest(fft_wn, fft_plot_max_wn, 'id')
    fft_wn_plot = fft_wn[:idx]
    TRACE, WN = np.meshgrid(xtraces, fft_wn_plot, indexing='ij')

    fig, axes = plt.subplots(2, 2, dpi=150, figsize=(8, 8))
    fig.suptitle(f"{fname}\nTime_range = {np.min(t)}, {np.max(t)} ps")
    axes = axes.flatten()

    # Amplitude map
    im = axes[0].pcolormesh(TRACE, WN, fft_amp[:idx, :].T, shading='nearest')
    hyp.colorbar_magic(im)
    axes[0].set(xlabel=xlabel, ylabel="Wavenumber (cm-1)", title="Amplitude map")
    axes[0].xaxis.set_minor_locator(AutoMinorLocator(5))
    if source == "wl":
        for wl in wl_of_interest:
            axes[0].axvline(wl, linestyle='--', alpha=0.75, c='white')

    # Phase map
    im = axes[1].pcolormesh(TRACE, WN, fft_phase[:idx, :].T, shading='nearest',
                            vmin=-np.pi, vmax=np.pi, cmap='twilight_shifted')
    hyp.colorbar_magic(im)
    axes[1].set(xlabel=xlabel, ylabel="Wavenumber (cm-1)", title="Phase map")
    axes[1].xaxis.set_minor_locator(AutoMinorLocator(5))

    # Averaged / 0th-component amplitude
    if source == "wl":
        axes[2].plot(fft_wn_plot, fft_wn_avg_amp[:idx], '-o')
        axes[2].set_title("Averaged Amplitude")
    else:
        axes[2].plot(fft_wn_plot, fft_amp[:idx, 0], '-o')
        axes[2].set_title("SVD 0th Component Amplitude")
    axes[2].set(xlabel="Wavenumber (cm-1)", ylabel="Average Amplitude")
    axes[2].xaxis.set_minor_locator(AutoMinorLocator(5))

    # Wavelengths / SVD components of interest
    if source == "wl":
        for wl in wl_of_interest:
            axes[3].plot(fft_wn, fft_amp[:, hyb.numpy_nearest(xtraces, wl, 'id')],
                         label=f"{wl:.1f} nm", alpha=0.75)
        axes[3].set_title("Wavelengths of Interest")
    else:
        for i, comp in enumerate(svd_comps):
            axes[3].plot(fft_wn, fft_amp[:, i], label=f"SVD {comp}", alpha=0.75)
        axes[3].set_title("SVD Components")
    axes[3].set(xlabel="Wavenumber (cm-1)", ylabel="Amplitude")
    axes[3].legend()

    plt.tight_layout()
    fig.savefig(f"{dir_FFT}\\{fname}_FFT_amp_phase_map.png", dpi=300)
    plt.close(fig)

# ── STFT ───────────────────────────────────────────────────────────────────────

def run_stft(data, t, stft_window_t, stft_hop_t):
    """Compute 2D STFT. Returns (stft_amp, stft_phase, stft_wn, window_centers, act_t_win)."""
    print("Calculating STFT...")
    stft_complex, stft_f, window_centers, act_t_win, _ = hyf.stft_2d_new(data, t, stft_window_t, stft_hop_t)
    stft_amp = np.abs(stft_complex)     # shape: [window, freq, trace]
    stft_phase = np.angle(stft_complex)
    stft_wn = stft_f * 33.4             # convert THz → cm-1
    return stft_amp, stft_phase, stft_wn, window_centers, act_t_win


def _stft_plot_limits(stft_amp, source, xtraces, wl_of_interest, fit_svd_comp_of_interest):
    """Compute global y-axis limits shared across all STFT window plots."""
    if source == "wl":
        p2max = np.max(np.mean(stft_amp, axis=2))
        amp_oi = np.stack(
            [stft_amp[:, :, hyb.numpy_nearest(xtraces, wl, 'id')] for wl in wl_of_interest],
            axis=2
        )
    else:
        p2max = np.max(stft_amp[:, :, 0])
        amp_oi = np.stack([stft_amp[:, :, c] for c in fit_svd_comp_of_interest], axis=2)
    return p2max, np.max(amp_oi)


def plot_stft_windows(stft_amp, stft_wn, window_centers, act_t_win, t, data, xtraces,
                      source, fname, fft_wn, fft_wn_avg_amp, fft_amp,
                      wl_of_interest, fit_svd_comp_of_interest, dir_stft):
    xlabel = "Wavelength (nm)" if source == "wl" else "SVD Component"
    p2max, p3max = _stft_plot_limits(stft_amp, source, xtraces, wl_of_interest, fit_svd_comp_of_interest)
    fft_ref = fft_wn_avg_amp if source == "wl" else fft_amp[:, 0]

    for i in range(window_centers.size):
        fig, axes = plt.subplots(2, 2, dpi=150, figsize=(10, 8))
        axes = axes.flatten()
        WN, TRACE = np.meshgrid(stft_wn, xtraces, indexing='ij')

        # Panel 0: 2D amplitude map
        im = axes[0].pcolormesh(WN, TRACE, stft_amp[i], shading='nearest')
        hyp.colorbar_magic(im)
        axes[0].set(
            title=f"STFT Amplitude Map\nWindow center = {window_centers[i]:.2f} ps, width = {act_t_win:.2e} ps",
            xlabel="Wavenumber (cm-1)", ylabel=xlabel
        )

        # Panel 1: time-domain traces with window bounds marked
        if source == "wl":
            for wl in wl_of_interest:
                axes[1].plot(t, data[:, hyb.numpy_nearest(xtraces, wl, 'id')],
                             label=f"{xlabel} = {wl:.1f} nm", alpha=0.75)
            axes[1].set_title("Traces of Wavelengths of Interest")
        else:
            for comp in fit_svd_comp_of_interest:
                axes[1].plot(t, data[:, comp], label=f"{xlabel} = SVD {comp}", alpha=0.75)
            axes[1].set_title("Traces of SVD Components of Interest")
        axes[1].axvline(window_centers[i] - act_t_win / 2, color='r', linestyle='--', alpha=0.5)
        axes[1].axvline(window_centers[i] + act_t_win / 2, color='r', linestyle='--', alpha=0.5)
        axes[1].set(xlabel="Time (ps)", ylabel="Intensity (a.u.)")
        axes[1].legend()

        # Panel 2: averaged amplitude + scaled FFT reference
        if source == "wl":
            y2 = np.mean(stft_amp[i], axis=1)
            axes[2].set_title(
                f"Wavelength-averaged STFT Amplitude\n"
                f"Window center = {window_centers[i]:.2f} ps, width = {act_t_win:.2e} ps"
            )
        else:
            y2 = stft_amp[i, :, 0]
            axes[2].set_title(
                f"0th Component STFT Amplitude\n"
                f"Window center = {window_centers[i]:.2f} ps, width = {act_t_win:.2e} ps"
            )
        axes[2].plot(stft_wn, y2, label="STFT Amplitude")
        axes[2].scatter(stft_wn, y2, alpha=0.75, c='k')
        fft_scaled = fft_ref / np.max(fft_ref) * p2max
        axes[2].plot(fft_wn, fft_scaled, '-', color='k', label="FFT", alpha=0.5)
        axes[2].set_ylim(-p2max * 0.1, p2max * 1.1)
        axes[2].set(xlabel="Wavenumber (cm-1)", ylabel="Amplitude")
        axes[2].legend()

        # Panel 3: traces / SVD components of interest
        if source == "wl":
            for wl in wl_of_interest:
                axes[3].plot(stft_wn, stft_amp[i, :, hyb.numpy_nearest(xtraces, wl, 'id')],
                             label=f"{wl:.1f} nm", alpha=0.75)
            axes[3].set_title("Wavelengths of Interest")
        else:
            for comp in fit_svd_comp_of_interest:
                axes[3].plot(stft_wn, stft_amp[i, :, comp], label=f"SVD {comp}", alpha=0.75)
            axes[3].set_title("SVD Components")
        axes[3].set_ylim(-p3max * 0.1, p3max * 1.1)
        axes[3].set(xlabel="Wavenumber (cm-1)", ylabel="Amplitude")
        axes[3].legend()

        plt.tight_layout()
        fig.savefig(f"{dir_stft}\\#{i:02d}_{fname}_STFT_{window_centers[i]:.2f} ps.png", dpi=300)
        plt.close(fig)

# ── STFT fit ───────────────────────────────────────────────────────────────────
def func_exp2(x, A, tao, c):
    x = np.asarray(x)
    y = np.zeros_like(x, dtype=float)
    mask = x >= 0
    y[mask] = A * np.exp(-(x[mask])/tao)
    y = y + c
    return y

func_class_STFT = hyfit.func_class(func_exp2, 
                                 funcname= 'STFT func class',
                                 param_name = ['A', 'tao',  'c'],
                                 p0 = np.array([1, 0, 0]),
                                 lb = np.array([0, 0, - 0]),
                                 hb = np.array([np.inf, 1000, np.inf]))

def run_stft_fit(stft_amp, stft_wn, window_centers, xtraces, source,
                 wl_of_interest, fit_wl_sm_range, fit_svd_comp_of_interest,
                 fit_wn_guess, fit_p0, fit_lb, fit_hb, fit_end_buffer,
                 fname, dir_out):
    n_fit_wns = fit_wn_guess.size

    # Build per-trace amplitude arrays
    if source == "wl":
        name_suffix = [f"{wl:.1f}nm" for wl in wl_of_interest]
        fit_amps = np.zeros((window_centers.size, stft_wn.size, wl_of_interest.size))
        for i, wl in enumerate(wl_of_interest):
            sm0 = np.clip(hyb.numpy_nearest(xtraces, wl - fit_wl_sm_range / 2, 'id'), 0, xtraces.size)
            sm1 = np.clip(hyb.numpy_nearest(xtraces, wl + fit_wl_sm_range / 2, 'id'), 0, xtraces.size)
            fit_amps[:, :, i] = np.mean(stft_amp[:, :, sm0:sm1], axis=2)
    else:
        name_suffix = [f"svd#{c}" for c in fit_svd_comp_of_interest]
        fit_amps = np.zeros((window_centers.size, stft_wn.size, fit_svd_comp_of_interest.size))
        for i, comp in enumerate(fit_svd_comp_of_interest):
            fit_amps[:, :, i] = stft_amp[:, :, comp]

    # Resolve wavenumber indices once
    wn_idx = np.array([hyb.numpy_nearest(stft_wn, wn, 'id') for wn in fit_wn_guess])
    act_wn_fit = stft_wn[wn_idx]

    for i, suffix in enumerate(name_suffix):
        dir_fit = hyb.check_make_dir(f"{dir_out}\\FD_STFT_fit#{i}_{suffix}", auto_rename=False)
        y_original = fit_amps[:, wn_idx, i]    # shape: [window, n_fit_wns]
        y_fitted = np.zeros_like(y_original)
        end = len(y_original) - fit_end_buffer
        y_original = y_original / np.max(y_original)  # normalize for fitting

        for j in range(n_fit_wns):
            t_fit = window_centers[fit_end_buffer:end]
            y_fit = y_original[fit_end_buffer:end, j]  # normalize for fitting

            fitter = hyfit.fitter_1D(
                f'wn {act_wn_fit[j]:.1f} cm-1', func_class_STFT,
                t_fit, y_fit, p0=fit_p0, lb=fit_lb, hb=fit_hb
            )
            fitter.fit()
            y_fitted[fit_end_buffer:end, j] = fitter.y_fit

            fig, ax = plt.subplots(dpi=150, figsize=(6, 4))
            ax.plot(window_centers, y_original[:, j], 'ko', label="Original")
            ax.plot(fitter.x, y_fitted[fit_end_buffer:end, j], 'r-', linewidth=4, label="Fitted", alpha=0.5)
            ax.set(xlabel="Time (ps)", ylabel="Amplitude (a.u.)",
                   title=(f"STFT Fit for WN = {act_wn_fit[j]:.1f} cm-1\n"
                          f"Time_constant = {fitter.params['value'].iloc[1]:.3f}±{fitter.params['std'].iloc[1]:.2e} ps"))
            ax.legend()
            fig.tight_layout()

            base = f"{dir_fit}\\#{j:02d}_{fname}_STFT_fit_wn{act_wn_fit[j]:.1f}cm-1"
            fig.savefig(f"{base}.png", dpi=150)
            plt.close(fig)
            fitter.save_params(f"{base}_params.csv")
            fitter.save_data(f"{base}_data.csv")

    print("STFT fit completed.")

# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    # I/O setup
    dir_in = hyb.GUI_qt_get_dir(remember=True, prompt="Select processed TA data directory")
    dir_out = hyb.check_make_dir(f"{dir_in}\\FD", auto_rename=True)
    params_all.to_json(f"{dir_out}\\FD_configs.json")
    print(f"Input directory: {dir_in}")

    # Load and preprocess
    t, data, xtraces, names, fname = load_data(source, dir_in, svd_comps, wllim0, wllim1)
    t, data = trim_and_even_time(t, data, tlim0, tlim1, t_even_mode, t_interp_dt_mode)
    data[np.isnan(data)] = 0
    if trig_remove_bg:
        for i in range(xtraces.size):
            data[:, i], _ = remove_exp_bg_1D(t, data[:, i])
        print("Exponential background removed from all traces.")

    # FFT
    fft_amp, fft_wn, fft_phase, fft_wn_avg_amp = run_fft(data, t)
    dir_FFT = hyb.check_make_dir(f"{dir_out}\\FD_FFT_data", auto_rename=False)
    plot_fft(fft_amp, fft_wn, fft_phase, fft_wn_avg_amp,
             xtraces, source, fname, t,
             fft_plot_max_wn, wl_of_interest, svd_comps, dir_FFT)
    hyb.save_combined_matrix(fft_amp, fft_wn, xtraces,
                             f"{dir_FFT}\\{fname}_FFT_amp_wn_wl.csv", delimiter=',')

    # STFT
    stft_amp, stft_phase, stft_wn, window_centers, act_t_win = run_stft(data, t, stft_window_t, stft_hop_t)
    dir_stft = hyb.check_make_dir(f"{dir_out}\\FD_STFT", auto_rename=False)
    plot_stft_windows(stft_amp, stft_wn, window_centers, act_t_win, t, data, xtraces,
                      source, fname, fft_wn, fft_wn_avg_amp, fft_amp,
                      wl_of_interest, fit_svd_comp_of_interest, dir_stft)
    dir_stft_txt = hyb.check_make_dir(f"{dir_out}\\FD_STFT_txt", auto_rename=False)
    for i in range(window_centers.size):
        hyb.save_combined_matrix(
            stft_amp[i], stft_wn, xtraces,
            f"{dir_stft_txt}\\#{i:02d}_{fname}_STFT_amp_wn_wl_t{window_centers[i]:.2f}.csv",
            delimiter=','
        )
    print("STFT calculation and visualization completed.")

    # STFT fit
    run_stft_fit(stft_amp, stft_wn, window_centers, xtraces, source,
                 wl_of_interest, fit_wl_sm_range, fit_svd_comp_of_interest,
                 fit_wn_guess, fit_p0, fit_lb, fit_hb, fit_end_buffer,
                 fname, dir_out)


if __name__ == "__main__":
    main()
