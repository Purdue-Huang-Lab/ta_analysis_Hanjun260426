'''
This script performs wavelet transform for TA data.
'''

import numpy as np
import pywt
import matplotlib.pyplot as plt

def CWT_1D(y, scales, sampling_period, wavelet='cmor1.5-1.0'):
    '''
    Perform continuous wavelet transform for 1D data.
    
    Parameters:
    y: 1D array of data
    scales: 1D array of scales to use for the CWT
    sampling_period: float, sampling period of the data
    wavelet: string, name of the wavelet to use (e.g., 'cmor1.5-1.0')
    
    Returns:
    coeffs: list of wavelet coefficients
    freqs: list of frequencies corresponding to the scales
    '''
    coeffs, freqs = pywt.cwt(y, scales, wavelet, sampling_period)
    return coeffs, freqs

# example code
if __name__ == "__main__":
    # Generate synthetic data
    t = np.linspace(0, 100, 1001)
    y = np.sin(2 * np.pi * t/5.0)*np.exp(-t/50) + 0.5*np.cos(2 * np.pi * t/1.0)*np.exp(-t/15) + 0.2 * np.random.normal(size=t.shape)    # oscillating signal with noise, period = 5, damp = 50

    # Perform CWT
    sampling_period = t[1] - t[0]

    scales = pywt.frequency2scale('cmor1.0-1.0', np.linspace(0.01, 1, 100)*sampling_period) # for cmor wavelets, the normalized frequency 1 = 1/sampling_period.
    # print(scales)
    # scales = np.arange(1, 128)
    coeffs, freqs = CWT_1D(y, scales, sampling_period, wavelet='cmor1.0-1.0')   

    power = np.abs(coeffs) ** 2
    T, F = np.meshgrid(t, freqs)
    plt.figure(figsize=(10, 6))
    plt.contourf(T, F, power, levels=100, cmap='viridis')
    plt.xlabel('Time (s)')
    plt.ylabel('Frequency (Hz)')
    plt.title('Continuous Wavelet Transform')
    plt.colorbar(label='Power')
    plt.show()
    print(freqs)