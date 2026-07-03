# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

plt.close('all')
# ==========================================
# 1. DAS PHYSICAL AND SIMULATION PARAMETERS
# ==========================================
c = 3.0e8                # Speed of light in vacuum (m/s)
n = 1.468                # Refractive index of silica optical fiber
pulse_width = 100e-9     # Optical pulse width: 100 ns
sampling_rate = 10e6     # Receiver sampling rate: 10 MS/s (dt = 0.1 us)

# Spatial resolution
delta_z = (c * pulse_width) / (2 * n)
print(f"Spatial resolution: {delta_z:.2f} meters")

fiber_length = 5000.0    # 5 km link
num_bins = int(fiber_length / delta_z)
z_axis = np.linspace(0, fiber_length, num_bins)

num_pulses = 1000
prt = 100e-6             # Pulse Repetition Time: PRP = 100 us (PRF = 10 kHz)
t_slow = np.arange(num_pulses) * prt

# ==========================================
# 2. PHASE MATRIX WITH 3 DISTURBANCES
# ==========================================
phase_matrix = np.zeros((num_bins, num_pulses))

z_s1, z_e1 = 500.0, 600.0
idx_s1, idx_e1 = np.searchsorted(z_axis, z_s1), np.searchsorted(z_axis, z_e1)

z_s2, z_e2 = 2000.0, 2100.0
idx_s2, idx_e2 = np.searchsorted(z_axis, z_s2), np.searchsorted(z_axis, z_e2)

z_s3, z_e3 = 3500.0, 3600.0
idx_s3, idx_e3 = np.searchsorted(z_axis, z_s3), np.searchsorted(z_axis, z_e3)

for p in range(num_pulses):
    phase_matrix[idx_s1:idx_e1, p] = 1 * np.sin(2 * np.pi * 30.0 * t_slow[p])
    phase_matrix[idx_s2:idx_e2, p] = 1 * np.sin(2 * np.pi * 100.0 * t_slow[p])
    
    # IMPORTANT: Explicit addition (sum) of two sinusoids in the same region
    phase_matrix[idx_s3:idx_e3, p] = 1 * np.sin(2 * np.pi * 70.0 * t_slow[p])
    phase_matrix[idx_s3:idx_e3, p] += 1 * np.sin(2 * np.pi * 180.0 * t_slow[p])

phase_matrix += np.random.normal(0, 0.05, phase_matrix.shape)

# ==========================================
# 3. INTERACTIVE GRAPHICAL INTERFACE
# ==========================================
fig, (ax_waterfall, ax_time, ax_fft) = plt.subplots(3, 1, figsize=(10, 11))

trace_numbers = np.arange(num_pulses)
cax = ax_waterfall.pcolormesh(z_axis / 1000.0, trace_numbers, phase_matrix.T, cmap='jet', shading='auto', vmin=-3, vmax=3)
fig.colorbar(cax, ax=ax_waterfall, label='Phase (rad)')

ax_waterfall.axvline(z_s1 / 1000.0, color='white', linestyle=':', label='Event 1 (30 Hz)')
ax_waterfall.axvline(z_s2 / 1000.0, color='white', linestyle='--', label='Event 2 (100 Hz)')
ax_waterfall.axvline(z_s3 / 1000.0, color='white', linestyle='-.', label='Event 3 (70+180 Hz)')

ax_waterfall.set_title("1. DAS Simulation: Interactive Waterfall (Click on Event 3, at 3.55 km)")
ax_waterfall.set_xlabel("Fiber Distance (km)")
ax_waterfall.set_ylabel("Trace Number (Pulse)")
ax_waterfall.grid(True, alpha=0.3)
ax_waterfall.legend(loc='upper right', fontsize=9)

cursor_km = 3.55  # Positioned at Event 3
cursor_line = ax_waterfall.axvline(cursor_km, color='white', linewidth=2, label=f'Cursor: {cursor_km:.2f} km')
ax_waterfall.legend(loc='upper right')

# Initialization of Panel 2 (Time Signal)
initial_bin = np.searchsorted(z_axis / 1000.0, cursor_km)
sinal_tempo = phase_matrix[initial_bin, :]

line_time, = ax_time.plot(t_slow, sinal_tempo, color='black')
ax_time.set_title(f"2. Acoustic Signal in Time - Position: {cursor_km:.2f} km")
ax_time.set_xlabel("Time (s)")
ax_time.set_ylabel("Amplitude (a.u.)")
ax_time.grid(True)

# Initialization of Panel 3 (FFT)
N = len(sinal_tempo)
fft_vals = np.fft.fft(sinal_tempo)
fft_mag = (2.0 / N) * np.abs(fft_vals[0:N//2])
f_axis = np.fft.fftfreq(N, d=prt)[0:N//2]

line_fft, = ax_fft.plot(f_axis, fft_mag, color='crimson', label='FFT Spectrum')

# Multiple peak detection (adjusted to be less restrictive)
limiar_ruido = 0.15 * np.max(fft_mag)
picos_indices, _ = find_peaks(fft_mag[:N//4], height=limiar_ruido, distance=5, prominence=0.05)
f_picos = f_axis[picos_indices]
mag_picos = fft_mag[picos_indices]

peaks_scatter = ax_fft.scatter(f_picos, mag_picos, color='blue', zorder=5, label='Detected Peaks')

texto_picos = "Detected Frequencies: " + ", ".join([f"{f:.1f} Hz" for f in f_picos])
ax_fft.set_title(f"3. Frequency Analysis (FFT) | {texto_picos}")
ax_fft.set_xlabel("Frequency (Hz)")
ax_fft.set_ylabel("Magnitude (a.u.)")
ax_fft.set_xlim(0, 300)

# Initial adaptive Y-axis
max_y = np.max(fft_mag[:N//4])
ax_fft.set_ylim(0, max_y * 1.1 if max_y > 0 else 1.0)

ax_fft.grid(True)
ax_fft.legend(loc='upper right')

def on_click(event):
    if event.inaxes == ax_waterfall:
        click_km = event.xdata
        
        if click_km is not None and 0 <= click_km <= (fiber_length / 1000.0):
            cursor_line.set_xdata(click_km)
            cursor_line.set_label(f'Cursor: {click_km:.2f} km')
            ax_waterfall.legend(loc='upper right')
            
            bin_idx = np.searchsorted(z_axis / 1000.0, click_km)
            bin_idx = np.clip(bin_idx, 0, len(z_axis)-1)
            
            new_sinal_tempo = phase_matrix[bin_idx, :]
            line_time.set_ydata(new_sinal_tempo)
            ax_time.set_title(f"2. Acoustic Signal in Time - Position: {click_km:.2f} km")
            
            new_fft_vals = np.fft.fft(new_sinal_tempo)
            new_fft_mag = (2.0 / N) * np.abs(new_fft_vals[0:N//2])
            line_fft.set_ydata(new_fft_mag)
            
            new_limiar = 0.15 * np.max(new_fft_mag)
            n_picos_idx, _ = find_peaks(new_fft_mag[:N//4], height=new_limiar, distance=5, prominence=0.05)
            n_f_picos = f_axis[n_picos_idx]
            n_mag_picos = new_fft_mag[n_picos_idx]
            
            peaks_scatter.set_offsets(np.column_stack((n_f_picos, n_mag_picos)))
            
            n_texto = "Detected Frequencies: " + ", ".join([f"{f:.1f} Hz" for f in n_f_picos]) if len(n_f_picos) > 0 else "Background noise"
            ax_fft.set_title(f"3. Frequency Analysis (FFT) | {n_texto}")
            
            # Dynamic Y-axis adjustment to include the peak with margin
            new_max_y = np.max(new_fft_mag[:N//4])
            ax_fft.set_ylim(0, new_max_y * 1.1 if new_max_y > 0 else 1.0)
            
            fig.canvas.draw_idle()

fig.canvas.mpl_connect('button_press_event', on_click)

plt.tight_layout()
plt.show()