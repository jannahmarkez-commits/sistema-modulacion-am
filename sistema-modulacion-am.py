import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

# ==========================================
# 1. PARÁMETROS Y DEFINICIÓN DE VARIABLES
# ==========================================
fs = 500000          # Frecuencia de muestreo (500 kHz)
t_final = 0.005      # Duración (5 ms)
t = np.arange(0, t_final, 1 / fs) # <-- AQUÍ SE DEFINE 't'

fm = 1000            # Frecuencia del mensaje = 1 kHz
fc = 20000           # Frecuencia de la portadora = 20 kHz
Am = 1.0             # Amplitud mensaje
Ac = 2.0             # Amplitud portadora
mu = 0.8             # Índice de modulación

# ==========================================
# 2. SEÑALES Y MODULACIÓN
# ==========================================
m_t = Am * np.cos(2 * np.pi * fm * t)
c_t = Ac * np.cos(2 * np.pi * fc * t)
s_am = Ac * (1 + mu * (m_t / Am)) * np.cos(2 * np.pi * fc * t)

# ==========================================
# 3. CANAL CON RUIDO (AWGN) Y DEMODULACIÓN
# ==========================================
snr_db = 12
potencia_senal = np.mean(s_am ** 2)
potencia_ruido = potencia_senal / (10 ** (snr_db / 10))
ruido = np.random.normal(0, np.sqrt(potencia_ruido), len(t))
s_recibida = (s_am * 0.7) + ruido

s_rectificada = np.maximum(0, s_recibida)
b, a = butter(4, (fm * 2.5) / (fs / 2), btype='low')
m_recuperada = filtfilt(b, a, s_rectificada)
m_recuperada = m_recuperada - np.mean(m_recuperada)

# ==========================================
# 4. CÁLCULO DE SPECTRO DE FRECUENCIA (FFT)
# ==========================================
def calcular_fft(signal):
    N = len(signal)
    fft_vals = np.fft.fft(signal)
    freqs = np.fft.fftfreq(N, 1 / fs)
    mask = freqs >= 0
    return freqs[mask] / 1e3, (2.0 / N) * np.abs(fft_vals[mask])

f_m, mag_m = calcular_fft(m_t)
f_am, mag_am = calcular_fft(s_am)
f_rec, mag_rec = calcular_fft(s_recibida)
f_dem, mag_dem = calcular_fft(m_recuperada)

# ==========================================
# 5. GRAFICACIÓN
# ==========================================
fig, axs = plt.subplots(4, 2, figsize=(12, 8))

# Columna Tiempo
axs[0, 0].plot(t * 1e3, m_t, color='blue')
axs[0, 0].set_title("1. Mensaje m(t)")
axs[1, 0].plot(t * 1e3, s_am, color='cyan')
axs[1, 0].set_title("2. Señal Modulada s_AM(t)")
axs[2, 0].plot(t * 1e3, s_recibida, color='red')
axs[2, 0].set_title("3. Señal Recibida con Ruido")
axs[3, 0].plot(t * 1e3, m_recuperada, color='green')
axs[3, 0].set_title("4. Mensaje Recuperado")

# Columna Frecuencia
axs[0, 1].plot(f_m, mag_m, color='blue')
axs[0, 1].set_title("Espectro Mensaje")
axs[1, 1].plot(f_am, mag_am, color='cyan')
axs[1, 1].set_title("Espectro AM")
axs[2, 1].plot(f_rec, mag_rec, color='red')
axs[2, 1].set_title("Espectro + Ruido")
axs[3, 1].plot(f_dem, mag_dem, color='green')
axs[3, 1].set_title("Espectro Filtrado")

for ax in axs.flat:
    ax.set_xlim(left=0)
    ax.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig("grafica_sistema_am.png", dpi=150)
plt.show()