import time
import numpy as np
import torch
import deepwave
import matplotlib.pyplot as plt

t0 = time.time()

v_full = np.fromfile("deepwave/docs/marmousi_vp.bin", dtype=np.float32).reshape(751, 2301)
v = torch.from_numpy(v_full[::4, ::4].copy())  # shape: (188, 576)
ny, nx = v.shape
dx = 16.0  # 4.0 m * 4

n_shots = 32
n_receivers = 128
nt = 512
dt = 0.004
freq = 10.0
peak_time = 1.5 / freq

source_locations = torch.zeros(n_shots, 1, 2, dtype=torch.long)
source_locations[:, 0, 0] = 1
source_locations[:, 0, 1] = torch.linspace(20, nx - 21, n_shots).long()

receiver_locations = torch.zeros(n_shots, n_receivers, 2, dtype=torch.long)
receiver_locations[:, :, 0] = 1
receiver_locations[:, :, 1] = torch.linspace(10, nx - 11, n_receivers).long().unsqueeze(0)

source_amplitudes = deepwave.wavelets.ricker(freq, nt, dt, peak_time).repeat(n_shots, 1, 1)

print(f"Simulando {n_shots} tiros na malha {ny}x{nx} (dx={dx} m)...")
out = deepwave.scalar(
    v, dx, dt,
    source_amplitudes=source_amplitudes,
    source_locations=source_locations,
    receiver_locations=receiver_locations,
    accuracy=4,
    pml_width=20,
)

sismogramas = out[-1].detach().cpu().numpy().astype(np.float32)

tiro_central = sismogramas[n_shots // 2].T
vmax = np.quantile(np.abs(tiro_central), 0.98)
plt.figure(figsize=(8, 6))
plt.imshow(tiro_central, aspect="auto", cmap="gray", vmin=-vmax, vmax=vmax)
plt.title("Sismograma Sintético - Marmousi (Tiro Central)")
plt.xlabel("Receptor")
plt.ylabel("Amostra de Tempo (nt)")
plt.tight_layout()
plt.savefig("preview_marmousi.png", dpi=150)

tracos = sismogramas.reshape(-1, nt)
tracos_norm = tracos / (np.max(np.abs(tracos)) + 1e-8)
tracos_norm.tofile("sismograma_marmousi.bin")

print(f"Concluído em {time.time() - t0:.1f} s!")
print(f"Dataset salvo: {tracos_norm.shape[0]} traços x {tracos_norm.shape[1]} amostras -> sismograma_marmousi.bin")
