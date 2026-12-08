import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.decomposition import PCA

META_PATH = os.environ.get("META_PATH", "marmousi_full_meta.json")
LAT_PATH = os.environ.get("LAT_PATH", "espaco_latente_full.bin")
REC_PATH = os.environ.get("REC_PATH", "reconstruido_full.bin")

if not os.path.exists(LAT_PATH):
    LAT_PATH = "espaco_latente.bin"
if not os.path.exists(REC_PATH):
    REC_PATH = "reconstruido.bin"

with open(META_PATH, "r", encoding="utf-8") as f:
    meta = json.load(f)

orig_path = meta["out_bin"]
n_shots = int(meta["n_shots"])
n_rec = int(meta["n_receivers"])
nt = int(meta["nt"])
n_traces = n_shots * n_rec

lat_bytes = os.path.getsize(LAT_PATH)
latent = lat_bytes // (4 * n_traces)

X_2d = np.fromfile(orig_path, dtype=np.float32).reshape(n_traces, nt)
Z_2d = np.fromfile(LAT_PATH, dtype=np.float32).reshape(n_traces, latent)
R_2d = np.fromfile(REC_PATH, dtype=np.float32).reshape(n_traces, nt)

sig_pow = float(np.mean(X_2d ** 2))
mse_ae = float(np.mean((X_2d - R_2d) ** 2))
snr_ae = 10.0 * np.log10(sig_pow / max(mse_ae, 1e-18))

pca = PCA(n_components=latent, svd_solver="full")
R_pca_2d = pca.inverse_transform(pca.fit_transform(X_2d)).astype(np.float32)
mse_pca = float(np.mean((X_2d - R_pca_2d) ** 2))
snr_pca = 10.0 * np.log10(sig_pow / max(mse_pca, 1e-18))

size_orig_mb = os.path.getsize(orig_path) / (1024 ** 2)
size_lat_mb = lat_bytes / (1024 ** 2)
ratio = size_orig_mb / size_lat_mb

print(f"Dataset: {orig_path} ({n_shots}x{n_rec}x{nt} | {size_orig_mb:.2f} MB)")
print(f"Latente: {LAT_PATH} ({latent} dims | {size_lat_mb:.2f} MB | {ratio:.1f}x)")
print(f"PCA ({latent} dims)         -> MSE: {mse_pca:.8f} | SNR: {snr_pca:.2f} dB")
print(f"Autoencoder ({latent} dims) -> MSE: {mse_ae:.8f} | SNR: {snr_ae:.2f} dB")
print(f"Ganho sobre PCA            -> +{snr_ae - snr_pca:.2f} dB (erro {mse_pca / max(mse_ae, 1e-18):.2f}x menor)")

X = X_2d.reshape(n_shots, n_rec, nt)
Z = Z_2d.reshape(n_shots, n_rec, latent)
R = R_2d.reshape(n_shots, n_rec, nt)
R_pca = R_pca_2d.reshape(n_shots, n_rec, nt)

shot_idx = n_shots // 2
rec_idx = n_rec // 2

shot_orig = X[shot_idx].T
shot_ae = R[shot_idx].T
shot_pca = R_pca[shot_idx].T
shot_res = shot_orig - shot_ae
shot_lat = Z[shot_idx].T

vmax = max(float(np.percentile(np.abs(shot_orig), 99)), 1e-12)
zmax = max(float(np.percentile(np.abs(shot_lat), 99)), 1e-12)

fig1, axes = plt.subplots(1, 4, figsize=(18, 6), sharey=True)
panels = [
    (shot_orig, f"Original (Tiro {shot_idx})"),
    (shot_pca, f"PCA {latent}d ({snr_pca:.2f} dB)"),
    (shot_ae, f"Autoencoder {latent}d ({snr_ae:.2f} dB)"),
    (shot_res, "Resíduo (Original - AE)"),
]
for ax, (img, title) in zip(axes, panels):
    ax.imshow(img, cmap="gray", aspect="auto", vmin=-vmax, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel("Receptor")
axes[0].set_ylabel("Amostra de Tempo (nt)")
fig1.suptitle(
    f"Marmousi Completo ({n_traces} traços x {nt} | Compressão {ratio:.0f}x)",
    fontsize=13,
    fontweight="bold",
)
plt.tight_layout()
plt.savefig("validacao_marmousi_full.png", dpi=180, bbox_inches="tight")
plt.close(fig1)

fig2 = plt.figure(figsize=(15, 8))
gs = gridspec.GridSpec(2, 3, height_ratios=[1.4, 1.0], hspace=0.38, wspace=0.25)

ax1 = fig2.add_subplot(gs[0, 0])
ax1.imshow(shot_orig, cmap="gray", aspect="auto", vmin=-vmax, vmax=vmax)
ax1.axvline(rec_idx, color="red", linestyle="--", linewidth=1, alpha=0.8)
ax1.set_title(f"Original ({nt} amostras)\nArquivo: {size_orig_mb:.2f} MB")
ax1.set_xlabel("Receptor")
ax1.set_ylabel("Amostra de Tempo (nt)")

ax2 = fig2.add_subplot(gs[0, 1])
ax2.imshow(shot_lat, cmap="coolwarm", aspect="auto", vmin=-zmax, vmax=zmax)
ax2.axvline(rec_idx, color="black", linestyle="--", linewidth=1, alpha=0.8)
ax2.set_title(f"Espaço Latente ({latent} dims | {ratio:.0f}x menor)\nArquivo: {size_lat_mb:.2f} MB")
ax2.set_xlabel("Receptor")
ax2.set_ylabel(f"Dimensão Latente (0 a {latent - 1})")

ax3 = fig2.add_subplot(gs[0, 2])
ax3.imshow(shot_ae, cmap="gray", aspect="auto", vmin=-vmax, vmax=vmax)
ax3.axvline(rec_idx, color="red", linestyle="--", linewidth=1, alpha=0.8)
ax3.set_title(f"Reconstruído pelo Decoder\nSNR: {snr_ae:.2f} dB | MSE: {mse_ae:.2e}")
ax3.set_xlabel("Receptor")
ax3.set_ylabel("Amostra de Tempo (nt)")

trace_orig = X[shot_idx, rec_idx]
trace_lat = Z[shot_idx, rec_idx]
trace_rec = R[shot_idx, rec_idx]

ax4 = fig2.add_subplot(gs[1, 0])
ax4.plot(trace_orig, color="black", linewidth=1.0)
ax4.set_title(f"Traço Original (Receptor {rec_idx} - {nt} valores)")
ax4.set_xlabel("Amostra de Tempo")
ax4.set_ylabel("Amplitude")
ax4.grid(True, alpha=0.3)

ax5 = fig2.add_subplot(gs[1, 1])
colors = ["#d62728" if v < 0 else "#1f77b4" for v in trace_lat]
ax5.bar(np.arange(latent), trace_lat, color=colors, width=0.75)
ax5.axhline(0, color="black", linewidth=0.8)
ax5.set_title(f"Código Comprimido ({latent} valores)")
ax5.set_xlabel("Índice Latente")
ax5.set_ylabel("Valor Latente")
ax5.grid(True, axis="y", alpha=0.3)

ax6 = fig2.add_subplot(gs[1, 2])
ax6.plot(trace_orig, color="black", linewidth=1.2, label="Original", alpha=0.7)
ax6.plot(trace_rec, color="crimson", linewidth=1.0, linestyle="--", label="Reconstruído")
ax6.set_title("Sobreposição do Traço (Original vs. Reconstruído)")
ax6.set_xlabel("Amostra de Tempo")
ax6.set_ylabel("Amplitude")
ax6.legend(loc="upper right", fontsize=9)
ax6.grid(True, alpha=0.3)

fig2.suptitle(
    f"Compressão Sísmica Marmousi Completo ({nt} -> {latent} -> {nt} | Taxa {ratio:.0f}x)",
    fontsize=13,
    fontweight="bold",
)
plt.savefig("visualizacao_compressao_full.png", dpi=180, bbox_inches="tight")
plt.close(fig2)

print("Figuras salvas: validacao_marmousi_full.png e visualizacao_compressao_full.png")
