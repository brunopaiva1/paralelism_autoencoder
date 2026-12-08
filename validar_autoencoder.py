import numpy as np
import matplotlib.pyplot as plt

N, nt, latent = 4096, 512, 32
n_shots, n_rec = 32, 128

X = np.fromfile("sismograma_marmousi.bin", dtype=np.float32).reshape(N, nt)
R = np.fromfile("reconstruido.bin", dtype=np.float32).reshape(N, nt)
Z = np.fromfile("espaco_latente.bin", dtype=np.float32).reshape(N, latent)

mse_ae = np.mean((X - R) ** 2)
snr_ae = 10.0 * np.log10(np.sum(X ** 2) / (np.sum((X - R) ** 2) + 1e-12))

media = X.mean(axis=0, keepdims=True)
Xc = X - media
_, _, Vt = np.linalg.svd(Xc, full_matrices=False)
X_pca = (Xc @ Vt[:latent].T) @ Vt[:latent] + media

mse_pca = np.mean((X - X_pca) ** 2)
snr_pca = 10.0 * np.log10(np.sum(X ** 2) / (np.sum((X - X_pca) ** 2) + 1e-12))

print(f"Taxa de compressão: {nt} -> {latent} ({nt/latent:.0f}x)")
print(f"Autoencoder | MSE: {mse_ae:.8f} | SNR: {snr_ae:.2f} dB")
print(f"PCA (32d)   | MSE: {mse_pca:.8f} | SNR: {snr_pca:.2f} dB")

tiro = n_shots // 2
orig = X[tiro * n_rec : (tiro + 1) * n_rec].T
rec  = R[tiro * n_rec : (tiro + 1) * n_rec].T
diff = orig - rec

vmax = np.quantile(np.abs(orig), 0.98)

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
axes[0].imshow(orig, aspect="auto", cmap="gray", vmin=-vmax, vmax=vmax)
axes[0].set_title("Original (Deepwave / Marmousi)")
axes[0].set_xlabel("Receptor")
axes[0].set_ylabel("Amostra de Tempo (nt)")

axes[1].imshow(rec, aspect="auto", cmap="gray", vmin=-vmax, vmax=vmax)
axes[1].set_title(f"Reconstruído AE ({latent} dims | SNR={snr_ae:.1f} dB)")
axes[1].set_xlabel("Receptor")

axes[2].imshow(diff, aspect="auto", cmap="gray", vmin=-vmax, vmax=vmax)
axes[2].set_title("Resíduo (Original - Reconstruído)")
axes[2].set_xlabel("Receptor")

plt.tight_layout()
plt.savefig("comparacao_reconstrucao.png", dpi=150)
print("Imagem salva em comparacao_reconstrucao.png")
