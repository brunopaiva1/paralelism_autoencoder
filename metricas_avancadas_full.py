import json
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

META_PATH = os.environ.get("META_PATH", "marmousi_full_meta.json")
LAT_PATH = os.environ.get("LAT_PATH", "espaco_latente_full.bin")
REC_PATH = os.environ.get("REC_PATH", "reconstruido_full.bin")

with open(META_PATH, "r", encoding="utf-8") as f:
    meta = json.load(f)

orig_path = meta["out_bin"]
n_shots = int(meta["n_shots"])
n_rec = int(meta["n_receivers"])
nt = int(meta["nt"])
dt = float(meta["dt_s"])
n_traces = n_shots * n_rec
latent = os.path.getsize(LAT_PATH) // (4 * n_traces)

X_2d = np.fromfile(orig_path, dtype=np.float32).reshape(n_traces, nt)
R_2d = np.fromfile(REC_PATH, dtype=np.float32).reshape(n_traces, nt)

pca = PCA(n_components=latent, svd_solver="full")
R_pca_2d = pca.inverse_transform(pca.fit_transform(X_2d)).astype(np.float32)

def compute_metrics(orig, rec):
    diff = orig - rec
    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(diff)))
    sig_pow = float(np.mean(orig ** 2))
    snr = 10.0 * np.log10(sig_pow / max(mse, 1e-18))
    peak = float(np.max(np.abs(orig)))
    psnr = 20.0 * np.log10(peak / max(rmse, 1e-18))
    r2 = 1.0 - float(np.sum(diff ** 2) / max(np.sum((orig - np.mean(orig)) ** 2), 1e-18))
    pearson = float(np.corrcoef(orig.ravel(), rec.ravel())[0, 1])
    nrmse = rmse / max(float(np.std(orig)), 1e-18)
    return {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "NRMSE": nrmse,
        "SNR_dB": snr,
        "PSNR_dB": psnr,
        "R2_pct": r2 * 100.0,
        "Pearson_r": pearson,
    }

m_ae = compute_metrics(X_2d, R_2d)
m_pca = compute_metrics(X_2d, R_pca_2d)

print(f"{'Metrica':<14} | {'Autoencoder':>14} | {'PCA':>14}")
print("-" * 48)
for k in m_ae:
    if k in ("MSE", "RMSE", "MAE"):
        print(f"{k:<14} | {m_ae[k]:14.6e} | {m_pca[k]:14.6e}")
    else:
        print(f"{k:<14} | {m_ae[k]:14.4f} | {m_pca[k]:14.4f}")

X = X_2d.reshape(n_shots, n_rec, nt)
R = R_2d.reshape(n_shots, n_rec, nt)
R_pca = R_pca_2d.reshape(n_shots, n_rec, nt)

sig_rec = np.mean(X ** 2, axis=(0, 2))
err_ae_rec = np.mean((X - R) ** 2, axis=(0, 2))
err_pca_rec = np.mean((X - R_pca) ** 2, axis=(0, 2))
snr_ae_rec = 10.0 * np.log10(sig_rec / np.maximum(err_ae_rec, 1e-18))
snr_pca_rec = 10.0 * np.log10(sig_rec / np.maximum(err_pca_rec, 1e-18))

sig_tr = np.mean(X_2d ** 2, axis=1)
err_ae_tr = np.mean((X_2d - R_2d) ** 2, axis=1)
err_pca_tr = np.mean((X_2d - R_pca_2d) ** 2, axis=1)
valid_tr = sig_tr > 1e-18
snr_ae_tr = 10.0 * np.log10(sig_tr[valid_tr] / np.maximum(err_ae_tr[valid_tr], 1e-18))
snr_pca_tr = 10.0 * np.log10(sig_tr[valid_tr] / np.maximum(err_pca_tr[valid_tr], 1e-18))

freqs = np.fft.rfftfreq(nt, d=dt)
spec_orig = np.mean(np.abs(np.fft.rfft(X_2d, axis=1)), axis=0)
spec_ae = np.mean(np.abs(np.fft.rfft(R_2d, axis=1)), axis=0)
spec_pca = np.mean(np.abs(np.fft.rfft(R_pca_2d, axis=1)), axis=0)

fig, axes = plt.subplots(2, 2, figsize=(14, 9))

axes[0, 0].plot(snr_ae_rec, label=f"Autoencoder ({m_ae['SNR_dB']:.2f} dB)", color="#1f77b4", linewidth=1.6)
axes[0, 0].plot(snr_pca_rec, label=f"PCA ({m_pca['SNR_dB']:.2f} dB)", color="#d62728", linestyle="--", linewidth=1.4)
axes[0, 0].set_title("SNR Medio por Receptor")
axes[0, 0].set_xlabel("Indice do Receptor")
axes[0, 0].set_ylabel("SNR (dB)")
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

axes[0, 1].plot(freqs, spec_orig, label="Original", color="black", linewidth=1.8)
axes[0, 1].plot(freqs, spec_ae, label="Autoencoder", color="#1f77b4", linestyle="--", linewidth=1.5)
axes[0, 1].plot(freqs, spec_pca, label="PCA", color="#d62728", linestyle=":", linewidth=1.5)
axes[0, 1].set_xlim(0, 80)
axes[0, 1].set_title("Espectro de Amplitude Medio (FFT)")
axes[0, 1].set_xlabel("Frequencia (Hz)")
axes[0, 1].set_ylabel("Amplitude Media")
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

axes[1, 0].hist(snr_ae_tr, bins=50, alpha=0.65, label="Autoencoder", color="#1f77b4")
axes[1, 0].hist(snr_pca_tr, bins=50, alpha=0.55, label="PCA", color="#d62728")
axes[1, 0].set_title("Distribuicao de SNR nos 13.824 Tracos")
axes[1, 0].set_xlabel("SNR por Traco (dB)")
axes[1, 0].set_ylabel("Quantidade de Tracos")
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

idx = np.random.default_rng(42).choice(X_2d.size, size=20000, replace=False)
x_sub = X_2d.ravel()[idx]
r_sub = R_2d.ravel()[idx]
lim = max(float(np.percentile(np.abs(x_sub), 99.9)), 1e-6)
axes[1, 1].scatter(x_sub, r_sub, s=2, alpha=0.25, color="#1f77b4")
axes[1, 1].plot([-lim, lim], [-lim, lim], color="black", linestyle="--", linewidth=1.0)
axes[1, 1].set_xlim(-lim, lim)
axes[1, 1].set_ylim(-lim, lim)
axes[1, 1].set_title(f"Original vs. Reconstruido (r = {m_ae['Pearson_r']:.4f} | R2 = {m_ae['R2_pct']:.2f}%)")
axes[1, 1].set_xlabel("Amplitude Original")
axes[1, 1].set_ylabel("Amplitude Reconstruida")
axes[1, 1].grid(True, alpha=0.3)

fig.suptitle("Metricas Avancadas de Reconstrucao Sismica (Marmousi Completo - 16x)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("metricas_sismicas_full.png", dpi=180, bbox_inches="tight")
plt.close(fig)
print("Figura salva: metricas_sismicas_full.png")
