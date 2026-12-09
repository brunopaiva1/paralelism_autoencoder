#!/usr/bin/env bash
#SBATCH --job-name=ae_marmousi_8h
#SBATCH --output=logs/ae_marmousi_%j.out
#SBATCH --error=logs/ae_marmousi_%j.err
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
##SBATCH --partition=gpu
##SBATCH --gres=gpu:1

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/paralelism_autoencoder}"
PASCAL_DIR="${PASCAL_DIR:-$HOME/pascalsuite-analyzer}"
PASCAL_REPO="${PASCAL_REPO:-https://gitlab.com/lappsufrn/pascalsuite-analyzer.git}"
PASCAL_BRANCH="${PASCAL_BRANCH:-feat/tau_integration}"

cd "$PROJECT_DIR"
mkdir -p logs resultados_npad saida_pascal

NCORES="${SLURM_CPUS_PER_TASK:-$(nproc)}"

if command -v module >/dev/null 2>&1; then
    module purge || true
    module load gcc 2>/dev/null || module load gnu 2>/dev/null || true
    module load python 2>/dev/null || module load anaconda3 2>/dev/null || module load miniconda3 2>/dev/null || true
    module load cuda 2>/dev/null || true
fi

if [ -f "$PROJECT_DIR/venv_npad/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$PROJECT_DIR/venv_npad/bin/activate"
elif [ -f "$PROJECT_DIR/venv_deepwave/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$PROJECT_DIR/venv_deepwave/bin/activate"
fi

if [ -f "autoencoder_pascal_lrelu_v2.c" ]; then
    gcc -O3 -march=native -fopenmp autoencoder_pascal_lrelu_v2.c -o autoencoder_pascal_lrelu_v2 -lm
fi

export OMP_PROC_BIND=close
export OMP_PLACES=cores

DATA_FILE="sismograma_marmousi_full.bin"
if [ ! -f "$DATA_FILE" ] && [ -f "gerar_dados_marmousi_full.py" ]; then
    python gerar_dados_marmousi_full.py
fi

NT=768
FILE_BYTES=$(stat -c%s "$DATA_FILE")
N_TRACES=$((FILE_BYTES / (4 * NT)))

OMP_NUM_THREADS="$NCORES" \
AE_FILE="$DATA_FILE" AE_INDIM=768 AE_H1=512 AE_LATENT=48 \
./autoencoder_pascal_lrelu_v2 "$N_TRACES" 300 64 "$DATA_FILE" 2>/dev/null

cp -f espaco_latente.bin resultados_npad/espaco_latente_mlp16x.bin
cp -f reconstruido.bin resultados_npad/reconstruido_mlp16x.bin
cp -f espaco_latente.bin espaco_latente_full.bin
cp -f reconstruido.bin reconstruido_full.bin

[ -f "validar_autoencoder_full.py" ] && python validar_autoencoder_full.py && cp -f validacao_marmousi_full.png resultados_npad/validacao_mlp16x.png
[ -f "metricas_avancadas_full.py" ] && python metricas_avancadas_full.py && cp -f metricas_sismicas_full.png resultados_npad/metricas_mlp16x.png

cat << 'PYEOF' > resultados_npad/train_conv2d_16x.py
import json, os, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

with open("marmousi_full_meta.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

n_shots, n_rec, nt = int(meta["n_shots"]), int(meta["n_receivers"]), int(meta["nt"])
X = np.fromfile(meta["out_bin"], dtype=np.float32).reshape(n_shots, n_rec, nt)
scale = float(np.std(X))
X_norm = (X / scale).astype(np.float32)

class SeismicConvAE16x(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=2, padding=2), nn.LeakyReLU(0.1, True),
            nn.Conv2d(32, 64, 5, stride=2, padding=2), nn.LeakyReLU(0.1, True),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.LeakyReLU(0.1, True),
            nn.Conv2d(64, 16, 3, stride=2, padding=1),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(16, 64, 4, stride=2, padding=1), nn.LeakyReLU(0.1, True),
            nn.ConvTranspose2d(64, 64, 4, stride=2, padding=1), nn.LeakyReLU(0.1, True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.LeakyReLU(0.1, True),
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),
        )
    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cpu":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))

model = SeismicConvAE16x().to(device)
epochs = 400 if device.type == "cuda" else 180
optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
criterion = nn.MSELoss()

tensor_x = torch.from_numpy(X_norm[:, None, :, :])
loader = DataLoader(TensorDataset(tensor_x), batch_size=6, shuffle=True)

t0 = time.time()
for ep in range(1, epochs + 1):
    model.train()
    for (bx,) in loader:
        bx = bx.to(device)
        optimizer.zero_grad()
        rec, _ = model(bx)
        loss = criterion(rec, bx)
        loss.backward()
        optimizer.step()
    scheduler.step()
    if ep % 50 == 0 or ep == epochs:
        print(f"Conv2D Epoca {ep:3d}/{epochs} | Loss: {loss.item():.6f} | Tempo: {time.time()-t0:.1f}s")

model.eval()
with torch.no_grad():
    rec_all, z_all = model(tensor_x.to(device))
    R = (rec_all[:, 0].cpu().numpy() * scale).astype(np.float32)
    Z = z_all.cpu().numpy().astype(np.float32)

Z.tofile("resultados_npad/espaco_latente_conv2d_16x.bin")
R.tofile("resultados_npad/reconstruido_conv2d_16x.bin")
sig_pow, mse = float(np.mean(X ** 2)), float(np.mean((X - R) ** 2))
snr = 10.0 * np.log10(sig_pow / max(mse, 1e-18))
r2 = (1.0 - float(np.sum((X - R) ** 2) / np.sum((X - np.mean(X)) ** 2))) * 100.0
pearson = float(np.corrcoef(X.ravel(), R.ravel())[0, 1])
print(f"Conv2D 16x ({X.nbytes / Z.nbytes:.1f}x) -> MSE: {mse:.8f} | SNR: {snr:.2f} dB | R2: {r2:.2f}% | r: {pearson:.4f}")
PYEOF

OMP_NUM_THREADS="$NCORES" python resultados_npad/train_conv2d_16x.py

if [ ! -d "$PASCAL_DIR/.git" ]; then
    git clone "$PASCAL_REPO" "$PASCAL_DIR"
fi
git -C "$PASCAL_DIR" fetch --all
git -C "$PASCAL_DIR" checkout "$PASCAL_BRANCH"
git -C "$PASCAL_DIR" pull origin "$PASCAL_BRANCH" || true

PASCAL_VENV="${PASCAL_VENV:-$HOME/pascalsuite-analyzer/venv/bin/activate}"
[ -f "$PASCAL_VENV" ] && source "$PASCAL_VENV"

PASCAL_TXT="saida_pascal/pascal_npad_${SLURM_JOB_ID:-local}.txt"

if command -v pascalanalyzer >/dev/null 2>&1; then
    export LD_LIBRARY_PATH="$PASCAL_DIR/pascalanalyzer/libinstr:${LD_LIBRARY_PATH:-}"
    CORES_LIST="1"; c=2
    while [ "$c" -le "$NCORES" ]; do CORES_LIST="${CORES_LIST},${c}"; c=$((c * 2)); done

    export AE_FILE="$DATA_FILE" AE_INDIM=768 AE_H1=512 AE_LATENT=48 AE_BATCH=64 AE_EPOCHS=5
    pascalanalyzer ./autoencoder_pascal_lrelu_v2 \
        -t man --ragt acc \
        -c "$CORES_LIST" \
        -i "$((N_TRACES/8)),$((N_TRACES/4)),$((N_TRACES/2)),${N_TRACES}" \
        -r 3 \
        -o "saida_pascal/resultados_npad_${SLURM_JOB_ID:-local}.json" \
        > "$PASCAL_TXT" 2>&1
fi