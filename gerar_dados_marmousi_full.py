import json
import os
import time
import numpy as np
import torch
import deepwave
from deepwave import scalar

VP_PATH = os.environ.get("VP_PATH", "deepwave/docs/marmousi_vp.bin")
OUT_BIN = os.environ.get("OUT_BIN", "sismograma_marmousi_full.bin")
OUT_META = os.environ.get("OUT_META", "marmousi_full_meta.json")
N_SHOTS = int(os.environ.get("N_SHOTS", "36"))
SHOT_BATCH = int(os.environ.get("SHOT_BATCH", "6"))
ACCURACY = int(os.environ.get("ACCURACY", "4"))
NT = int(os.environ.get("NT", "768"))

NY, NX = 751, 2301
DX = 4.0
DT = 0.004
FREQ = 25.0
PEAK_TIME = 1.5 / FREQ

SOURCE_DEPTH = 2
N_RECEIVERS = 384
D_RECEIVER = 6
FIRST_RECEIVER = 0
RECEIVER_DEPTH = 2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

v_raw = np.fromfile(VP_PATH, dtype=np.float32)
if v_raw.size != NY * NX:
    raise ValueError(f"Esperava {NY * NX} floats em {VP_PATH}, mas encontrou {v_raw.size}")

v_a = v_raw.reshape(NY, NX)
v_b = v_raw.reshape(NX, NY).T

if np.std(v_a[0]) < 1.0 and 1400.0 <= np.mean(v_a[0]) <= 1600.0:
    v_np = v_a
elif np.std(v_b[0]) < 1.0 and 1400.0 <= np.mean(v_b[0]) <= 1600.0:
    v_np = v_b
else:
    v_np = v_a

v = torch.from_numpy(np.ascontiguousarray(v_np)).to(device)
wavelet = deepwave.wavelets.ricker(FREQ, NT, DT, PEAK_TIME, dtype=torch.float32)

rec_loc_base = torch.zeros(N_RECEIVERS, 2, dtype=torch.long)
rec_loc_base[:, 0] = RECEIVER_DEPTH
rec_loc_base[:, 1] = torch.arange(N_RECEIVERS) * D_RECEIVER + FIRST_RECEIVER

all_src_x = torch.linspace(10, 2290, N_SHOTS).round().long()
data = np.empty((N_SHOTS, N_RECEIVERS, NT), dtype=np.float32)

print(
    f"Dispositivo: {device} | Threads PyTorch: {torch.get_num_threads()} | "
    f"Modelo: {NY}x{NX} (dx={DX}m) | Tiros: {N_SHOTS} (batch={SHOT_BATCH}) | "
    f"Receptores: {N_RECEIVERS} | nt: {NT} | accuracy: {ACCURACY}",
    flush=True,
)
t0 = time.time()

with torch.no_grad():
    for s0 in range(0, N_SHOTS, SHOT_BATCH):
        s1 = min(s0 + SHOT_BATCH, N_SHOTS)
        cur_shots = s1 - s0

        src_loc = torch.zeros(cur_shots, 1, 2, dtype=torch.long, device=device)
        src_loc[:, 0, 0] = SOURCE_DEPTH
        src_loc[:, 0, 1] = all_src_x[s0:s1].to(device)

        src_amp = wavelet.view(1, 1, NT).repeat(cur_shots, 1, 1).to(device)
        rec_loc = rec_loc_base.unsqueeze(0).repeat(cur_shots, 1, 1).to(device)

        out = scalar(
            v,
            DX,
            DT,
            source_amplitudes=src_amp,
            source_locations=src_loc,
            receiver_locations=rec_loc,
            accuracy=ACCURACY,
            pml_freq=FREQ,
        )

        data[s0:s1] = out[-1].detach().cpu().numpy()

        elapsed = time.time() - t0
        rate = s1 / elapsed
        eta = (N_SHOTS - s1) / rate if rate > 0 else 0.0
        print(f"Tiros {s1:3d}/{N_SHOTS} | Decorrido: {elapsed/60:5.1f} min | ETA: {eta/60:5.1f} min", flush=True)

data.tofile(OUT_BIN)

meta = {
    "vp_path": VP_PATH,
    "out_bin": OUT_BIN,
    "ny": NY,
    "nx": NX,
    "dx_m": DX,
    "dt_s": DT,
    "nt": NT,
    "total_time_s": round(NT * DT, 4),
    "freq_hz": FREQ,
    "accuracy": ACCURACY,
    "n_shots": N_SHOTS,
    "n_receivers": N_RECEIVERS,
    "n_traces": N_SHOTS * N_RECEIVERS,
    "v_min_ms": float(v_np.min()),
    "v_max_ms": float(v_np.max()),
    "file_size_mb": round(os.path.getsize(OUT_BIN) / (1024 ** 2), 2),
    "generation_time_s": round(time.time() - t0, 2),
}

with open(OUT_META, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print(f"Concluido: {OUT_BIN} ({meta['file_size_mb']} MB, {meta['n_traces']} tracos) | Tempo total: {meta['generation_time_s']/60:.1f} min")
