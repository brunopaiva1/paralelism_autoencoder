#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

PASCAL_DIR="${PASCAL_DIR:-$HOME/pascalsuite-analyzer}"
PASCAL_LIB="${PASCAL_LIB:-$PASCAL_DIR/pascalanalyzer/libinstr}"
PASCAL_VENV="${PASCAL_VENV:-$PASCAL_DIR/venv}"
PY_VENV="${PY_VENV:-$PROJECT_DIR/venv_deepwave}"

THREADS="${THREADS:-8}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-150}"
BENCH_EPOCHS="${BENCH_EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LATENT_DIM="${LATENT_DIM:-32}"
N_TRACES="${N_TRACES:-4096}"
CORES_LIST="${CORES_LIST:-1,2,4,8}"
INPUTS_LIST="${INPUTS_LIST:-512,1024,2048,4096}"
REPS="${REPS:-3}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-}"

setup_env() {
    if [ ! -d "$PY_VENV" ]; then
        python3 -m venv "$PY_VENV"
    fi

    "$PY_VENV/bin/pip" install --upgrade pip setuptools wheel

    if [ -n "$TORCH_INDEX_URL" ]; then
        "$PY_VENV/bin/pip" install torch --index-url "$TORCH_INDEX_URL"
    elif command -v nvidia-smi >/dev/null 2>&1; then
        "$PY_VENV/bin/pip" install torch
    else
        "$PY_VENV/bin/pip" install torch --index-url https://download.pytorch.org/whl/cpu
    fi

    "$PY_VENV/bin/pip" install deepwave

    if [ -f "$PROJECT_DIR/requirements.txt" ]; then
        "$PY_VENV/bin/pip" install -r "$PROJECT_DIR/requirements.txt"
    fi

    "$PY_VENV/bin/python" -c "import torch, deepwave; print('PyTorch:', torch.__version__, '| Deepwave:', deepwave.__version__, '| CUDA:', torch.cuda.is_available())"
}

generate_data() {
    if [ ! -f "$PROJECT_DIR/gerar_dados_marmousi.py" ]; then
        echo "Arquivo gerar_dados_marmousi.py nao encontrado." >&2
        exit 1
    fi
    "$PY_VENV/bin/python" "$PROJECT_DIR/gerar_dados_marmousi.py"
}

compile_one() {
    local src="$1"
    local bin="$2"
    if [ -f "$src" ]; then
        gcc -O3 -march=native -fopenmp \
            -I"$PASCAL_LIB" \
            -L"$PASCAL_LIB" \
            -Wl,-rpath,"$PASCAL_LIB" \
            "$src" -lm -lmpascalops -o "$bin"
    fi
}

build_bins() {
    compile_one "$PROJECT_DIR/autoencoder_pascal_lrelu.c" "$PROJECT_DIR/autoencoder_pascal_lrelu"
    compile_one "$PROJECT_DIR/autoencoder_pascal_lrelu_v2.c" "$PROJECT_DIR/autoencoder_pascal_lrelu_v2"
}

run_train() {
    local version="${1:-v2}"
    local bin="$PROJECT_DIR/autoencoder_pascal_lrelu_v2"
    if [ "$version" = "v1" ] || [ ! -x "$bin" ]; then
        bin="$PROJECT_DIR/autoencoder_pascal_lrelu"
    fi
    if [ ! -x "$bin" ]; then
        echo "Binario nao encontrado. Execute: $0 build" >&2
        exit 1
    fi

    OMP_NUM_THREADS="$THREADS" \
    OMP_PROC_BIND=close \
    OMP_PLACES=cores \
    AE_EPOCHS="$TRAIN_EPOCHS" \
    AE_BATCH="$BATCH_SIZE" \
    AE_LATENT="$LATENT_DIM" \
    "$bin" "$N_TRACES" 2>/dev/null

    cp -f "$PROJECT_DIR/espaco_latente.bin" "$PROJECT_DIR/espaco_latente_20db.bin"
    cp -f "$PROJECT_DIR/reconstruido.bin" "$PROJECT_DIR/reconstruido_20db.bin"

    if [ -f "$PROJECT_DIR/validar_autoencoder.py" ]; then
        "$PY_VENV/bin/python" "$PROJECT_DIR/validar_autoencoder.py"
    fi
    if [ -f "$PROJECT_DIR/visualizar_compressao.py" ]; then
        "$PY_VENV/bin/python" "$PROJECT_DIR/visualizar_compressao.py"
    fi
}

run_pascal_for() {
    local bin="$1"
    local out_json="$2"
    if [ ! -x "$bin" ]; then
        echo "Binario $bin nao encontrado. Pulando." >&2
        return
    fi

    LD_LIBRARY_PATH="$PASCAL_LIB:${LD_LIBRARY_PATH:-}" \
    OMP_PROC_BIND=close \
    OMP_PLACES=cores \
    AE_EPOCHS="$BENCH_EPOCHS" \
    AE_BATCH="$BATCH_SIZE" \
    AE_LATENT="$LATENT_DIM" \
    "$PASCAL_VENV/bin/pascalanalyzer" "$bin" \
        -t man \
        --ragt acc \
        -c "$CORES_LIST" \
        -i "$INPUTS_LIST" \
        -r "$REPS" \
        -o "$out_json"
}

run_benchmark() {
    local target="${1:-both}"
    if [ ! -x "$PASCAL_VENV/bin/pascalanalyzer" ]; then
        echo "pascalanalyzer nao encontrado em $PASCAL_VENV/bin/pascalanalyzer" >&2
        exit 1
    fi

    case "$target" in
        v1)
            run_pascal_for "$PROJECT_DIR/autoencoder_pascal_lrelu" "$PROJECT_DIR/resultados_ae_lrelu_v1.json"
            ;;
        v2)
            run_pascal_for "$PROJECT_DIR/autoencoder_pascal_lrelu_v2" "$PROJECT_DIR/resultados_ae_lrelu_v2.json"
            ;;
        both)
            run_pascal_for "$PROJECT_DIR/autoencoder_pascal_lrelu" "$PROJECT_DIR/resultados_ae_lrelu_v1.json"
            run_pascal_for "$PROJECT_DIR/autoencoder_pascal_lrelu_v2" "$PROJECT_DIR/resultados_ae_lrelu_v2.json"
            ;;
        *)
            echo "Alvo invalido: $target (use v1, v2 ou both)" >&2
            exit 1
            ;;
    esac
}

CMD="${1:-all}"
ARG="${2:-}"

case "$CMD" in
    setup)
        setup_env
        ;;
    data)
        generate_data
        ;;
    build)
        build_bins
        ;;
    train)
        run_train "${ARG:-v2}"
        ;;
    benchmark)
        run_benchmark "${ARG:-both}"
        ;;
    all)
        setup_env
        if [ ! -f "$PROJECT_DIR/sismograma_marmousi.bin" ]; then
            generate_data
        fi
        build_bins
        run_train v2
        run_benchmark both
        ;;
    *)
        echo "Uso: $0 {setup|data|build|train [v1|v2]|benchmark [v1|v2|both]|all}" >&2
        exit 1
        ;;
esac
