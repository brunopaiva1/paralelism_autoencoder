# Compressão Sísmica de Alto Desempenho com Autoencoder em C/OpenMP

> **Status:** Trabalho em desenvolvimento pelo grupo **PaScal Suite Team** — Universidade Federal do Rio Grande do Norte (**UFRN**).

Implementação, otimização e análise de escalabilidade de um **Autoencoder denso em C com OpenMP** para compressão **16x** de traços sísmicos sintéticos do modelo **Marmousi** (gerados via **Deepwave**), instrumentado e avaliado com o **PaScal Suite**.

## Visão Geral

Levantamentos sísmicos modernos e algoritmos de imageamento como **RTM** (*Reverse Time Migration*) e **FWI** (*Full Waveform Inversion*) enfrentam severos gargalos de armazenamento e memória RAM. Este projeto investiga a compressão não linear de traços sísmicos de **512 amostras para 32 dimensões latentes** (redução de **93,75%** em disco: de `8,0 MB` para `512 KB`), comparando a qualidade de reconstrução frente ao teto linear do **PCA** e analisando gargalos de paralelismo em arquitetura multicore com o **PaScal Analyzer / PaScal Viewer**.

## Arquitetura e Técnicas de Estabilização

* **Topologia (compressão 16x):** `512 → 256 (LeakyReLU) → 32 (Linear) → 256 (LeakyReLU) → 512 (Linear)`
* **Inicialização:** He/Kaiming nas camadas com `LeakyReLU` ($\alpha = 0{,}01$) e Xavier/Glorot nas camadas lineares
* **Pré-processamento interno:** padronização Z-score (`(X - média) / std`) antes do treino e reversão na escrita da reconstrução
* **Otimização:** Adam ($\beta_1 = 0{,}9$, $\beta_2 = 0{,}999$, $\varepsilon = 10^{-8}$) com *mini-batch* (`B = 64`), embaralhamento determinístico (Fisher-Yates) por época e decaimento de taxa de aprendizado (*step decay*) em dois degraus (`>70% → 0,2·lr`, `>90% → 0,05·lr`)

## Resultados de Reconstrução (Dataset Marmousi: 32 tiros × 128 receptores × 512 amostras)

| Modelo (32 dimensões latentes / 16x) | Configuração | MSE | SNR (dB) | Observação |
| :--- | :--- | :---: | :---: | :--- |
| **PCA (baseline linear)** | SVD exato | 0,00000608 | 13,74 | Limite ótimo para projeção linear |
| **Autoencoder `tanh`** | `h1=128`, 100 ép., *shuffle* | 0,00000640 | 13,52 | Regime quase linear ($\tanh(z) \approx z$) |
| **Autoencoder `LeakyReLU`** | `h1=256`, 100 ép., `lr` fixo | — | 17,80 | Supera PCA (+4,06 dB), leve granulação no silêncio |
| **Autoencoder `LeakyReLU` + *Step Decay*** | `h1=256`, 150 ép., 2 degraus | **0,00000143** | **20,03** | Erro **4,25x menor** que o PCA |

## Estratégias de Paralelismo e Instrumentação (PaScal Suite)

A instrumentação **manual** (`-t man`, via `pascalops.h`) foi adotada no lugar da automática (`-t aut`) para eliminar o *probe effect* causado pela interceptação de dezenas de diretivas OpenMP curtas por *mini-batch*.

* **v1 (`autoencoder_pascal_lrelu.c` — Paralelismo Intra-camada):** paraleliza internamente cada multiplicação matricial, redução de MSE e atualização Adam. Em `N = 4096` (20 épocas, 4 núcleos físicos / 8 threads SMT), atingiu **1,75x (87,4%)** em 2 threads, **2,89x (72,3%)** em 4 threads e **3,18x (39,8%)** em 8 threads. Os mapas de calor do PaScal Viewer apontaram perda de eficiência nas regiões `0.1.3` (redução de MSE) e `0.1.2` (*Forward Pass*) por excesso de barreiras OpenMP.
* **v2 (`autoencoder_pascal_lrelu_v2.c` — Paralelismo de Dados):** divide o *mini-batch* em fatias contíguas por thread com buffers privados (`ThreadWorkspace`), fundindo *Forward*, MSE e *Backpropagation* sem barreiras intermediárias e executando uma única redução de gradientes antes do Adam.

## Estrutura do Repositório

```text
.
├── gerar_dados_marmousi.py         # Aquisição sintética 2D com Deepwave (Ricker + Marmousi)
├── autoencoder_pascal_lrelu.c      # v1: OpenMP intra-camada + instrumentação manual PaScal
├── autoencoder_pascal_lrelu_v2.c   # v2: OpenMP paralelismo de dados + instrumentação manual PaScal
├── validar_autoencoder.py          # Cálculo de MSE/SNR, baseline PCA e gráfico de resíduo
├── visualizar_compressao.py        # Visualização Original -> Espaço Latente (32d) -> Reconstruído
├── run_pipeline.sh                 # Automação completa (setup, dados, build, treino e benchmark)
├── requirements.txt                # Dependências Python
└── README.md
```

## Pré-requisitos

* GCC com suporte a OpenMP (`-fopenmp`)
* Python 3.10+
* [PaScal Suite](https://github.com/lappsufrn/pascalsuite-analyzer) instalado em `~/pascalsuite-analyzer` (configurável via variável `PASCAL_DIR`)

## Execução Automatizada

```bash
chmod +x run_pipeline.sh
./run_pipeline.sh all
```

Execução por etapas individuais:

```bash
./run_pipeline.sh setup
./run_pipeline.sh data
./run_pipeline.sh build
./run_pipeline.sh train v2
./run_pipeline.sh benchmark both
```

Parâmetros ajustáveis via variáveis de ambiente:

```bash
THREADS=8 TRAIN_EPOCHS=150 BENCH_EPOCHS=20 BATCH_SIZE=64 LATENT_DIM=32 ./run_pipeline.sh train v2
CORES_LIST=1,2,4,8 INPUTS_LIST=512,1024,2048,4096 REPS=3 ./run_pipeline.sh benchmark v2
```

## Equipe

Trabalho em desenvolvimento pelo **PaScal Suite Team** na **Universidade Federal do Rio Grande do Norte (UFRN)**:

* **Bruno Victor Paiva da Silva** — MSc Student (UFRN / PaScal Suite Team)
* **Elisa Gabriela Machado Lucena** — PhD Student (UFRN / PaScal Suite Team)
