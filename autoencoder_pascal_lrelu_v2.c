#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <omp.h>
#include "pascalops.h"

#define LEAKY_ALPHA 0.01f

typedef struct {
    int in_dim;
    int out_dim;
    int use_act;
    float *W, *b;
    float *dW, *db;
    float *mW, *vW;
    float *mb, *vb;
} DenseLayer;

typedef struct {
    float *X_loc;
    float *A1, *A2, *A3, *A4;
    float *dA4, *dA3, *dA2, *dA1, *dZ;
    float *dW[4];
    float *db[4];
} ThreadWorkspace;

static DenseLayer create_layer(int in_dim, int out_dim, int use_act) {
    DenseLayer L;
    L.in_dim = in_dim;
    L.out_dim = out_dim;
    L.use_act = use_act;

    int nW = in_dim * out_dim;
    L.W  = (float *)malloc((size_t)nW * sizeof(float));
    L.b  = (float *)calloc((size_t)out_dim, sizeof(float));
    L.dW = (float *)calloc((size_t)nW, sizeof(float));
    L.db = (float *)calloc((size_t)out_dim, sizeof(float));
    L.mW = (float *)calloc((size_t)nW, sizeof(float));
    L.vW = (float *)calloc((size_t)nW, sizeof(float));
    L.mb = (float *)calloc((size_t)out_dim, sizeof(float));
    L.vb = (float *)calloc((size_t)out_dim, sizeof(float));

    float limit = use_act
        ? sqrtf(6.0f / ((1.0f + LEAKY_ALPHA * LEAKY_ALPHA) * (float)in_dim))
        : sqrtf(6.0f / (float)(in_dim + out_dim));

    for (int i = 0; i < nW; i++) {
        float r = (float)rand() / (float)RAND_MAX;
        L.W[i] = r * 2.0f * limit - limit;
    }
    return L;
}

static void free_layer(DenseLayer *L) {
    free(L->W);  free(L->b);
    free(L->dW); free(L->db);
    free(L->mW); free(L->vW);
    free(L->mb); free(L->vb);
}

static void shuffle_indices(int *perm, int N) {
    for (int i = N - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
    }
}

static void layer_forward_seq(const DenseLayer *L, const float *X, float *Y, int B) {
    int in_d = L->in_dim;
    int out_d = L->out_dim;

    for (int i = 0; i < B; i++) {
        float *y_row = &Y[(size_t)i * out_d];
        for (int j = 0; j < out_d; j++) {
            y_row[j] = L->b[j];
        }
        for (int k = 0; k < in_d; k++) {
            float x_ik = X[(size_t)i * in_d + k];
            const float *w_row = &L->W[(size_t)k * out_d];
            for (int j = 0; j < out_d; j++) {
                y_row[j] += x_ik * w_row[j];
            }
        }
        if (L->use_act) {
            for (int j = 0; j < out_d; j++) {
                if (y_row[j] < 0.0f) {
                    y_row[j] *= LEAKY_ALPHA;
                }
            }
        }
    }
}

static void layer_backward_seq(const DenseLayer *L, const float *X, const float *Y,
                               const float *dY, float *dX, float *dZ,
                               float *dW_loc, float *db_loc, int B) {
    int in_d = L->in_dim;
    int out_d = L->out_dim;
    int total_out = B * out_d;

    for (int idx = 0; idx < total_out; idx++) {
        dZ[idx] = L->use_act
            ? ((Y[idx] > 0.0f) ? dY[idx] : (LEAKY_ALPHA * dY[idx]))
            : dY[idx];
    }

    for (int k = 0; k < in_d; k++) {
        float *dw_row = &dW_loc[(size_t)k * out_d];
        memset(dw_row, 0, (size_t)out_d * sizeof(float));
        for (int i = 0; i < B; i++) {
            float x_ik = X[(size_t)i * in_d + k];
            const float *dz_row = &dZ[(size_t)i * out_d];
            for (int j = 0; j < out_d; j++) {
                dw_row[j] += x_ik * dz_row[j];
            }
        }
    }

    memset(db_loc, 0, (size_t)out_d * sizeof(float));
    for (int i = 0; i < B; i++) {
        const float *dz_row = &dZ[(size_t)i * out_d];
        for (int j = 0; j < out_d; j++) {
            db_loc[j] += dz_row[j];
        }
    }

    if (dX != NULL) {
        for (int i = 0; i < B; i++) {
            const float *dz_row = &dZ[(size_t)i * out_d];
            float *dx_row = &dX[(size_t)i * in_d];
            for (int k = 0; k < in_d; k++) {
                float sum = 0.0f;
                const float *w_row = &L->W[(size_t)k * out_d];
                for (int j = 0; j < out_d; j++) {
                    sum += dz_row[j] * w_row[j];
                }
                dx_row[k] = sum;
            }
        }
    }
}

int main(int argc, char **argv) {
    const char *env_ep  = getenv("AE_EPOCHS");
    const char *env_bs  = getenv("AE_BATCH");
    const char *env_lat = getenv("AE_LATENT");

    int N          = (argc > 1) ? atoi(argv[1]) : 4096;
    int epochs     = (argc > 2) ? atoi(argv[2]) : ((env_ep && env_ep[0]) ? atoi(env_ep) : 100);
    int batch_size = (argc > 3) ? atoi(argv[3]) : ((env_bs && env_bs[0]) ? atoi(env_bs) : 64);
    const char *env_file = getenv("AE_FILE"); const char *arquivo = (argc > 4) ? argv[4] : ((env_file && env_file[0]) ? env_file : "sismograma_marmousi.bin");

    const char *env_in = getenv("AE_INDIM"); int in_dim = (env_in && env_in[0]) ? atoi(env_in) : 512;
    const char *env_h1 = getenv("AE_H1"); int h1 = (env_h1 && env_h1[0]) ? atoi(env_h1) : 256;
    int latent = (env_lat && env_lat[0]) ? atoi(env_lat) : 32;
    float lr   = 0.001f;

    size_t total_elems = (size_t)N * (size_t)in_dim;
    float *X_all = (float *)malloc(total_elems * sizeof(float));
    FILE *fp = fopen(arquivo, "rb");
    if (!fp) {
        fprintf(stderr, "Erro ao abrir %s\n", arquivo);
        return 1;
    }
    size_t lidos = fread(X_all, sizeof(float), total_elems, fp);
    fclose(fp);
    if (lidos != total_elems) {
        fprintf(stderr, "Esperava %zu floats (%d tracos), mas leu %zu\n", total_elems, N, lidos);
        free(X_all);
        return 1;
    }

    double sum = 0.0, sum_sq = 0.0;
    for (size_t i = 0; i < total_elems; i++) {
        double v = (double)X_all[i];
        sum += v;
        sum_sq += v * v;
    }
    double mean_val = sum / (double)total_elems;
    double var_val  = (sum_sq / (double)total_elems) - (mean_val * mean_val);
    double std_val  = sqrt(var_val > 0.0 ? var_val : 1e-12);

    float inv_std = (float)(1.0 / std_val);
    float f_mean  = (float)mean_val;
    for (size_t i = 0; i < total_elems; i++) {
        X_all[i] = (X_all[i] - f_mean) * inv_std;
    }

    srand(42);
    DenseLayer layers[4];
    layers[0] = create_layer(in_dim, h1, 1);
    layers[1] = create_layer(h1, latent, 0);
    layers[2] = create_layer(latent, h1, 1);
    layers[3] = create_layer(h1, in_dim, 0);

    int max_dim = in_dim;
    if (h1 > max_dim) max_dim = h1;
    if (latent > max_dim) max_dim = latent;

    int *perm = (int *)malloc((size_t)N * sizeof(int));
    for (int i = 0; i < N; i++) perm[i] = i;

    omp_set_dynamic(0);
    int max_threads = omp_get_max_threads();
    int max_local_B = (batch_size + max_threads - 1) / max_threads;
    if (max_local_B < 1) max_local_B = 1;

    ThreadWorkspace *ws = (ThreadWorkspace *)malloc((size_t)max_threads * sizeof(ThreadWorkspace));
    for (int t = 0; t < max_threads; t++) {
        ws[t].X_loc = (float *)malloc((size_t)max_local_B * in_dim * sizeof(float));
        ws[t].A1    = (float *)malloc((size_t)max_local_B * h1 * sizeof(float));
        ws[t].A2    = (float *)malloc((size_t)max_local_B * latent * sizeof(float));
        ws[t].A3    = (float *)malloc((size_t)max_local_B * h1 * sizeof(float));
        ws[t].A4    = (float *)malloc((size_t)max_local_B * in_dim * sizeof(float));
        ws[t].dA4   = (float *)malloc((size_t)max_local_B * in_dim * sizeof(float));
        ws[t].dA3   = (float *)malloc((size_t)max_local_B * h1 * sizeof(float));
        ws[t].dA2   = (float *)malloc((size_t)max_local_B * latent * sizeof(float));
        ws[t].dA1   = (float *)malloc((size_t)max_local_B * h1 * sizeof(float));
        ws[t].dZ    = (float *)malloc((size_t)max_local_B * max_dim * sizeof(float));
        for (int l = 0; l < 4; l++) {
            size_t nW = (size_t)layers[l].in_dim * (size_t)layers[l].out_dim;
            ws[t].dW[l] = (float *)calloc(nW, sizeof(float));
            ws[t].db[l] = (float *)calloc((size_t)layers[l].out_dim, sizeof(float));
        }
    }

    int step = 0;
    double final_mse_std = 0.0;
    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;

    pascal_start(1);
    for (int ep = 1; ep <= epochs; ep++) {
        double epoch_sse = 0.0;
        shuffle_indices(perm, N);

        float cur_lr = lr;
        if (ep > (epochs * 9) / 10) {
            cur_lr = lr * 0.05f;
        } else if (ep > (epochs * 7) / 10) {
            cur_lr = lr * 0.2f;
        }

        for (int start = 0; start < N; start += batch_size) {
            int cur_B = (start + batch_size <= N) ? batch_size : (N - start);
            float scale = 2.0f / (float)(cur_B * in_dim);
            double batch_sse = 0.0;

            pascal_start(2);
            #pragma omp parallel num_threads(max_threads) reduction(+:batch_sse)
            {
                int tid = omp_get_thread_num();
                int nt  = omp_get_num_threads();
                int base = cur_B / nt;
                int rem  = cur_B % nt;
                int t_start = tid * base + (tid < rem ? tid : rem);
                int local_B = base + (tid < rem ? 1 : 0);

                ThreadWorkspace *w = &ws[tid];
                if (local_B > 0) {
                    for (int i = 0; i < local_B; i++) {
                        memcpy(&w->X_loc[(size_t)i * in_dim],
                               &X_all[(size_t)perm[start + t_start + i] * in_dim],
                               (size_t)in_dim * sizeof(float));
                    }

                    layer_forward_seq(&layers[0], w->X_loc, w->A1, local_B);
                    layer_forward_seq(&layers[1], w->A1, w->A2, local_B);
                    layer_forward_seq(&layers[2], w->A2, w->A3, local_B);
                    layer_forward_seq(&layers[3], w->A3, w->A4, local_B);

                    int local_elems = local_B * in_dim;
                    double local_sse = 0.0;
                    for (int idx = 0; idx < local_elems; idx++) {
                        float diff = w->A4[idx] - w->X_loc[idx];
                        local_sse += (double)(diff * diff);
                        w->dA4[idx] = scale * diff;
                    }
                    batch_sse += local_sse;

                    layer_backward_seq(&layers[3], w->A3, w->A4, w->dA4, w->dA3, w->dZ, w->dW[3], w->db[3], local_B);
                    layer_backward_seq(&layers[2], w->A2, w->A3, w->dA3, w->dA2, w->dZ, w->dW[2], w->db[2], local_B);
                    layer_backward_seq(&layers[1], w->A1, w->A2, w->dA2, w->dA1, w->dZ, w->dW[1], w->db[1], local_B);
                    layer_backward_seq(&layers[0], w->X_loc, w->A1, w->dA1, NULL, w->dZ, w->dW[0], w->db[0], local_B);
                } else {
                    for (int l = 0; l < 4; l++) {
                        size_t nW = (size_t)layers[l].in_dim * (size_t)layers[l].out_dim;
                        memset(w->dW[l], 0, nW * sizeof(float));
                        memset(w->db[l], 0, (size_t)layers[l].out_dim * sizeof(float));
                    }
                }
            }
            epoch_sse += batch_sse;
            pascal_stop(2);

            pascal_start(3);
            #pragma omp parallel num_threads(max_threads)
            {
                for (int l = 0; l < 4; l++) {
                    int nW = layers[l].in_dim * layers[l].out_dim;
                    int out_d = layers[l].out_dim;

                    #pragma omp for schedule(static) nowait
                    for (int i = 0; i < nW; i++) {
                        float s = 0.0f;
                        for (int t = 0; t < max_threads; t++) {
                            s += ws[t].dW[l][i];
                        }
                        layers[l].dW[i] = s;
                    }

                    #pragma omp for schedule(static) nowait
                    for (int j = 0; j < out_d; j++) {
                        float s = 0.0f;
                        for (int t = 0; t < max_threads; t++) {
                            s += ws[t].db[l][j];
                        }
                        layers[l].db[j] = s;
                    }
                }
            }
            pascal_stop(3);

            pascal_start(4);
            step++;
            float bc1 = 1.0f - powf(beta1, (float)step);
            float bc2 = 1.0f - powf(beta2, (float)step);

            #pragma omp parallel num_threads(max_threads)
            {
                for (int l = 0; l < 4; l++) {
                    DenseLayer *L = &layers[l];
                    int nW = L->in_dim * L->out_dim;
                    int out_d = L->out_dim;

                    #pragma omp for schedule(static) nowait
                    for (int i = 0; i < nW; i++) {
                        float g = L->dW[i];
                        L->mW[i] = beta1 * L->mW[i] + (1.0f - beta1) * g;
                        L->vW[i] = beta2 * L->vW[i] + (1.0f - beta2) * g * g;
                        float m_hat = L->mW[i] / bc1;
                        float v_hat = L->vW[i] / bc2;
                        L->W[i] -= cur_lr * m_hat / (sqrtf(v_hat) + eps);
                    }

                    #pragma omp for schedule(static) nowait
                    for (int j = 0; j < out_d; j++) {
                        float g = L->db[j];
                        L->mb[j] = beta1 * L->mb[j] + (1.0f - beta1) * g;
                        L->vb[j] = beta2 * L->vb[j] + (1.0f - beta2) * g * g;
                        float m_hat = L->mb[j] / bc1;
                        float v_hat = L->vb[j] / bc2;
                        L->b[j] -= cur_lr * m_hat / (sqrtf(v_hat) + eps);
                    }
                }
            }
            pascal_stop(4);
        }

        final_mse_std = epoch_sse / (double)total_elems;
    }
    pascal_stop(1);

    double final_mse_orig = final_mse_std * std_val * std_val;
    printf("N=%d | Epocas=%d | Batch=%d | Latent=%d | Threads=%d | MSE_final=%.8f\n",
           N, epochs, batch_size, latent, max_threads, final_mse_orig);

    float *Z_all = (float *)malloc((size_t)N * latent * sizeof(float));
    float *R_all = (float *)malloc(total_elems * sizeof(float));

    for (int start = 0; start < N; start += max_local_B) {
        int cur_B = (start + max_local_B <= N) ? max_local_B : (N - start);
        const float *X_orig = &X_all[(size_t)start * in_dim];
        layer_forward_seq(&layers[0], X_orig, ws[0].A1, cur_B);
        layer_forward_seq(&layers[1], ws[0].A1, &Z_all[(size_t)start * latent], cur_B);
        layer_forward_seq(&layers[2], &Z_all[(size_t)start * latent], ws[0].A3, cur_B);
        layer_forward_seq(&layers[3], ws[0].A3, &R_all[(size_t)start * in_dim], cur_B);
    }

    float f_std = (float)std_val;
    for (size_t i = 0; i < total_elems; i++) {
        R_all[i] = R_all[i] * f_std + f_mean;
    }

    FILE *fz = fopen("espaco_latente.bin", "wb");
    fwrite(Z_all, sizeof(float), (size_t)N * latent, fz);
    fclose(fz);

    FILE *fr = fopen("reconstruido.bin", "wb");
    fwrite(R_all, sizeof(float), total_elems, fr);
    fclose(fr);

    free(X_all); free(Z_all); free(R_all); free(perm);
    for (int t = 0; t < max_threads; t++) {
        free(ws[t].X_loc);
        free(ws[t].A1); free(ws[t].A2); free(ws[t].A3); free(ws[t].A4);
        free(ws[t].dA4); free(ws[t].dA3); free(ws[t].dA2); free(ws[t].dA1); free(ws[t].dZ);
        for (int l = 0; l < 4; l++) {
            free(ws[t].dW[l]);
            free(ws[t].db[l]);
        }
    }
    free(ws);
    for (int l = 0; l < 4; l++) free_layer(&layers[l]);
    return 0;
}
