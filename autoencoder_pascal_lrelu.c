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

static void layer_forward(const DenseLayer *L, const float *X, float *Y, int B) {
    int in_d = L->in_dim;
    int out_d = L->out_dim;

    #pragma omp parallel for schedule(static)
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

static void layer_backward(DenseLayer *L, const float *X, const float *Y,
                           const float *dY, float *dX, float *dZ, int B) {
    int in_d = L->in_dim;
    int out_d = L->out_dim;
    int total_out = B * out_d;

    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < total_out; idx++) {
        dZ[idx] = L->use_act
            ? ((Y[idx] > 0.0f) ? dY[idx] : (LEAKY_ALPHA * dY[idx]))
            : dY[idx];
    }

    #pragma omp parallel for schedule(static)
    for (int k = 0; k < in_d; k++) {
        float *dw_row = &L->dW[(size_t)k * out_d];
        memset(dw_row, 0, (size_t)out_d * sizeof(float));
        for (int i = 0; i < B; i++) {
            float x_ik = X[(size_t)i * in_d + k];
            const float *dz_row = &dZ[(size_t)i * out_d];
            for (int j = 0; j < out_d; j++) {
                dw_row[j] += x_ik * dz_row[j];
            }
        }
    }

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < out_d; j++) {
        float sum = 0.0f;
        for (int i = 0; i < B; i++) {
            sum += dZ[(size_t)i * out_d + j];
        }
        L->db[j] = sum;
    }

    if (dX != NULL) {
        #pragma omp parallel for collapse(2) schedule(static)
        for (int i = 0; i < B; i++) {
            for (int k = 0; k < in_d; k++) {
                float sum = 0.0f;
                const float *dz_row = &dZ[(size_t)i * out_d];
                const float *w_row = &L->W[(size_t)k * out_d];
                for (int j = 0; j < out_d; j++) {
                    sum += dz_row[j] * w_row[j];
                }
                dX[(size_t)i * in_d + k] = sum;
            }
        }
    }
}

static void adam_update(DenseLayer *L, float lr, int step) {
    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    float bc1 = 1.0f - powf(beta1, (float)step);
    float bc2 = 1.0f - powf(beta2, (float)step);
    int nW = L->in_dim * L->out_dim;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nW; i++) {
        float g = L->dW[i];
        L->mW[i] = beta1 * L->mW[i] + (1.0f - beta1) * g;
        L->vW[i] = beta2 * L->vW[i] + (1.0f - beta2) * g * g;
        float m_hat = L->mW[i] / bc1;
        float v_hat = L->vW[i] / bc2;
        L->W[i] -= lr * m_hat / (sqrtf(v_hat) + eps);
    }

    for (int j = 0; j < L->out_dim; j++) {
        float g = L->db[j];
        L->mb[j] = beta1 * L->mb[j] + (1.0f - beta1) * g;
        L->vb[j] = beta2 * L->vb[j] + (1.0f - beta2) * g * g;
        float m_hat = L->mb[j] / bc1;
        float v_hat = L->vb[j] / bc2;
        L->b[j] -= lr * m_hat / (sqrtf(v_hat) + eps);
    }
}

int main(int argc, char **argv) {
    const char *env_ep  = getenv("AE_EPOCHS");
    const char *env_bs  = getenv("AE_BATCH");
    const char *env_lat = getenv("AE_LATENT");

    int N          = (argc > 1) ? atoi(argv[1]) : 4096;
    int epochs     = (argc > 2) ? atoi(argv[2]) : ((env_ep && env_ep[0]) ? atoi(env_ep) : 100);
    int batch_size = (argc > 3) ? atoi(argv[3]) : ((env_bs && env_bs[0]) ? atoi(env_bs) : 64);
    const char *arquivo = (argc > 4) ? argv[4] : "sismograma_marmousi.bin";

    int in_dim = 512;
    int h1     = 256;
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
    DenseLayer L1 = create_layer(in_dim, h1, 1);
    DenseLayer L2 = create_layer(h1, latent, 0);
    DenseLayer L3 = create_layer(latent, h1, 1);
    DenseLayer L4 = create_layer(h1, in_dim, 0);

    int max_dim = in_dim;
    if (h1 > max_dim) max_dim = h1;
    if (latent > max_dim) max_dim = latent;

    int *perm = (int *)malloc((size_t)N * sizeof(int));
    for (int i = 0; i < N; i++) perm[i] = i;

    float *X_batch = (float *)malloc((size_t)batch_size * in_dim * sizeof(float));
    float *A1  = (float *)malloc((size_t)batch_size * h1 * sizeof(float));
    float *A2  = (float *)malloc((size_t)batch_size * latent * sizeof(float));
    float *A3  = (float *)malloc((size_t)batch_size * h1 * sizeof(float));
    float *A4  = (float *)malloc((size_t)batch_size * in_dim * sizeof(float));
    float *dA4 = (float *)malloc((size_t)batch_size * in_dim * sizeof(float));
    float *dA3 = (float *)malloc((size_t)batch_size * h1 * sizeof(float));
    float *dA2 = (float *)malloc((size_t)batch_size * latent * sizeof(float));
    float *dA1 = (float *)malloc((size_t)batch_size * h1 * sizeof(float));
    float *dZ  = (float *)malloc((size_t)batch_size * max_dim * sizeof(float));

    int step = 0;
    double final_mse_std = 0.0;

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

            #pragma omp parallel for schedule(static)
            for (int i = 0; i < cur_B; i++) {
                memcpy(&X_batch[(size_t)i * in_dim],
                       &X_all[(size_t)perm[start + i] * in_dim],
                       (size_t)in_dim * sizeof(float));
            }

            pascal_start(2);
            layer_forward(&L1, X_batch, A1, cur_B);
            layer_forward(&L2, A1, A2, cur_B);
            layer_forward(&L3, A2, A3, cur_B);
            layer_forward(&L4, A3, A4, cur_B);
            pascal_stop(2);

            pascal_start(3);
            int n_batch_elems = cur_B * in_dim;
            float scale = 2.0f / (float)n_batch_elems;
            double batch_sse = 0.0;

            #pragma omp parallel for reduction(+:batch_sse) schedule(static)
            for (int idx = 0; idx < n_batch_elems; idx++) {
                float diff = A4[idx] - X_batch[idx];
                batch_sse += (double)(diff * diff);
                dA4[idx] = scale * diff;
            }
            epoch_sse += batch_sse;
            pascal_stop(3);

            pascal_start(4);
            layer_backward(&L4, A3, A4, dA4, dA3, dZ, cur_B);
            layer_backward(&L3, A2, A3, dA3, dA2, dZ, cur_B);
            layer_backward(&L2, A1, A2, dA2, dA1, dZ, cur_B);
            layer_backward(&L1, X_batch, A1, dA1, NULL, dZ, cur_B);
            pascal_stop(4);

            pascal_start(5);
            step++;
            adam_update(&L1, cur_lr, step);
            adam_update(&L2, cur_lr, step);
            adam_update(&L3, cur_lr, step);
            adam_update(&L4, cur_lr, step);
            pascal_stop(5);
        }

        final_mse_std = epoch_sse / (double)total_elems;
    }
    pascal_stop(1);

    double final_mse_orig = final_mse_std * std_val * std_val;
    printf("N=%d | Epocas=%d | Batch=%d | Latent=%d | Threads=%d | MSE_final=%.8f\n",
           N, epochs, batch_size, latent, omp_get_max_threads(), final_mse_orig);

    float *Z_all = (float *)malloc((size_t)N * latent * sizeof(float));
    float *R_all = (float *)malloc(total_elems * sizeof(float));

    for (int start = 0; start < N; start += batch_size) {
        int cur_B = (start + batch_size <= N) ? batch_size : (N - start);
        const float *X_orig = &X_all[(size_t)start * in_dim];
        layer_forward(&L1, X_orig, A1, cur_B);
        layer_forward(&L2, A1, &Z_all[(size_t)start * latent], cur_B);
        layer_forward(&L3, &Z_all[(size_t)start * latent], A3, cur_B);
        layer_forward(&L4, A3, &R_all[(size_t)start * in_dim], cur_B);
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

    free(X_all); free(Z_all); free(R_all);
    free(perm); free(X_batch);
    free(A1); free(A2); free(A3); free(A4);
    free(dA1); free(dA2); free(dA3); free(dA4); free(dZ);
    free_layer(&L1); free_layer(&L2); free_layer(&L3); free_layer(&L4);
    return 0;
}