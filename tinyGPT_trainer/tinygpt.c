#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Matches export.py's struct.pack("<5i", ...) 20-byte header */
typedef struct {
    int32_t vocab_size;
    int32_t block_size;
    int32_t n_embd;
    int32_t n_head;
    int32_t n_layer;
} Config;

/* Pointers into weights_buf for one Transformer block */
typedef struct {
    float *ln1_w; /* (n_embd) */
    float *ln1_b; /* (n_embd) */
    float *wq;    /* (n_embd, n_embd) */
    float *wk;    /* (n_embd, n_embd) */
    float *wv;    /* (n_embd, n_embd) */
    float *wo;    /* (n_embd, n_embd) */
    float *ln2_w; /* (n_embd) */
    float *ln2_b; /* (n_embd) */
    float *w1;    /* (4 * n_embd, n_embd) */
    float *w2;    /* (n_embd, 4 * n_embd) */
} LayerWeights;

typedef struct {
    float val;
    int id;
} Cand;

/* Pre-allocated scratch buffers + KV cache (zero malloc during inference) */
typedef struct {
    float *x;         /* (n_embd) running residual stream */
    float *xb;        /* (n_embd) normalized / attention output scratch */
    float *xb2;       /* (n_embd) projected sub-layer output scratch */
    float *q;         /* (n_embd) query vector */
    float *hb;        /* (4 * n_embd) MLP hidden layer */
    float *att;       /* (block_size) attention scores for one head */
    float *logits;    /* (vocab_size) raw output scores */
    float *probs;     /* (vocab_size) softmax probabilities for sampling */
    Cand  *cands;     /* (vocab_size) top-k sorting workspace */
    float *key_cache; /* (n_layer, block_size, n_embd) */
    float *val_cache; /* (n_layer, block_size, n_embd) */
} RunState;

typedef struct {
    Config cfg;
    float *weights_buf;
    LayerWeights *layers;

    float *wte;     /* (vocab_size, n_embd) */
    float *wpe;     /* (block_size, n_embd) */
    float *ln_f_w;  /* (n_embd) */
    float *ln_f_b;  /* (n_embd) */
    float *lm_head; /* (vocab_size, n_embd) */

    RunState state;
} Model;

/* --- Helpers --- */

static void *xmalloc(size_t bytes) {
    void *p = malloc(bytes);
    if (!p) {
        fprintf(stderr, "Out of memory allocating %lu bytes\n", (unsigned long)bytes);
        exit(1);
    }
    return p;
}

static float *take_floats(float **cursor, size_t count) {
    float *ptr = *cursor;
    *cursor += count;
    return ptr;
}

static size_t count_model_floats(const Config *c) {
    size_t V = (size_t)c->vocab_size;
    size_t B = (size_t)c->block_size;
    size_t C = (size_t)c->n_embd;
    size_t L = (size_t)c->n_layer;
    size_t H_DIM = 4 * C;

    size_t per_layer = (2 * C)          /* ln1_w, ln1_b */
                     + (4 * C * C)      /* wq, wk, wv, wo */
                     + (2 * C)          /* ln2_w, ln2_b */
                     + (2 * H_DIM * C); /* w1, w2 */

    return (V * C) + (B * C) + (L * per_layer) + (2 * C) + (V * C);
}

static void init_run_state(RunState *s, const Config *c) {
    size_t V = (size_t)c->vocab_size;
    size_t B = (size_t)c->block_size;
    size_t C = (size_t)c->n_embd;
    size_t L = (size_t)c->n_layer;

    s->x      = (float *)xmalloc(C * sizeof(float));
    s->xb     = (float *)xmalloc(C * sizeof(float));
    s->xb2    = (float *)xmalloc(C * sizeof(float));
    s->q      = (float *)xmalloc(C * sizeof(float));
    s->hb     = (float *)xmalloc((4 * C) * sizeof(float));
    s->att    = (float *)xmalloc(B * sizeof(float));
    s->logits = (float *)xmalloc(V * sizeof(float));
    s->probs  = (float *)xmalloc(V * sizeof(float));
    s->cands  = (Cand  *)xmalloc(V * sizeof(Cand));

    s->key_cache = (float *)calloc(L * B * C, sizeof(float));
    s->val_cache = (float *)calloc(L * B * C, sizeof(float));
    if (!s->key_cache || !s->val_cache) {
        fprintf(stderr, "Out of memory allocating KV cache\n");
        exit(1);
    }
}

static void map_weights(Model *m) {
    const Config *c = &m->cfg;
    size_t V = (size_t)c->vocab_size;
    size_t B = (size_t)c->block_size;
    size_t C = (size_t)c->n_embd;
    size_t H_DIM = 4 * C;

    float *ptr = m->weights_buf;
    m->wte = take_floats(&ptr, V * C);
    m->wpe = take_floats(&ptr, B * C);

    m->layers = (LayerWeights *)xmalloc((size_t)c->n_layer * sizeof(LayerWeights));
    for (int l = 0; l < c->n_layer; l++) {
        LayerWeights *lw = &m->layers[l];
        lw->ln1_w = take_floats(&ptr, C);
        lw->ln1_b = take_floats(&ptr, C);
        lw->wq    = take_floats(&ptr, C * C);
        lw->wk    = take_floats(&ptr, C * C);
        lw->wv    = take_floats(&ptr, C * C);
        lw->wo    = take_floats(&ptr, C * C);
        lw->ln2_w = take_floats(&ptr, C);
        lw->ln2_b = take_floats(&ptr, C);
        lw->w1    = take_floats(&ptr, H_DIM * C);
        lw->w2    = take_floats(&ptr, C * H_DIM);
    }

    m->ln_f_w  = take_floats(&ptr, C);
    m->ln_f_b  = take_floats(&ptr, C);
    m->lm_head = take_floats(&ptr, V * C);

    size_t expected = count_model_floats(c);
    if ((size_t)(ptr - m->weights_buf) != expected) {
        fprintf(stderr, "Internal pointer mapping mismatch\n");
        exit(1);
    }
}

static int load_model(Model *m, const char *path) {
    memset(m, 0, sizeof(*m));

    FILE *f = fopen(path, "rb"); /* "rb" is mandatory on Windows! */
    if (!f) {
        fprintf(stderr, "Could not open %s\n", path);
        return -1;
    }

    if (fread(&m->cfg, sizeof(Config), 1, f) != 1) {
        fprintf(stderr, "Failed to read 20-byte header\n");
        fclose(f);
        return -1;
    }

    Config *c = &m->cfg;
    if (c->vocab_size <= 0 || c->block_size <= 0 || c->n_embd <= 0 ||
        c->n_head <= 0 || c->n_layer <= 0 || (c->n_embd % c->n_head != 0)) {
        fprintf(stderr, "Invalid config in header\n");
        fclose(f);
        return -1;
    }

    size_t expected_floats = count_model_floats(c);
    size_t expected_bytes = sizeof(Config) + expected_floats * sizeof(float);

    fseek(f, 0, SEEK_END);
    long file_bytes = ftell(f);
    fseek(f, (long)sizeof(Config), SEEK_SET);

    if (file_bytes < 0 || (size_t)file_bytes != expected_bytes) {
        fprintf(stderr, "File size mismatch: got %ld bytes, expected %lu bytes\n",
                file_bytes, (unsigned long)expected_bytes);
        fclose(f);
        return -1;
    }

    m->weights_buf = (float *)xmalloc(expected_floats * sizeof(float));
    if (fread(m->weights_buf, sizeof(float), expected_floats, f) != expected_floats) {
        fprintf(stderr, "Failed to read weights payload\n");
        free(m->weights_buf);
        fclose(f);
        return -1;
    }
    fclose(f);

    map_weights(m);
    init_run_state(&m->state, c);

    printf("Loaded %s | vocab=%d block=%d embd=%d head=%d layer=%d | floats=%lu (%lu bytes)\n",
           path, c->vocab_size, c->block_size, c->n_embd, c->n_head, c->n_layer,
           (unsigned long)expected_floats, (unsigned long)expected_bytes);
    return 0;
}

static void free_model(Model *m) {
    free(m->weights_buf);
    free(m->layers);
    free(m->state.x);
    free(m->state.xb);
    free(m->state.xb2);
    free(m->state.q);
    free(m->state.hb);
    free(m->state.att);
    free(m->state.logits);
    free(m->state.probs);
    free(m->state.cands);
    free(m->state.key_cache);
    free(m->state.val_cache);
}

/* --- Core Neural Math --- */

/* Computes out[i] = dot(w[i, :], x[:])  (matches PyTorch x @ W.T) */
static void matmul(float *out, const float *x, const float *w, int in_dim, int out_dim) {
    for (int i = 0; i < out_dim; i++) {
        const float *row = w + (size_t)i * in_dim;
        float sum = 0.0f;
        for (int j = 0; j < in_dim; j++) {
            sum += row[j] * x[j];
        }
        out[i] = sum;
    }
}

/* Matches PyTorch F.layer_norm(..., eps=1e-5) using population variance (1/N) */
static void layernorm(float *out, const float *x, const float *weight, const float *bias, int size) {
    float mean = 0.0f;
    for (int i = 0; i < size; i++) {
        mean += x[i];
    }
    mean /= (float)size;

    float var = 0.0f;
    for (int i = 0; i < size; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    var /= (float)size;

    float inv_std = 1.0f / sqrtf(var + 1e-5f);
    for (int i = 0; i < size; i++) {
        out[i] = ((x[i] - mean) * inv_std) * weight[i] + bias[i];
    }
}

/* Numerically stable softmax (subtract max before expf) */
static void softmax(float *x, int size) {
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < size; i++) {
        x[i] *= inv_sum;
    }
}

/* --- Forward Pass (1 token at position pos, updates KV cache) --- */

static float *forward(Model *m, int token, int pos) {
    const Config *c = &m->cfg;
    RunState *s = &m->state;

    int V = c->vocab_size;
    int B = c->block_size;
    int C = c->n_embd;
    int H = c->n_head;
    int L = c->n_layer;
    int head_size = C / H;
    int hidden_dim = 4 * C;
    float scale = 1.0f / sqrtf((float)head_size);

    /* 1. Token + Position embedding */
    const float *tok_row = m->wte + (size_t)token * C;
    const float *pos_row = m->wpe + (size_t)pos * C;
    for (int i = 0; i < C; i++) {
        s->x[i] = tok_row[i] + pos_row[i];
    }

    /* 2. Transformer blocks */
    for (int l = 0; l < L; l++) {
        const LayerWeights *w = &m->layers[l];

        /* Pre-LN before attention */
        layernorm(s->xb, s->x, w->ln1_w, w->ln1_b, C);

        /* Project Q for current token; write K, V directly into KV cache at [l, pos] */
        float *k_cur = s->key_cache + ((size_t)l * B + pos) * C;
        float *v_cur = s->val_cache + ((size_t)l * B + pos) * C;
        matmul(s->q, s->xb, w->wq, C, C);
        matmul(k_cur, s->xb, w->wk, C, C);
        matmul(v_cur, s->xb, w->wv, C, C);

        /* Multi-head causal self-attention (loop stops at t <= pos, so masking is automatic!) */
        for (int h = 0; h < H; h++) {
            const float *qh = s->q + h * head_size;
            float *att = s->att;

            for (int t = 0; t <= pos; t++) {
                const float *kh = s->key_cache + ((size_t)l * B + t) * C + h * head_size;
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) {
                    score += qh[i] * kh[i];
                }
                att[t] = score * scale;
            }

            softmax(att, pos + 1);

            /* Weighted sum of cached values into s->xb slice (safe: s->xb already consumed) */
            float *oh = s->xb + h * head_size;
            for (int i = 0; i < head_size; i++) {
                oh[i] = 0.0f;
            }
            for (int t = 0; t <= pos; t++) {
                const float *vh = s->val_cache + ((size_t)l * B + t) * C + h * head_size;
                float wt = att[t];
                for (int i = 0; i < head_size; i++) {
                    oh[i] += wt * vh[i];
                }
            }
        }

        /* Output projection + residual connection */
        matmul(s->xb2, s->xb, w->wo, C, C);
        for (int i = 0; i < C; i++) {
            s->x[i] += s->xb2[i];
        }

        /* Pre-LN + MLP (64 -> 256 -> ReLU -> 64) + residual connection */
        layernorm(s->xb, s->x, w->ln2_w, w->ln2_b, C);
        matmul(s->hb, s->xb, w->w1, C, hidden_dim);
        for (int i = 0; i < hidden_dim; i++) {
            if (s->hb[i] < 0.0f) s->hb[i] = 0.0f;
        }
        matmul(s->xb2, s->hb, w->w2, hidden_dim, C);
        for (int i = 0; i < C; i++) {
            s->x[i] += s->xb2[i];
        }
    }

    /* 3. Final LayerNorm + lm_head */
    layernorm(s->xb, s->x, m->ln_f_w, m->ln_f_b, C);
    matmul(s->logits, s->xb, m->lm_head, C, V);
    return s->logits;
}

/* --- Sampling (Temperature + Top-K + xorshift32) --- */

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static float random_f32(uint32_t *state) {
    return (float)(xorshift32(state) >> 8) * (1.0f / 16777216.0f);
}

static int cmp_cand_desc(const void *a, const void *b) {
    float va = ((const Cand *)a)->val;
    float vb = ((const Cand *)b)->val;
    if (va < vb) return 1;
    if (va > vb) return -1;
    return 0;
}

static int argmax_f32(const float *x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) {
        if (x[i] > x[best]) best = i;
    }
    return best;
}

static int sample_token(RunState *s, int vocab_size, float temperature, int top_k, uint32_t *rng) {
    if (temperature <= 0.0f) {
        return argmax_f32(s->logits, vocab_size);
    }

    for (int i = 0; i < vocab_size; i++) {
        s->cands[i].val = s->logits[i] / temperature;
        s->cands[i].id  = i;
    }

    int k = (top_k > 0 && top_k < vocab_size) ? top_k : vocab_size;
    if (k < vocab_size) {
        qsort(s->cands, (size_t)vocab_size, sizeof(Cand), cmp_cand_desc);
    }

    for (int i = 0; i < k; i++) {
        s->probs[i] = s->cands[i].val;
    }
    softmax(s->probs, k);

    float r = random_f32(rng);
    float cdf = 0.0f;
    for (int i = 0; i < k; i++) {
        cdf += s->probs[i];
        if (r < cdf) return s->cands[i].id;
    }
    return s->cands[k - 1].id;
}

/* --- Golden Verification Print (matches export.py) --- */

static void print_golden_check(const float *logits, int vocab_size, const char *prompt) {
    printf("\nGolden check for prompt \"%s\":\n", prompt);
    printf("First 5 logits: [");
    for (int i = 0; i < 5 && i < vocab_size; i++) {
        printf("%.5f%s", logits[i], (i < 4) ? ", " : "");
    }
    printf("]\n");

    if (vocab_size >= 70) {
        printf("Logits [65..69] ('A'..'E'): [");
        for (int i = 65; i < 70; i++) {
            printf("%.5f%s", logits[i], (i < 69) ? ", " : "");
        }
        printf("]\n");
    }

    int top_id = argmax_f32(logits, vocab_size);
    if (top_id >= 32 && top_id <= 126) {
        printf("Argmax token: %d ('%c') | logit: %.5f\n", top_id, (char)top_id, logits[top_id]);
    } else {
        printf("Argmax token: %d (0x%02X) | logit: %.5f\n", top_id, top_id, logits[top_id]);
    }
}

/* --- Entry Point --- */

int main(int argc, char **argv) {
    const char *prompt = (argc > 1 && argv[1][0] != '\0') ? argv[1] : "The:\n";
    float temperature  = (argc > 2) ? (float)atof(argv[2]) : 0.8f;
    int top_k          = (argc > 3) ? atoi(argv[3]) : 20;
    int max_new_tokens = (argc > 4) ? atoi(argv[4]) : 300;
    uint32_t rng       = (argc > 5) ? (uint32_t)strtoul(argv[5], NULL, 10) : (uint32_t)time(NULL);
    if (rng == 0) rng = 1;

    Model m;
    if (load_model(&m, "model.bin") != 0) {
        return 1;
    }

    int B = m.cfg.block_size;
    int V = m.cfg.vocab_size;
    int *ctx = (int *)xmalloc((size_t)B * sizeof(int));

    size_t plen = strlen(prompt);
    if (plen > (size_t)B) {
        prompt += (plen - (size_t)B);
        plen = (size_t)B;
    }

    /* Prefill prompt tokens into KV cache */
    float *logits = NULL;
    int ctx_len = 0;
    for (size_t i = 0; i < plen; i++) {
        int tok = (int)(unsigned char)prompt[i];
        if (tok >= V) tok = (int)' ';
        ctx[ctx_len] = tok;
        logits = forward(&m, tok, ctx_len);
        ctx_len++;
    }

    print_golden_check(logits, V, prompt);

    printf("\n--- tinyGPT.c Sample (temp=%.2f, top_k=%d) ---\n%s", temperature, top_k, prompt);
    fflush(stdout);

    clock_t start = clock();
    for (int step = 0; step < max_new_tokens; step++) {
        int next = sample_token(&m.state, V, temperature, top_k, &rng);
        putchar(next);
        fflush(stdout);

        if (step == max_new_tokens - 1) break;

        if (ctx_len < B) {
            ctx[ctx_len] = next;
            logits = forward(&m, next, ctx_len);
            ctx_len++;
        } else {
            /* Context full: drop the oldest half and rebuild KV cache so wpe positions stay valid */
            int drop = (B > 1) ? (B / 2) : 1;
            memmove(ctx, ctx + drop, (size_t)(B - drop) * sizeof(int));
            ctx_len = B - drop;
            ctx[ctx_len++] = next;
            for (int p = 0; p < ctx_len; p++) {
                logits = forward(&m, ctx[p], p);
            }
        }
    }
    clock_t end = clock();

    double secs = (double)(end - start) / (double)CLOCKS_PER_SEC;
    if (secs > 0.0) {
        printf("\n\n[Generated %d chars in %.3f s -> %.1f chars/s]\n",
               max_new_tokens, secs, (double)max_new_tokens / secs);
    } else {
        printf("\n");
    }

    free(ctx);
    free_model(&m);
    return 0;
}