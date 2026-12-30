#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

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

static void *xalloc_fast(size_t bytes, int zero_init) {
    uint32_t fast = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
    uint32_t psram = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
    void *p = zero_init ? heap_caps_calloc(1, bytes, fast)
                        : heap_caps_malloc(bytes, fast);
    if (!p) {
        p = zero_init ? heap_caps_calloc(1, bytes, psram)
                      : heap_caps_malloc(bytes, psram);
    }
    if (!p) {
        printf("OOM allocating %lu bytes\n", (unsigned long)bytes);
        abort();
    }
    return p;
}

static void init_run_state(RunState *s, const Config *c) {
    size_t V = (size_t)c->vocab_size;
    size_t B = (size_t)c->block_size;
    size_t C = (size_t)c->n_embd;
    size_t L = (size_t)c->n_layer;

    s->x         = (float *)xalloc_fast(C * sizeof(float), 0);
    s->xb        = (float *)xalloc_fast(C * sizeof(float), 0);
    s->xb2       = (float *)xalloc_fast(C * sizeof(float), 0);
    s->q         = (float *)xalloc_fast(C * sizeof(float), 0);
    s->hb        = (float *)xalloc_fast((4 * C) * sizeof(float), 0);
    s->att       = (float *)xalloc_fast(B * sizeof(float), 0);
    s->logits    = (float *)xalloc_fast(V * sizeof(float), 0);
    s->probs     = (float *)xalloc_fast(V * sizeof(float), 0);
    s->cands     = (Cand  *)xalloc_fast(V * sizeof(Cand), 0);
    s->key_cache = (float *)xalloc_fast(L * B * C * sizeof(float), 1);
    s->val_cache = (float *)xalloc_fast(L * B * C * sizeof(float), 1);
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

static int load_model(Model *m, const char *label) {
    memset(m, 0, sizeof(*m));

    const esp_partition_t *part = esp_partition_find_first(
        ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, label);
    if (!part) {
        printf("Partition '%s' not found\n", label);
        return -1;
    }

    esp_err_t err = esp_partition_read(part, 0, &m->cfg, sizeof(Config));
    if (err != ESP_OK) {
        printf("Header read failed: %s\n", esp_err_to_name(err));
        return -1;
    }

    Config *c = &m->cfg;
    if (c->vocab_size <= 0 || c->block_size <= 0 || c->n_embd <= 0 ||
        c->n_head <= 0 || c->n_layer <= 0 || (c->n_embd % c->n_head != 0)) {
        printf("Invalid header (did you flash model.bin to 0x110000?)\n");
        return -1;
    }

    size_t expected_floats = count_model_floats(c);
    size_t payload_bytes   = expected_floats * sizeof(float);
    size_t total_bytes     = sizeof(Config) + payload_bytes;

    if (total_bytes > part->size) {
        printf("Model (%lu B) exceeds partition (%lu B)\n",
               (unsigned long)total_bytes, (unsigned long)part->size);
        return -1;
    }

    m->weights_buf = (float *)heap_caps_malloc(
        payload_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!m->weights_buf) {
        printf("PSRAM alloc failed for %lu B (check Octal/Quad mode)\n",
               (unsigned long)payload_bytes);
        return -1;
    }

    const size_t CHUNK = 4096;
    uint8_t *buf = (uint8_t *)malloc(CHUNK);
    if (!buf) {
        printf("Bounce buffer alloc failed\n");
        return -1;
    }

    uint8_t *dst = (uint8_t *)m->weights_buf;
    size_t offset = sizeof(Config);
    size_t remaining = payload_bytes;
    while (remaining > 0) {
        size_t n = (remaining < CHUNK) ? remaining : CHUNK;
        err = esp_partition_read(part, offset, buf, n);
        if (err != ESP_OK) {
            printf("Payload read failed at %lu: %s\n",
                   (unsigned long)offset, esp_err_to_name(err));
            free(buf);
            return -1;
        }
        memcpy(dst, buf, n);
        dst += n;
        offset += n;
        remaining -= n;
    }
    free(buf);

    map_weights(m);
    init_run_state(&m->state, c);

    printf("Loaded '%s' | vocab=%d block=%d embd=%d head=%d layer=%d | %lu B\n",
           label, (int)c->vocab_size, (int)c->block_size, (int)c->n_embd,
           (int)c->n_head, (int)c->n_layer, (unsigned long)total_bytes);
    printf("Free PSRAM: %lu B | Free Internal: %lu B\n",
           (unsigned long)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
           (unsigned long)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    return 0;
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

        /* Multi-head causal self-attention (loop stops at t <= pos, so masking is automatic) */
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

        /* Pre-LN + MLP (C -> 4C -> ReLU -> C) + residual connection */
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

/* --- Interactive Serial Line Reader --- */

static int read_line(char *buf, int max_len) {
    int len = 0;
    static bool last_was_cr = false;

    while (1) {
        int c = getchar();
        if (c == EOF) {
            clearerr(stdin);
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }
        if (c == '\r') {
            last_was_cr = true;
            putchar('\n');
            fflush(stdout);
            buf[len] = '\0';
            return len;
        }
        if (c == '\n') {
            if (last_was_cr) {
                last_was_cr = false;
                continue;  /* Skip LF half of CRLF */
            }
            putchar('\n');
            fflush(stdout);
            buf[len] = '\0';
            return len;
        }
        last_was_cr = false;

        if (c == '\b' || c == 0x7F) {  /* Backspace / Delete */
            if (len > 0) {
                len--;
                fputs("\b \b", stdout);
                fflush(stdout);
            }
            continue;
        }
        if (c >= 32 && c <= 126 && len < max_len - 1) {
            buf[len++] = (char)c;
            putchar(c);
            fflush(stdout);
        }
    }
}

/* --- Entry Point --- */

void app_main(void) {
    setvbuf(stdin, NULL, _IONBF, 0);
    setvbuf(stdout, NULL, _IONBF, 0);

    const float temperature  = 0.40f; /* 0.0f = greedy; 0.3-0.6 works well for Q&A */
    const int top_k          = 10;
    const int max_new_tokens = 96;
    uint32_t rng             = esp_random();
    if (rng == 0) rng = 1;

    Model m;
    if (load_model(&m, "model") != 0) {
        return;
    }

    int B = m.cfg.block_size;
    int V = m.cfg.vocab_size;

    /* One-shot math check against export.py (overwritten on first user turn) */
    const char *golden_prompt = "User: Hi\nBot:";
    size_t g_len = strlen(golden_prompt);
    if ((int)g_len <= B) {
        float *g_logits = NULL;
        for (size_t i = 0; i < g_len; i++) {
            int tok = (int)(unsigned char)golden_prompt[i];
            if (tok >= V) tok = (int)' ';
            g_logits = forward(&m, tok, (int)i);
            vTaskDelay(1);
        }
        print_golden_check(g_logits, V, golden_prompt);
    }

    char user_buf[96];
    char prompt[128];
    int max_user = B - 38; /* Leaves room for "User: \nBot:" + >=27 chars reply */
    if (max_user < 16) max_user = (B > 12) ? (B - 12) : 1;
    if (max_user > (int)sizeof(user_buf) - 1) max_user = (int)sizeof(user_buf) - 1;

    printf("\n=== TinyGPT ESP32-S3 Ready (temp=%.2f, top_k=%d) ===\n",
           temperature, top_k);
    printf("Type a message and press Enter (max %d chars). Ctrl+] exits monitor.\n\n",
           max_user);

    while (1) {
        printf("You> ");
        fflush(stdout);

        int ulen = read_line(user_buf, max_user + 1);
        if (ulen == 0) continue;

        int plen = snprintf(prompt, sizeof(prompt), "User: %s\nBot:", user_buf);
        if (plen <= 0) continue;
        if (plen >= (int)sizeof(prompt)) plen = (int)sizeof(prompt) - 1;
        if (plen > B) plen = B;

        /* Prefill prompt from pos 0 (overwrites KV cache cleanly per turn) */
        float *logits = NULL;
        int ctx_len = 0;
        for (int i = 0; i < plen; i++) {
            int tok = (int)(unsigned char)prompt[i];
            if (tok >= V) tok = (int)' ';
            logits = forward(&m, tok, ctx_len);
            ctx_len++;
            vTaskDelay(1); /* Keep Task Watchdog fed on long prompts */
        }

        (void)logits; /* sample_token reads m.state.logits directly */

        printf("Bot> ");
        fflush(stdout);

        int64_t infer_us = 0;
        int generated = 0;
        int prev = -1;
        bool pending_nl = false;

        for (int step = 0; step < max_new_tokens; step++) {
            int64_t t0 = esp_timer_get_time();
            int next = sample_token(&m.state, V, temperature, top_k, &rng);
            infer_us += esp_timer_get_time() - t0;

            if (next == '\n' && prev == '\n') {
                break; /* Stop cleanly at end-of-reply "\n\n" */
            }

            if (next == '\n') {
                pending_nl = true;
            } else if (!(step == 0 && next == ' ')) { /* Trim leading space after "Bot:" */
                if (pending_nl) {
                    putchar('\n');
                    pending_nl = false;
                }
                if (next >= 32 && next <= 126) {
                    putchar(next);
                }
                fflush(stdout);
            }

            prev = next;
            generated++;

            if (step == max_new_tokens - 1 || ctx_len >= B) {
                break;
            }

            t0 = esp_timer_get_time();
            forward(&m, next, ctx_len);
            ctx_len++;
            infer_us += esp_timer_get_time() - t0;

            vTaskDelay(1); /* Feed Task Watchdog */
        }

        double secs = (double)infer_us / 1e6;
        printf("\n[%d chars | %.2f s compute | %.1f chars/s]\n\n",
               generated, secs, (secs > 0.0) ? ((double)generated / secs) : 0.0);
    }
}