// bonsai-margins MODEL SEQS CTX TOKENS: a GGUF model as a margin oracle over stdin/stdout, for llm/server.py.
// It loads the model once, reads requests and answers them; it opens no file but the model and no socket.
// Wire format, little-endian int32 throughout; a string is its byte count and bytes, a token list its count and ids.
//   on start      writes the vocabulary size, once the model is loaded
//   't' string    -> its token ids (no BOS, special tokens parsed, as llama-server's /tokenize)
//   'd' tokens    -> their text (as llama-server's /detokenize)
//   'm' n, n x (prompt string, failure tokens, expected tokens)
//                 -> n float32 margins: the best failure-set logit minus the best expected-set logit at the prompt's
//                    last position; an empty set is every token outside the other set
// A batch is a run of the distinct prompts sorted by length (cases with the same prompt share its sequence), up to SEQS
// sequences of at most CTX tokens and TOKENS tokens in all, one sequence id each, right-padded to its longest prompt and
// decoded after clearing the memory. Padding is exact, since the model is causal, and it is what makes batches fast:
// Bonsai's memory is hybrid (attention KV plus one recurrent cell per sequence, zeroed for each new one), and the batch
// splitter advances a batch's sequences in lockstep, one ubatch per distinct length.
#include "llama.h"

#include <fcntl.h>
#include <io.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

static FILE * out;

static void die(const char * why) {
    fprintf(stderr, "bonsai-margins: %s\n", why);
    exit(1);
}

static void get(void * p, size_t n) {
    if (n && fread(p, 1, n, stdin) != n) die("truncated request");
}

static int32_t get_i() {
    int32_t v;
    get(&v, 4);
    return v;
}

static std::vector<int32_t> get_ids() {
    std::vector<int32_t> v(get_i());
    get(v.data(), 4 * v.size());
    return v;
}

static std::string get_str() {
    std::string s(get_i(), '\0');
    get(s.data(), s.size());
    return s;
}

static void put(const void * p, size_t n) { fwrite(p, 1, n, out); }

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & s) {
    std::vector<llama_token> t(s.size() + 8);
    const int n = llama_tokenize(vocab, s.data(), (int32_t) s.size(), t.data(), (int32_t) t.size(), false, true);
    if (n < 0) die("tokenize overflow");
    t.resize(n);
    return t;
}

// the largest of x[0..n), eight lanes so the compiler vectorizes it
static float vmax(const float * x, int n) {
    float m[8] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int i = 0;
    for (; i + 8 <= n; i += 8)
        for (int j = 0; j < 8; ++j) m[j] = x[i + j] > m[j] ? x[i + j] : m[j];
    for (; i < n; ++i) m[0] = x[i] > m[0] ? x[i] : m[0];
    return *std::max_element(m, m + 8);
}

// the best logit in `mine`, or, when it is empty, outside `other`
static float best(float * logits, int n_vocab, const std::vector<int32_t> & mine, const std::vector<int32_t> & other) {
    float m = -INFINITY;
    for (int32_t t : mine) m = std::max(m, logits[t]);
    if (!mine.empty()) return m;
    std::vector<float> kept;
    for (int32_t t : other) kept.push_back(logits[t]), logits[t] = -INFINITY;
    m = vmax(logits, n_vocab);
    for (size_t k = 0; k < other.size(); ++k) logits[other[k]] = kept[k];
    return m;
}

// Batch ends for ascending lengths: the split minimizing padded tokens plus OVERHEAD tokens' worth per batch (a
// decode's fixed cost, about 10 ms on 2B against 40 us a token), by dynamic programming over the sorted lengths.
static std::vector<size_t> split(const std::vector<size_t> & len, size_t seqs, size_t tokens) {
    const double OVERHEAD = 256;
    const size_t n = len.size();
    std::vector<double> cost(n + 1, INFINITY);
    std::vector<size_t> from(n + 1, 0), ends;
    cost[0] = 0;
    for (size_t j = 1; j <= n; ++j)
        for (size_t i = j - 1, w = 1; w <= seqs && w * len[j - 1] <= tokens; --i, ++w) {
            if (cost[i] + OVERHEAD + w * len[j - 1] < cost[j]) cost[j] = cost[i] + OVERHEAD + w * len[j - 1], from[j] = i;
            if (i == 0) break;
        }
    for (size_t j = n; j > 0; j = from[j]) ends.push_back(j);
    std::reverse(ends.begin(), ends.end());
    return ends;
}

struct Case {
    std::vector<llama_token> ids;
    std::vector<int32_t> failure, expected;
};

int main(int argc, char ** argv) {
    if (argc != 5) die("usage: bonsai-margins MODEL SEQS CTX TOKENS");
    const int seqs = atoi(argv[2]), ctx_len = atoi(argv[3]), tokens = atoi(argv[4]);
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);  // a failed assert exits; no dialog holds the pipe
    const int fd = _dup(1);  // the protocol's own handle; fd 1 then points at stderr, so no library print reaches it
    _dup2(2, 1);
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(fd, _O_BINARY);
    out = _fdopen(fd, "wb");

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = -1;
    // llama.cpp keeps the token embedding on the CPU, which splits every graph; on the GPU each pass runs 5% faster
    static llama_model_tensor_buft_override embd_on_gpu[] = {
        {"token_embd\\.weight", ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU))}, {nullptr, nullptr}};
    mp.tensor_buft_overrides = embd_on_gpu;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) die("cannot load the model");
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = seqs * ctx_len;
    cp.n_batch = cp.n_ubatch = tokens;
    cp.n_seq_max = seqs;
    cp.n_outputs_max = seqs;  // one logit row per sequence; the compute buffer is sized by this, not by TOKENS
    cp.n_outputs_max_per_seq = 1;
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) die("cannot create the context");
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    llama_memory_t mem = llama_get_memory(ctx);
    llama_batch batch = llama_batch_init(tokens, 0, 1);
    put(&n_vocab, 4);
    fflush(out);

    for (int op; (op = fgetc(stdin)) != EOF; fflush(out)) {
        if (op == 't') {
            const std::vector<llama_token> t = tokenize(vocab, get_str());
            const int32_t n = (int32_t) t.size();
            put(&n, 4);
            put(t.data(), 4 * t.size());
        } else if (op == 'd') {
            const std::vector<int32_t> t = get_ids();
            std::string s(16 * t.size(), '\0');
            int n = llama_detokenize(vocab, t.data(), (int32_t) t.size(), s.data(), (int32_t) s.size(), false, true);
            if (n < 0) {  // a token's text can run to 256 bytes
                s.resize(-n);
                n = llama_detokenize(vocab, t.data(), (int32_t) t.size(), s.data(), (int32_t) s.size(), false, true);
            }
            put(&n, 4);
            put(s.data(), n);
        } else if (op == 'm') {
            std::vector<Case> cs(get_i());
            for (Case & c : cs) {
                c.ids = tokenize(vocab, get_str());
                c.failure = get_ids();
                c.expected = get_ids();
                if (c.ids.empty() || (int) c.ids.size() > std::min(ctx_len, tokens)) die("a prompt is empty or longer than CTX");
                for (const auto * set : {&c.failure, &c.expected})
                    for (int32_t t : *set)
                        if (t < 0 || t >= n_vocab) die("a token id is outside the vocabulary");
            }
            // cases sorted by prompt length, then tokens; first[u] is where the u-th distinct prompt starts in `order`
            std::vector<size_t> order(cs.size()), first, len;
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return cs[a].ids.size() != cs[b].ids.size() ? cs[a].ids.size() < cs[b].ids.size() : cs[a].ids < cs[b].ids;
            });
            for (size_t k = 0; k < order.size(); ++k)
                if (k == 0 || cs[order[k]].ids != cs[order[k - 1]].ids) first.push_back(k), len.push_back(cs[order[k]].ids.size());
            first.push_back(order.size());
            std::vector<float> res(cs.size());
            size_t a = 0;
            for (size_t b : split(len, seqs, tokens)) {
                const size_t width = len[b - 1];
                batch.n_tokens = 0;
                for (size_t u = a; u < b; ++u) {
                    const std::vector<llama_token> & ids = cs[order[first[u]]].ids;
                    for (size_t p = 0; p < width; ++p) {
                        const int i = batch.n_tokens++;
                        batch.token[i] = ids[std::min(p, ids.size() - 1)];
                        batch.pos[i] = (llama_pos) p;
                        batch.n_seq_id[i] = 1;
                        batch.seq_id[i][0] = (llama_seq_id) (u - a);
                        batch.logits[i] = p + 1 == ids.size();
                    }
                }
                llama_memory_clear(mem, false);
                if (llama_decode(ctx, batch) != 0) die("llama_decode failed");
                for (size_t u = a; u < b; ++u) {
                    float * logits = llama_get_logits_ith(ctx, (int32_t) ((u - a) * width + len[u] - 1));
                    for (size_t k = first[u]; k < first[u + 1]; ++k) {
                        const Case & c = cs[order[k]];
                        res[order[k]] = best(logits, n_vocab, c.failure, c.expected) - best(logits, n_vocab, c.expected, c.failure);
                    }
                }
                a = b;
            }
            put(res.data(), 4 * res.size());
        } else {
            die("unknown request");
        }
    }
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
