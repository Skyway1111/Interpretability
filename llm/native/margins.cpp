// bonsai-margins MODEL SEQS CTX TOKENS: a GGUF model as a margin oracle over stdin/stdout, for llm/server.py.
// It loads the model once, reads requests and answers them; it opens no file but the model and no socket.
// Wire format, little-endian int32 throughout; a string is its byte count and bytes, a token list its count and ids.
//   on start      writes the vocabulary size, once the model is loaded
//   't' string    -> its token ids (no BOS, special tokens parsed, as llama-server's /tokenize)
//   'd' tokens    -> their text (as llama-server's /detokenize)
//   'm' n, n x (prompt string, failure tokens, expected tokens)
//                 -> n float32 margins: the best failure-set logit minus the best expected-set logit at the prompt's
//                    last position; an empty set is every token outside the other set
//   'c' n, n x (prompt string, k, k x (side int32, continuation tokens))
//                 -> n float32 log-odds: log P(side 1) - log P(side 0), a side's P the summed probability of its
//                    continuations, each token scored after the prompt and the continuation's earlier tokens; a side
//                    with no continuations is everything else, log(1 - P(other side))
// A batch is a run of the distinct prompts sorted by length (cases with the same prompt share its sequence), up to SEQS
// sequences of at most CTX tokens and TOKENS tokens in all, one sequence id each, right-padded to its longest prompt and
// decoded after clearing the memory. Padding is exact, since the model is causal, and it is what makes batches fast:
// Bonsai's memory is hybrid (attention KV plus one recurrent cell per sequence, zeroed for each new one), and the batch
// splitter advances a batch's sequences in lockstep, one ubatch per distinct length. A continuation must start from
// the prompt's own state, which padding would have advanced, so 'c' decodes its prompts unpadded, sorted by length, in
// the first quarter of the sequence ids, then copies each prompt's state into the rest (llama_memory_seq_cp; the
// recurrent cell is shared until the copy moves on) and decodes there each path, a continuation's tokens but its last
// that no other continuation's extends, right-padded, since nothing reads past them. A sequence costs about as much
// as the tokens it decodes, so each distinct prefix is decoded once and its logits score every continuation through it.
// Sharing prompt prefixes the same way loses: a recurrent model's ubatch holds one segment length, and the tree's
// segments of many lengths cost more graph runs than the shared tokens save (5 times slower on sycophancy).
#include "llama.h"

#include <fcntl.h>
#include <immintrin.h>
#include <io.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

static FILE * out;
static const int MAX_CONT = 8;  // tokens in a continuation

// BONSAI_PROFILE set: each request's seconds by phase on stderr, the GPU synchronized at every mark (llama_decode
// returns before the GPU finishes)
static llama_context * prof_ctx = nullptr;
static double prof[8];
static const char * PHASES[8] = {"tokenize", "prompt decode", "prompt logprobs", "state copy", "continuation decode",
                                 "continuation logprobs", "state remove", "other"};
static std::chrono::steady_clock::time_point prof_t;
static void mark(int phase) {
    if (!prof_ctx) return;
    llama_synchronize(prof_ctx);
    const auto now = std::chrono::steady_clock::now();
    prof[phase] += std::chrono::duration<double>(now - prof_t).count();
    prof_t = now;
}
static void prof_report(const char * op, size_t n) {
    if (!prof_ctx) return;
    fprintf(stderr, "profile %s, %zu cases:", op, n);
    for (int k = 0; k < 8; ++k) fprintf(stderr, " %s %.3f s;", PHASES[k], prof[k]), prof[k] = 0;
    fprintf(stderr, "\n");
    fflush(stderr);
}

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

// e^x for x <= 0, eight lanes: x = n ln 2 + r, e^r by Cephes' expf polynomial (relative error about 1e-7)
static inline __m256 exp8(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.0f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    for (float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f}) p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    return _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23)));
}

// log of a logit row's softmax denominator: the max, then e^(x - max) summed in four eight-lane accumulators
static double lse(const float * x, int n) {
    const float m = vmax(x, n);
    const __m256 vm = _mm256_set1_ps(m);
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    int i = 0;
    for (; i + 32 <= n; i += 32)
        for (int j = 0; j < 4; ++j) acc[j] = _mm256_add_ps(acc[j], exp8(_mm256_sub_ps(_mm256_loadu_ps(x + i + 8 * j), vm)));
    float s[32];
    for (int j = 0; j < 4; ++j) _mm256_storeu_ps(s + 8 * j, acc[j]);
    double t = 0;
    for (float v : s) t += v;
    for (; i < n; ++i) t += std::exp((double) (x[i] - m));
    return m + std::log(t);
}

// each logit row's log softmax denominator, computed in parallel
static std::vector<double> denominators(const std::vector<const float *> & rows, int n_vocab) {
    std::vector<double> out(rows.size());
#pragma omp parallel for schedule(dynamic, 4)
    for (int k = 0; k < (int) rows.size(); ++k) out[k] = lse(rows[k], n_vocab);
    return out;
}

static void add(llama_batch & batch, llama_token t, size_t pos, llama_seq_id seq, bool logits) {
    const int i = batch.n_tokens++;
    batch.token[i] = t;
    batch.pos[i] = (llama_pos) pos;
    batch.n_seq_id[i] = 1;
    batch.seq_id[i][0] = seq;
    batch.logits[i] = logits;
}

// log(sum of exp(x)) over a side's continuations; -inf for none
static double logsum(const std::vector<double> & x) {
    double m = -INFINITY, s = 0;
    for (double v : x) m = std::max(m, v);
    if (m == -INFINITY) return m;
    for (double v : x) s += std::exp(v - m);
    return m + std::log(s);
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
    // a logit row per prompt, or per continuation token past the first; the compute buffer is sized by this, not TOKENS
    cp.n_outputs_max = seqs * (MAX_CONT - 1);
    cp.n_outputs_max_per_seq = MAX_CONT - 1;
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) die("cannot create the context");
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    llama_memory_t mem = llama_get_memory(ctx);
    llama_batch batch = llama_batch_init(tokens, 0, 1);
    if (getenv("BONSAI_PROFILE")) prof_ctx = ctx;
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
        } else if (op == 'c') {
            struct Alt {
                int32_t side;
                std::vector<int32_t> t;
                double lp;
            };
            struct Cont {
                std::vector<llama_token> ids;
                std::vector<Alt> alts;
            };
            prof_t = std::chrono::steady_clock::now();
            std::vector<Cont> cs(get_i());
            for (Cont & c : cs) {
                c.ids = tokenize(vocab, get_str());
                c.alts.resize(get_i());
                size_t longest = 0;
                for (Alt & a : c.alts) {
                    a.side = get_i();
                    a.t = get_ids();
                    if (a.t.empty() || a.t.size() > (size_t) MAX_CONT || (a.side != 0 && a.side != 1)) die("a continuation is empty, too long, or of no side");
                    for (int32_t t : a.t)
                        if (t < 0 || t >= n_vocab) die("a token id is outside the vocabulary");
                    longest = std::max(longest, a.t.size());
                }
                if (c.ids.empty() || c.ids.size() + longest > (size_t) std::min(ctx_len, tokens)) die("a prompt is empty or longer than CTX");
            }
            mark(0);
            // prompts sorted by length, so a batch of them is mostly one length: one ubatch, as padding would give
            std::vector<size_t> order(cs.size());
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return cs[x].ids.size() < cs[y].ids.size(); });
            std::vector<Cont> sorted;
            for (size_t i : order) sorted.push_back(std::move(cs[i]));
            cs = std::move(sorted);
            if (seqs < 2) die("a continuation request needs SEQS of at least 2: one for a prompt, one for its paths");
            const int half = std::max(1, seqs / 4);  // prompt ids 0..half-1; a continuation is a few tokens, so the rest run them
            std::vector<float> res(cs.size());
            for (size_t a = 0; a < cs.size();) {
                // the prompts, unpadded, on sequence ids 0..half-1
                size_t b = a, n = 0;
                while (b < cs.size() && b - a < (size_t) half && n + cs[b].ids.size() <= (size_t) tokens) n += cs[b++].ids.size();
                llama_memory_clear(mem, false);
                batch.n_tokens = 0;
                std::vector<int> last;
                for (size_t u = a; u < b; ++u) {
                    for (size_t p = 0; p < cs[u].ids.size(); ++p) add(batch, cs[u].ids[p], p, (llama_seq_id) (u - a), p + 1 == cs[u].ids.size());
                    last.push_back(batch.n_tokens - 1);
                }
                if (llama_decode(ctx, batch) != 0) die("llama_decode failed");
                mark(1);
                // a prompt row's log denominator, computed once, scores every continuation's first token
                std::vector<const float *> prow;
                for (size_t u = a; u < b; ++u) prow.push_back(llama_get_logits_ith(ctx, last[u - a]));
                std::vector<double> z = denominators(prow, n_vocab);
                // a path is a continuation's tokens but its last that no other continuation's extends, so each distinct
                // prefix is decoded once: on a copy of its prompt's state, its logits at every position score every
                // continuation through that prefix (the recurrent state's copy is the cost of a sequence)
                struct Path {
                    size_t u;
                    std::vector<int32_t> t;
                    std::vector<Alt *> alts;
                };
                std::vector<Path> paths;
                for (size_t u = a; u < b; ++u) {
                    const size_t p0 = paths.size();
                    for (Alt & alt : cs[u].alts) {
                        alt.lp = prow[u - a][alt.t[0]] - z[u - a];
                        if (alt.t.size() < 2) continue;
                        const std::vector<int32_t> pre(alt.t.begin(), alt.t.end() - 1);
                        size_t k = p0;
                        for (; k < paths.size(); ++k) {
                            std::vector<int32_t> & q = paths[k].t;
                            const size_t m = std::min(q.size(), pre.size());
                            if (!std::equal(pre.begin(), pre.begin() + m, q.begin())) continue;
                            if (pre.size() > q.size()) q = pre;  // the new prefix extends the path
                            break;
                        }
                        if (k == paths.size()) paths.push_back({u, pre, {}});
                        paths[k].alts.push_back(&alt);
                    }
                }
                mark(2);
                // the paths, each on a copy of its prompt's state in ids half.., right-padded
                for (size_t s = 0; s < paths.size();) {
                    size_t e = s, width = 0;
                    while (e < paths.size() && e - s < (size_t) (seqs - half)) {
                        const size_t w = std::max(width, paths[e].t.size());
                        if ((e - s + 1) * w > (size_t) tokens) break;
                        width = w, ++e;
                    }
                    batch.n_tokens = 0;
                    for (size_t i = s; i < e; ++i) llama_memory_seq_cp(mem, (llama_seq_id) (paths[i].u - a), (llama_seq_id) (half + i - s), -1, -1);
                    mark(3);
                    for (size_t i = s; i < e; ++i) {
                        const std::vector<int32_t> & t = paths[i].t;
                        for (size_t q = 0; q < width; ++q)
                            add(batch, t[std::min(q, t.size() - 1)], cs[paths[i].u].ids.size() + q, (llama_seq_id) (half + i - s), q < t.size());
                    }
                    if (llama_decode(ctx, batch) != 0) die("llama_decode failed");
                    mark(4);
                    std::vector<const float *> rows;
                    std::vector<size_t> row0;  // each path's first row
                    for (size_t i = s; i < e; ++i) {
                        row0.push_back(rows.size());
                        for (size_t q = 0; q < paths[i].t.size(); ++q) rows.push_back(llama_get_logits_ith(ctx, (int32_t) ((i - s) * width + q)));
                    }
                    const std::vector<double> zr = denominators(rows, n_vocab);
                    for (size_t i = s; i < e; ++i)
                        for (Alt * alt : paths[i].alts)
                            for (size_t j = 1; j < alt->t.size(); ++j) {
                                const size_t r = row0[i - s] + j - 1;
                                alt->lp += rows[r][alt->t[j]] - zr[r];
                            }
                    mark(5);
                    for (size_t i = s; i < e; ++i) llama_memory_seq_rm(mem, (llama_seq_id) (half + i - s), -1, -1);
                    mark(6);
                    s = e;
                }
                for (size_t u = a; u < b; ++u) {
                    std::vector<double> side[2];
                    for (const Alt & alt : cs[u].alts) side[alt.side].push_back(alt.lp);
                    double lp[2] = {logsum(side[0]), logsum(side[1])};
                    for (int k = 0; k < 2; ++k)  // no continuations: everything but the other side's
                        if (side[k].empty()) lp[k] = std::log(-std::expm1(std::min(lp[1 - k], -1e-12)));
                    res[order[u]] = (float) (lp[1] - lp[0]);
                }
                a = b;
            }
            mark(7);
            prof_report("c", cs.size());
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
