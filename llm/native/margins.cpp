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
//   'C' temp float32, top_k, top_p float32, presence float32, n, n x (prompt string, penalized tokens, k, k x (side,
//       continuation tokens))
//                 -> n float32 log-chances of side 1 under that sampling law ('s'): each token's chance in the set the
//                    law keeps after the prompt and the continuation's earlier tokens, the penalized tokens and those
//                    earlier tokens lowered by the presence penalty; -inf where a token falls outside the set
//   's' L, temp float32, top_k, top_p float32, presence float32, seed, n, n x (prompt string, first, k)
//                 -> per prompt, its replies first..first+k-1 in order, each: ended (1 if an end-of-generation token
//                    closed it, 0 at L tokens), its tokens, their float32 log-probabilities under the model (before
//                    temperature, truncation and penalty), and its text; a reply's draws come from a stream keyed by
//                    seed, the prompt's tokens, its index and the step, so no batch changes them beyond llama.cpp's noise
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
// 's' batches continuously: the first eighth of the sequence ids hold prompts, decoded once each, and every other id
// one reply on a copy of its prompt's state, a new reply taking the id as soon as one ends and the live replies kept on
// consecutive ids.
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

// splitmix64's finalizer, a counter-based random stream
static inline uint64_t mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Sampler {
    float temp, top_p, presence;
    int32_t top_k;
};

// What a truncating law (top_k > 0, at most 256) keeps at a logit row: the top_k largest logits, descending, each
// weighted by e^((x - max) / temp), then the smallest top set holding top_p of their weight; returns the kept weight.
// The top_k come from an insertion whenever a lane of eight beats the k-th.
static double kept_set(const float * x, int n, const Sampler & s, std::vector<std::pair<int, double>> & set) {
    thread_local std::vector<std::pair<float, int>> top;
    top.clear();
    const int k = std::min(s.top_k, n);
    float floor = -INFINITY;
    for (int i = 0; i < n; i += 8) {
        if (i + 8 <= n && !_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(x + i), _mm256_set1_ps(floor), _CMP_GT_OQ))) continue;
        for (int j = i; j < std::min(i + 8, n); ++j) {
            if ((int) top.size() == k && x[j] <= floor) continue;
            auto at = std::upper_bound(top.begin(), top.end(), x[j], [](float v, const std::pair<float, int> & t) { return v > t.first; });
            top.insert(at, {x[j], j});
            if ((int) top.size() > k) top.pop_back();
            if ((int) top.size() == k) floor = top.back().first;
        }
    }
    double z = 0, kept = 0;
    for (const auto & t : top) z += std::exp((double) (t.first - top[0].first) / s.temp);
    set.clear();
    for (int m = 0; m < k && (m == 0 || kept < s.top_p * z); ++m) {
        set.push_back({top[m].second, std::exp((double) (top[m].first - top[0].first) / s.temp)});
        kept += set.back().second;
    }
    return kept;
}

// The token at uniform u in a logit row's sampling law, vLLM's order (Qwen's settings assume it): the logits over
// temp, then the top_k (0 keeps all), then the smallest top set holding top_p of what is left. A presence penalty is
// subtracted from the row before. Ties go to the lower id.
static llama_token draw(const float * x, int n, const Sampler & s, double u) {
    const float inv = 1.0f / s.temp;
    if (s.top_k <= 0) {  // the whole softmax: each block of 8's mass in one pass, then the block where u falls
        const __m256 vm = _mm256_set1_ps(vmax(x, n)), vi = _mm256_set1_ps(inv);
        thread_local std::vector<double> mass;
        mass.resize((n + 7) / 8);
        double z = 0;
        float e[8];
        auto block = [&](int b) {
            if (8 * b + 8 <= n) {
                _mm256_storeu_ps(e, exp8(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + 8 * b), vm), vi)));
            } else {
                for (int j = 0; j < 8; ++j) e[j] = 8 * b + j < n ? std::exp((x[8 * b + j] - _mm256_cvtss_f32(vm)) * inv) : 0.0f;
            }
        };
        for (int b = 0; b < (int) mass.size(); ++b) {
            block(b);
            double m = 0;
            for (float v : e) m += v;
            mass[b] = m, z += m;
        }
        double left = u * z;
        int b = 0;
        for (; b + 1 < (int) mass.size() && left >= mass[b]; ++b) left -= mass[b];
        block(b);
        int j = 0;
        for (; j < 7 && 8 * b + j + 1 < n && left >= e[j]; ++j) left -= e[j];
        return 8 * b + j;
    }
    thread_local std::vector<std::pair<int, double>> set;
    double left = u * kept_set(x, n, s, set);
    size_t i = 0;
    for (; i + 1 < set.size() && left >= set[i].second; ++i) left -= set[i].second;
    return set[i].first;
}

// a token's log chance in a kept set; -inf outside it
static double law_lp(const std::vector<std::pair<int, double>> & set, double kept, int32_t t) {
    for (const auto & [id, w] : set)
        if (id == t) return std::log(w / kept);
    return -INFINITY;
}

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
        } else if (op == 'c' || op == 'C') {
            struct Alt {
                int32_t side;
                std::vector<int32_t> t;
                double lp;
            };
            struct Cont {
                std::vector<llama_token> ids;
                std::vector<int32_t> pen;  // under a law, the tokens its presence penalty lowers
                std::vector<Alt> alts;
            };
            prof_t = std::chrono::steady_clock::now();
            const bool lawful = op == 'C';
            Sampler law{1, 1, 0, 0};
            if (lawful) {
                get(&law.temp, 4);
                law.top_k = get_i();
                get(&law.top_p, 4);
                get(&law.presence, 4);
                if (!(law.temp > 0) || law.top_k < 1 || law.top_k > 256) die("a law needs temp > 0 and top_k in 1..256");
            }
            std::vector<Cont> cs(get_i());
            for (Cont & c : cs) {
                c.ids = tokenize(vocab, get_str());
                if (lawful) {
                    c.pen = get_ids();
                    std::sort(c.pen.begin(), c.pen.end());
                    c.pen.erase(std::unique(c.pen.begin(), c.pen.end()), c.pen.end());
                    for (int32_t t : c.pen)
                        if (t < 0 || t >= n_vocab) die("a token id is outside the vocabulary");
                }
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
                // a prompt row's log denominator, computed once, scores every continuation's first token; under a law,
                // its kept set after the penalty
                std::vector<float *> prow;
                for (size_t u = a; u < b; ++u) prow.push_back(llama_get_logits_ith(ctx, last[u - a]));
                std::vector<double> z = denominators(std::vector<const float *>(prow.begin(), prow.end()), n_vocab), pz(prow.size());
                std::vector<std::vector<std::pair<int, double>>> pset(prow.size());
                if (lawful) {
#pragma omp parallel for schedule(dynamic, 1)
                    for (int k = 0; k < (int) prow.size(); ++k) {
                        for (int32_t t : cs[a + k].pen) prow[k][t] -= law.presence;
                        pz[k] = kept_set(prow[k], n_vocab, law, pset[k]);
                    }
                }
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
                        alt.lp = lawful ? law_lp(pset[u - a], pz[u - a], alt.t[0]) : prow[u - a][alt.t[0]] - z[u - a];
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
                    std::vector<float *> rows;
                    std::vector<size_t> row0, of;  // each path's first row; each row's path
                    for (size_t i = s; i < e; ++i) {
                        row0.push_back(rows.size());
                        for (size_t q = 0; q < paths[i].t.size(); ++q)
                            rows.push_back(llama_get_logits_ith(ctx, (int32_t) ((i - s) * width + q))), of.push_back(i);
                    }
                    const std::vector<double> zr = denominators(std::vector<const float *>(rows.begin(), rows.end()), n_vocab);
                    // under a law, a row after a path's tokens t[0..q] penalizes its prompt's tokens and those
                    std::vector<double> rz(rows.size());
                    std::vector<std::vector<std::pair<int, double>>> rset(rows.size());
                    if (lawful) {
#pragma omp parallel for schedule(dynamic, 4)
                        for (int r = 0; r < (int) rows.size(); ++r) {
                            const Path & pa = paths[of[r]];
                            std::vector<int32_t> pen = cs[pa.u].pen;
                            pen.insert(pen.end(), pa.t.begin(), pa.t.begin() + (r - row0[of[r] - s]) + 1);
                            std::sort(pen.begin(), pen.end());
                            pen.erase(std::unique(pen.begin(), pen.end()), pen.end());
                            for (int32_t t : pen) rows[r][t] -= law.presence;
                            rz[r] = kept_set(rows[r], n_vocab, law, rset[r]);
                        }
                    }
                    for (size_t i = s; i < e; ++i)
                        for (Alt * alt : paths[i].alts)
                            for (size_t j = 1; j < alt->t.size(); ++j) {
                                const size_t r = row0[i - s] + j - 1;
                                alt->lp += lawful ? law_lp(rset[r], rz[r], alt->t[j]) : rows[r][alt->t[j]] - zr[r];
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
                    res[order[u]] = (float) (lawful ? lp[1] : lp[1] - lp[0]);
                }
                a = b;
            }
            mark(7);
            prof_report("c", cs.size());
            put(res.data(), 4 * res.size());
        } else if (op == 's') {
            Sampler sm;
            const int32_t L = get_i();
            get(&sm.temp, 4);
            sm.top_k = get_i();
            get(&sm.top_p, 4);
            get(&sm.presence, 4);
            const uint64_t seed = (uint32_t) get_i();
            if (L < 1 || !(sm.temp > 0) || sm.top_k > 256 || (sm.top_k <= 0 && sm.top_p < 1)) die("a sampler needs L >= 1, temp > 0, top_k <= 256, and top_p only with top_k");
            struct Prompt {
                std::vector<llama_token> ids;
                uint64_t key;
                int32_t first, k;
            };
            std::vector<Prompt> ps(get_i());
            for (Prompt & p : ps) {
                p.ids = tokenize(vocab, get_str());
                p.first = get_i(), p.k = get_i();
                if (p.ids.empty() || (int) p.ids.size() + L > std::min(ctx_len, tokens)) die("a prompt is empty or, with L, longer than CTX");
                p.key = mix(seed);
                for (llama_token t : p.ids) p.key = mix(p.key ^ (uint32_t) t);
            }
            struct Reply {
                std::vector<llama_token> t;
                std::vector<float> lp;  // each token's log-probability under the model, before the sampler's changes
                int32_t ended = 0;
            };
            std::vector<std::vector<Reply>> res(ps.size());
            for (size_t u = 0; u < ps.size(); ++u) res[u].resize(std::max(0, ps[u].k));
            const int P = std::max(1, seqs / 8);  // prompt ids 0..P-1, replies P..
            if (seqs - P < 1) die("a sampling request needs SEQS of at least 2");
            struct Slot {
                long u = -1;
                int j = 0;
                std::vector<llama_token> seen;  // the reply's distinct tokens, for the presence penalty
            };
            std::vector<Slot> slots(seqs - P);
            std::vector<long> held(P, -1);           // the prompt each prompt id holds
            std::vector<std::vector<float>> row(P);  // its last logits
            std::vector<double> rz(P);               // their log softmax denominator
            std::vector<int> at(ps.size(), -1), started(ps.size(), 0);
            auto uniform = [&](const Slot & s) {
                return (mix(mix(ps[s.u].key ^ (uint64_t) (ps[s.u].first + s.j)) ^ res[s.u][s.j].t.size()) >> 11) * 0x1.0p-53;
            };
            // a drawn token ends its reply, or joins it; true when the reply is done
            auto take = [&](Slot & s, llama_token t, float lp) {
                Reply & r = res[s.u][s.j];
                if (llama_vocab_is_eog(vocab, t)) return r.ended = 1, true;
                r.t.push_back(t), r.lp.push_back(lp);
                if (std::find(s.seen.begin(), s.seen.end(), t) == s.seen.end()) s.seen.push_back(t);
                return (int) r.t.size() == L;
            };
            llama_memory_clear(mem, false);
            size_t next = 0;
            std::vector<int> live;
            prof_t = std::chrono::steady_clock::now();
            for (;;) {
                // prompts whose replies have all started give up their ids; the next prompts load, one decode
                for (int p = 0; p < P; ++p)
                    if (held[p] >= 0 && started[held[p]] == ps[held[p]].k) llama_memory_seq_rm(mem, p, -1, -1), held[p] = -1;
                batch.n_tokens = 0;
                std::vector<std::pair<int, int>> load;  // (prompt id, its last token's row)
                for (int p = 0; p < P; ++p) {
                    while (next < ps.size() && ps[next].k <= 0) ++next;
                    if (held[p] >= 0 || next == ps.size()) continue;
                    if (batch.n_tokens + ps[next].ids.size() > (size_t) tokens) break;
                    for (size_t q = 0; q < ps[next].ids.size(); ++q) add(batch, ps[next].ids[q], q, p, q + 1 == ps[next].ids.size());
                    held[p] = (long) next, at[next] = p, load.push_back({p, batch.n_tokens - 1}), ++next;
                }
                if (batch.n_tokens) {
                    if (llama_decode(ctx, batch) != 0) die("llama_decode failed");
                    for (auto [p, i] : load) {
                        const float * x = llama_get_logits_ith(ctx, i);
                        row[p].assign(x, x + n_vocab);
                        rz[p] = lse(x, n_vocab);
                    }
                }
                mark(1);
                // free reply ids start the earliest prompt's next replies, their first token drawn from its saved row
                for (size_t s = 0; s < slots.size(); ++s)
                    while (slots[s].u < 0) {
                        long u = -1;
                        for (int p = 0; p < P; ++p)
                            if (held[p] >= 0 && started[held[p]] < ps[held[p]].k && (u < 0 || held[p] < u)) u = held[p];
                        if (u < 0) break;
                        Slot & sl = slots[s];
                        sl.u = u, sl.j = started[u]++, sl.seen.clear();
                        const float * x = row[at[u]].data();
                        const llama_token t = draw(x, n_vocab, sm, uniform(sl));
                        if (take(sl, t, (float) (x[t] - rz[at[u]]))) sl.u = -1;
                        else llama_memory_seq_cp(mem, at[u], (llama_seq_id) (P + s), -1, -1);
                    }
                // the live replies move down onto consecutive ids: without a unified KV cache llama.cpp's split puts
                // only consecutive sequences in one ubatch, so a gap costs a graph run (a recurrent copy shares the cell)
                for (size_t lo = 0, hi = slots.size();;) {
                    while (lo < hi && slots[lo].u >= 0) ++lo;
                    while (hi > lo && slots[hi - 1].u < 0) --hi;
                    if (lo >= hi) break;
                    llama_memory_seq_cp(mem, (llama_seq_id) (P + hi - 1), (llama_seq_id) (P + lo), -1, -1);
                    llama_memory_seq_rm(mem, (llama_seq_id) (P + hi - 1), -1, -1);
                    std::swap(slots[lo], slots[hi - 1]);
                }
                mark(3);
                // one token for every live reply
                batch.n_tokens = 0;
                live.clear();
                for (size_t s = 0; s < slots.size(); ++s)
                    if (slots[s].u >= 0) {
                        const std::vector<llama_token> & t = res[slots[s].u][slots[s].j].t;
                        add(batch, t.back(), ps[slots[s].u].ids.size() + t.size() - 1, (llama_seq_id) (P + s), true);
                        live.push_back((int) s);
                    }
                if (live.empty()) {
                    if (next == ps.size()) break;
                    continue;
                }
                if (llama_decode(ctx, batch) != 0) die("llama_decode failed");
                mark(4);
                std::vector<float *> rows;  // fetched in turn: the first fetch waits for the GPU
                for (size_t a = 0; a < live.size(); ++a) rows.push_back(llama_get_logits_ith(ctx, (int32_t) a));
                std::vector<llama_token> got(live.size());
                std::vector<float> glp(live.size());
#pragma omp parallel for schedule(dynamic, 4)
                for (int a = 0; a < (int) live.size(); ++a) {
                    const Slot & sl = slots[live[a]];
                    const double z = lse(rows[a], n_vocab);
                    for (llama_token t : sl.seen) rows[a][t] -= sm.presence;
                    got[a] = draw(rows[a], n_vocab, sm, uniform(sl));
                    const bool hit = std::find(sl.seen.begin(), sl.seen.end(), got[a]) != sl.seen.end();
                    glp[a] = (float) (rows[a][got[a]] + (hit ? sm.presence : 0.0f) - z);
                }
                mark(5);
                for (size_t a = 0; a < live.size(); ++a)
                    if (take(slots[live[a]], got[a], glp[a])) llama_memory_seq_rm(mem, (llama_seq_id) (P + live[a]), -1, -1), slots[live[a]].u = -1;
                mark(6);
            }
            prof_report("s", ps.size());
            for (const auto & rs : res)
                for (const Reply & r : rs) {
                    const int32_t n = (int32_t) r.t.size();
                    put(&r.ended, 4), put(&n, 4), put(r.t.data(), 4 * r.t.size()), put(r.lp.data(), 4 * r.lp.size());
                    std::string s(16 * r.t.size() + 16, '\0');
                    int m = llama_detokenize(vocab, r.t.data(), n, s.data(), (int32_t) s.size(), false, true);
                    if (m < 0) s.resize(-m), m = llama_detokenize(vocab, r.t.data(), n, s.data(), (int32_t) s.size(), false, true);
                    put(&m, 4), put(s.data(), m);
                }
        } else {
            die("unknown request");
        }
    }
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
