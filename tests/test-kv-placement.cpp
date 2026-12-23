// KV cache split between device memory and mapped host memory: same output, budgets respected, bad settings refused.

#include "../src/llama-ext.h"
#include "ggml-backend.h"
#include "llama.h"
#include "llama-cpp.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

static const size_t MiB = 1024 * 1024;

struct settings {
    size_t limit   = 0;
    size_t staging = 0;
    size_t mapped  = 0;
    bool   offload = true;
    llama_flash_attn_type fa = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    ggml_type type = GGML_TYPE_F16;
    uint32_t n_seq = 1;
};

static llama_context_ptr make(llama_model * model, const settings & s) {
    llama_context_params params = llama_context_default_params();
    params.n_ctx           = 8192;
    params.n_batch         = 512;
    params.n_ubatch        = 512;
    params.n_seq_max       = s.n_seq;
    params.kv_unified      = false;
    params.offload_kqv     = s.offload;
    params.flash_attn_type = s.fa;
    params.type_k          = s.type;
    params.type_v          = s.type;
    params.kv_device_limit = s.limit;
    params.kv_mapped_limit = s.mapped;
    params.kv_staging_size = s.staging;
    return llama_context_ptr(llama_init_from_model(model, params));
}

static std::vector<float> decode(llama_context * ctx, int n_prompt, llama_pos pos, int n_gen, uint32_t n_seq = 1) {
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    std::vector<float> result;

    llama_batch batch = llama_batch_init(512, 0, 1);
    const auto add = [&](llama_token token, llama_pos p, llama_seq_id seq, bool logits) {
        const int i = batch.n_tokens++;
        batch.token[i]     = token;
        batch.pos[i]       = p;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = seq;
        batch.logits[i]    = logits;
    };
    for (uint32_t s = 0; s < n_seq; s++) {
        for (int i = 0; i < n_prompt; i++) {
            add(5 + (i * 7919 + s * 13) % (n_vocab - 5), pos + i, s, i + 1 == n_prompt);
        }
    }
    CHECK(llama_decode(ctx, batch) == 0);
    pos += n_prompt;

    for (int g = 0; g <= n_gen; g++) {
        std::vector<llama_token> next;
        for (uint32_t s = 0; s < n_seq; s++) {
            const float * logits = llama_get_logits_ith(ctx, g == 0 ? (s + 1) * n_prompt - 1 : s);
            result.insert(result.end(), logits, logits + n_vocab);
            int best = 0;
            for (int i = 1; i < n_vocab; i++) {
                best = logits[i] > logits[best] ? i : best;
            }
            next.push_back(best);
        }
        if (g < n_gen) {
            batch.n_tokens = 0;
            for (uint32_t s = 0; s < n_seq; s++) {
                add(next[s], pos, s, true);
            }
            pos++;
            CHECK(llama_decode(ctx, batch) == 0);
        }
    }
    llama_batch_free(batch);
    return result;
}

struct usage {
    size_t device = 0; // K/V and staging buffer in device memory
    size_t mapped = 0;
};

static usage get_usage(const llama_context * ctx) {
    usage res;
    for (const auto & [buft, mb] : llama_get_memory_breakdown(ctx)) {
        if (strstr(ggml_backend_buft_name(buft), "_Mapped") && !ggml_backend_buft_is_host(buft)) {
            res.mapped += mb.context;
        } else if (!ggml_backend_buft_is_host(buft)) {
            res.device += mb.context;
        }
    }
    return res;
}

static void test_model(ggml_backend_dev_t dev, const char * path);

int main(int argc, char ** argv) {
    CHECK(argc > 2 && std::string(argv[1]) == "-m");

    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !dev; i++) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_dev_get(i));
        auto get_mapped = (ggml_backend_buffer_type_t (*)(ggml_backend_dev_t))
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_mapped_buffer_type");
        dev = get_mapped && get_mapped(ggml_backend_dev_get(i)) ? ggml_backend_dev_get(i) : nullptr;
    }
    if (!dev) {
        printf("SKIP: no device with mapped buffers\n");
        return 0;
    }

    for (int i = 2; i < argc; i++) {
        printf("testing %s\n", argv[i]);
        test_model(dev, argv[i]);
    }
    printf("OK\n");
    return 0;
}

static void test_model(ggml_backend_dev_t dev, const char * path) {
    ggml_backend_dev_t devices[] = { dev, nullptr };
    llama_model_params mparams = llama_model_default_params();
    mparams.devices      = devices;
    mparams.n_gpu_layers = 99;
    llama_model_ptr model(llama_model_load_from_file(path, mparams));
    CHECK(model);
    mparams.no_alloc  = true;
    mparams.load_mode = LLAMA_LOAD_MODE_NONE;
    llama_model_ptr model_no_alloc(llama_model_load_from_file(path, mparams));
    CHECK(model_no_alloc);

    for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        for (uint32_t n_seq : { 1u, 3u }) {
            settings s;
            s.type  = type;
            s.n_seq = n_seq;
            llama_context_ptr ref = make(model.get(), s);
            CHECK(ref);
            const std::vector<float> expected = decode(ref.get(), 150, 0, 24, n_seq);
            const usage all = get_usage(ref.get());
            CHECK(all.device > 0 && all.mapped == 0);

            // the staging buffer is not used, holds every layer, or is too small
            for (size_t staging : { (size_t) 0, all.device, (size_t) 4096 }) {
                for (size_t limit : { std::max(staging, (size_t) 4096), all.device / 2 + staging, all.device + staging }) {
                    s.staging = staging;
                    s.limit   = limit;
                    llama_context_ptr ctx = make(model.get(), s);
                    CHECK(ctx);
                    const usage u = get_usage(ctx.get());
                    const size_t used = u.mapped > 0 ? staging : 0;
                    CHECK(u.device <= s.limit);
                    CHECK(u.device - used + u.mapped == all.device);
                    CHECK(u.device == used || limit > std::max(staging, (size_t) 4096));
                    CHECK((u.mapped == 0) == (limit == all.device + staging));
                    CHECK(decode(ctx.get(), 150, 0, 24, n_seq) == expected);

                    // the sizes are known without allocating, --fit depends on it
                    llama_context_ptr dry = make(model_no_alloc.get(), s);
                    CHECK(dry);
                    CHECK(get_usage(dry.get()).device == u.device && get_usage(dry.get()).mapped == u.mapped);
                }
            }
        }
    }

    const size_t kv_size = get_usage(make(model.get(), {}).get()).device;

    // without flash attention the K/V are read directly and no staging buffer is allocated
    {
        settings s;
        s.fa = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        const std::vector<float> expected = decode(make(model.get(), s).get(), 100, 0, 8);
        s.limit = s.staging = kv_size;
        llama_context_ptr ctx = make(model.get(), s);
        CHECK(ctx);
        CHECK(get_usage(ctx.get()).device == 0);
        CHECK(decode(ctx.get(), 100, 0, 8) == expected);
    }

    // states move between placements
    {
        settings device, split;
        split.limit   = kv_size + kv_size / 2;
        split.staging = kv_size;
        const auto continued = [&](const settings & from, const settings & to) {
            llama_context_ptr a = make(model.get(), from), b = make(model.get(), to);
            CHECK(a && b);
            decode(a.get(), 200, 0, 0);
            std::vector<uint8_t> state(llama_state_seq_get_size(a.get(), 0));
            CHECK(llama_state_seq_get_data(a.get(), state.data(), state.size(), 0) == state.size());
            CHECK(llama_state_seq_set_data(b.get(), state.data(), state.size(), 0) == state.size());
            return decode(b.get(), 20, 200, 8);
        };
        const std::vector<float> expected = continued(device, device);
        CHECK(continued(device, split)  == expected);
        CHECK(continued(split,  device) == expected);
        CHECK(continued(split,  split)  == expected);
    }

    // bad settings and failed allocations are refused, and leave nothing behind
    size_t free_before = 0, free_after = 0, total = 0;
    ggml_backend_dev_memory(dev, &free_before, &total);
    for (int i = 0; i < 16; i++) {
        settings s;
        s.staging = 1 * MiB;
        CHECK(!make(model.get(), s)); // no limit
        s.limit = 1 * MiB - 1;
        CHECK(!make(model.get(), s)); // more than the limit
        s.limit   = 32 * MiB;
        s.offload = false;
        CHECK(!make(model.get(), s)); // K/V are not on the device
        s = {};
        s.limit  = kv_size / 2;
        s.mapped = kv_size / 8;
        CHECK(!make(model.get(), s)); // too much host memory
        s = {};
        s.limit = s.staging = (size_t) 1 << 50;
        CHECK(!make(model.get(), s)); // the staging buffer cannot be allocated
        s.limit = s.staging = 64 * MiB;
        CHECK(make(model.get(), s));  // a valid setting still works
    }
    ggml_backend_dev_memory(dev, &free_after, &total);
    CHECK(free_after + 256 * MiB > free_before);
}
