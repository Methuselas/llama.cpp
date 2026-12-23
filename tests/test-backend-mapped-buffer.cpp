// Device-mapped host buffers must behave like device memory: copies, clears and graph ops give the same values.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

typedef ggml_backend_buffer_type_t (*get_mapped_t)(ggml_backend_dev_t);

static const int NE0 = 256;
static const int NE1 = 64;

static std::vector<float> get(const ggml_tensor * t) {
    std::vector<float> data(ggml_nelements(t));
    ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
    return data;
}

static void test_device(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft_mapped) {
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    CHECK(backend != nullptr);
    CHECK(ggml_backend_supports_buft(backend, buft_mapped));
    CHECK(!ggml_backend_buft_is_host(buft_mapped));

    // another device of the same backend must not accept the buffer
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); i++) {
        ggml_backend_dev_t other = ggml_backend_reg_dev_get(reg, i);
        CHECK(other == dev || !ggml_backend_dev_supports_buft(other, buft_mapped));
    }

    ggml_init_params params = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };

    ggml_context_ptr ctx_mapped(ggml_init(params));
    ggml_tensor * a = ggml_new_tensor_2d(ctx_mapped.get(), GGML_TYPE_F32, NE0, NE1);
    ggml_tensor * b = ggml_new_tensor_2d(ctx_mapped.get(), GGML_TYPE_F32, NE0, NE1);
    ggml_tensor * q = ggml_new_tensor_2d(ctx_mapped.get(), GGML_TYPE_F16, NE0, NE1);
    ggml_backend_buffer_ptr buf_mapped(ggml_backend_alloc_ctx_tensors_from_buft(ctx_mapped.get(), buft_mapped));
    CHECK(buf_mapped);

    ggml_context_ptr ctx_dev(ggml_init(params));
    ggml_tensor * d = ggml_new_tensor_2d(ctx_dev.get(), GGML_TYPE_F32, NE0, NE1);
    ggml_tensor * rows = ggml_new_tensor_2d(ctx_dev.get(), GGML_TYPE_F32, NE0, 4);
    ggml_tensor * idxs = ggml_new_tensor_1d(ctx_dev.get(), GGML_TYPE_I32, 4);
    ggml_backend_buffer_ptr buf_dev(ggml_backend_alloc_ctx_tensors(ctx_dev.get(), backend));
    CHECK(buf_dev);

    // clear, set and get
    ggml_backend_buffer_clear(buf_mapped.get(), 0);
    for (float x : get(a)) {
        CHECK(x == 0.0f);
    }

    std::vector<float> va(NE0 * NE1);
    std::vector<float> vrows(NE0 * 4);
    for (size_t i = 0; i < va.size(); i++) {
        va[i] = (float) (i % 1000);
    }
    for (size_t i = 0; i < vrows.size(); i++) {
        vrows[i] = -(float) (i % 100) - 1.0f;
    }
    const std::vector<int32_t> vidxs = { 1, 7, 33, 63 };

    ggml_backend_tensor_set(a, va.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(rows, vrows.data(), 0, ggml_nbytes(rows));
    ggml_backend_tensor_set(idxs, vidxs.data(), 0, ggml_nbytes(idxs));
    CHECK(get(a) == va);

    // buffer copies in both directions
    ggml_backend_tensor_copy(a, d);
    CHECK(get(d) == va);
    ggml_backend_tensor_copy(d, b);
    CHECK(get(b) == va);

    // asynchronous copies on the backend stream
    std::vector<float> vb(va.rbegin(), va.rend());
    std::vector<float> read_back(va.size());
    ggml_backend_tensor_set_async(backend, b, vb.data(), 0, ggml_nbytes(b));
    ggml_backend_tensor_get_async(backend, b, read_back.data(), 0, ggml_nbytes(b));
    ggml_backend_synchronize(backend);
    CHECK(read_back == vb);

    // graph ops: copy, write rows into mapped memory, read rows from it
    ggml_context_ptr ctx_graph(ggml_init(params));
    ggml_cgraph * graph = ggml_new_graph(ctx_graph.get());
    ggml_tensor * cpy   = ggml_cpy(ctx_graph.get(), a, b);
    ggml_tensor * set   = ggml_set_rows(ctx_graph.get(), cpy, rows, idxs);
    ggml_tensor * cast  = ggml_cpy(ctx_graph.get(), set, q);
    ggml_tensor * out   = ggml_get_rows(ctx_graph.get(), cast, idxs);
    ggml_build_forward_expand(graph, out);

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    CHECK(ggml_gallocr_alloc_graph(galloc, graph));
    CHECK(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
    // ordered after the graph without a synchronization in between
    ggml_backend_tensor_get_async(backend, b, read_back.data(), 0, ggml_nbytes(b));
    ggml_backend_synchronize(backend);

    std::vector<float> expected = va;
    for (size_t r = 0; r < vidxs.size(); r++) {
        for (int i = 0; i < NE0; i++) {
            expected[vidxs[r] * NE0 + i] = vrows[r * NE0 + i];
        }
    }
    CHECK(read_back == expected);
    CHECK(get(b) == expected);
    CHECK(get(out) == vrows);

    ggml_gallocr_free(galloc);
    buf_dev.reset();
    buf_mapped.reset();
    ggml_backend_free(backend);
}

int main() {
    ggml_backend_load_all();

    int tested = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        auto get_mapped = (get_mapped_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_mapped_buffer_type");
        if (!get_mapped) {
            continue;
        }
        printf("testing %s\n", ggml_backend_dev_name(dev));
        test_device(dev, get_mapped(dev));
        tested++;
    }

    printf("%s\n", tested ? "OK" : "SKIP: no device with mapped buffers");
    return 0;
}
