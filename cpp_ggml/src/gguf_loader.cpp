#include "gguf_loader.hpp"

#include "gguf.h"

#include <cstring>

namespace loopmap {

namespace {

int get_i32(const gguf_context* g, const char* key, int def) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0) return def;
    switch (gguf_get_kv_type(g, id)) {
        case GGUF_TYPE_UINT32: return (int)gguf_get_val_u32(g, id);
        case GGUF_TYPE_INT32:  return gguf_get_val_i32(g, id);
        case GGUF_TYPE_UINT64: return (int)gguf_get_val_u64(g, id);
        case GGUF_TYPE_INT64:  return (int)gguf_get_val_i64(g, id);
        default: return def;
    }
}

// Reads an INT32/UINT32 array key; false when the key is absent or not an
// int array. An explicitly empty array is accepted (LoopMap allows no
// register-attention blocks).
bool get_i32_array(const gguf_context* g, const char* key,
                   std::vector<int>& out) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY) return false;
    const gguf_type at = gguf_get_arr_type(g, id);
    if (at != GGUF_TYPE_INT32 && at != GGUF_TYPE_UINT32) return false;
    const size_t n = gguf_get_arr_n(g, id);
    out.clear();
    if (n == 0) return true;
    const void* p = gguf_get_arr_data(g, id);
    if (p == nullptr) return false;
    out.resize(n);
    if (at == GGUF_TYPE_INT32) {
        const int32_t* v = (const int32_t*)p;
        for (size_t i = 0; i < n; i++) out[i] = v[i];
        return true;
    }
    const uint32_t* v = (const uint32_t*)p;
    for (size_t i = 0; i < n; i++) out[i] = (int)v[i];
    return true;
}

std::string get_str(const gguf_context* g, const char* key, const char* def) {
    const int64_t id = gguf_find_key(g, key);
    return id >= 0 ? std::string(gguf_get_val_str(g, id)) : std::string(def);
}

// Every structural constant the builder needs is REQUIRED. A missing key is
// a converter bug or a foreign GGUF; inheriting a default would build a
// silently wrong graph (wrong tap set / register count / head count).
bool parse_meta(const gguf_context* g, LoopMapMeta& m) {
    m.architecture = get_str(g, "general.architecture", "");
    if (m.architecture != "loopmap") {
        log_error("unsupported architecture '%s' (expected 'loopmap')",
                  m.architecture.c_str());
        return false;
    }
    m.name = get_str(g, "general.name", "loopmap");
    m.dtype = get_str(g, "loopmap.dtype", "?");

    struct Req {
        const char* key;
        int* dst;
        int min_value;
    };
    const Req required[] = {
        {"loopmap.patch_size", &m.patch_size, 1},
        {"loopmap.embed_dim", &m.embed_dim, 1},
        {"loopmap.depth", &m.depth, 1},
        {"loopmap.aa_depth", &m.aa_depth, 1},
        {"loopmap.num_heads", &m.num_heads, 1},
        {"loopmap.bb_num_heads", &m.bb_num_heads, 1},
        {"loopmap.cam_num_heads", &m.cam_num_heads, 1},
        {"loopmap.num_register_tokens", &m.num_register_tokens, 0},
        {"loopmap.trunk_depth", &m.trunk_depth, 0},
        {"loopmap.dpt_features", &m.dpt_features, 4},
    };
    for (const Req& r : required) {
        if (gguf_find_key(g, r.key) < 0) {
            log_error("missing required GGUF key %s", r.key);
            return false;
        }
        *r.dst = get_i32(g, r.key, 0);
        if (*r.dst < r.min_value) {
            log_error("invalid GGUF value %s = %d (min %d)", r.key, *r.dst,
                      r.min_value);
            return false;
        }
    }
    if (m.embed_dim % m.num_heads != 0) {
        log_error("embed_dim %d is not a multiple of num_heads %d", m.embed_dim,
                  m.num_heads);
        return false;
    }
    if (m.embed_dim % m.bb_num_heads != 0 ||
        (2 * m.embed_dim) % m.cam_num_heads != 0) {
        log_error("embed_dim %d is not divisible by the encoder head count %d "
                  "or 2*embed_dim by the camera head count %d", m.embed_dim,
                  m.bb_num_heads, m.cam_num_heads);
        return false;
    }
    m.image_resolution = get_i32(g, "loopmap.image_resolution", 512);

    std::vector<int> taps;
    if (!get_i32_array(g, "loopmap.cached_layer_idx", taps) || taps.size() != 4) {
        log_error("loopmap.cached_layer_idx must be an array of 4 indices");
        return false;
    }
    for (int i = 0; i < 4; i++) {
        if (taps[i] < 0 || taps[i] >= m.aa_depth) {
            log_error("cached_layer_idx[%d] = %d outside [0, %d)", i, taps[i],
                      m.aa_depth);
            return false;
        }
        if (i > 0 && taps[i] <= taps[i - 1]) {
            log_error("cached_layer_idx must be strictly increasing");
            return false;
        }
        m.cached_layer_idx[i] = taps[i];
    }
    if (m.cached_layer_idx[3] != m.aa_depth - 1) {
        log_error("the final aggregator layer (%d) must be cached (got %d)",
                  m.aa_depth - 1, m.cached_layer_idx[3]);
        return false;
    }

    std::vector<int> reg;
    if (!get_i32_array(g, "loopmap.register_attn_block_idx", reg)) {
        log_error("loopmap.register_attn_block_idx must be an int array");
        return false;
    }
    for (int idx : reg) {
        if (idx < 0 || idx >= m.aa_depth) {
            log_error("register_attn_block_idx %d outside [0, %d)", idx,
                      m.aa_depth);
            return false;
        }
    }
    m.register_attn_block_idx = reg;

    if (int64_t id = gguf_find_key(g, "loopmap.img_mean"); id >= 0) {
        const size_t n = gguf_get_arr_n(g, id);
        const float* p = (const float*)gguf_get_arr_data(g, id);
        for (int i = 0; i < 3 && (size_t)i < n; i++) m.img_mean[i] = p[i];
    }
    if (int64_t id = gguf_find_key(g, "loopmap.img_std"); id >= 0) {
        const size_t n = gguf_get_arr_n(g, id);
        const float* p = (const float*)gguf_get_arr_data(g, id);
        for (int i = 0; i < 3 && (size_t)i < n; i++) m.img_std[i] = p[i];
    }
    return true;
}

}  // namespace

std::unique_ptr<GGUFModel> load_gguf(const std::string& path) {
    ggml_context* weight_ctx = nullptr;
    gguf_init_params ip{};
    ip.no_alloc = false;  // map tensor data directly
    ip.ctx = &weight_ctx;

    gguf_context* g = gguf_init_from_file(path.c_str(), ip);
    if (!g) {
        log_error("failed to open GGUF: %s", path.c_str());
        return nullptr;
    }

    auto model = std::make_unique<GGUFModel>();
    if (!parse_meta(g, model->meta)) {
        log_error("failed to parse GGUF metadata: %s", path.c_str());
        gguf_free(g);
        ggml_free(weight_ctx);
        return nullptr;
    }

    const int64_t n_tensors = gguf_get_n_tensors(g);
    for (int64_t t = 0; t < n_tensors; t++) {
        const char* name = gguf_get_tensor_name(g, t);
        ggml_tensor* cur = ggml_get_tensor(weight_ctx, name);
        if (!cur) {
            log_error("tensor %s missing from ggml context", name);
            gguf_free(g);
            ggml_free(weight_ctx);
            return nullptr;
        }
        HostTensor ht;
        ht.name = name;
        ht.type = cur->type;
        for (int d = 0; d < 4; d++) ht.ne[d] = cur->ne[d];
        ht.data.resize(ggml_nbytes(cur));
        memcpy(ht.data.data(), cur->data, ggml_nbytes(cur));
        model->tensors[name] = std::move(ht);
    }

    const LoopMapMeta& m = model->meta;
    log_info("loaded %s: %lld tensors, dtype=%s", path.c_str(),
             (long long)n_tensors, m.dtype.c_str());
    log_info("  arch=%s patch=%d dim=%d heads={enc %d, agg %d, cam %d} "
             "enc_depth=%d agg_depth=%d nreg=%d trunk=%d",
             m.architecture.c_str(), m.patch_size, m.embed_dim, m.bb_num_heads,
             m.num_heads, m.cam_num_heads, m.depth, m.aa_depth,
             m.num_register_tokens, m.trunk_depth);
    log_info("  mean={%.3f,%.3f,%.3f} std={%.3f,%.3f,%.3f} taps={%d,%d,%d,%d} "
             "reg_blocks=%zu",
             m.img_mean[0], m.img_mean[1], m.img_mean[2], m.img_std[0],
             m.img_std[1], m.img_std[2], m.cached_layer_idx[0],
             m.cached_layer_idx[1], m.cached_layer_idx[2], m.cached_layer_idx[3],
             m.register_attn_block_idx.size());

    gguf_free(g);
    ggml_free(weight_ctx);
    return model;
}

}  // namespace loopmap
