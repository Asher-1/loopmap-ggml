// GGUF loader for LoopMap weights + metadata.
// Loads every tensor onto the host (mmapped by gguf), exposes the scalar /
// array metadata that drives the graph, and hands the tensors to the model.
//
// Only ONE architecture exists here (general.architecture == "loopmap"), so
// the key space is a single `loopmap.*` namespace. Structural constants that
// the builder depends on are HARD-REQUIRED: a GGUF that misses one fails the
// load instead of inheriting a default that would silently build the wrong
// graph (e.g. a different register count or tap set).
#pragma once

#include "common.hpp"

#include <memory>
#include <vector>

namespace loopmap {

struct LoopMapMeta {
    std::string name = "loopmap";
    std::string dtype = "?";
    // GGUF general.architecture, normalized to the builder-registry key.
    std::string architecture = "loopmap";

    int patch_size = 16;
    int embed_dim = 1024;
    int depth = 24;      // image-encoder blocks (DINOv3 ViT-L)
    int aa_depth = 24;   // aggregator frame / inter-frame block pairs
    int num_heads = 16;  // AGGREGATOR heads
    // The DINOv3 encoder hardcodes 16 heads and the camera-head trunk hardcodes
    // 16 heads over 2*embed_dim channels; the aggregator takes the
    // checkpoint's `num_heads`. They are separate keys because they only
    // coincide on the released checkpoint.
    int bb_num_heads = 16;
    int cam_num_heads = 16;
    int num_register_tokens = 16;
    int trunk_depth = 4; // camera-head trunk blocks
    int dpt_features = 256;
    // Nominal long side the checkpoint was trained at; the CLI uses it as the
    // default preprocessing size (0 = keep the request).
    int image_resolution = 512;

    // Exactly four taps, shallowest to deepest (the dense head's contract).
    int cached_layer_idx[4] = {4, 11, 17, 23};
    // Variable length: the inter-frame blocks that attend over the camera and
    // register tokens only (5 for the released checkpoint, 1 for the tiny
    // test model).
    std::vector<int> register_attn_block_idx = {2, 6, 9, 14, 20};

    float img_mean[3] = {0.485f, 0.456f, 0.406f};
    float img_std[3] = {0.229f, 0.224f, 0.225f};
};

struct GGUFModel {
    LoopMapMeta meta;
    std::map<std::string, HostTensor> tensors;

    const HostTensor* tensor(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

// Loads the whole GGUF (tensors staged on host). Returns nullptr on failure.
std::unique_ptr<GGUFModel> load_gguf(const std::string& path);

}  // namespace loopmap
