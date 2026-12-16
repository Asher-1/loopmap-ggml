#include "image_io.hpp"

#include "common.hpp"
#include "loopmap_ggml/capi.h"

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image.h"
#include "stb_image_resize.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace loopmap {

namespace {

// Python round(): round half to even (the legacy MapAnything balanced/max_size
// preprocessing relies on builtins.round / np.round for target shapes).
int round_half_even(double v) {
    const double f = std::floor(v);
    const double diff = v - f;
    if (diff > 0.5) return (int)f + 1;
    if (diff < 0.5) return (int)f;
    return ((int)f % 2 == 0) ? (int)f : (int)f + 1;
}

struct ImageBuf {
    int w = 0, h = 0;
    std::vector<unsigned char> px;  // RGB uint8, row-major
};

bool is_upstream_mode(const std::string& mode) {
    return mode == "strict" || mode == "stretch";
}

// ---- EXIF orientation (JPEG APP1 / PNG eXIf), matching
// loopmap.inference.load_image_sequence -> PIL ImageOps.exif_transpose.

uint16_t read_u16(const unsigned char* p, bool le) {
    return le ? (uint16_t)(p[0] | ((uint16_t)p[1] << 8))
              : (uint16_t)(((uint16_t)p[0] << 8) | p[1]);
}

uint32_t read_u32(const unsigned char* p, bool le) {
    if (le)
        return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
               ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

int tiff_orientation(const unsigned char* t, size_t n) {
    if (n < 8) return 1;
    bool le;
    if (t[0] == 'I' && t[1] == 'I') {
        le = true;
    } else if (t[0] == 'M' && t[1] == 'M') {
        le = false;
    } else {
        return 1;
    }
    if (read_u16(t + 2, le) != 42) return 1;
    const uint32_t ifd = read_u32(t + 4, le);
    if ((size_t)ifd + 2 > n) return 1;
    const uint16_t count = read_u16(t + ifd, le);
    size_t off = (size_t)ifd + 2;
    for (uint16_t i = 0; i < count; i++, off += 12) {
        if (off + 12 > n) break;
        if (read_u16(t + off, le) != 0x0112) continue;
        const uint16_t type = read_u16(t + off + 2, le);
        const uint32_t cnt = read_u32(t + off + 4, le);
        if (cnt < 1) return 1;
        int v = 1;
        if (type == 3) {
            v = read_u16(t + off + 8, le);
        } else if (type == 4) {
            v = (int)read_u32(t + off + 8, le);
        } else {
            return 1;
        }
        return (v >= 1 && v <= 8) ? v : 1;
    }
    return 1;
}

int jpeg_exif_orientation(const unsigned char* d, size_t n) {
    if (n < 4 || d[0] != 0xFF || d[1] != 0xD8) return 1;
    size_t pos = 2;
    while (pos + 4 <= n) {
        if (d[pos] != 0xFF) {
            pos++;
            continue;
        }
        while (pos < n && d[pos] == 0xFF) pos++;  // fill bytes
        if (pos >= n) break;
        const unsigned char marker = d[pos++];
        if (marker == 0xD8 || marker == 0x01 ||
            (marker >= 0xD0 && marker <= 0xD7)) {
            continue;
        }
        if (marker == 0xD9 || marker == 0xDA) break;  // EOI / SOS
        if (pos + 2 > n) break;
        const size_t seg_len =
            ((size_t)d[pos] << 8) | (size_t)d[pos + 1];
        if (seg_len < 2 || pos + seg_len > n) break;
        const unsigned char* seg = d + pos + 2;
        const size_t len = seg_len - 2;
        if (marker == 0xE1 && len >= 6 &&
            memcmp(seg, "Exif\0\0", 6) == 0) {
            const int o = tiff_orientation(seg + 6, len - 6);
            if (o > 1) return o;
        }
        pos += seg_len;
    }
    return 1;
}

int png_exif_orientation(const unsigned char* d, size_t n) {
    static const unsigned char kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (n < 8 || memcmp(d, kSig, 8) != 0) return 1;
    size_t pos = 8;
    while (pos + 12 <= n) {
        const uint32_t len = ((uint32_t)d[pos] << 24) |
                            ((uint32_t)d[pos + 1] << 16) |
                            ((uint32_t)d[pos + 2] << 8) | (uint32_t)d[pos + 3];
        if (pos + 12 + (size_t)len > n) break;
        const unsigned char* type = d + pos + 4;
        const unsigned char* data = d + pos + 8;
        if (memcmp(type, "eXIf", 4) == 0 && len >= 8) {
            const int o = tiff_orientation(data, len);
            if (o > 1) return o;
        }
        if (memcmp(type, "IEND", 4) == 0) break;
        pos += 12 + (size_t)len;
    }
    return 1;
}

int image_exif_orientation(const unsigned char* d, size_t n) {
    int o = jpeg_exif_orientation(d, n);
    if (o == 1) o = png_exif_orientation(d, n);
    return o;
}

// PIL Image.Transpose mapping used by ImageOps.exif_transpose:
//   1 normal, 2 FLIP_LEFT_RIGHT, 3 ROTATE_180, 4 FLIP_TOP_BOTTOM,
//   5 TRANSPOSE, 6 ROTATE_270 (90 CW), 7 TRANSVERSE, 8 ROTATE_90 (90 CCW).
void apply_exif_orientation(ImageBuf& im, int orientation) {
    if (orientation <= 1 || orientation > 8) return;
    if (orientation <= 4) {
        ImageBuf out;
        out.w = im.w;
        out.h = im.h;
        out.px.resize(im.px.size());
        for (int y = 0; y < im.h; y++) {
            for (int x = 0; x < im.w; x++) {
                const int sx =
                    (orientation == 2 || orientation == 3) ? im.w - 1 - x : x;
                const int sy =
                    (orientation == 3 || orientation == 4) ? im.h - 1 - y : y;
                memcpy(&out.px[((size_t)y * im.w + x) * 3],
                       &im.px[((size_t)sy * im.w + sx) * 3], 3);
            }
        }
        im = std::move(out);
        return;
    }
    // Orientations 5..8 swap width/height.
    ImageBuf out;
    out.w = im.h;
    out.h = im.w;
    out.px.resize(im.px.size());
    for (int y = 0; y < out.h; y++) {
        for (int x = 0; x < out.w; x++) {
            int sx = 0, sy = 0;
            switch (orientation) {
                case 5:  // TRANSPOSE
                    sx = y;
                    sy = x;
                    break;
                case 6:  // ROTATE_270 (90 CW)
                    sx = y;
                    sy = im.h - 1 - x;
                    break;
                case 7:  // TRANSVERSE
                    sx = im.w - 1 - y;
                    sy = im.h - 1 - x;
                    break;
                case 8:  // ROTATE_90 (90 CCW)
                    sx = im.w - 1 - y;
                    sy = x;
                    break;
            }
            memcpy(&out.px[((size_t)y * out.w + x) * 3],
                   &im.px[((size_t)sy * im.w + sx) * 3], 3);
        }
    }
    im = std::move(out);
}

// ---- shared resize step ----

void resize_rgb_to(const ImageBuf& im, int target_h, int target_w,
                   std::vector<unsigned char>& out8) {
    out8.resize((size_t)target_w * target_h * 3);
    // Catmull-Rom filter == Keys cubic with a=-0.5, i.e. PIL "BICUBIC"
    // (implementation rounding differs; not bit-identical).
    stbir_resize(im.px.data(), im.w, im.h, 0, out8.data(), target_w, target_h,
                 0, (stbir_pixel_layout)3, STBIR_TYPE_UINT8, STBIR_EDGE_CLAMP,
                 STBIR_FILTER_CATMULLROM);
}

// ---- upstream loopmap.inference.load_images semantics ----

bool upstream_target_hw(int h, int w, int long_side, int patch_size, int& th,
                        int& tw) {
    const double scale = (double)long_side / (double)std::max(h, w);
    auto one = [&](int size) {
        return std::max(
            patch_size,
            (int)std::floor((double)size * scale / patch_size + 0.5) *
                patch_size);
    };
    th = one(h);
    tw = one(w);
    return true;
}

bool aspect_close(double a, double b) {
    // Python math.isclose(a, b, rel_tol=0.01) (abs_tol=0.0).
    return std::abs(a - b) <= 0.01 * std::max(std::abs(a), std::abs(b));
}

bool preprocess_upstream(std::vector<ImageBuf>& ims, int long_side,
                         int patch_size, const std::string& mode,
                         std::vector<float>& out, int& height, int& width) {
    if (ims.empty()) {
        log_error("no input images");
        return false;
    }
    int th = 0, tw = 0;
    upstream_target_hw(ims[0].h, ims[0].w, long_side, patch_size, th, tw);
    const double first_ratio =
        (double)ims[0].w / (double)std::max(ims[0].h, 1);
    out.clear();
    out.resize((size_t)ims.size() * 3 * (size_t)th * (size_t)tw);
    size_t idx = 0;
    for (size_t s = 0; s < ims.size(); s++) {
        const ImageBuf& im = ims[s];
        if (mode == "strict") {
            const double ratio = (double)im.w / (double)std::max(im.h, 1);
            if (!aspect_close(first_ratio, ratio)) {
                log_error("image %zu aspect ratio %.6f differs from the first "
                          "image %.6f by more than 1%% (crop or use "
                          "resize_mode=stretch)",
                          s, ratio, first_ratio);
                return false;
            }
        }
        std::vector<unsigned char> out8;
        resize_rgb_to(im, th, tw, out8);
        for (int c = 0; c < 3; c++) {
            for (int y = 0; y < th; y++) {
                for (int x = 0; x < tw; x++) {
                    out[idx++] =
                        (float)out8[((size_t)y * tw + x) * 3 + c] / 255.0f;
                }
            }
        }
    }
    height = th;
    width = tw;
    return true;
}

// ---- legacy MapAnything/VGGT-style balanced/max_size preprocessing ----

// official _crop_to_supported_aspect_ratio: center-crop extreme aspect
// ratios (height/width) into [0.5, 2.0]
void crop_to_supported_aspect(ImageBuf& im) {
    const double aspect = (double)im.h / (double)std::max(im.w, 1);
    if (aspect < 0.5) {
        const int crop_w =
            std::min(im.w, std::max(1, round_half_even(im.h / 0.5)));
        const int left = std::max((im.w - crop_w) / 2, 0);
        ImageBuf out;
        out.w = crop_w;
        out.h = im.h;
        out.px.resize((size_t)crop_w * im.h * 3);
        for (int y = 0; y < im.h; y++) {
            memcpy(&out.px[(size_t)y * crop_w * 3],
                   &im.px[((size_t)y * im.w + left) * 3], (size_t)crop_w * 3);
        }
        im = std::move(out);
    } else if (aspect > 2.0) {
        const int crop_h =
            std::min(im.h, std::max(1, round_half_even(im.w * 2.0)));
        const int top = std::max((im.h - crop_h) / 2, 0);
        ImageBuf out;
        out.w = im.w;
        out.h = crop_h;
        out.px.resize((size_t)im.w * crop_h * 3);
        memcpy(out.px.data(), &im.px[(size_t)top * im.w * 3],
               (size_t)im.w * crop_h * 3);
        im = std::move(out);
    }
}

bool preprocess_legacy(std::vector<ImageBuf>& ims, int image_resolution,
                       int patch_size, const std::string& mode,
                       std::vector<float>& out, int& height, int& width) {
    out.clear();
    height = width = 0;

    const int token_number = (image_resolution / patch_size) *
                             (image_resolution / patch_size);

    struct Plane {
        int w = 0, h = 0;
        std::vector<float> px;  // (h, w, c) rows in [0,1]
    };
    std::vector<Plane> planes;

    for (ImageBuf& im : ims) {
        crop_to_supported_aspect(im);

        const double ar = (double)im.h / (double)std::max(im.w, 1);
        // official _balanced_target_shape: w_patches = round(sqrt(T/ar)),
        // then h_patches = round(T / w_patches_FLOAT) — the float w (NOT the
        // rounded one) feeds the h division, i.e. h = round(sqrt(T*ar)).
        // Using the rounded w here shifts h by one patch for some aspect
        // ratios (e.g. ar=1.24: official 576 vs 560) and desyncs the two
        // runtimes' preprocessing for mixed-size image sets.
        const double w_patches_f = std::sqrt((double)token_number / ar);
        int target_w = 0, target_h = 0;
        if (mode == "balanced") {
            const int w_patches = std::max(1, round_half_even(w_patches_f));
            const int h_patches = std::max(
                1, round_half_even((double)token_number / w_patches_f));
            target_w = w_patches * patch_size;
            target_h = h_patches * patch_size;
        } else {
            // official _max_size_target_shape + _round_to_patch_multiple:
            // longest side = image_resolution, other side rounded to a
            // patch multiple (max(patch, round(v/patch)*patch))
            auto round_to_patch = [&](double v) {
                return std::max(patch_size,
                                round_half_even(v / patch_size) * patch_size);
            };
            if (ar >= 1.0) {
                target_h = image_resolution;
                target_w = round_to_patch(image_resolution / ar);
            } else {
                target_w = image_resolution;
                target_h = round_to_patch(image_resolution * ar);
            }
        }

        Plane pl;
        pl.w = target_w;
        pl.h = target_h;
        // stbir writes STBIR_TYPE_UINT8 bytes; stage through a byte buffer —
        // writing it straight into the float vector would reinterpret every
        // 4 bytes as one float (garbage/NaN downstream)
        std::vector<unsigned char> out8;
        resize_rgb_to(im, target_h, target_w, out8);
        pl.px.resize((size_t)target_w * target_h * 3);
        for (size_t i = 0; i < pl.px.size(); i++) pl.px[i] = out8[i] / 255.0f;
        planes.push_back(std::move(pl));
    }

    // official _pad_images_to_common_size: white padding (value 1.0),
    // centered (pad_top = (maxh-h)//2 etc.). Output layout must match the
    // graph input ggml ne{W,H,3,S} == (S,3,H,W) C-order: channel before
    // height/width per frame (the previous (h,w,c) layout produced finite
    // but WRONG pixels — the model never saw the real image).
    int max_h = 0, max_w = 0;
    for (const auto& pl : planes) {
        max_h = std::max(max_h, pl.h);
        max_w = std::max(max_w, pl.w);
    }
    for (const auto& pl : planes) {
        const int pad_top = (max_h - pl.h) / 2;
        const int pad_bottom = (max_h - pl.h) - pad_top;
        const int pad_left = (max_w - pl.w) / 2;
        const int pad_right = (max_w - pl.w) - pad_left;
        const auto push_white = [&](int pixels) {
            for (int i = 0; i < pixels; i++) out.push_back(1.0f);
        };
        for (int c = 0; c < 3; c++) {
            push_white(pad_top * max_w);
            for (int y = 0; y < pl.h; y++) {
                push_white(pad_left);
                const float* row = &pl.px[(size_t)y * pl.w * 3];
                for (int x = 0; x < pl.w; x++) {
                    out.push_back(row[(size_t)x * 3 + c]);
                }
                push_white(pad_right);
            }
            push_white(pad_bottom * max_w);
        }
    }
    height = max_h;
    width = max_w;
    // (h, w, c) per image matches (H, W, C) = ggml {W, H, 3, S} rows.
    return true;
}

}  // namespace

// Shared core: input buffers are already RGB8 row-major (EXIF orientation
// applied for the file-path entry point).
static bool preprocess_official(std::vector<ImageBuf>& ims,
                                int image_resolution, int patch_size,
                                const std::string& mode,
                                std::vector<float>& out, int& height,
                                int& width) {
    if (patch_size <= 0 || image_resolution <= 0 ||
        image_resolution % patch_size != 0) {
        log_error("image_resolution (%d) must be positive and divisible by "
                  "patch_size (%d)",
                  image_resolution, patch_size);
        return false;
    }
    if (is_upstream_mode(mode)) {
        return preprocess_upstream(ims, image_resolution, patch_size, mode,
                                   out, height, width);
    }
    if (mode != "balanced" && mode != "max_size") {
        log_error("unknown resize mode: %s "
                  "(strict|stretch|balanced|max_size)",
                  mode.c_str());
        return false;
    }
    return preprocess_legacy(ims, image_resolution, patch_size, mode, out,
                             height, width);
}

// Convert one borrowed view (RGB8/RGBA8/GRAY8/BGR8/BGRA8, arbitrary stride)
// into a packed RGB8 ImageBuf.
static bool view_to_rgb(const loopmap_image_view& v, ImageBuf& im) {
    if (!v.data || v.width <= 0 || v.height <= 0) {
        log_error("image view has no data or non-positive dimensions");
        return false;
    }
    im.w = v.width;
    im.h = v.height;
    im.px.resize((size_t)v.width * v.height * 3);
    const int w = v.width, h = v.height;
    switch (v.format) {
        case LOOPMAP_IMAGE_RGB8:
            for (int y = 0; y < h; y++)
                memcpy(&im.px[(size_t)y * w * 3],
                       v.data + (size_t)y * v.row_stride_bytes,
                       (size_t)w * 3);
            break;
        case LOOPMAP_IMAGE_RGBA8:
            for (int y = 0; y < h; y++) {
                const uint8_t* row =
                    v.data + (size_t)y * v.row_stride_bytes;
                for (int x = 0; x < w; x++) {
                    im.px[((size_t)y * w + x) * 3 + 0] = row[x * 4 + 0];
                    im.px[((size_t)y * w + x) * 3 + 1] = row[x * 4 + 1];
                    im.px[((size_t)y * w + x) * 3 + 2] = row[x * 4 + 2];
                }
            }
            break;
        case LOOPMAP_IMAGE_BGR8:
            for (int y = 0; y < h; y++) {
                const uint8_t* row =
                    v.data + (size_t)y * v.row_stride_bytes;
                for (int x = 0; x < w; x++) {
                    im.px[((size_t)y * w + x) * 3 + 0] = row[x * 3 + 2];
                    im.px[((size_t)y * w + x) * 3 + 1] = row[x * 3 + 1];
                    im.px[((size_t)y * w + x) * 3 + 2] = row[x * 3 + 0];
                }
            }
            break;
        case LOOPMAP_IMAGE_BGRA8:
            for (int y = 0; y < h; y++) {
                const uint8_t* row =
                    v.data + (size_t)y * v.row_stride_bytes;
                for (int x = 0; x < w; x++) {
                    im.px[((size_t)y * w + x) * 3 + 0] = row[x * 4 + 2];
                    im.px[((size_t)y * w + x) * 3 + 1] = row[x * 4 + 1];
                    im.px[((size_t)y * w + x) * 3 + 2] = row[x * 4 + 0];
                }
            }
            break;
        case LOOPMAP_IMAGE_GRAY8:
            for (int y = 0; y < h; y++) {
                const uint8_t* row =
                    v.data + (size_t)y * v.row_stride_bytes;
                for (int x = 0; x < w; x++) {
                    im.px[((size_t)y * w + x) * 3 + 0] = row[x];
                    im.px[((size_t)y * w + x) * 3 + 1] = row[x];
                    im.px[((size_t)y * w + x) * 3 + 2] = row[x];
                }
            }
            break;
        default:
            log_error("unknown image format %d", (int)v.format);
            return false;
    }
    return true;
}

bool load_images_official(const std::vector<std::string>& paths,
                          int image_resolution, int patch_size,
                          std::vector<float>& out, int& height, int& width,
                          const std::string& mode) {
    if (paths.empty()) {
        log_error("no input images");
        return false;
    }
    std::vector<ImageBuf> ims;
    ims.reserve(paths.size());
    for (const auto& path : paths) {
        const std::vector<uint8_t> bytes = read_file_bytes(path);
        if (bytes.empty()) {
            log_error("cannot read image: %s", path.c_str());
            return false;
        }
        int w = 0, h = 0, c = 0;
        unsigned char* data = stbi_load_from_memory(
            bytes.data(), (int)bytes.size(), &w, &h, &c, 3);
        if (!data) {
            log_error("stbi_load failed: %s", path.c_str());
            return false;
        }
        ImageBuf im;
        im.w = w;
        im.h = h;
        im.px.assign(data, data + (size_t)w * h * 3);
        stbi_image_free(data);
        if (is_upstream_mode(mode)) {
            apply_exif_orientation(
                im, image_exif_orientation(bytes.data(), bytes.size()));
        }
        ims.push_back(std::move(im));
    }
    return preprocess_official(ims, image_resolution, patch_size, mode, out,
                               height, width);
}

bool load_images_official_views(const loopmap_image_view* views, int n,
                                int image_resolution, int patch_size,
                                std::vector<float>& out, int& height,
                                int& width, const std::string& mode) {
    if (!views || n <= 0) {
        log_error("no input image views");
        return false;
    }
    std::vector<ImageBuf> ims;
    ims.reserve((size_t)n);
    for (int i = 0; i < n; i++) {
        ImageBuf im;
        if (!view_to_rgb(views[i], im)) return false;
        ims.push_back(std::move(im));
    }
    return preprocess_official(ims, image_resolution, patch_size, mode, out,
                               height, width);
}

}  // namespace loopmap
