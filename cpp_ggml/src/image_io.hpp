// Image loading for loopmap.
//
// PARITY NOTE: the bit-exact input path is the raw f32 --bin feed produced by
// the official Python loader (PIL bicubic). stb's Catmull-Rom resampler is
// close to but not identical to PIL's BICUBIC; use --bin / loopmap_run_frames
// for bit-exact parity.
#pragma once

#include "loopmap_ggml/capi.h"

#include <string>
#include <vector>

namespace loopmap {

// C++ port of loopmap.inference.load_image_sequence / load_images.
//   strict (default): upstream semantics — EXIF orientation transpose (JPEG
//     APP1 / PNG eXIf), target grid from the first oriented image with
//     long_side = image_resolution (round-half-up patch multiples), reject
//     mixed source aspect ratios differing by more than 1%, resize every frame
//     to that grid; no crop, no padding.
//   stretch: same target-grid rules, mixed aspect ratios allowed (upstream
//     resize_policy="stretch").
//   balanced / max_size: legacy MapAnything/VGGT-style preprocessing kept for
//     explicit opt-in:
//     balanced: extreme aspect ratios center-cropped into [0.5, 2.0],
//       patch-multiple target shape around (image_resolution/patch_size)^2
//       tokens; mixed sizes white-padded to a common size.
//     max_size: longest side = image_resolution, other side rounded to a
//       patch multiple; mixed sizes white-padded to a common size.
// Resize filter is stb Catmull-Rom (PIL BICUBIC equivalent up to rounding);
// returns (S, 3, H, W) floats in [0, 1] plus H, W.
bool load_images_official(const std::vector<std::string>& paths,
                          int image_resolution, int patch_size,
                          std::vector<float>& out, int& height, int& width,
                          const std::string& mode = "strict");

// In-memory variant with the same preprocessing: views are borrowed for the
// duration of the call; RGB8/RGBA8/GRAY8/BGR8/BGRA8 are converted to RGB
// internally and row_stride_bytes is honored. Feeds the host-application
// (ACloudViewer AICore) integration path.
bool load_images_official_views(const loopmap_image_view* views, int n,
                                int image_resolution, int patch_size,
                                std::vector<float>& out, int& height,
                                int& width, const std::string& mode);

}  // namespace loopmap
