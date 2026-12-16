// Host-side camera and point decode, in IEEE float32.
//
// Mirrors loopmap.utils.camera (pixel_rays / quat_to_mat / encoding_to_camera
// / closed_form_inverse_se3) and loopmap.inference.decode_cameras_and_points.
// The physical-quantity decoding runs in float32 on the host, exactly like
// the python path (autocast disabled there).
#pragma once

#include <vector>

namespace loopmap {

// pose_enc: {S, 9} = translation(3) + quaternion(4, xyzw) + FoV(2:
// vertical, horizontal). depth: {S, H, W} z-depth.
//
// Writes
//   camera_to_world {S, 4, 4} row-major, RELATIVE TO VIEW 0 (so view 0 is the
//       identity), OpenCV axes (+X right, +Y down, +Z forward)
//   intrinsics {S, 3, 3} row-major, zero skew, principal point (W/2, H/2)
//   points {S, H, W, 3} world points in the same frame as the cameras
//
// Returns false (after logging) when the inputs cannot decode to valid
// geometry: non-finite values, a zero quaternion, a FoV outside (0, pi), or
// non-finite / non-positive depth. The python path raises in the same cases.
bool decode_cameras_and_points(const std::vector<float>& pose_enc, int S, int H,
                               int W, const std::vector<float>& depth,
                               std::vector<float>& camera_to_world,
                               std::vector<float>& intrinsics,
                               std::vector<float>& points);

// The pose half only (camera_to_world + intrinsics), for the passes that keep
// no dense taps and therefore have no depth to unproject.
bool decode_cameras_only(const std::vector<float>& pose_enc, int S, int H,
                         int W, std::vector<float>& camera_to_world,
                         std::vector<float>& intrinsics);

}  // namespace loopmap
