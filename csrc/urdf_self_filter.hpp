// Thin pybind11 adapter over robot_hal::geometry::UrdfKinematics plus scan blind-zone
// compaction and lossless multi-LiDAR merging.
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <robot_hal/geometry/urdf_self_filter.hpp>

#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace urdf_fk {

using robot_hal::geometry::LinkEnvelope;
using robot_hal::geometry::Mat3;
using robot_hal::geometry::OrientedBox;
using robot_hal::geometry::Transform3;
using robot_hal::geometry::UrdfKinematics;
using robot_hal::geometry::Vec3;
using robot_hal::geometry::build_sensor_obbs;
using robot_hal::geometry::mat_mul;
using robot_hal::geometry::mat_transpose;
using robot_hal::geometry::tf_point;

inline Transform3 parse_se3_array(
    const pybind11::array_t<double, pybind11::array::c_style | pybind11::array::forcecast>& mat,
    const char* label) {
  if (mat.ndim() != 2 || mat.shape(0) != 4 || mat.shape(1) != 4)
    throw std::invalid_argument(std::string(label) + " must be a 4x4 matrix");
  auto m = mat.unchecked<2>();
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j)
      if (!std::isfinite(m(i, j)))
        throw std::invalid_argument(std::string(label) + " contains non-finite elements");
  if (std::abs(m(3, 0)) > 1e-5 || std::abs(m(3, 1)) > 1e-5 || std::abs(m(3, 2)) > 1e-5 ||
      std::abs(m(3, 3) - 1.0) > 1e-5)
    throw std::invalid_argument(std::string(label) + " has invalid homogeneous bottom row");
  Transform3 out;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) out.R[i][j] = m(i, j);
    out.t[i] = m(i, 3);
  }
  const Mat3 gram = mat_mul(mat_transpose(out.R), out.R);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      if (std::abs(gram[i][j] - (i == j ? 1.0 : 0.0)) > 1e-4)
        throw std::invalid_argument(std::string(label) + " rotation is not orthogonal");
  const double det = out.R[0][0] * (out.R[1][1] * out.R[2][2] - out.R[1][2] * out.R[2][1]) -
                     out.R[0][1] * (out.R[1][0] * out.R[2][2] - out.R[1][2] * out.R[2][0]) +
                     out.R[0][2] * (out.R[1][0] * out.R[2][1] - out.R[1][1] * out.R[2][0]);
  if (std::abs(det - 1.0) > 1e-4)
    throw std::invalid_argument(std::string(label) + " rotation determinant != 1");
  return out;
}

class UrdfSelfFilterKinematics {
 public:
  UrdfSelfFilterKinematics(
      const std::string& urdf_path_str, const std::string& package_path_str,
      double link_padding_m = 0.04,
      const std::vector<std::tuple<std::string, Vec3, Vec3>>& extra_envelopes = {})
      : link_padding_m_(validate_padding(link_padding_m)),
        model_(urdf_path_str, package_path_str, to_envelopes(extra_envelopes),
               UrdfKinematics::Options{{}, /*require_nonempty_bounds=*/true,
                                       /*validate_kinematic_chains=*/true}) {}

  const std::string& base_link() const { return model_.base_link(); }
  std::size_t bound_count() const { return model_.bound_count(); }
  const std::set<std::string>& required_joints() const { return model_.required_joints(); }

  std::vector<std::string> missing_joints(
      const std::map<std::string, double>& joint_positions) const {
    return model_.missing_joints(joint_positions);
  }

  pybind11::tuple filter_points(
      pybind11::array_t<float, 0> points,
      const pybind11::array_t<double, pybind11::array::c_style | pybind11::array::forcecast>&
          base_from_lidar_mat,
      const std::map<std::string, double>& joint_positions) const {
    if (points.ndim() != 2 || points.shape(1) < 3)
      throw std::invalid_argument("points must have shape (N, >=3)");
    const Transform3 base_from_lidar = parse_se3_array(base_from_lidar_mat, "base_from_lidar");
    const auto eval = model_.evaluate_boxes(joint_positions, /*fill_missing_with_zero=*/false);
    if (!eval.complete) return pybind11::make_tuple(points, std::int64_t(0), eval.missing_joints);

    auto p = points.unchecked<2>();
    if (p.shape(0) == 0) return pybind11::make_tuple(points, std::int64_t(0), eval.missing_joints);

    std::vector<pybind11::ssize_t> kept;
    {
      pybind11::gil_scoped_release release;
      const auto boxes = build_sensor_obbs(eval.boxes, base_from_lidar, link_padding_m_);
      kept.reserve(static_cast<std::size_t>(p.shape(0)));
      for (pybind11::ssize_t i = 0; i < p.shape(0); ++i) {
        const Vec3 pt{p(i, 0), p(i, 1), p(i, 2)};
        bool inside = false;
        for (const auto& box : boxes) {
          if (box.contains(pt)) {
            inside = true;
            break;
          }
        }
        if (!inside) kept.push_back(i);
      }
    }
    const std::int64_t removed = p.shape(0) - static_cast<std::int64_t>(kept.size());
    if (removed == 0) return pybind11::make_tuple(points, std::int64_t(0), eval.missing_joints);
    pybind11::array_t<float> result({static_cast<pybind11::ssize_t>(kept.size()), p.shape(1)});
    auto out = result.mutable_unchecked<2>();
    {
      pybind11::gil_scoped_release release;
      for (std::size_t r = 0; r < kept.size(); ++r)
        for (pybind11::ssize_t c = 0; c < p.shape(1); ++c)
          out(static_cast<pybind11::ssize_t>(r), c) = p(kept[r], c);
    }
    return pybind11::make_tuple(result, removed, eval.missing_joints);
  }

 private:
  static double validate_padding(double pad) {
    if (!std::isfinite(pad) || pad < 0.0)
      throw std::invalid_argument("invalid URDF self-filter link_padding_m");
    return pad;
  }

  static std::vector<LinkEnvelope> to_envelopes(
      const std::vector<std::tuple<std::string, Vec3, Vec3>>& raw) {
    std::vector<LinkEnvelope> out;
    out.reserve(raw.size());
    for (const auto& [link, center_m, half_m] : raw)
      out.push_back(LinkEnvelope{link, center_m, half_m});
    return out;
  }

  double link_padding_m_ = 0.04;
  UrdfKinematics model_;
};

// Prepare one scan into FAST-LIO2's 8-column float32 layout [x, y, z, intensity, rel_ms, ox, oy,
// oz], transforming points and sensor origin by target_from_sensor and shifting timestamps by
// (scan_begin_ns - union_begin_ns) * 1e-6 ms. Drops points within blind_m of the sensor itself.
inline pybind11::tuple prepare_scan_points(
    pybind11::array_t<float, 0> xyz, pybind11::array_t<float, 0> intensity,
    pybind11::array_t<std::int64_t, 0> offsets_ns, double blind_m, std::int64_t time_shift_ns,
    const pybind11::array_t<double, pybind11::array::c_style | pybind11::array::forcecast>&
        target_from_sensor_mat) {
  if (xyz.ndim() != 2 || xyz.shape(1) != 3 || intensity.ndim() != 1 || offsets_ns.ndim() != 1 ||
      intensity.shape(0) != xyz.shape(0) || offsets_ns.shape(0) != xyz.shape(0) ||
      !std::isfinite(blind_m) || blind_m < 0.0)
    throw std::invalid_argument("invalid scan preparation arguments");
  const Transform3 T = parse_se3_array(target_from_sensor_mat, "target_from_sensor");
  const double blind_sq = blind_m * blind_m;
  auto p = xyz.unchecked<2>();
  auto inten = intensity.unchecked<1>();
  auto stamp = offsets_ns.unchecked<1>();
  std::vector<pybind11::ssize_t> kept;
  {
    pybind11::gil_scoped_release release;
    kept.reserve(static_cast<std::size_t>(p.shape(0)));
    for (pybind11::ssize_t i = 0; i < p.shape(0); ++i) {
      const double x = p(i, 0), y = p(i, 1), z = p(i, 2);
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || !std::isfinite(inten(i)) ||
          stamp(i) < 0 || stamp(i) + time_shift_ns < 0)
        throw std::invalid_argument("invalid scan point fields or negative shifted offset");
      if (x * x + y * y + z * z > blind_sq) kept.push_back(i);
    }
  }
  pybind11::array_t<float> result(
      {static_cast<pybind11::ssize_t>(kept.size()), pybind11::ssize_t(8)});
  auto out = result.mutable_unchecked<2>();
  {
    pybind11::gil_scoped_release release;
    const float ox = static_cast<float>(T.t[0]);
    const float oy = static_cast<float>(T.t[1]);
    const float oz = static_cast<float>(T.t[2]);
    for (std::size_t r = 0; r < kept.size(); ++r) {
      const pybind11::ssize_t i = kept[r];
      const Vec3 tp = tf_point(T, {p(i, 0), p(i, 1), p(i, 2)});
      const auto row = static_cast<pybind11::ssize_t>(r);
      out(row, 0) = static_cast<float>(tp[0]);
      out(row, 1) = static_cast<float>(tp[1]);
      out(row, 2) = static_cast<float>(tp[2]);
      out(row, 3) = inten(i);
      out(row, 4) = static_cast<float>(static_cast<double>(stamp(i) + time_shift_ns) * 1e-6);
      out(row, 5) = ox;
      out(row, 6) = oy;
      out(row, 7) = oz;
    }
  }
  const std::int64_t dropped = p.shape(0) - static_cast<std::int64_t>(kept.size());
  return pybind11::make_tuple(result, dropped);
}

}  // namespace urdf_fk
