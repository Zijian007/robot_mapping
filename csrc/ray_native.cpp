// GIL-free C++17 native kernels for robot_mapping:
// 1. VoxelStore: persistent 3D surface voxel map with isotropic 3D Amanatides-Woo DDA
//    chord-length clearing, 26-neighbor hit protection, and per-voxel measured surface mean.
// 2. polar_grid_update: single-pass height-binned + polar-sector 2D ray occupancy update.
// 3. UrdfSelfFilterKinematics & prepare_scan_points: zero-dependency URDF FK + tight OBB
//    self-filter and lossless multi-LiDAR scan preparation.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "polar_grid.hpp"
#include "urdf_self_filter.hpp"

namespace py = pybind11;
using I = std::int64_t;
using Key = std::array<I, 3>;
using Floats = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Ints = py::array_t<I, py::array::c_style | py::array::forcecast>;

struct KeyHash {
  std::size_t operator()(const Key& k) const {
    std::size_t h = 0;
    for (I x : k)
      h ^= std::hash<I>{}(x) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
};
using KeySet = std::unordered_set<Key, KeyHash>;

namespace {

using polar_grid::assign_sensor_cluster;
using polar_grid::floor_index;
using polar_grid::kPi;
using polar_grid::RayGroup;
using polar_grid::RayGroupHash;

py::array_t<I> key_array(const std::vector<Key>& keys) {
  py::array_t<I> result({static_cast<py::ssize_t>(keys.size()), py::ssize_t(3)});
  auto out = result.mutable_unchecked<2>();
  for (std::size_t i = 0; i < keys.size(); ++i)
    for (int j = 0; j < 3; ++j)
      out(static_cast<py::ssize_t>(i), j) = keys[i][j];
  return result;
}

// Traverse one ray segment [t_start, t_end] (in meters along unit direction dir from origin)
// through the 3D voxel lattice of side `resolution` using exact Amanatides-Woo DDA.
// Any occupied voxel in `cells` crossed with chord length >= min_chord_m is added to `visited`.
void traverse_voxel_dda(const std::array<double, 3>& origin, const std::array<double, 3>& dir,
                        double t_start, double t_end, double resolution, double inv_res,
                        double min_chord_m, const KeySet& cells, KeySet& visited) {
  if (!(t_end > t_start))
    return;
  std::array<double, 3> start_pt{
      origin[0] + dir[0] * t_start,
      origin[1] + dir[1] * t_start,
      origin[2] + dir[2] * t_start,
  };
  Key cur{
      floor_index(start_pt[0] * inv_res),
      floor_index(start_pt[1] * inv_res),
      floor_index(start_pt[2] * inv_res),
  };
  std::array<I, 3> step{};
  std::array<double, 3> t_max{};
  std::array<double, 3> t_delta{};
  constexpr double kInf = std::numeric_limits<double>::infinity();

  for (int axis = 0; axis < 3; ++axis) {
    if (std::abs(dir[axis]) <= 1e-12) {
      step[axis] = 0;
      t_max[axis] = kInf;
      t_delta[axis] = kInf;
    } else if (dir[axis] > 0.0) {
      step[axis] = 1;
      const double next_boundary = static_cast<double>(cur[axis] + 1) * resolution;
      t_max[axis] = t_start + std::max(0.0, (next_boundary - start_pt[axis]) / dir[axis]);
      t_delta[axis] = resolution / dir[axis];
    } else {
      step[axis] = -1;
      const double next_boundary = static_cast<double>(cur[axis]) * resolution;
      t_max[axis] = t_start + std::max(0.0, (next_boundary - start_pt[axis]) / dir[axis]);
      t_delta[axis] = -resolution / dir[axis];
    }
  }

  double t_enter = t_start;
  constexpr I kMaxSteps = 1000000;
  for (I iter = 0; iter < kMaxSteps && t_enter < t_end; ++iter) {
    int advance_axis = 0;
    if (t_max[1] < t_max[0])
      advance_axis = 1;
    if (t_max[2] < t_max[advance_axis])
      advance_axis = 2;

    const double t_exit = std::min(t_end, t_max[advance_axis]);
    if (t_exit - t_enter >= min_chord_m && cells.count(cur))
      visited.insert(cur);

    t_enter = t_max[advance_axis];
    if (!(t_enter < t_end))
      break;
    t_max[advance_axis] += t_delta[advance_axis];
    cur[advance_axis] += step[advance_axis];
  }
}

} // namespace

struct VoxelStore {
  const double resolution, inv;
  const bool clearing;
  const I clear_observations;
  const double max_ray_range_m;
  const I max_rays;
  KeySet cells;
  std::unordered_map<Key, I, KeyHash> misses;
  std::unordered_map<Key, std::array<double, 4>, KeyHash> sums;
  I removed = 0;
  std::mutex mutex;

  explicit VoxelStore(double value, bool enable_clearing = true, I min_clear_obs = 3,
                      double ray_range_m = 30.0, I ray_budget = 2048)
      : resolution(value), inv(1.0 / value), clearing(enable_clearing),
        clear_observations(min_clear_obs), max_ray_range_m(ray_range_m), max_rays(ray_budget) {
    if (!std::isfinite(value) || value <= 0.0 || !std::isfinite(inv))
      throw std::invalid_argument("voxel resolution_m must be finite and positive");
    if (min_clear_obs < 2)
      throw std::invalid_argument("3D clearing requires clear_observations >= 2");
    if (!std::isfinite(ray_range_m) || ray_range_m <= 0.0 || ray_budget < 1)
      throw std::invalid_argument("3D ray range and ray budget must be positive");
  }

  py::array_t<float> centers(const std::vector<Key>& keys) const {
    py::array_t<float> result({static_cast<py::ssize_t>(keys.size()), py::ssize_t(3)});
    auto out = result.mutable_unchecked<2>();
    py::gil_scoped_release release;
    for (std::size_t i = 0; i < keys.size(); ++i)
      for (int j = 0; j < 3; ++j)
        out(static_cast<py::ssize_t>(i), j) =
            static_cast<float>((static_cast<double>(keys[i][j]) + 0.5) * resolution);
    return result;
  }

  py::array_t<float> add_points(Floats points) {
    if (points.ndim() != 2 || points.shape(1) < 3)
      throw std::invalid_argument("points must be (N, >=3)");
    auto data = points.unchecked<2>();
    std::vector<Key> keys, added;
    {
      py::gil_scoped_release release;
      keys.reserve(static_cast<std::size_t>(data.shape(0)));
      for (py::ssize_t i = 0; i < data.shape(0); ++i)
        keys.push_back({floor_index(data(i, 0) * inv), floor_index(data(i, 1) * inv),
                        floor_index(data(i, 2) * inv)});
      std::lock_guard<std::mutex> lock(mutex);
      for (std::size_t i = 0; i < keys.size(); ++i) {
        const auto& key = keys[i];
        if (cells.insert(key).second)
          added.push_back(key);
        misses.erase(key);
        auto& sum = sums[key];
        const auto row = static_cast<py::ssize_t>(i);
        sum[0] += data(row, 0);
        sum[1] += data(row, 1);
        sum[2] += data(row, 2);
        sum[3] += 1.0;
      }
    }
    return centers(added);
  }

  std::vector<Key> snapshot() {
    py::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(mutex);
    return {cells.begin(), cells.end()};
  }

  py::array_t<I> keys() {
    return key_array(snapshot());
  }

  py::array_t<float> points_array() {
    return centers(snapshot());
  }

  py::array_t<float> surface_points_array() {
    std::vector<std::array<double, 3>> points;
    {
      py::gil_scoped_release release;
      std::lock_guard<std::mutex> lock(mutex);
      points.reserve(cells.size());
      for (const auto& key : cells) {
        const auto found = sums.find(key);
        if (found != sums.end() && found->second[3] > 0.0) {
          const auto& sum = found->second;
          points.push_back({sum[0] / sum[3], sum[1] / sum[3], sum[2] / sum[3]});
        } else {
          points.push_back({(static_cast<double>(key[0]) + 0.5) * resolution,
                            (static_cast<double>(key[1]) + 0.5) * resolution,
                            (static_cast<double>(key[2]) + 0.5) * resolution});
        }
      }
    }
    py::array_t<float> result({static_cast<py::ssize_t>(points.size()), py::ssize_t(3)});
    auto out = result.mutable_unchecked<2>();
    for (std::size_t i = 0; i < points.size(); ++i)
      for (int j = 0; j < 3; ++j)
        out(static_cast<py::ssize_t>(i), j) = static_cast<float>(points[i][j]);
    return result;
  }

  std::size_t size() {
    py::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(mutex);
    return cells.size();
  }

  I removed_voxels() {
    py::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(mutex);
    return removed;
  }

  void ingest_rays(Floats rays) {
    if (rays.ndim() != 2 || rays.shape(1) != 6)
      throw std::invalid_argument("3D rays must be finite (N, 6)");
    auto r = rays.unchecked<2>();
    for (py::ssize_t i = 0; i < r.shape(0); ++i)
      for (py::ssize_t c = 0; c < 6; ++c)
        if (!std::isfinite(r(i, c)))
          throw std::invalid_argument("3D rays must be finite (N, 6)");
    if (!clearing || r.shape(0) == 0)
      return;

    py::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(mutex);
    if (cells.empty())
      return;

    // 1. Group rays by (sensor cluster, 1-deg azimuth, 1-deg elevation) and collect all hit voxels.
    std::vector<std::array<double, 3>> sensor_centroids;
    std::unordered_map<RayGroup, std::pair<py::ssize_t, double>, RayGroupHash> nearest;
    nearest.reserve(static_cast<std::size_t>(std::min<py::ssize_t>(r.shape(0), 16384)));
    KeySet hits;
    hits.reserve(static_cast<std::size_t>(r.shape(0)));

    for (py::ssize_t i = 0; i < r.shape(0); ++i) {
      const double ox = r(i, 0), oy = r(i, 1), oz = r(i, 2);
      const double ex = r(i, 3), ey = r(i, 4), ez = r(i, 5);
      if (!std::isfinite(ox) || !std::isfinite(oy) || !std::isfinite(oz) || !std::isfinite(ex) ||
          !std::isfinite(ey) || !std::isfinite(ez))
        throw std::invalid_argument("non-finite 3D ray coordinates");
      const double dx = ex - ox, dy = ey - oy, dz = ez - oz;
      const double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
      if (!(dist > 1e-6))
        continue;

      hits.insert({floor_index(ex * inv), floor_index(ey * inv), floor_index(ez * inv)});

      const int sensor_id = assign_sensor_cluster(sensor_centroids, ox, oy, oz);
      const I az = static_cast<I>(std::floor(std::atan2(dy, dx) * 180.0 / kPi));
      const I el = static_cast<I>(std::floor(std::atan2(dz, std::hypot(dx, dy)) * 180.0 / kPi));
      auto ins = nearest.emplace(RayGroup{sensor_id, az, el}, std::make_pair(i, dist));
      if (!ins.second && dist < ins.first->second.second)
        ins.first->second = {i, dist};
    }
    if (nearest.empty())
      return;

    auto is_protected = [&](const Key& key) {
      for (I dx = -1; dx <= 1; ++dx)
        for (I dy = -1; dy <= 1; ++dy)
          for (I dz = -1; dz <= 1; ++dz)
            if (hits.count({key[0] + dx, key[1] + dy, key[2] + dz}))
              return true;
      return false;
    };

    // Reset miss counts on any voxel within the 26-neighborhood of a current return.
    for (auto it = misses.begin(); it != misses.end();) {
      if (is_protected(it->first))
        it = misses.erase(it);
      else
        ++it;
    }

    // 2. Uniformly bound the grouped ray subset to max_rays and run exact 3D DDA traversal.
    std::vector<std::pair<RayGroup, std::pair<py::ssize_t, double>>> ordered(nearest.begin(),
                                                                             nearest.end());
    std::sort(ordered.begin(), ordered.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    const I selected = std::min<I>(max_rays, static_cast<I>(ordered.size()));
    const double spacing = selected > 1 ? double(ordered.size() - 1) / double(selected - 1) : 0.0;
    const double min_chord_m = 0.5 * resolution;

    KeySet visited;
    for (I k = 0; k < selected; ++k) {
      const I idx = (k == selected - 1 && selected > 1) ? static_cast<I>(ordered.size() - 1)
                                                        : static_cast<I>(k * spacing);
      const py::ssize_t i = ordered[static_cast<std::size_t>(idx)].second.first;
      const double len = ordered[static_cast<std::size_t>(idx)].second.second;
      const double t_end = std::min(len - 2.0 * resolution, max_ray_range_m);
      if (!(t_end > resolution))
        continue;
      const double inv_len = 1.0 / len;
      const std::array<double, 3> origin{r(i, 0), r(i, 1), r(i, 2)};
      const std::array<double, 3> dir{
          (r(i, 3) - r(i, 0)) * inv_len,
          (r(i, 4) - r(i, 1)) * inv_len,
          (r(i, 5) - r(i, 2)) * inv_len,
      };
      traverse_voxel_dda(origin, dir, resolution, t_end, resolution, inv, min_chord_m, cells,
                         visited);
    }

    // 3. Increment miss counters once per observation for unprotected crossed voxels.
    for (const auto& key : visited) {
      if (is_protected(key))
        continue;
      auto& count = misses[key];
      if (++count >= clear_observations) {
        cells.erase(key);
        misses.erase(key);
        sums.erase(key);
        ++removed;
      }
    }
  }
};

PYBIND11_MODULE(_ray_native, m) {
  m.doc() =
      "Mandatory C++17 ray occupancy, 3D DDA voxel store, and URDF FK OBB self-filter kernels";
  m.attr("API_VERSION") = 11;

  py::class_<VoxelStore>(m, "VoxelStore")
      .def(py::init<double, bool, I, double, I>(), py::arg("resolution_m") = 0.15,
           py::arg("clearing") = true, py::arg("clear_observations") = 3,
           py::arg("max_ray_range_m") = 30.0, py::arg("max_rays") = 2048)
      .def("__len__", &VoxelStore::size)
      .def_readonly("resolution_m", &VoxelStore::resolution)
      .def_readonly("clearing", &VoxelStore::clearing)
      .def_readonly("clear_observations", &VoxelStore::clear_observations)
      .def_readonly("max_ray_range_m", &VoxelStore::max_ray_range_m)
      .def_readonly("max_rays", &VoxelStore::max_rays)
      .def("add_points", &VoxelStore::add_points)
      .def("points_array", &VoxelStore::points_array)
      .def("surface_points_array", &VoxelStore::surface_points_array)
      .def("keys", &VoxelStore::keys)
      .def_property_readonly("size", &VoxelStore::size)
      .def_property_readonly("removed_voxels", &VoxelStore::removed_voxels)
      .def("ingest_rays", &VoxelStore::ingest_rays, py::arg("rays"));

  py::class_<urdf_fk::UrdfSelfFilterKinematics>(m, "UrdfSelfFilterKinematics")
      .def(py::init<const std::string&, const std::string&, double,
                    const std::vector<std::tuple<std::string, urdf_fk::Vec3, urdf_fk::Vec3>>&>(),
           py::arg("urdf_path"), py::arg("package_path"), py::arg("link_padding_m") = 0.04,
           py::arg("extra_envelopes") =
               std::vector<std::tuple<std::string, urdf_fk::Vec3, urdf_fk::Vec3>>{})
      .def_property_readonly("base_link", &urdf_fk::UrdfSelfFilterKinematics::base_link)
      .def_property_readonly("bound_count", &urdf_fk::UrdfSelfFilterKinematics::bound_count)
      .def_property_readonly("required_joints", &urdf_fk::UrdfSelfFilterKinematics::required_joints)
      .def("missing_joints", &urdf_fk::UrdfSelfFilterKinematics::missing_joints)
      .def("filter_points", &urdf_fk::UrdfSelfFilterKinematics::filter_points, py::arg("points"),
           py::arg("base_from_lidar"), py::arg("joint_positions"));

  m.def("prepare_scan_points", &urdf_fk::prepare_scan_points, py::arg("xyz").noconvert(),
        py::arg("intensity").noconvert(), py::arg("offsets_ns").noconvert(), py::arg("blind_m"),
        py::arg("time_shift_ns"), py::arg("target_from_sensor"));

  m.def("polar_grid_update", &polar_grid::polar_grid_update, py::arg("rays"),
        py::arg("scores").noconvert(), py::arg("values").noconvert(),
        py::arg("planar_counts").noconvert(), py::arg("origin_x"), py::arg("origin_y"),
        py::arg("resolution_m"), py::arg("min_height_m"), py::arg("max_height_m"),
        py::arg("height_resolution_m"), py::arg("max_range_m"), py::arg("max_rays"),
        py::arg("free_radius_m"), py::arg("previous"), py::arg("current"),
        py::arg("planar_min_observations"), py::arg("planar_max_range_m"), py::arg("polar_bins"),
        py::arg("polar_closest_margin_m"), py::arg("free_end_margin_m"), py::arg("score_hit"),
        py::arg("score_miss"), py::arg("score_min"), py::arg("score_max"),
        py::arg("score_occupied"));
}
