// Fused single-pass height-binned + polar-sector 2D ray occupancy update.
// Performs angular ray grouping, height-binned hit/miss score accumulation,
// per-sector nearest-obstacle planar ray clearing, and dirty-column cell refresh
// entirely in GIL-free C++ with O(rays) work per observation (zero full-map scans).
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace polar_grid {

namespace py = pybind11;
using I = std::int64_t;
using Floats = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Scores = py::array_t<std::int8_t, py::array::c_style>;
using GridValues = py::array_t<std::int16_t, py::array::c_style>;
using Footprint = std::optional<std::array<double, 2>>;

constexpr double kPi = 3.14159265358979323846;
constexpr int kElevationBinDeg = 2;

inline I floor_index(double x) {
  constexpr double bound = 9.0e18;
  if (!std::isfinite(x) || x <= -bound || x >= bound)
    throw std::invalid_argument("ray coordinate exceeds supported integer range");
  return static_cast<I>(std::floor(x));
}

inline I grid_coordinate(double value) {
  const I result = floor_index(value);
  if (result < -1000000000LL || result > 1000000000LL)
    throw std::invalid_argument("grid coordinate exceeds supported range");
  return result;
}

inline I floor_div(I a, I b) {
  const I q = a / b;
  return q - ((a % b) < 0);
}

inline double free_until_fraction(double distance, double max_range, double margin) {
  if (distance > max_range || margin <= 0.0)
    return 1.0;
  return 1.0 - margin / distance;
}

// Cluster deskewed ray origins into distinct sensor heads within one scan
// (e.g. front vs back LiDAR > 0.35 m apart, while deskewed motion of one sensor
// over 0.1 s is contiguous and < 0.20 m) without grid-boundary splitting artifacts.
inline int assign_sensor_cluster(std::vector<std::array<double, 3>>& centroids, double ox,
                                 double oy, double oz) {
  constexpr double kClusterRadiusSq = 0.25 * 0.25;
  for (std::size_t idx = 0; idx < centroids.size(); ++idx) {
    const double dx = ox - centroids[idx][0];
    const double dy = oy - centroids[idx][1];
    const double dz = oz - centroids[idx][2];
    if (dx * dx + dy * dy + dz * dz <= kClusterRadiusSq)
      return static_cast<int>(idx);
  }
  centroids.push_back({ox, oy, oz});
  return static_cast<int>(centroids.size() - 1);
}

using RayGroup = std::array<I, 3>; // (sensor_id, azimuth_deg_0_359, elevation_bin)
struct RayGroupHash {
  std::size_t operator()(const RayGroup& k) const {
    std::size_t h = 0;
    for (I x : k)
      h ^= std::hash<I>{}(x) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
};

struct HeightBeam {
  I row0, col0, row1, col1;
  double z0, z1;
  double free_until;
};

struct PolarBeam {
  double ox, oy, ex, ey, planar;
  I sector_key;
};

inline void polar_grid_update(Floats rays, Scores scores, GridValues values, Scores planar_counts,
                              double origin_x, double origin_y, double resolution,
                              double min_height, double max_height, double height_resolution,
                              double max_range, I max_rays, double free_radius, Footprint previous,
                              Footprint current, I planar_min_observations, double planar_max_range,
                              I polar_bins, double polar_closest_margin, double free_end_margin,
                              int score_hit, int score_miss, int score_min, int score_max,
                              int score_occupied) {
  if (score_hit < 1 || score_hit > 127 || score_miss < 1 || score_miss > 127 || score_min < -128 ||
      score_min > -1 || score_occupied < 1 || score_occupied > score_max || score_max > 127)
    throw std::invalid_argument("invalid grid score rules");
  if (rays.ndim() != 2 || rays.shape(1) != 6 || scores.ndim() != 3 || values.ndim() != 2 ||
      planar_counts.ndim() != 2 || scores.shape(0) != values.shape(0) ||
      scores.shape(1) != values.shape(1) || planar_counts.shape(0) != values.shape(0) ||
      planar_counts.shape(1) != values.shape(1) || scores.shape(2) <= 0 || !scores.writeable() ||
      !values.writeable() || !planar_counts.writeable())
    throw std::invalid_argument("invalid polar_grid_update buffers");
  for (double v : {origin_x, origin_y, resolution, min_height, max_height, height_resolution,
                   max_range, free_radius, planar_max_range, polar_closest_margin, free_end_margin})
    if (!std::isfinite(v))
      throw std::invalid_argument("non-finite grid configuration");
  if (resolution <= 0.0 || height_resolution <= 0.0 || max_height < min_height ||
      max_range <= 0.0 || max_rays < 1 || planar_max_range <= 0.0 || planar_min_observations < 1 ||
      planar_min_observations > 127 || polar_bins < 8 || polar_bins > 3600 ||
      polar_closest_margin < 0.0 || free_end_margin < 0.0 || free_end_margin > 1.0)
    throw std::invalid_argument("invalid polar_grid_update parameters");

  const I height = scores.shape(0), width = scores.shape(1), depth = scores.shape(2);
  if (width > std::numeric_limits<I>::max() / height / depth)
    throw std::invalid_argument("grid dimensions exceed supported range");

  auto r = rays.unchecked<2>();
  auto* score = scores.mutable_data();
  auto* value = values.mutable_data();
  auto* pcount = planar_counts.mutable_data();
  py::gil_scoped_release release;

  const I columns = height * width;
  const I total_layers = columns * depth;
  auto row_of = [&](double y) { return grid_coordinate((y - origin_y) / resolution); };
  auto col_of = [&](double x) { return grid_coordinate((x - origin_x) / resolution); };

  const I radius = std::max<I>(1, grid_coordinate(std::ceil(free_radius / resolution)));
  auto footprint_cell = [&](const Footprint& xy) -> std::array<I, 2> {
    return xy ? std::array<I, 2>{row_of((*xy)[1]), col_of((*xy)[0])} : std::array<I, 2>{0, 0};
  };
  const auto prev_fp = footprint_cell(previous), cur_fp = footprint_cell(current);

  std::vector<std::array<double, 3>> sensor_centroids;
  std::unordered_map<RayGroup, std::pair<py::ssize_t, double>, RayGroupHash> nearest_3d;
  nearest_3d.reserve(static_cast<std::size_t>(std::min<py::ssize_t>(r.shape(0), 16384)));

  std::vector<I> hits;
  hits.reserve(static_cast<std::size_t>(r.shape(0)));
  std::vector<PolarBeam> polar_beams;
  polar_beams.reserve(static_cast<std::size_t>(r.shape(0)));
  std::unordered_map<I, double> sector_nearest;
  sector_nearest.reserve(512);

  for (py::ssize_t i = 0; i < r.shape(0); ++i) {
    const double ox = r(i, 0), oy = r(i, 1), oz = r(i, 2);
    const double ex = r(i, 3), ey = r(i, 4), ez = r(i, 5);
    if (!std::isfinite(ox) || !std::isfinite(oy) || !std::isfinite(oz) || !std::isfinite(ex) ||
        !std::isfinite(ey) || !std::isfinite(ez))
      throw std::invalid_argument("non-finite ray coordinates");
    const double dx = ex - ox, dy = ey - oy, dz = ez - oz;
    const double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (!(dist > 1e-6))
      continue;

    const int sensor_id = assign_sensor_cluster(sensor_centroids, ox, oy, oz);
    const double planar = std::hypot(dx, dy);
    const I az =
        ((static_cast<I>(std::floor((std::atan2(dy, dx) + kPi) * 180.0 / kPi)) % 360) + 360) % 360;
    const I el =
        static_cast<I>(std::floor((std::atan2(dz, planar) * 180.0 / kPi) / kElevationBinDeg));
    const RayGroup gkey{sensor_id, az, el};
    auto ins = nearest_3d.emplace(gkey, std::make_pair(i, dist));
    if (!ins.second && dist < ins.first->second.second)
      ins.first->second = {i, dist};

    if (dist <= max_range && ez >= min_height && ez <= max_height) {
      const I row = row_of(ey), col = col_of(ex);
      const I layer = std::min(floor_index((ez - min_height) / height_resolution), depth - 1);
      if (row >= 0 && row < height && col >= 0 && col < width)
        hits.push_back((row * width + col) * depth + layer);

      if (oz >= min_height && oz <= max_height && planar > 1e-6) {
        const double bearing = std::atan2(dy, dx);
        I bin = static_cast<I>(
            std::floor((bearing + kPi) / (2.0 * kPi) * static_cast<double>(polar_bins)));
        bin = ((bin % polar_bins) + polar_bins) % polar_bins;
        const I skey = static_cast<I>(sensor_id) * polar_bins + bin;
        polar_beams.push_back({ox, oy, ex, ey, planar, skey});
        auto sins = sector_nearest.emplace(skey, planar);
        if (!sins.second && planar < sins.first->second)
          sins.first->second = planar;
      }
    }
  }

  std::vector<std::pair<RayGroup, std::pair<py::ssize_t, double>>> ordered(nearest_3d.begin(),
                                                                           nearest_3d.end());
  std::sort(ordered.begin(), ordered.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  const I selected = std::min<I>(max_rays, static_cast<I>(ordered.size()));
  std::vector<HeightBeam> height_beams;
  height_beams.reserve(static_cast<std::size_t>(selected));
  const double spacing = selected > 1 ? double(ordered.size() - 1) / double(selected - 1) : 0.0;
  for (I k = 0; k < selected; ++k) {
    const I idx = (k == selected - 1 && selected > 1) ? static_cast<I>(ordered.size() - 1)
                                                      : static_cast<I>(k * spacing);
    const py::ssize_t i = ordered[static_cast<std::size_t>(idx)].second.first;
    const double dist = ordered[static_cast<std::size_t>(idx)].second.second;
    const double scale = std::min(1.0, max_range / dist);
    const double x = r(i, 0) + (r(i, 3) - r(i, 0)) * scale;
    const double y = r(i, 1) + (r(i, 4) - r(i, 1)) * scale;
    const double z = r(i, 2) + (r(i, 5) - r(i, 2)) * scale;
    height_beams.push_back({row_of(r(i, 1)), col_of(r(i, 0)), row_of(y), col_of(x), r(i, 2), z,
                            free_until_fraction(dist, max_range, free_end_margin)});
  }

  std::vector<std::uint64_t> seen_layer(static_cast<std::size_t>(total_layers / 64 + 1), 0);
  std::vector<std::uint64_t> dirty_bits(static_cast<std::size_t>(columns / 64 + 1), 0);
  std::vector<std::uint64_t> hit_cols(static_cast<std::size_t>(columns / 64 + 1), 0);
  std::vector<I> dirty;
  dirty.reserve(4096);

  auto mark_bit = [](std::vector<std::uint64_t>& bits, I key) -> bool {
    const auto mask = std::uint64_t(1) << (key % 64);
    auto& word = bits[static_cast<std::size_t>(key / 64)];
    if (word & mask)
      return false;
    word |= mask;
    return true;
  };
  auto test_bit = [](const std::vector<std::uint64_t>& bits, I key) -> bool {
    return (bits[static_cast<std::size_t>(key / 64)] >> (key % 64)) & 1ULL;
  };
  auto touch = [&](I col) {
    if (mark_bit(dirty_bits, col))
      dirty.push_back(col);
  };
  auto has_positive_layer = [&](I col) -> bool {
    const I base = col * depth;
    for (I l = 0; l < depth; ++l)
      if (score[base + l] > 0)
        return true;
    return false;
  };

  // 1. Apply 3D hits first (hits win over free traversal in the same observation
  // and immediately reset planar visibility counts for that column).
  for (I key : hits) {
    if (mark_bit(seen_layer, key)) {
      score[key] = static_cast<std::int8_t>(std::min<int>(score[key] + score_hit, score_max));
      const I col = key / depth;
      mark_bit(hit_cols, col);
      pcount[col] = 0;
      touch(col);
    }
  }

  // 2. Apply 3D height-binned miss traversal.
  for (const auto& beam : height_beams) {
    const I dr = beam.row1 - beam.row0, dc = beam.col1 - beam.col0;
    const I steps = std::max(std::abs(dr), std::abs(dc));
    for (I k = 1; k < steps; ++k) {
      if (double(k) / double(steps) >= beam.free_until)
        break;
      const I row = beam.row0 + floor_div(k * dr + steps / 2, steps);
      const I col = beam.col0 + floor_div(k * dc + steps / 2, steps);
      const double alt = beam.z0 + (double(k) / double(steps)) * (beam.z1 - beam.z0);
      if (alt < min_height || alt > max_height || row < 0 || row >= height || col < 0 ||
          col >= width)
        continue;
      const I layer = std::min(floor_index((alt - min_height) / height_resolution), depth - 1);
      const I key = (row * width + col) * depth + layer;
      if (mark_bit(seen_layer, key)) {
        score[key] = static_cast<std::int8_t>(std::max<int>(score[key] - score_miss, score_min));
        touch(key / depth);
      }
    }
  }

  // 3. Apply polar-sector planar visibility clearing (bounded to traversed rays only).
  std::vector<std::uint64_t> planar_seen(static_cast<std::size_t>(columns / 64 + 1), 0);
  std::unordered_map<I, bool> blocked_cache;
  blocked_cache.reserve(4096);
  auto is_blocked = [&](I col) -> bool {
    const auto it = blocked_cache.find(col);
    if (it != blocked_cache.end())
      return it->second;
    const bool blk = test_bit(hit_cols, col) || has_positive_layer(col);
    blocked_cache.emplace(col, blk);
    return blk;
  };

  std::unordered_set<std::uint64_t> seen_segments;
  seen_segments.reserve(polar_beams.size());
  for (const auto& beam : polar_beams) {
    const double limit = sector_nearest.at(beam.sector_key);
    double ex = beam.ex, ey = beam.ey;
    if (beam.planar > limit + polar_closest_margin) {
      const double ratio = limit / beam.planar;
      ex = beam.ox + (beam.ex - beam.ox) * ratio;
      ey = beam.oy + (beam.ey - beam.oy) * ratio;
    }
    const double pdist = std::hypot(ex - beam.ox, ey - beam.oy);
    const double scale = std::min(1.0, planar_max_range / pdist);
    ex = beam.ox + (ex - beam.ox) * scale;
    ey = beam.oy + (ey - beam.oy) * scale;
    const I row0 = row_of(beam.oy), col0 = col_of(beam.ox), row1 = row_of(ey), col1 = col_of(ex);
    const std::uint64_t seg_hash =
        ((static_cast<std::uint64_t>(static_cast<std::uint16_t>(row0)) << 48) |
         (static_cast<std::uint64_t>(static_cast<std::uint16_t>(col0)) << 32) |
         (static_cast<std::uint64_t>(static_cast<std::uint16_t>(row1)) << 16) |
         static_cast<std::uint64_t>(static_cast<std::uint16_t>(col1)));
    if (row0 >= 0 && row0 < 65536 && col0 >= 0 && col0 < 65536 && row1 >= 0 && row1 < 65536 &&
        col1 >= 0 && col1 < 65536 && !seen_segments.insert(seg_hash).second)
      continue;
    const I dr = row1 - row0, dc = col1 - col0;
    const I steps = std::max(std::abs(dr), std::abs(dc));
    for (I k = 1; k < steps; ++k) {
      const I row = row0 + floor_div(k * dr + steps / 2, steps);
      const I col = col0 + floor_div(k * dc + steps / 2, steps);
      if (row < 0 || row >= height || col < 0 || col >= width)
        continue;
      const I column = row * width + col;
      if (is_blocked(column))
        break;
      if (mark_bit(planar_seen, column)) {
        pcount[column] =
            static_cast<std::int8_t>(std::min<I>(pcount[column] + 1, planar_min_observations));
        touch(column);
      }
    }
  }

  // 4. Refresh previous temporary footprint patch and all dirty columns in O(|dirty|).
  if (previous) {
    for (I row = std::max<I>(0, prev_fp[0] - radius);
         row < std::min(height, prev_fp[0] + radius + 1); ++row)
      for (I col = std::max<I>(0, prev_fp[1] - radius);
           col < std::min(width, prev_fp[1] + radius + 1); ++col)
        touch(row * width + col);
  }

  for (I column : dirty) {
    bool occupied = false, all_negative = true, any_positive = false;
    const I base = column * depth;
    for (I layer = 0; layer < depth; ++layer) {
      const int ev = score[base + layer];
      occupied = occupied || ev >= score_occupied;
      all_negative = all_negative && ev < 0;
      any_positive = any_positive || ev > 0;
    }
    if (any_positive)
      pcount[column] = 0;
    const bool free = !any_positive && (all_negative || pcount[column] >= planar_min_observations);
    value[column] = occupied ? 100 : (free ? 0 : -1);
  }

  // 5. Paint current temporary footprint free-disk prior over remaining unknown cells.
  if (current) {
    for (I row = std::max<I>(0, cur_fp[0] - radius); row < std::min(height, cur_fp[0] + radius + 1);
         ++row) {
      for (I col = std::max<I>(0, cur_fp[1] - radius);
           col < std::min(width, cur_fp[1] + radius + 1); ++col) {
        if ((row - cur_fp[0]) * (row - cur_fp[0]) + (col - cur_fp[1]) * (col - cur_fp[1]) >
            radius * radius)
          continue;
        const I column = row * width + col;
        if (value[column] != -1)
          continue;
        if (!test_bit(hit_cols, column) && !has_positive_layer(column))
          value[column] = 0;
      }
    }
  }
}

} // namespace polar_grid
