// Zero-dependency URDF collision forward kinematics (tight oriented bounding boxes,
// matching robot_navigation::UrdfSelfFilterKinematics) plus scan blind-zone compaction
// and lossless multi-LiDAR merging.
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace urdf_fk {

using Vec3 = std::array<double, 3>;
using Mat3 = std::array<std::array<double, 3>, 3>;

struct Transform3 {
  Mat3 R{{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
  Vec3 t{0.0, 0.0, 0.0};

  static Transform3 identity() {
    return {};
  }
};

inline Vec3 vec_add(const Vec3& a, const Vec3& b) {
  return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}
inline Vec3 vec_sub(const Vec3& a, const Vec3& b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
inline Vec3 vec_scale(const Vec3& a, double s) {
  return {a[0] * s, a[1] * s, a[2] * s};
}
inline double vec_dot(const Vec3& a, const Vec3& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
inline double vec_norm2(const Vec3& a) {
  return vec_dot(a, a);
}
inline bool vec_finite(const Vec3& a) {
  return std::isfinite(a[0]) && std::isfinite(a[1]) && std::isfinite(a[2]);
}

inline Vec3 mat_mul_vec(const Mat3& R, const Vec3& v) {
  return {
      R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2],
      R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2],
      R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2],
  };
}

inline Mat3 mat_mul(const Mat3& A, const Mat3& B) {
  Mat3 C{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
  return C;
}

inline Mat3 mat_transpose(const Mat3& A) {
  Mat3 T{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      T[i][j] = A[j][i];
  return T;
}

inline Vec3 tf_point(const Transform3& T, const Vec3& p) {
  return vec_add(mat_mul_vec(T.R, p), T.t);
}

inline Transform3 tf_compose(const Transform3& A, const Transform3& B) {
  return {mat_mul(A.R, B.R), vec_add(mat_mul_vec(A.R, B.t), A.t)};
}

inline Transform3 tf_inverse(const Transform3& T) {
  const Mat3 Rt = mat_transpose(T.R);
  const Vec3 nt = mat_mul_vec(Rt, T.t);
  return {Rt, {-nt[0], -nt[1], -nt[2]}};
}

inline Mat3 axis_angle_rot(const Vec3& unit_axis, double angle) {
  const double c = std::cos(angle);
  const double s = std::sin(angle);
  const double t = 1.0 - c;
  const double x = unit_axis[0], y = unit_axis[1], z = unit_axis[2];
  return {{
      {t * x * x + c, t * x * y - s * z, t * x * z + s * y},
      {t * x * y + s * z, t * y * y + c, t * y * z - s * x},
      {t * x * z - s * y, t * y * z + s * x, t * z * z + c},
  }};
}

inline Mat3 rpy_rot(const Vec3& rpy) {
  const double cr = std::cos(rpy[0]), sr = std::sin(rpy[0]);
  const double cp = std::cos(rpy[1]), sp = std::sin(rpy[1]);
  const double cy = std::cos(rpy[2]), sy = std::sin(rpy[2]);
  return {{
      {cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr},
      {sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr},
      {-sp, cp * sr, cp * cr},
  }};
}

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
    for (int j = 0; j < 3; ++j)
      out.R[i][j] = m(i, j);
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

struct XmlNode {
  std::string tag;
  std::map<std::string, std::string> attrs;
  std::vector<XmlNode> children;

  const std::string* attr(const std::string& key) const {
    const auto it = attrs.find(key);
    return it == attrs.end() ? nullptr : &it->second;
  }
  const XmlNode* child(const std::string& name) const {
    for (const auto& c : children)
      if (c.tag == name)
        return &c;
    return nullptr;
  }
};

inline std::string decode_xml_entities(std::string_view raw) {
  std::string out;
  out.reserve(raw.size());
  for (std::size_t i = 0; i < raw.size(); ++i) {
    if (raw[i] == '&') {
      const auto semi = raw.find(';', i + 1);
      if (semi != std::string_view::npos) {
        const auto ent = raw.substr(i + 1, semi - i - 1);
        if (ent == "quot") {
          out.push_back('"');
          i = semi;
          continue;
        }
        if (ent == "apos") {
          out.push_back('\'');
          i = semi;
          continue;
        }
        if (ent == "amp") {
          out.push_back('&');
          i = semi;
          continue;
        }
        if (ent == "lt") {
          out.push_back('<');
          i = semi;
          continue;
        }
        if (ent == "gt") {
          out.push_back('>');
          i = semi;
          continue;
        }
      }
    }
    out.push_back(raw[i]);
  }
  return out;
}

class XmlParser {
public:
  explicit XmlParser(std::string_view text) : text_(text) {}

  XmlNode parse_root() {
    while (skip_trivia()) {
      if (pos_ >= text_.size())
        break;
      if (text_[pos_] != '<')
        throw std::invalid_argument("URDF XML expected '<'");
      return parse_element();
    }
    throw std::invalid_argument("empty URDF XML document");
  }

private:
  static bool is_name_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == ':' ||
           c == '.';
  }

  void skip_ws() {
    while (pos_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[pos_])))
      ++pos_;
  }

  bool skip_trivia() {
    while (true) {
      skip_ws();
      if (pos_ >= text_.size())
        return false;
      if (text_.substr(pos_, 4) == "<!--") {
        const auto end = text_.find("-->", pos_ + 4);
        if (end == std::string_view::npos)
          throw std::invalid_argument("unclosed XML comment");
        pos_ = end + 3;
      } else if (text_.substr(pos_, 2) == "<?") {
        const auto end = text_.find("?>", pos_ + 2);
        if (end == std::string_view::npos)
          throw std::invalid_argument("unclosed XML declaration");
        pos_ = end + 2;
      } else if (text_.substr(pos_, 2) == "<!") {
        const auto end = text_.find('>', pos_ + 2);
        if (end == std::string_view::npos)
          throw std::invalid_argument("unclosed XML directive");
        pos_ = end + 1;
      } else {
        return true;
      }
    }
  }

  std::string parse_name() {
    const std::size_t start = pos_;
    while (pos_ < text_.size() && is_name_char(text_[pos_]))
      ++pos_;
    if (pos_ == start)
      throw std::invalid_argument("expected XML identifier");
    return std::string(text_.substr(start, pos_ - start));
  }

  XmlNode parse_element() {
    if (pos_ >= text_.size() || text_[pos_] != '<')
      throw std::invalid_argument("expected XML element start");
    ++pos_;
    XmlNode node;
    node.tag = parse_name();
    while (true) {
      skip_ws();
      if (pos_ >= text_.size())
        throw std::invalid_argument("unclosed XML tag: " + node.tag);
      if (text_.substr(pos_, 2) == "/>") {
        pos_ += 2;
        return node;
      }
      if (text_[pos_] == '>') {
        ++pos_;
        break;
      }
      const std::string attr_name = parse_name();
      skip_ws();
      if (pos_ >= text_.size() || text_[pos_] != '=')
        throw std::invalid_argument("expected '=' after XML attribute " + attr_name);
      ++pos_;
      skip_ws();
      if (pos_ >= text_.size() || (text_[pos_] != '"' && text_[pos_] != '\''))
        throw std::invalid_argument("expected quoted XML attribute value");
      const char quote = text_[pos_++];
      const auto end_quote = text_.find(quote, pos_);
      if (end_quote == std::string_view::npos)
        throw std::invalid_argument("unclosed XML attribute string");
      node.attrs[attr_name] = decode_xml_entities(text_.substr(pos_, end_quote - pos_));
      pos_ = end_quote + 1;
    }
    while (true) {
      if (!skip_trivia())
        throw std::invalid_argument("unclosed XML element: " + node.tag);
      if (text_[pos_] != '<') {
        const auto next_lt = text_.find('<', pos_);
        if (next_lt == std::string_view::npos)
          throw std::invalid_argument("unclosed XML element: " + node.tag);
        pos_ = next_lt;
        continue;
      }
      if (text_.substr(pos_, 2) == "</") {
        pos_ += 2;
        const std::string close_name = parse_name();
        skip_ws();
        if (close_name != node.tag || pos_ >= text_.size() || text_[pos_] != '>')
          throw std::invalid_argument("mismatched XML closing tag for " + node.tag);
        ++pos_;
        return node;
      }
      node.children.push_back(parse_element());
    }
  }

  std::string_view text_;
  std::size_t pos_ = 0;
};

inline double parse_finite_double(const std::string& s, const char* context) {
  std::size_t used = 0;
  double val = 0.0;
  try {
    val = std::stod(s, &used);
  } catch (const std::exception&) {
    throw std::invalid_argument(std::string("invalid number in ") + context + ": " + s);
  }
  while (used < s.size() && std::isspace(static_cast<unsigned char>(s[used])))
    ++used;
  if (used != s.size() || !std::isfinite(val))
    throw std::invalid_argument(std::string("non-finite number in ") + context + ": " + s);
  return val;
}

inline Vec3 parse_vec3(const std::string* raw, const Vec3& fallback = {0.0, 0.0, 0.0}) {
  if (!raw)
    return fallback;
  std::istringstream in(*raw);
  std::string a, b, c, extra;
  if (!(in >> a >> b >> c) || (in >> extra))
    throw std::invalid_argument("invalid URDF 3-vector: " + *raw);
  return {parse_finite_double(a, "URDF vector"), parse_finite_double(b, "URDF vector"),
          parse_finite_double(c, "URDF vector")};
}

inline Transform3 parse_origin(const XmlNode* origin_node) {
  if (!origin_node)
    return Transform3::identity();
  return {rpy_rot(parse_vec3(origin_node->attr("rpy"))), parse_vec3(origin_node->attr("xyz"))};
}

inline std::string read_file_bytes(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream)
    throw std::runtime_error("cannot open file: " + path.string());
  const auto size = stream.tellg();
  if (size < 0)
    throw std::runtime_error("cannot stat file: " + path.string());
  std::string data(static_cast<std::size_t>(size), '\0');
  stream.seekg(0);
  if (!data.empty())
    stream.read(data.data(), static_cast<std::streamsize>(data.size()));
  if (!stream)
    throw std::runtime_error("failed reading file: " + path.string());
  return data;
}

inline std::pair<Vec3, Vec3> read_stl_bounds(const std::filesystem::path& path, const Vec3& scale) {
  const std::string data = read_file_bytes(path);
  constexpr double inf = std::numeric_limits<double>::infinity();
  Vec3 low{inf, inf, inf}, high{-inf, -inf, -inf};
  std::size_t vertices = 0;

  const auto accumulate = [&](double x, double y, double z) {
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
      throw std::invalid_argument("non-finite STL vertex in " + path.string());
    const Vec3 v{x * scale[0], y * scale[1], z * scale[2]};
    for (int i = 0; i < 3; ++i) {
      low[i] = std::min(low[i], v[i]);
      high[i] = std::max(high[i], v[i]);
    }
    ++vertices;
  };

  std::uint32_t tri_count = 0;
  if (data.size() >= 84) {
    tri_count = static_cast<std::uint32_t>(static_cast<unsigned char>(data[80])) |
                (static_cast<std::uint32_t>(static_cast<unsigned char>(data[81])) << 8) |
                (static_cast<std::uint32_t>(static_cast<unsigned char>(data[82])) << 16) |
                (static_cast<std::uint32_t>(static_cast<unsigned char>(data[83])) << 24);
  }
  if (tri_count > 0 && data.size() == 84 + 50 * static_cast<std::size_t>(tri_count)) {
    for (std::size_t offset = 84; offset < data.size(); offset += 50) {
      for (std::size_t v_off : {12u, 24u, 36u}) {
        float xyz[3]{};
        std::memcpy(xyz, data.data() + offset + v_off, sizeof(xyz));
        accumulate(xyz[0], xyz[1], xyz[2]);
      }
    }
  } else {
    std::istringstream lines(data);
    std::string line;
    while (std::getline(lines, line)) {
      std::size_t first = 0;
      while (first < line.size() && std::isspace(static_cast<unsigned char>(line[first])))
        ++first;
      if (line.compare(first, 7, "vertex ") == 0) {
        const std::string coords = line.substr(first + 7);
        const Vec3 v = parse_vec3(&coords);
        accumulate(v[0], v[1], v[2]);
      }
    }
  }
  if (vertices == 0)
    throw std::invalid_argument("empty STL mesh: " + path.string());
  return {low, high};
}

inline std::pair<Vec3, Vec3> parse_geometry_bounds(const XmlNode& geometry,
                                                   const std::filesystem::path& urdf_path,
                                                   const std::filesystem::path& package_path) {
  if (const auto* mesh = geometry.child("mesh")) {
    const auto* filename = mesh->attr("filename");
    if (!filename || filename->empty())
      throw std::invalid_argument("URDF mesh missing filename");
    std::filesystem::path resolved;
    constexpr std::string_view kPkg = "package://";
    constexpr std::string_view kFile = "file://";
    if (std::string_view(*filename).substr(0, kPkg.size()) == kPkg)
      resolved = package_path / filename->substr(kPkg.size());
    else if (std::string_view(*filename).substr(0, kFile.size()) == kFile)
      resolved = filename->substr(kFile.size());
    else
      resolved = urdf_path.parent_path() / *filename;
    std::string ext = resolved.extension().string();
    for (char& c : ext)
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (ext != ".stl")
      throw std::invalid_argument("URDF self-filter supports STL meshes only: " +
                                  resolved.string());
    const Vec3 scale = parse_vec3(mesh->attr("scale"), {1.0, 1.0, 1.0});
    if (!vec_finite(scale) || scale[0] <= 0.0 || scale[1] <= 0.0 || scale[2] <= 0.0)
      throw std::invalid_argument("URDF mesh scale must be finite and positive");
    return read_stl_bounds(resolved, scale);
  }
  Vec3 half{};
  if (const auto* box = geometry.child("box")) {
    half = vec_scale(parse_vec3(box->attr("size")), 0.5);
  } else if (const auto* cylinder = geometry.child("cylinder")) {
    const auto* r_str = cylinder->attr("radius");
    const auto* l_str = cylinder->attr("length");
    if (!r_str || !l_str)
      throw std::invalid_argument("URDF cylinder missing radius or length");
    const double r = parse_finite_double(*r_str, "cylinder radius");
    const double hl = 0.5 * parse_finite_double(*l_str, "cylinder length");
    half = {r, r, hl};
  } else if (const auto* sphere = geometry.child("sphere")) {
    const auto* r_str = sphere->attr("radius");
    if (!r_str)
      throw std::invalid_argument("URDF sphere missing radius");
    const double r = parse_finite_double(*r_str, "sphere radius");
    half = {r, r, r};
  } else {
    throw std::invalid_argument("unsupported URDF collision geometry");
  }
  if (!vec_finite(half) || half[0] <= 0.0 || half[1] <= 0.0 || half[2] <= 0.0)
    throw std::invalid_argument("URDF collision geometry extents must be finite and positive");
  return {{-half[0], -half[1], -half[2]}, half};
}

inline std::array<Vec3, 8> make_transformed_corners(const Transform3& pose, const Vec3& low,
                                                    const Vec3& high) {
  std::array<Vec3, 8> corners{};
  std::size_t idx = 0;
  for (int ix = 0; ix < 2; ++ix)
    for (int iy = 0; iy < 2; ++iy)
      for (int iz = 0; iz < 2; ++iz)
        corners[idx++] =
            tf_point(pose, {ix ? high[0] : low[0], iy ? high[1] : low[1], iz ? high[2] : low[2]});
  return corners;
}

struct OrientedBox {
  Vec3 center{};
  // Each row k stores scaled axis u_k / (u_k . u_k), so point p is inside iff
  // |dot(inv_half_axes[k], p - center)| <= 1.0 for k = 0, 1, 2.
  std::array<Vec3, 3> inv_half_axes{};
  Vec3 aabb_min{};
  Vec3 aabb_max{};
};

class UrdfSelfFilterKinematics {
public:
  UrdfSelfFilterKinematics(
      const std::string& urdf_path_str, const std::string& package_path_str,
      double link_padding_m = 0.04,
      const std::vector<std::tuple<std::string, Vec3, Vec3>>& extra_envelopes = {}) {
    if (!std::isfinite(link_padding_m) || link_padding_m < 0.0)
      throw std::invalid_argument("invalid URDF self-filter link_padding_m");
    const std::filesystem::path urdf_path(urdf_path_str);
    const std::filesystem::path package_path(package_path_str);

    const XmlNode root = XmlParser(read_file_bytes(urdf_path)).parse_root();
    if (root.tag != "robot")
      throw std::invalid_argument("URDF root element must be <robot>");

    std::set<std::string> links;
    for (const auto& child : root.children) {
      if (child.tag != "link")
        continue;
      const auto* name = child.attr("name");
      if (!name || name->empty())
        throw std::invalid_argument("URDF link missing name");
      links.insert(*name);
    }

    std::map<std::string, std::pair<std::string, Transform3>> fixed;
    std::set<std::string> child_links;
    for (const auto& node : root.children) {
      if (node.tag != "joint")
        continue;
      const auto* name = node.attr("name");
      const auto* parent_node = node.child("parent");
      const auto* child_node = node.child("child");
      const auto* parent = parent_node ? parent_node->attr("link") : nullptr;
      const auto* child = child_node ? child_node->attr("link") : nullptr;
      if (!name || name->empty() || !parent || !child)
        throw std::invalid_argument("URDF joint missing name, parent or child");
      const std::string kind_str = node.attr("type") ? *node.attr("type") : "fixed";
      JointKind kind = JointKind::Unsupported;
      if (kind_str == "fixed")
        kind = JointKind::Fixed;
      else if (kind_str == "revolute")
        kind = JointKind::Revolute;
      else if (kind_str == "continuous")
        kind = JointKind::Continuous;
      else if (kind_str == "prismatic")
        kind = JointKind::Prismatic;

      const auto* axis_node = node.child("axis");
      const Vec3 axis = parse_vec3(axis_node ? axis_node->attr("xyz") : nullptr, {1.0, 0.0, 0.0});
      const Transform3 origin = parse_origin(node.child("origin"));

      joints_by_child_[*child] = JointSpec{*name, *parent, *child, kind, axis, origin};
      child_links.insert(*child);
      if (kind == JointKind::Fixed)
        fixed[*child] = {*parent, origin};
    }

    std::set<std::string> roots;
    for (const auto& l : links)
      if (!child_links.count(l))
        roots.insert(l);
    if (roots.count("base_link"))
      base_link_ = "base_link";
    else if (!roots.empty())
      base_link_ = *roots.begin();
    else
      base_link_ = "base_link";

    std::map<std::string, std::vector<std::pair<Vec3, Vec3>>> envelopes_by_link;
    for (const auto& [link, center_m, half_m] : extra_envelopes) {
      if (!links.count(link))
        throw std::invalid_argument("self_filter_envelopes references unknown URDF link: " + link);
      if (!vec_finite(center_m) || !vec_finite(half_m) || half_m[0] <= 0.0 || half_m[1] <= 0.0 ||
          half_m[2] <= 0.0)
        throw std::invalid_argument("invalid self_filter_envelopes geometry on link: " + link);
      envelopes_by_link[link].emplace_back(center_m, half_m);
    }

    for (const auto& node : root.children) {
      if (node.tag != "link")
        continue;
      const std::string& link_name = *node.attr("name");
      std::string frame = link_name;
      Transform3 fixed_pose = Transform3::identity();
      std::set<std::string> seen;
      while (frame != base_link_ && fixed.count(frame)) {
        if (!seen.insert(frame).second)
          throw std::invalid_argument("fixed joint cycle in URDF");
        const auto& [parent, pose] = fixed.at(frame);
        fixed_pose = tf_compose(pose, fixed_pose);
        frame = parent;
      }
      // Match robot_navigation: root base_link stays unpadded; movable links use link_padding_m.
      const double phys_pad = (frame == base_link_) ? 0.0 : link_padding_m;
      const Vec3 pad_vec{phys_pad, phys_pad, phys_pad};

      for (const auto& child : node.children) {
        if (child.tag != "collision")
          continue;
        const auto* geometry = child.child("geometry");
        if (!geometry)
          throw std::invalid_argument("URDF collision missing <geometry>: " + link_name);
        const auto [low, high] = parse_geometry_bounds(*geometry, urdf_path, package_path);
        const Transform3 pose = tf_compose(fixed_pose, parse_origin(child.child("origin")));
        bounds_.push_back(BoundSpec{
            frame, make_transformed_corners(pose, vec_sub(low, pad_vec), vec_add(high, pad_vec))});
      }
      if (const auto it = envelopes_by_link.find(link_name); it != envelopes_by_link.end()) {
        for (const auto& [center, half] : it->second) {
          const Vec3 low = vec_sub(vec_sub(center, half), pad_vec);
          const Vec3 high = vec_add(vec_add(center, half), pad_vec);
          bounds_.push_back(BoundSpec{frame, make_transformed_corners(fixed_pose, low, high)});
        }
      }
    }
    if (bounds_.empty())
      throw std::invalid_argument("URDF contains no collision geometry or envelopes: " +
                                  urdf_path_str);

    // Precompute required movable joint names reachable by collision bounds.
    for (const auto& bound : bounds_) {
      std::string cur = bound.frame;
      while (cur != base_link_) {
        const auto jit = joints_by_child_.find(cur);
        if (jit == joints_by_child_.end())
          throw std::invalid_argument("URDF collision link disconnected from base_link: " + cur);
        if (jit->second.kind == JointKind::Unsupported)
          throw std::invalid_argument("unsupported URDF joint type on link: " + cur);
        if (jit->second.kind != JointKind::Fixed)
          required_joints_.insert(jit->second.name);
        cur = jit->second.parent;
      }
    }
  }

  const std::string& base_link() const {
    return base_link_;
  }
  std::size_t bound_count() const {
    return bounds_.size();
  }
  const std::set<std::string>& required_joints() const {
    return required_joints_;
  }

  std::vector<std::string>
  missing_joints(const std::map<std::string, double>& joint_positions) const {
    std::vector<std::string> missing;
    for (const auto& name : required_joints_) {
      const auto it = joint_positions.find(name);
      if (it == joint_positions.end() || !std::isfinite(it->second))
        missing.push_back(name);
    }
    return missing;
  }

  // Evaluate base-frame poses for every bound frame (caller must verify missing_joints is empty).
  std::map<std::string, Transform3>
  solve_link_transforms(const std::map<std::string, double>& joint_positions) const {
    std::map<std::string, Transform3> transforms;
    transforms.emplace(base_link_, Transform3::identity());

    auto solve = [&](auto& self, const std::string& link) -> const Transform3* {
      if (const auto found = transforms.find(link); found != transforms.end())
        return &found->second;
      const auto jit = joints_by_child_.find(link);
      if (jit == joints_by_child_.end() || jit->second.kind == JointKind::Unsupported)
        return nullptr;
      const JointSpec& j = jit->second;
      const Transform3* parent_pose = self(self, j.parent);
      if (!parent_pose)
        return nullptr;

      Transform3 motion = Transform3::identity();
      if (j.kind != JointKind::Fixed) {
        const double q = joint_positions.at(j.name);
        const double norm = std::sqrt(vec_norm2(j.axis));
        if (norm <= 1e-12)
          throw std::invalid_argument("URDF joint axis is zero: " + j.name);
        const Vec3 unit = vec_scale(j.axis, 1.0 / norm);
        if (j.kind == JointKind::Prismatic)
          motion.t = vec_scale(unit, q);
        else
          motion.R = axis_angle_rot(unit, q);
      }
      auto [inserted, _] =
          transforms.emplace(j.child, tf_compose(*parent_pose, tf_compose(j.origin, motion)));
      return &inserted->second;
    };

    for (const auto& bound : bounds_) {
      if (!solve(solve, bound.frame))
        throw std::runtime_error("failed solving URDF FK for link: " + bound.frame);
    }
    return transforms;
  }

  std::vector<OrientedBox>
  build_sensor_obbs(const Transform3& base_from_lidar,
                    const std::map<std::string, Transform3>& base_transforms) const {
    const Transform3 lidar_from_base = tf_inverse(base_from_lidar);
    std::vector<OrientedBox> boxes;
    boxes.reserve(bounds_.size());
    constexpr int axis_indices[3] = {4, 2, 1};
    for (const auto& bound : bounds_) {
      const Transform3 lidar_from_link =
          tf_compose(lidar_from_base, base_transforms.at(bound.frame));
      const Vec3 origin = tf_point(lidar_from_link, bound.corners[0]);
      const Vec3 opposite = tf_point(lidar_from_link, bound.corners[7]);
      OrientedBox box;
      box.center = vec_scale(vec_add(origin, opposite), 0.5);
      Vec3 extent_sum{0.0, 0.0, 0.0};
      bool valid = true;
      for (int k = 0; k < 3; ++k) {
        const Vec3 axis = vec_scale(
            vec_sub(tf_point(lidar_from_link, bound.corners[axis_indices[k]]), origin), 0.5);
        const double len2 = vec_norm2(axis);
        if (len2 <= 1e-14) {
          valid = false;
          break;
        }
        box.inv_half_axes[k] = vec_scale(axis, 1.0 / len2);
        extent_sum[0] += std::abs(axis[0]);
        extent_sum[1] += std::abs(axis[1]);
        extent_sum[2] += std::abs(axis[2]);
      }
      if (!valid)
        continue;
      box.aabb_min = vec_sub(box.center, extent_sum);
      box.aabb_max = vec_add(box.center, extent_sum);
      boxes.push_back(box);
    }
    return boxes;
  }

  pybind11::tuple filter_points(
      pybind11::array_t<float, 0> points,
      const pybind11::array_t<double, pybind11::array::c_style | pybind11::array::forcecast>&
          base_from_lidar_mat,
      const std::map<std::string, double>& joint_positions) const {
    if (points.ndim() != 2 || points.shape(1) < 3)
      throw std::invalid_argument("points must have shape (N, >=3)");
    const Transform3 base_from_lidar = parse_se3_array(base_from_lidar_mat, "base_from_lidar");
    const std::vector<std::string> missing = missing_joints(joint_positions);
    if (!missing.empty())
      return pybind11::make_tuple(points, std::int64_t(0), missing);
    const auto base_transforms = solve_link_transforms(joint_positions);

    auto p = points.unchecked<2>();
    if (p.shape(0) == 0)
      return pybind11::make_tuple(points, std::int64_t(0), missing);

    std::vector<pybind11::ssize_t> kept;
    {
      pybind11::gil_scoped_release release;
      const auto boxes = build_sensor_obbs(base_from_lidar, base_transforms);
      kept.reserve(static_cast<std::size_t>(p.shape(0)));
      for (pybind11::ssize_t i = 0; i < p.shape(0); ++i) {
        const double px = p(i, 0), py_v = p(i, 1), pz = p(i, 2);
        bool inside = false;
        for (const auto& box : boxes) {
          if (px < box.aabb_min[0] || px > box.aabb_max[0] || py_v < box.aabb_min[1] ||
              py_v > box.aabb_max[1] || pz < box.aabb_min[2] || pz > box.aabb_max[2])
            continue;
          const Vec3 d{px - box.center[0], py_v - box.center[1], pz - box.center[2]};
          if (std::abs(vec_dot(box.inv_half_axes[0], d)) <= 1.0 &&
              std::abs(vec_dot(box.inv_half_axes[1], d)) <= 1.0 &&
              std::abs(vec_dot(box.inv_half_axes[2], d)) <= 1.0) {
            inside = true;
            break;
          }
        }
        if (!inside)
          kept.push_back(i);
      }
    }
    const std::int64_t removed = p.shape(0) - static_cast<std::int64_t>(kept.size());
    if (removed == 0)
      return pybind11::make_tuple(points, std::int64_t(0), missing);
    pybind11::array_t<float> result({static_cast<pybind11::ssize_t>(kept.size()), p.shape(1)});
    auto out = result.mutable_unchecked<2>();
    {
      pybind11::gil_scoped_release release;
      for (std::size_t r = 0; r < kept.size(); ++r)
        for (pybind11::ssize_t c = 0; c < p.shape(1); ++c)
          out(static_cast<pybind11::ssize_t>(r), c) = p(kept[r], c);
    }
    return pybind11::make_tuple(result, removed, missing);
  }

private:
  enum class JointKind { Fixed, Revolute, Continuous, Prismatic, Unsupported };

  struct JointSpec {
    std::string name;
    std::string parent;
    std::string child;
    JointKind kind = JointKind::Fixed;
    Vec3 axis{1.0, 0.0, 0.0};
    Transform3 origin{};
  };

  struct BoundSpec {
    std::string frame;
    std::array<Vec3, 8> corners{};
  };

  std::string base_link_;
  std::map<std::string, JointSpec> joints_by_child_;
  std::vector<BoundSpec> bounds_;
  std::set<std::string> required_joints_;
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
      if (x * x + y * y + z * z > blind_sq)
        kept.push_back(i);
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

} // namespace urdf_fk
