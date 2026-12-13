#include "preprocess.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <unordered_map>

namespace nexus {

namespace {

struct Plane {
  float a, b, c, d;
  float dist(const float *p) const { return std::fabs(a * p[0] + b * p[1] + c * p[2] + d); }
};

Plane fit_ground(const std::vector<const float *> &pts, const PreprocessParams &params) {
  std::vector<float> zs;
  zs.reserve(pts.size());
  for (const float *p : pts) zs.push_back(p[2]);
  const size_t k = static_cast<size_t>(zs.size() * params.seed_percentile / 100.0f);
  std::nth_element(zs.begin(), zs.begin() + k, zs.end());
  const float z_cut = zs[k];

  std::vector<const float *> seeds;
  for (const float *p : pts)
    if (p[2] <= z_cut) seeds.push_back(p);

  Plane best{0.f, 0.f, 1.f, 0.f};
  int best_count = -1;
  if (seeds.size() < 3) return best;

  std::mt19937 rng(42);
  std::uniform_int_distribution<size_t> pick(0, seeds.size() - 1);

  for (int it = 0; it < params.ransac_iters; ++it) {
    const float *p0 = seeds[pick(rng)];
    const float *p1 = seeds[pick(rng)];
    const float *p2 = seeds[pick(rng)];
    const float ux = p1[0] - p0[0], uy = p1[1] - p0[1], uz = p1[2] - p0[2];
    const float vx = p2[0] - p0[0], vy = p2[1] - p0[1], vz = p2[2] - p0[2];
    float nx = uy * vz - uz * vy;
    float ny = uz * vx - ux * vz;
    float nz = ux * vy - uy * vx;
    const float norm = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (norm < 1e-8f) continue;
    nx /= norm; ny /= norm; nz /= norm;
    if (std::fabs(nz) < 0.85f) continue;
    const float d = -(nx * p0[0] + ny * p0[1] + nz * p0[2]);
    const Plane cand{nx, ny, nz, d};
    int count = 0;
    for (const float *p : seeds)
      if (cand.dist(p) < params.ground_threshold) ++count;
    if (count > best_count) {
      best_count = count;
      best = cand;
    }
  }
  return best;
}

}

PreprocessResult preprocess(CloudView cloud, const PreprocessParams &params) {
  const float min_r2 = params.min_range * params.min_range;
  const float max_r2 = params.max_range * params.max_range;

  std::vector<const float *> kept;
  kept.reserve(cloud.n);
  for (int64_t i = 0; i < cloud.n; ++i) {
    const float *p = cloud.data + i * 4;
    const float r2 = p[0] * p[0] + p[1] * p[1];
    if (r2 < min_r2 || r2 > max_r2) continue;
    if (p[3] < params.min_intensity || p[3] > params.max_intensity) continue;
    kept.push_back(p);
  }

  PreprocessResult result;
  if (!params.remove_ground || kept.size() < 100) {
    result.non_ground.reserve(kept.size() * 4);
    for (const float *p : kept) result.non_ground.insert(result.non_ground.end(), p, p + 4);
    return result;
  }

  const Plane plane = fit_ground(kept, params);
  result.non_ground.reserve(kept.size() * 3);
  result.ground.reserve(kept.size() * 2);
  for (const float *p : kept) {
    auto &dst = (plane.dist(p) < params.ground_threshold) ? result.ground : result.non_ground;
    dst.insert(dst.end(), p, p + 4);
  }
  return result;
}

std::vector<float> voxel_downsample(CloudView cloud, float voxel_size) {
  if (cloud.n == 0) return {};
  struct Acc {
    double sum[4] = {0, 0, 0, 0};
    int count = 0;
  };
  std::unordered_map<uint64_t, Acc> voxels;
  voxels.reserve(cloud.n / 4);

  const float inv = 1.0f / voxel_size;
  std::vector<int64_t> vc(static_cast<size_t>(cloud.n) * 3);
  int64_t lo[3] = {INT64_MAX, INT64_MAX, INT64_MAX};
  int64_t hi[3] = {INT64_MIN, INT64_MIN, INT64_MIN};
  for (int64_t i = 0; i < cloud.n; ++i) {
    const float *p = cloud.data + i * 4;
    for (int k = 0; k < 3; ++k) {
      const auto v = static_cast<int64_t>(std::floor(p[k] * inv));
      vc[i * 3 + k] = v;
      lo[k] = std::min(lo[k], v);
      hi[k] = std::max(hi[k], v);
    }
  }
  const uint64_t ey = static_cast<uint64_t>(hi[1] - lo[1] + 1);
  const uint64_t ez = static_cast<uint64_t>(hi[2] - lo[2] + 1);

  for (int64_t i = 0; i < cloud.n; ++i) {
    const float *p = cloud.data + i * 4;
    const uint64_t key = (static_cast<uint64_t>(vc[i * 3] - lo[0]) * ey +
                          static_cast<uint64_t>(vc[i * 3 + 1] - lo[1])) * ez +
                         static_cast<uint64_t>(vc[i * 3 + 2] - lo[2]);
    Acc &acc = voxels[key];
    for (int k = 0; k < 4; ++k) acc.sum[k] += p[k];
    ++acc.count;
  }

  std::vector<float> out;
  out.reserve(voxels.size() * 4);
  for (const auto &[key, acc] : voxels)
    for (double s : acc.sum) out.push_back(static_cast<float>(s / acc.count));
  return out;
}

}
