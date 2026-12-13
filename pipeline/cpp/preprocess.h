#pragma once

#include <cstdint>
#include <vector>

namespace nexus {

struct CloudView {
  const float *data;
  int64_t n;
};

struct PreprocessParams {
  float min_range = 0.5f;
  float max_range = 70.0f;
  float min_intensity = 0.0f;
  float max_intensity = 1.0f;
  int ransac_iters = 60;
  float ground_threshold = 0.18f;
  float seed_percentile = 20.0f;
  bool remove_ground = true;
};

struct PreprocessResult {
  std::vector<float> non_ground;
  std::vector<float> ground;
};

PreprocessResult preprocess(CloudView cloud, const PreprocessParams &params);

std::vector<float> voxel_downsample(CloudView cloud, float voxel_size);

}
