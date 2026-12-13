#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "preprocess.h"

namespace py = pybind11;

namespace {

nexus::CloudView view_of(const py::array_t<float, py::array::c_style | py::array::forcecast> &arr) {
  if (arr.ndim() != 2 || arr.shape(1) != 4)
    throw py::value_error("expected (N, 4) float32 array");
  return {arr.data(), arr.shape(0)};
}

py::array_t<float> to_numpy(std::vector<float> &&flat) {
  const py::ssize_t n = static_cast<py::ssize_t>(flat.size() / 4);
  auto *owner = new std::vector<float>(std::move(flat));
  py::capsule free_when_done(owner, [](void *p) { delete static_cast<std::vector<float> *>(p); });
  return py::array_t<float>({n, static_cast<py::ssize_t>(4)},
                            {4 * sizeof(float), sizeof(float)},
                            owner->data(), free_when_done);
}

}

PYBIND11_MODULE(nexus_cpp, m) {
  m.doc() = "NEXUS C++ preprocessing hot path";

  m.def(
      "preprocess",
      [](py::array_t<float, py::array::c_style | py::array::forcecast> points, float min_range,
         float max_range, float min_intensity, float max_intensity, int ransac_iters,
         float ground_threshold, float seed_percentile, bool remove_ground) {
        nexus::PreprocessParams params;
        params.min_range = min_range;
        params.max_range = max_range;
        params.min_intensity = min_intensity;
        params.max_intensity = max_intensity;
        params.ransac_iters = ransac_iters;
        params.ground_threshold = ground_threshold;
        params.seed_percentile = seed_percentile;
        params.remove_ground = remove_ground;

        nexus::PreprocessResult result;
        {
          py::gil_scoped_release release;
          result = nexus::preprocess(view_of(points), params);
        }
        return py::make_tuple(to_numpy(std::move(result.non_ground)),
                              to_numpy(std::move(result.ground)));
      },
      py::arg("points"), py::arg("min_range") = 0.5f, py::arg("max_range") = 70.0f,
      py::arg("min_intensity") = 0.0f, py::arg("max_intensity") = 1.0f,
      py::arg("ransac_iters") = 60, py::arg("ground_threshold") = 0.18f,
      py::arg("seed_percentile") = 20.0f, py::arg("remove_ground") = true);

  m.def(
      "voxel_downsample",
      [](py::array_t<float, py::array::c_style | py::array::forcecast> points, float voxel_size) {
        std::vector<float> out;
        {
          py::gil_scoped_release release;
          out = nexus::voxel_downsample(view_of(points), voxel_size);
        }
        return to_numpy(std::move(out));
      },
      py::arg("points"), py::arg("voxel_size"));
}
