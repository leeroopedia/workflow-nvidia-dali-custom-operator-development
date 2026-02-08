// Copyright (c) 2023-2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef DALI_NAIVE_HISTOGRAM_H
#define DALI_NAIVE_HISTOGRAM_H

#include <vector>
#include "dali/core/tensor_shape.h"
#include "dali/pipeline/operator/operator.h"

namespace naive_histogram {

/**
 * @brief A custom DALI operator that computes a histogram for single-channel images.
 *
 * This operator demonstrates the pattern for writing a GPU-accelerated custom
 * DALI operator. It accepts a batch of single-channel (grayscale) images and
 * produces a 1D histogram vector for each image in the batch.
 *
 * Template parameter Backend selects between CPUBackend and GPUBackend execution.
 *
 * @tparam Backend  dali::CPUBackend or dali::GPUBackend
 */
template<typename Backend>
class NaiveHistogram : public ::dali::Operator<Backend> {
 public:
  /**
   * @brief Construct the operator, extracting parameters from the OpSpec.
   * @param spec  Operator specification containing user-provided arguments.
   */
  explicit NaiveHistogram(const ::dali::OpSpec &spec) :
          ::dali::Operator<Backend>(spec),
          n_histogram_bins_(spec.GetArgument<int>("n_bins")) {}

  virtual inline ~NaiveHistogram() = default;

  NaiveHistogram(const NaiveHistogram &) = delete;
  NaiveHistogram &operator=(const NaiveHistogram &) = delete;
  NaiveHistogram(NaiveHistogram &&) = delete;
  NaiveHistogram &operator=(NaiveHistogram &&) = delete;

 protected:
  /**
   * @brief Declare output tensor shapes and types.
   *
   * Called before RunImpl to allow the framework to pre-allocate output memory.
   * Each output sample is a 1D vector of shape [n_histogram_bins_] with int32 type.
   *
   * @param output_desc  Vector of output descriptors to populate.
   * @param ws           Workspace providing access to input tensors.
   * @return true if the operator should be executed (always true here).
   */
  bool SetupImpl(std::vector<::dali::OutputDesc> &output_desc,
                 const ::dali::Workspace &ws) override {
    using namespace ::dali;
    const auto &input = ws.Input<Backend>(0);

    output_desc.resize(1);
    output_desc[0] = {uniform_list_shape(input.num_samples(), {n_histogram_bins_}), DALI_INT32};
    return true;
  }

  /**
   * @brief Execute the histogram computation.
   *
   * For GPU backend, this launches CUDA kernels. See naive_histogram.cu.
   *
   * @param ws  Workspace with input/output tensor lists.
   */
  void RunImpl(::dali::Workspace &ws) override;

 private:
  int n_histogram_bins_;
};

}  // namespace naive_histogram

#endif  // DALI_NAIVE_HISTOGRAM_H
