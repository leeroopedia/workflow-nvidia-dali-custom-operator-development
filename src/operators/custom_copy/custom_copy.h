// A minimal CPU-only custom DALI operator that copies input to output.
//
// This serves as a simpler starting template compared to the GPU-based
// NaiveHistogram operator. It demonstrates:
//   - Inheriting from dali::Operator<CPUBackend>
//   - Implementing SetupImpl and RunImpl for CPU execution
//   - Using the thread pool for parallel per-sample processing

#ifndef DALI_CUSTOM_COPY_H
#define DALI_CUSTOM_COPY_H

#include <vector>
#include "dali/pipeline/operator/operator.h"

namespace custom_copy {

/**
 * @brief A trivial CPU operator that copies input tensors to output unchanged.
 *
 * Useful as a skeleton when starting a new CPU operator implementation.
 */
template <typename Backend>
class CustomCopy : public ::dali::Operator<Backend> {
 public:
  inline explicit CustomCopy(const ::dali::OpSpec &spec) :
    ::dali::Operator<Backend>(spec) {}

  virtual inline ~CustomCopy() = default;

  CustomCopy(const CustomCopy&) = delete;
  CustomCopy& operator=(const CustomCopy&) = delete;
  CustomCopy(CustomCopy&&) = delete;
  CustomCopy& operator=(CustomCopy&&) = delete;

 protected:
  bool SetupImpl(std::vector<::dali::OutputDesc> &output_desc,
                 const ::dali::Workspace &ws) override {
    const auto &input = ws.Input<Backend>(0);
    output_desc.resize(1);
    // Output has the same shape and type as the input.
    output_desc[0] = {input.shape(), input.type()};
    return true;
  }

  void RunImpl(::dali::Workspace &ws) override;
};

}  // namespace custom_copy

#endif  // DALI_CUSTOM_COPY_H
