// CPU implementation and schema registration for the CustomCopy operator.

#include "custom_copy.h"

namespace custom_copy {

using namespace ::dali;

template <>
void CustomCopy<CPUBackend>::RunImpl(Workspace &ws) {
  const auto &input = ws.Input<CPUBackend>(0);
  auto &output = ws.Output<CPUBackend>(0);

  TypeInfo type = input.type_info();
  auto &tp = ws.GetThreadPool();
  const auto &in_shape = input.shape();

  for (int sample_id = 0; sample_id < in_shape.num_samples(); sample_id++) {
    tp.AddWork(
        [&, sample_id](int thread_id) {
          type.Copy<CPUBackend, CPUBackend>(
              output.raw_mutable_tensor(sample_id),
              std::nullopt,
              input.raw_tensor(sample_id),
              std::nullopt,
              in_shape.tensor_size(sample_id), 0);
        },
        in_shape.tensor_size(sample_id));
  }
  tp.RunAll();
}

}  // namespace custom_copy

// Register the operator under the name "CustomCopy" for CPU backend.
DALI_REGISTER_OPERATOR(CustomCopy, ::custom_copy::CustomCopy<::dali::CPUBackend>,
                       ::dali::CPU);

DALI_SCHEMA(CustomCopy)
    .DocStr("Copy input tensor to output unchanged. "
            "Serves as a minimal template for CPU custom operators.")
    .NumInput(1)
    .NumOutput(1);
