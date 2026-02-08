// Copyright (c) 2023, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "naive_histogram.h"

namespace naive_histogram {

using namespace ::dali;

// ---------------------------------------------------------------------------
// Schema: defines the operator's Python-facing name, documentation,
// parameters, and I/O counts. After registration the operator is callable
// as fn.naive_histogram(...) in a DALI pipeline.
// ---------------------------------------------------------------------------

DALI_SCHEMA(NaiveHistogram)
                .DocStr("Creates a histogram from a single-channel image.")
                .AddOptionalArg("n_bins",
                    "Number of bins in the histogram. Each pixel value is "
                    "assigned to bin = value % n_bins.",
                    24)
                .NumInput(1)
                .NumOutput(1);

// Register the GPU implementation so DALI can instantiate it at runtime.
DALI_REGISTER_OPERATOR(NaiveHistogram, NaiveHistogram<GPUBackend>, GPU);

}  // namespace naive_histogram
