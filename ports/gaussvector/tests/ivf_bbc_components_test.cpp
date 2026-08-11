#include <lite/subindex/ivf_bbc/exact_result_sink.h>
#include <lite/subindex/ivf_bbc/ivfflat.h>
#include <lite/subindex/ivf_bbc/mem_ivfflat.h>
#include <lite/subindex/ivf_bbc/quantized_result_sink.h>
#include <lite/subindex/ivf_bbc/topk_buffer_soa.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using annlite::ivf_bbc::ExactResultSink;
using annlite::ivf_bbc::ExactResultSinkOptions;
using annlite::ivf_bbc::CandidateLocation;
using annlite::ivf_bbc::IvfBbc;
using annlite::ivf_bbc::MemIvfBbc;
using annlite::ivf_bbc::PersistentIvfBbc;
using annlite::ivf_bbc::QuantizedResultSink;
using annlite::ivf_bbc::ResultSinkOptions;
using annlite::ivf_bbc::TopKBufferSoA;

class TestFailure : public std::runtime_error {
public:
  explicit TestFailure(const std::string &message)
      : std::runtime_error(message) {}
};

void check(bool condition, const std::string &message) {
  if (!condition) {
    throw TestFailure(message);
  }
}

template <typename Left, typename Right>
void check_equal(const Left &left, const Right &right,
                 const std::string &message) {
  if (!(left == right)) {
    throw TestFailure(message);
  }
}

std::vector<std::uint64_t>
full_sort_values(const std::vector<std::pair<float, std::uint64_t>> &input,
                 std::size_t k) {
  auto sorted = input;
  std::sort(sorted.begin(), sorted.end(),
            [](const auto &left, const auto &right) {
              return left.first < right.first;
            });
  sorted.resize(std::min(k, sorted.size()));

  std::vector<std::uint64_t> values;
  values.reserve(sorted.size());
  for (const auto &[distance, value] : sorted) {
    (void)distance;
    values.push_back(value);
  }
  return values;
}

std::vector<std::uint64_t>
collect(const std::vector<std::pair<float, std::uint64_t>> &input,
        std::size_t k, std::size_t sample_size,
        std::size_t update_interval,
        std::size_t candidate_budget = 0) {
  if (candidate_budget == 0) {
    candidate_budget = k;
  }
  ExactResultSink<std::uint64_t> sink(ExactResultSinkOptions{
      candidate_budget, 8, 64, sample_size, update_interval});
  for (const auto &[distance, value] : input) {
    sink.emplace_back(distance, value);
  }

  std::vector<std::uint64_t> output(k);
  const std::size_t count = sink.finalize(output.data(), k);
  output.resize(count);
  return output;
}

void builds_monotonic_codebook() {
  TopKBufferSoA buffer(8, 4, 16);
  const float samples[] = {0.1F, 0.2F, 0.3F, 0.4F,
                           1.0F, 1.1F, 2.0F, 3.0F};
  buffer.build_codebook(samples, std::size(samples));

  const auto &mapping = buffer.logical_to_physical();
  check_equal(mapping.size(), std::size_t{16},
              "codebook must cover every logical bucket");
  for (std::size_t i = 0; i < mapping.size(); ++i) {
    check(mapping[i] < 4, "physical bucket id must be in range");
    if (i > 0) {
      check(mapping[i - 1] <= mapping[i],
            "logical-to-physical mapping must be monotonic");
    }
  }
}

void matches_full_sort_for_exact_distances() {
  std::vector<std::pair<float, std::uint64_t>> input;
  input.reserve(1000);
  for (std::uint64_t i = 0; i < 1000; ++i) {
    const std::uint64_t mixed = (i * 7919U) % 1009U;
    const float distance =
        static_cast<float>(mixed) + static_cast<float>(i) * 0.0001F;
    input.emplace_back(distance, 1'000'000'000ULL + i);
  }

  const auto expected = full_sort_values(input, 37);
  const auto actual = collect(input, 37, 64, 11);
  check_equal(actual, expected, "BBC results must match full exact sort");
}

void accepts_late_closer_candidates() {
  std::vector<std::pair<float, std::uint64_t>> input;
  for (std::uint64_t i = 0; i < 100; ++i) {
    input.emplace_back(1000.0F + static_cast<float>(i), i);
  }
  for (std::uint64_t i = 0; i < 20; ++i) {
    input.emplace_back(static_cast<float>(i), 10'000U + i);
  }

  const auto expected = full_sort_values(input, 10);
  const auto actual = collect(input, 10, 16, 4);
  check_equal(actual, expected,
              "late close candidates must pass the active threshold");
}

void candidate_budget_is_independent_from_final_k() {
  std::vector<std::pair<float, std::uint64_t>> input;
  for (std::uint64_t i = 0; i < 500; ++i) {
    const float distance =
        static_cast<float>((i * 3571U) % 509U) +
        static_cast<float>(i) * 0.0001F;
    input.emplace_back(distance, 20'000U + i);
  }

  const auto expected = full_sort_values(input, 17);
  const auto actual = collect(input, 17, 31, 7, 83);
  check_equal(actual, expected,
              "candidate budget and final k must remain independent");
}

void randomized_exact_differential() {
  std::uint64_t state = 0x9e3779b97f4a7c15ULL;
  const auto next = [&state]() {
    state ^= state >> 12U;
    state ^= state << 25U;
    state ^= state >> 27U;
    return state * 0x2545f4914f6cdd1dULL;
  };

  for (std::size_t round = 0; round < 200; ++round) {
    const std::size_t count = 1 + next() % 1500;
    const std::size_t k = 1 + next() % std::min<std::size_t>(count, 100);
    const std::size_t candidate_budget =
        k + next() % (std::min<std::size_t>(count, 180) - k + 1);
    const std::size_t sample_size = 1 + next() % 200;
    const std::size_t update_interval = 1 + next() % 73;

    std::vector<std::pair<float, std::uint64_t>> input;
    input.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      const std::uint64_t bits = next();
      const float distance =
          static_cast<float>(bits % 1'000'003ULL) +
          static_cast<float>(i) * 0.00001F;
      input.emplace_back(distance,
                         50'000'000ULL + round * 10'000ULL + i);
    }

    const auto expected = full_sort_values(input, k);
    const auto actual =
        collect(input, k, sample_size, update_interval, candidate_budget);
    check_equal(actual, expected,
                "randomized BBC result must match full exact sort");
  }
}

void handles_fewer_candidates_than_budget() {
  const std::vector<std::pair<float, std::uint64_t>> input = {
      {3.0F, 30}, {1.0F, 10}, {2.0F, 20}};
  const auto expected = full_sort_values(input, 8);
  const auto actual = collect(input, 8, 16, 4);
  check_equal(actual, expected,
              "collector must return every available candidate");
}

void handles_all_equal_sample_distances() {
  TopKBufferSoA buffer(4, 2, 8);
  const float samples[] = {7.0F, 7.0F, 7.0F, 7.0F};
  buffer.build_codebook(samples, std::size(samples));
  check(std::isfinite(buffer.delta()) && buffer.delta() > 0.0,
        "equal samples must produce a positive finite delta");

  for (std::uint32_t i = 0; i < 6; ++i) {
    check(buffer.try_push(7.0F, i), "equal candidate must be retained");
  }
  buffer.update_threshold();
  check(buffer.physical_threshold() > 0,
        "equal candidates must produce a valid threshold");
}

void clamps_distances_outside_sample_range() {
  TopKBufferSoA buffer(4, 2, 8);
  const float samples[] = {10.0F, 11.0F, 12.0F, 13.0F};
  buffer.build_codebook(samples, std::size(samples));
  check(buffer.try_push(-100.0F, 0),
        "distance below the sample range must clamp to the first bucket");
  check(buffer.try_push(1000.0F, 1),
        "distance above the sample range must clamp to the last bucket");
}

void prunes_threshold_bucket_to_candidate_budget() {
  TopKBufferSoA buffer(8, 2, 8);
  const float samples[] = {1.0F, 1.0F, 1.0F, 1.0F};
  buffer.build_codebook(samples, std::size(samples));
  for (std::uint32_t ordinal = 0; ordinal < 10'000; ++ordinal) {
    check(buffer.try_push(1.0F, ordinal),
          "equal candidate must reach the threshold bucket");
  }

  buffer.update_threshold();
  check_equal(buffer.retained_size(), std::size_t{8},
              "threshold update must strictly enforce candidate budget");
  std::size_t stored = 0;
  for (const auto &bucket : buffer.buckets()) {
    stored += bucket.size();
  }
  check_equal(stored, std::size_t{8},
              "bucket storage must match the bounded retained count");
}

void reset_clears_query_state() {
  TopKBufferSoA buffer(4, 2, 8);
  const float samples[] = {1.0F, 2.0F, 3.0F, 4.0F};
  buffer.build_codebook(samples, std::size(samples));
  buffer.try_push(1.0F, 0);
  buffer.update_threshold();
  buffer.reset();

  check(!buffer.calibrated(), "reset must clear calibration");
  check_equal(buffer.retained_size(), std::size_t{0},
              "reset must clear retained count");
  check_equal(buffer.logical_threshold(), std::uint32_t{8},
              "reset must restore the logical threshold");
  check_equal(buffer.physical_threshold(), std::uint32_t{2},
              "reset must restore the physical threshold");

  buffer.build_codebook(samples, std::size(samples));
  check(buffer.try_push(2.0F, 1),
        "collector must be reusable after reset");
}

void final_k_zero_returns_without_output_access() {
  ExactResultSink<std::uint64_t> sink(
      ExactResultSinkOptions{4, 2, 8, 4, 2});
  sink.emplace_back(1.0F, 42);
  check_equal(sink.finalize(nullptr, 0), std::size_t{0},
              "zero-k finalization must not access output");
}

void finalized_sink_requires_reset_before_reuse() {
  ExactResultSink<std::uint64_t> sink(
      ExactResultSinkOptions{4, 2, 8, 2, 1});
  sink.emplace_back(2.0F, 20);
  sink.emplace_back(1.0F, 10);
  std::uint64_t output = 0;
  check_equal(sink.finalize(&output, 1), std::size_t{1},
              "first finalization must succeed");
  check_equal(output, std::uint64_t{10},
              "first finalization must return the closest value");

  bool append_rejected = false;
  try {
    sink.emplace_back(0.0F, 0);
  } catch (const std::logic_error &) {
    append_rejected = true;
  }
  check(append_rejected,
        "a finalized sink must reject candidates until reset");

  sink.reset();
  sink.emplace_back(0.5F, 5);
  check_equal(sink.finalize(&output, 1), std::size_t{1},
              "reset sink must finalize a new query");
  check_equal(output, std::uint64_t{5},
              "reset sink must not retain the previous query");
}

void supports_non_uint32_values() {
  const std::vector<std::pair<float, std::uint64_t>> input = {
      {4.0F, 8'000'000'001ULL},
      {1.0F, 8'000'000'002ULL},
      {3.0F, 8'000'000'003ULL},
      {2.0F, 8'000'000'004ULL}};
  const auto actual = collect(input, 2, 2, 1);
  const std::vector<std::uint64_t> expected = {
      8'000'000'002ULL, 8'000'000'004ULL};
  check_equal(actual, expected,
              "external values must not be narrowed to uint32");
}

struct TestLocation {
  std::size_t leaf;
  std::size_t offset;
};

struct QuantizedCandidate {
  float approximate_distance;
  float exact_distance;
  std::uint64_t value;
  TestLocation location;
};

std::vector<std::uint64_t> quantized_reference(
    std::vector<QuantizedCandidate> input, std::size_t candidate_budget,
    std::size_t final_k) {
  std::sort(input.begin(), input.end(),
            [](const QuantizedCandidate &left,
               const QuantizedCandidate &right) {
              return left.approximate_distance <
                     right.approximate_distance;
            });
  input.resize(std::min(candidate_budget, input.size()));
  std::sort(input.begin(), input.end(),
            [](const QuantizedCandidate &left,
               const QuantizedCandidate &right) {
              return left.exact_distance < right.exact_distance;
            });
  input.resize(std::min(final_k, input.size()));

  std::vector<std::uint64_t> values;
  values.reserve(input.size());
  for (const QuantizedCandidate &candidate : input) {
    values.push_back(candidate.value);
  }
  return values;
}

void quantized_sink_reranks_bounded_candidates() {
  std::vector<QuantizedCandidate> input;
  input.reserve(200);
  std::vector<std::vector<float>> exact_distances(4);
  for (std::size_t leaf = 0; leaf < exact_distances.size(); ++leaf) {
    exact_distances[leaf].resize(50);
    for (std::size_t offset = 0; offset < 50; ++offset) {
      const std::size_t ordinal = leaf * 50 + offset;
      const float approximate =
          static_cast<float>((ordinal * 43U) % 211U) +
          static_cast<float>(ordinal) * 0.0001F;
      const float exact =
          static_cast<float>((ordinal * 97U) % 223U) +
          static_cast<float>(ordinal) * 0.0002F;
      exact_distances[leaf][offset] = exact;
      input.push_back(QuantizedCandidate{
          approximate, exact, 90'000U + ordinal,
          TestLocation{leaf, offset}});
    }
  }

  std::size_t exact_distance_calls = 0;
  const auto exact_distance_batch =
      [&exact_distances, &exact_distance_calls](
          const std::vector<TestLocation> &locations) {
        std::vector<float> scores;
        scores.reserve(locations.size());
        for (TestLocation location : locations) {
          ++exact_distance_calls;
          scores.push_back(
              exact_distances.at(location.leaf).at(location.offset));
        }
        return scores;
      };
  constexpr std::size_t candidate_budget = 47;
  constexpr std::size_t final_k = 13;
  QuantizedResultSink<std::uint64_t, TestLocation,
                      decltype(exact_distance_batch)>
      sink(ResultSinkOptions{candidate_budget, 8, 64, 29, 7},
           exact_distance_batch);
  for (const QuantizedCandidate &candidate : input) {
    sink.emplace_back(candidate.approximate_distance, candidate.value,
                      candidate.location);
  }

  std::vector<std::uint64_t> actual(final_k);
  const std::size_t count = sink.finalize(actual.data(), final_k);
  actual.resize(count);
  const auto expected =
      quantized_reference(input, candidate_budget, final_k);
  check_equal(actual, expected,
              "quantized sink must rerank the bounded approximate set");
  check_equal(exact_distance_calls, candidate_budget,
              "exact rerank must not exceed the candidate budget");
}

void quantized_sink_can_recover_global_exact_topk() {
  const std::vector<QuantizedCandidate> input = {
      {1.0F, 90.0F, 1, {0, 0}},
      {2.0F, 80.0F, 2, {0, 1}},
      {3.0F, 1.0F, 3, {1, 0}},
      {4.0F, 2.0F, 4, {1, 1}},
  };
  const std::vector<std::vector<float>> exact_distances = {
      {90.0F, 80.0F}, {1.0F, 2.0F}};
  const auto exact_distance_batch =
      [&exact_distances](const std::vector<TestLocation> &locations) {
        std::vector<float> scores;
        scores.reserve(locations.size());
        for (TestLocation location : locations) {
          scores.push_back(
              exact_distances.at(location.leaf).at(location.offset));
        }
        return scores;
  };
  QuantizedResultSink<std::uint64_t, TestLocation,
                      decltype(exact_distance_batch)>
      sink(ResultSinkOptions{input.size(), 2, 8, 2, 1},
           exact_distance_batch);
  for (const QuantizedCandidate &candidate : input) {
    sink.emplace_back(candidate.approximate_distance, candidate.value,
                      candidate.location);
  }

  std::uint64_t results[2] = {};
  check_equal(sink.finalize(results, std::size(results)),
              std::size_t{2},
              "quantized sink must return the requested result count");
  check_equal(results[0], std::uint64_t{3},
              "exact rerank must be able to reverse approximate ordering");
  check_equal(results[1], std::uint64_t{4},
              "exact rerank must sort by exact distance");
}

void candidate_metadata_stays_bounded() {
  constexpr std::size_t candidate_budget = 8;
  constexpr std::size_t update_interval = 17;
  constexpr std::size_t input_count = 10'000;
  const ResultSinkOptions options{
      candidate_budget, 2, 8, 1, update_interval};

  ExactResultSink<std::uint64_t> exact_sink(options);
  const auto exact_distance_batch =
      [](const std::vector<TestLocation> &locations) {
        std::vector<float> scores;
        scores.reserve(locations.size());
        for (TestLocation location : locations) {
          scores.push_back(static_cast<float>(location.offset));
        }
        return scores;
  };
  QuantizedResultSink<std::uint64_t, TestLocation,
                      decltype(exact_distance_batch)>
      quantized_sink(options, exact_distance_batch);

  for (std::size_t i = 0; i < input_count; ++i) {
    exact_sink.emplace_back(1.0F, i);
    quantized_sink.emplace_back(1.0F, i, TestLocation{0, i});
    check(exact_sink.stored_value_count() <=
              candidate_budget + update_interval,
          "exact candidate metadata must remain interval-bounded");
    check(quantized_sink.stored_candidate_count() <=
              candidate_budget + update_interval,
          "quantized candidate metadata must remain interval-bounded");
  }

  std::uint64_t exact_result = 0;
  std::uint64_t quantized_result = 0;
  check_equal(exact_sink.finalize(&exact_result, 1), std::size_t{1},
              "bounded exact sink must finalize");
  check_equal(quantized_sink.finalize(&quantized_result, 1),
              std::size_t{1},
              "bounded quantized sink must finalize");
  check(exact_sink.stored_value_count() <= candidate_budget,
        "final exact metadata must not exceed candidate budget");
  check(quantized_sink.stored_candidate_count() <= candidate_budget,
        "final quantized metadata must not exceed candidate budget");
}

void memory_ivf_bbc_scans_leaf_offsets() {
  struct Leaf {
    std::vector<float> approximate;
    std::vector<float> exact;
    std::vector<std::uint64_t> values;
    std::vector<bool> valid;
  };
  const std::vector<Leaf> leaves = {
      {{1.0F, 2.0F, 3.0F, 4.0F},
       {100.0F, 90.0F, 80.0F, 70.0F},
       {10, 11, 12, 13},
       {true, true, false, true}},
      {{5.0F, 6.0F, 7.0F, 8.0F},
       {4.0F, 3.0F, 2.0F, 1.0F},
       {20, 21, 22, 23},
       {true, true, true, true}},
  };

  using Location = CandidateLocation<std::uint32_t>;
  const auto exact_distance_batch =
      [&leaves](const std::vector<Location> &locations) {
        std::vector<float> scores;
        scores.reserve(locations.size());
        for (Location location : locations) {
          scores.push_back(leaves.at(location.leaf_id)
                               .exact.at(location.local_offset));
        }
        return scores;
  };
  MemIvfBbc<std::uint64_t, std::uint32_t,
            decltype(exact_distance_batch)>
      index(ResultSinkOptions{4, 2, 8, 2,
                              std::numeric_limits<std::size_t>::max()},
            exact_distance_batch);
  auto accept_even = [](std::uint64_t value) {
    return value % 2 == 0;
  };

  for (std::uint32_t leaf_id = 0; leaf_id < leaves.size();
       ++leaf_id) {
    const Leaf &leaf = leaves[leaf_id];
    const std::size_t emitted = index.compute_all(
        leaf_id, leaf.values.size(),
        [&leaf](std::size_t offset) {
          return leaf.approximate.at(offset);
        },
        [&leaf](std::size_t offset) -> const std::uint64_t & {
          return leaf.values.at(offset);
        },
        [&leaf](std::size_t offset) {
          return leaf.valid.at(offset);
        },
        accept_even);
    check_equal(emitted, leaf_id == 0 ? std::size_t{1}
                                      : std::size_t{2},
                "memory leaf scan must apply null and value filters");
  }

  std::uint64_t results[2] = {};
  check_equal(index.finalize(results, std::size(results)),
              std::size_t{2},
              "memory IVF-BBC must return the requested results");
  check_equal(results[0], std::uint64_t{22},
              "exact rerank must preserve the leaf-local offset");
  check_equal(results[1], std::uint64_t{20},
              "exact rerank must preserve the leaf document id");
  check_equal(index.visited_leaf_count(), std::size_t{2},
              "memory IVF-BBC must track completed leaf boundaries");
}

void memory_ivf_bbc_updates_threshold_per_leaf() {
  using Location = CandidateLocation<std::uint32_t>;
  const auto exact_distance_batch =
      [](const std::vector<Location> &locations) {
        std::vector<float> scores;
        scores.reserve(locations.size());
        for (Location location : locations) {
          scores.push_back(static_cast<float>(location.local_offset));
        }
        return scores;
  };
  MemIvfBbc<std::uint32_t, std::uint32_t,
            decltype(exact_distance_batch)>
      index(ResultSinkOptions{
                4, 4, 16, 4,
                std::numeric_limits<std::size_t>::max()},
            exact_distance_batch);
  const std::vector<float> approximate = {
      0.0F, 1.0F, 2.0F, 3.0F, 0.1F,
      0.1F, 0.1F, 0.1F, 0.1F, 0.1F};
  auto accept_all = [](std::uint32_t) { return true; };

  index.compute_all(
      0, approximate.size(),
      [&approximate](std::size_t offset) {
        return approximate.at(offset);
      },
      [](std::size_t offset) {
        return static_cast<std::uint32_t>(offset);
      },
      [](std::size_t) { return true; }, accept_all);

  check(index.buffer().logical_threshold() <
            index.buffer().logical_bucket_count(),
        "finishing a leaf must update the BBC threshold");
  check_equal(index.visited_leaf_count(), std::size_t{1},
              "one compute_all call must finish one leaf");

  std::uint32_t result = 0;
  check_equal(index.finalize(&result, 1), std::size_t{1},
              "memory IVF-BBC must finalize after threshold update");
  index.reset();
  check_equal(index.visited_leaf_count(), std::size_t{0},
              "reset must clear visited leaf state");
}

struct FakeSearchOptions {
  std::size_t probes = 0;
};

struct FakePersistentOptions {
  std::uint32_t marker = 0;
};

struct FakeOpenOptions {
  bool modifiable = false;
};

struct FakeDocumentFactory {
  std::uint32_t created_id = 0;
  std::uint32_t created_marker = 0;
  std::size_t reserved_count = 0;
};

struct FakeDataSource {
  std::size_t count = 0;
};

struct FakePersistentLeaf {
  std::vector<float> approximate;
  std::vector<float> exact;
  std::vector<std::uint64_t> values;
  std::vector<bool> valid;
};

class FakePersistentStorage {
public:
  using Options = FakePersistentOptions;

  struct LeafHandle {
    std::uint32_t id;
    bool closed = false;
  };

  struct ExactLeafHandle {
    std::uint32_t id;
    bool closed = false;
  };

  static bool create(FakeDocumentFactory &factory, std::uint32_t id,
                     const Options &options, std::size_t count) {
    factory.created_id = id;
    factory.created_marker = options.marker;
    factory.reserved_count = count;
    return true;
  }

  explicit FakePersistentStorage(
      std::vector<FakePersistentLeaf> leaves,
      Options options = Options{})
      : options_(options), leaves_(std::move(leaves)) {}

  void open(const FakeOpenOptions &options) {
    ++lifecycle_open_count;
    opened_modifiable = options.modifiable;
  }

  void close() {
    ++lifecycle_close_count;
  }

  std::size_t build_from(FakeDataSource &source, int *,
                         int *, int *) {
    ++build_count;
    return source.count;
  }

  void emplace_back_in_closest_bucket(
      const float *, std::size_t dim, const std::uint64_t &value) {
    ++insert_count;
    last_insert_dimension = dim;
    last_insert_value = value;
  }

  void load_quantization_context() {
    ++quantization_load_count;
  }

  void load_transform_context() {
    ++transform_load_count;
  }

  const Options &options() const {
    return options_;
  }

  void adapt_search_options(FakeSearchOptions &options) {
    options.probes = std::min(options.probes, leaves_.size());
  }

  std::vector<std::uint32_t>
  select_leaf_documents(const float *, std::size_t,
                        const FakeSearchOptions &options) {
    std::vector<std::uint32_t> ids(options.probes);
    std::iota(ids.begin(), ids.end(), 0);
    return ids;
  }

  LeafHandle open_leaf(std::uint32_t id) {
    ++open_count;
    return LeafHandle{id, false};
  }

  void close_leaf(LeafHandle &leaf) {
    if (leaf.closed) {
      throw TestFailure("persistent leaf must close exactly once");
    }
    leaf.closed = true;
    ++close_count;
  }

  template <typename EmitCandidate>
  void scan_leaf(LeafHandle &leaf, const float *, std::size_t,
                 EmitCandidate &&emit_candidate) {
    ++scan_count;
    const FakePersistentLeaf &data = leaves_.at(leaf.id);
    for (std::size_t local_offset = 0;
         local_offset < data.values.size(); ++local_offset) {
      if (!data.valid.at(local_offset)) {
        continue;
      }
      emit_candidate(data.approximate.at(local_offset),
                     data.values.at(local_offset), local_offset);
    }
  }

  ExactLeafHandle open_exact_leaf(std::uint32_t id) {
    ++exact_open_count;
    return ExactLeafHandle{id, false};
  }

  void close_exact_leaf(ExactLeafHandle &leaf) {
    if (leaf.closed) {
      throw TestFailure("exact leaf must close exactly once");
    }
    leaf.closed = true;
    ++exact_close_count;
  }

  float exact_distance(const ExactLeafHandle &leaf, const float *,
                       std::size_t, std::size_t local_offset) {
    if (local_offset == throw_exact_offset) {
      throw std::runtime_error("exact distance failure");
    }
    ++exact_distance_count;
    return leaves_.at(leaf.id).exact.at(local_offset);
  }

  std::size_t open_count = 0;
  std::size_t close_count = 0;
  std::size_t scan_count = 0;
  std::size_t exact_open_count = 0;
  std::size_t exact_close_count = 0;
  std::size_t exact_distance_count = 0;
  std::size_t lifecycle_open_count = 0;
  std::size_t lifecycle_close_count = 0;
  std::size_t build_count = 0;
  std::size_t insert_count = 0;
  std::size_t quantization_load_count = 0;
  std::size_t transform_load_count = 0;
  std::size_t last_insert_dimension = 0;
  std::size_t throw_exact_offset =
      std::numeric_limits<std::size_t>::max();
  std::uint64_t last_insert_value = 0;
  bool opened_modifiable = false;

private:
  Options options_;
  std::vector<FakePersistentLeaf> leaves_;
};

void persistent_ivf_bbc_opens_scans_and_closes_leaves() {
  FakePersistentStorage storage({
      {{10.0F, 2.0F}, {100.0F, 1.0F}, {10, 11},
       {true, true}},
      {{1.0F, 3.0F}, {3.0F, 2.0F}, {20, 21},
       {true, true}},
      {{0.0F}, {0.0F}, {30}, {true}},
  });
  PersistentIvfBbc<float, std::uint32_t,
                   FakePersistentStorage>
      persistent(storage);
  const float query[] = {0.0F};
  auto exact_distances = persistent.make_exact_distances(query, 1);
  MemIvfBbc<std::uint64_t, std::uint32_t,
            decltype(exact_distances)>
      results(ResultSinkOptions{4, 2, 8, 2,
                                std::numeric_limits<std::size_t>::max()},
              exact_distances);
  FakeSearchOptions options{2};
  auto accept_all = [](std::uint64_t) { return true; };

  check_equal(persistent.compute_all(query, 1, results, options,
                                     accept_all),
              std::size_t{4},
              "persistent traversal must emit all selected candidates");
  std::uint64_t output[2] = {};
  check_equal(results.finalize(output, std::size(output)),
              std::size_t{2},
              "persistent traversal results must finalize");
  check_equal(output[0], std::uint64_t{11},
              "persistent exact rerank must use leaf-local offset");
  check_equal(output[1], std::uint64_t{21},
              "persistent exact rerank must use leaf document identity");
  check_equal(storage.open_count, std::size_t{2},
              "only probed leaf documents may be opened");
  check_equal(storage.scan_count, std::size_t{2},
              "each probed leaf must use one host scan");
  check_equal(storage.close_count, std::size_t{2},
              "every opened leaf document must be closed");
  check_equal(storage.exact_open_count, std::size_t{2},
              "exact rerank must open each retained leaf once");
  check_equal(storage.exact_close_count, std::size_t{2},
              "exact rerank must close each retained leaf once");
  check_equal(storage.exact_distance_count, std::size_t{4},
              "exact distance must run only for bounded candidates");
}

void randomized_persistent_quantized_differential() {
  struct ReferenceCandidate {
    float approximate;
    float exact;
    std::uint64_t value;
    std::uint32_t leaf_id;
  };

  std::uint64_t state = 0xd1b54a32d192ed03ULL;
  const auto next = [&state]() {
    state ^= state >> 12U;
    state ^= state << 25U;
    state ^= state >> 27U;
    return state * 0x2545f4914f6cdd1dULL;
  };

  for (std::size_t round = 0; round < 100; ++round) {
    const std::size_t leaf_count = 1 + next() % 12;
    const std::size_t probes = 1 + next() % leaf_count;
    std::vector<FakePersistentLeaf> leaves;
    leaves.reserve(leaf_count);
    std::vector<ReferenceCandidate> reference;
    std::size_t ordinal = 0;

    for (std::size_t leaf_id = 0; leaf_id < leaf_count; ++leaf_id) {
      FakePersistentLeaf leaf;
      const std::size_t entry_count = 1 + next() % 50;
      leaf.approximate.reserve(entry_count);
      leaf.exact.reserve(entry_count);
      leaf.values.reserve(entry_count);
      leaf.valid.reserve(entry_count);

      for (std::size_t local_offset = 0;
           local_offset < entry_count; ++local_offset, ++ordinal) {
        const float approximate =
            static_cast<float>(next() % 1000) +
            static_cast<float>(ordinal) * 0.0001F;
        const float exact = static_cast<float>(next() % 1000) +
                            static_cast<float>(ordinal) * 0.0001F;
        const std::uint64_t value =
            1'000'000ULL * round + ordinal;
        const bool valid = next() % 8 != 0;
        leaf.approximate.push_back(approximate);
        leaf.exact.push_back(exact);
        leaf.values.push_back(value);
        leaf.valid.push_back(valid);

        if (leaf_id < probes && valid && value % 3 != 0) {
          reference.push_back(ReferenceCandidate{
              approximate, exact, value,
              static_cast<std::uint32_t>(leaf_id)});
        }
      }
      leaves.push_back(std::move(leaf));
    }

    const std::size_t candidate_budget =
        reference.empty() ? 1 : 1 + next() % reference.size();
    const std::size_t final_k = 1 + next() % candidate_budget;
    std::sort(reference.begin(), reference.end(),
              [](const ReferenceCandidate &left,
                 const ReferenceCandidate &right) {
                return left.approximate < right.approximate;
              });
    reference.resize(
        std::min(candidate_budget, reference.size()));

    std::vector<bool> exact_leaf_seen(leaf_count, false);
    std::size_t expected_exact_leaf_count = 0;
    for (const ReferenceCandidate &candidate : reference) {
      if (!exact_leaf_seen[candidate.leaf_id]) {
        exact_leaf_seen[candidate.leaf_id] = true;
        ++expected_exact_leaf_count;
      }
    }
    const std::size_t expected_exact_distance_count = reference.size();

    std::sort(reference.begin(), reference.end(),
              [](const ReferenceCandidate &left,
                 const ReferenceCandidate &right) {
                return left.exact < right.exact;
              });
    reference.resize(std::min(final_k, reference.size()));
    std::vector<std::uint64_t> expected;
    expected.reserve(reference.size());
    for (const ReferenceCandidate &candidate : reference) {
      expected.push_back(candidate.value);
    }

    FakePersistentStorage storage(std::move(leaves));
    PersistentIvfBbc<float, std::uint32_t,
                     FakePersistentStorage>
        persistent(storage);
    const float query[] = {0.0F};
    auto exact_distances = persistent.make_exact_distances(query, 1);
    MemIvfBbc<std::uint64_t, std::uint32_t,
              decltype(exact_distances)>
        results(ResultSinkOptions{
                    candidate_budget, 4, 64,
                    1 + next() % 17, 1 + next() % 11},
                exact_distances);
    FakeSearchOptions search_options{probes};
    auto filter = [](std::uint64_t value) {
      return value % 3 != 0;
    };

    persistent.compute_all(query, 1, results, search_options, filter);
    std::vector<std::uint64_t> actual(final_k);
    const std::size_t result_count =
        results.finalize(actual.data(), final_k);
    actual.resize(result_count);

    check_equal(actual, expected,
                "persistent quantized result must match two-stage sort");
    check_equal(storage.open_count, probes,
                "persistent differential must open every probed leaf");
    check_equal(storage.scan_count, probes,
                "persistent differential must scan every probed leaf once");
    check_equal(storage.close_count, probes,
                "persistent differential must close every probed leaf");
    check_equal(storage.exact_distance_count,
                expected_exact_distance_count,
                "persistent differential must bound exact distances");
    check_equal(storage.exact_open_count,
                expected_exact_leaf_count,
                "persistent differential must group exact reads by leaf");
    check_equal(storage.exact_close_count,
                expected_exact_leaf_count,
                "persistent differential must close grouped exact reads");
  }
}

void persistent_ivf_bbc_closes_leaf_on_scan_failure() {
  FakePersistentStorage storage({
      {{1.0F}, {1.0F}, {10}, {true}},
  });
  PersistentIvfBbc<float, std::uint32_t,
                   FakePersistentStorage>
      persistent(storage);
  const float query[] = {0.0F};
  auto exact_distances = persistent.make_exact_distances(query, 1);
  MemIvfBbc<std::uint64_t, std::uint32_t,
            decltype(exact_distances)>
      results(ResultSinkOptions{1, 1, 1, 1, 1}, exact_distances);
  FakeSearchOptions options{1};
  auto reject_with_error = [](std::uint64_t) -> bool {
    throw std::runtime_error("filter failure");
  };

  bool failed = false;
  try {
    persistent.compute_all(query, 1, results, options,
                           reject_with_error);
  } catch (const std::runtime_error &) {
    failed = true;
  }
  check(failed, "persistent traversal must propagate scan failures");
  check_equal(storage.open_count, std::size_t{1},
              "failing scan must open one leaf");
  check_equal(storage.scan_count, std::size_t{1},
              "failing scan must enter one host scan");
  check_equal(storage.close_count, std::size_t{1},
              "failing scan must still close its leaf");
}

void persistent_ivf_bbc_closes_exact_leaf_on_rerank_failure() {
  FakePersistentStorage storage({
      {{1.0F, 2.0F}, {1.0F, 2.0F}, {10, 20},
       {true, true}},
  });
  PersistentIvfBbc<float, std::uint32_t,
                   FakePersistentStorage>
      persistent(storage);
  const float query[] = {0.0F};
  auto exact_distances = persistent.make_exact_distances(query, 1);
  MemIvfBbc<std::uint64_t, std::uint32_t,
            decltype(exact_distances)>
      results(ResultSinkOptions{2, 1, 2, 2, 1}, exact_distances);
  FakeSearchOptions options{1};
  auto accept_all = [](std::uint64_t) { return true; };
  check_equal(persistent.compute_all(query, 1, results, options,
                                     accept_all),
              std::size_t{2},
              "rerank failure setup must collect both candidates");

  storage.throw_exact_offset = 1;
  std::uint64_t output = 0;
  bool failed = false;
  try {
    results.finalize(&output, 1);
  } catch (const std::runtime_error &) {
    failed = true;
  }
  check(failed, "persistent rerank must propagate distance failures");
  check_equal(storage.exact_open_count, std::size_t{1},
              "failing rerank must open one exact leaf");
  check_equal(storage.exact_close_count, std::size_t{1},
              "failing rerank must still close its exact leaf");
}

void ivf_bbc_facade_matches_subindex_api_shape() {
  using Subindex =
      IvfBbc<float, std::uint64_t, std::uint32_t,
             FakePersistentStorage>;

  FakeDocumentFactory factory;
  const FakePersistentOptions create_options{71};
  check(Subindex::create(factory, 19, create_options, 23),
        "subindex create must report host creation success");
  check_equal(factory.created_id, std::uint32_t{19},
              "subindex create must forward the document id");
  check_equal(factory.created_marker, std::uint32_t{71},
              "subindex create must forward persistent options");
  check_equal(factory.reserved_count, std::size_t{23},
              "subindex create must forward the reserved count");

  Subindex subindex(
      FakePersistentStorage(
          {{{2.0F, 1.0F}, {20.0F, 10.0F}, {20, 10},
            {true, true}}},
          FakePersistentOptions{83}));
  subindex.open(FakeOpenOptions{true});
  check_equal(subindex.host_storage().lifecycle_open_count,
              std::size_t{1},
              "subindex open must forward to persistent storage");
  check(subindex.host_storage().opened_modifiable,
        "subindex open must preserve write intent");

  FakeDataSource source{9};
  int runner = 0;
  int memory_statistics = 0;
  int time_statistics = 0;
  check_equal(subindex.build_from(source, &runner, &memory_statistics,
                                  &time_statistics),
              std::size_t{9},
              "subindex build_from must return the host build count");
  check_equal(subindex.host_storage().build_count, std::size_t{1},
              "subindex build_from must execute once");

  const float inserted[] = {1.0F, 2.0F, 3.0F};
  subindex.emplace_back_in_closest_bucket(inserted, std::size(inserted),
                                          99);
  check_equal(subindex.host_storage().insert_count, std::size_t{1},
              "subindex insertion must forward once");
  check_equal(subindex.host_storage().last_insert_dimension,
              std::size(inserted),
              "subindex insertion must forward vector dimension");
  check_equal(subindex.host_storage().last_insert_value,
              std::uint64_t{99},
              "subindex insertion must preserve external value");

  subindex.load_quantization_context();
  subindex.load_transform_context();
  check_equal(subindex.host_storage().quantization_load_count,
              std::size_t{1},
              "subindex must expose quantization context loading");
  check_equal(subindex.host_storage().transform_load_count,
              std::size_t{1},
              "subindex must expose transform context loading");
  check_equal(subindex.options().marker, std::uint32_t{83},
              "subindex options must come from persistent metadata");

  const float query[] = {0.0F};
  auto exact_distances = subindex.make_exact_distances(query, 1);
  MemIvfBbc<std::uint64_t, std::uint32_t,
            decltype(exact_distances)>
      results(ResultSinkOptions{2, 2, 8, 2, 1}, exact_distances);
  FakeSearchOptions search_options{1};
  auto accept_all = [](std::uint64_t) { return true; };
  check_equal(subindex.compute_all(query, 1, results, search_options,
                                   accept_all),
              std::size_t{2},
              "subindex compute_all must scan selected leaves");
  std::uint64_t output = 0;
  check_equal(results.finalize(&output, 1), std::size_t{1},
              "subindex query state must finalize");
  check_equal(output, std::uint64_t{10},
              "subindex exact rerank must retain leaf-local identity");

  subindex.close();
  check_equal(subindex.host_storage().lifecycle_close_count,
              std::size_t{1},
              "subindex close must forward to persistent storage");
}

template <typename Callable>
void expect_invalid_argument(Callable &&callable,
                             const std::string &message) {
  try {
    callable();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw TestFailure(message);
}

void rejects_invalid_configuration() {
  expect_invalid_argument(
      [] { TopKBufferSoA buffer(0, 1, 1); },
      "zero candidate budget must be rejected");
  expect_invalid_argument(
      [] { TopKBufferSoA buffer(1, 0, 1); },
      "zero physical bucket count must be rejected");
  expect_invalid_argument(
      [] { TopKBufferSoA buffer(1, 1, 0); },
      "zero logical bucket count must be rejected");
  expect_invalid_argument(
      [] { TopKBufferSoA buffer(1, 2, 1); },
      "physical bucket count above logical count must be rejected");
}

using Test = std::pair<const char *, void (*)()>;

} // namespace

int main() {
  const std::vector<Test> tests = {
      {"BuildsMonotonicCodebook", builds_monotonic_codebook},
      {"MatchesFullSortForExactDistances",
       matches_full_sort_for_exact_distances},
      {"AcceptsLateCloserCandidates", accepts_late_closer_candidates},
      {"CandidateBudgetIsIndependentFromFinalK",
       candidate_budget_is_independent_from_final_k},
      {"RandomizedExactDifferential", randomized_exact_differential},
      {"HandlesFewerCandidatesThanBudget",
       handles_fewer_candidates_than_budget},
      {"HandlesAllEqualSampleDistances",
       handles_all_equal_sample_distances},
      {"ClampsDistancesOutsideSampleRange",
       clamps_distances_outside_sample_range},
      {"PrunesThresholdBucketToCandidateBudget",
       prunes_threshold_bucket_to_candidate_budget},
      {"ResetClearsQueryState", reset_clears_query_state},
      {"FinalKZeroReturnsWithoutOutputAccess",
       final_k_zero_returns_without_output_access},
      {"FinalizedSinkRequiresResetBeforeReuse",
       finalized_sink_requires_reset_before_reuse},
      {"SupportsNonUint32Values", supports_non_uint32_values},
      {"QuantizedSinkReranksBoundedCandidates",
       quantized_sink_reranks_bounded_candidates},
      {"QuantizedSinkCanRecoverGlobalExactTopk",
       quantized_sink_can_recover_global_exact_topk},
      {"CandidateMetadataStaysBounded",
       candidate_metadata_stays_bounded},
      {"MemoryIvfBbcScansLeafOffsets",
       memory_ivf_bbc_scans_leaf_offsets},
      {"MemoryIvfBbcUpdatesThresholdPerLeaf",
       memory_ivf_bbc_updates_threshold_per_leaf},
      {"PersistentIvfBbcOpensScansAndClosesLeaves",
       persistent_ivf_bbc_opens_scans_and_closes_leaves},
      {"RandomizedPersistentQuantizedDifferential",
       randomized_persistent_quantized_differential},
      {"PersistentIvfBbcClosesLeafOnScanFailure",
       persistent_ivf_bbc_closes_leaf_on_scan_failure},
      {"PersistentIvfBbcClosesExactLeafOnRerankFailure",
       persistent_ivf_bbc_closes_exact_leaf_on_rerank_failure},
      {"IvfBbcFacadeMatchesSubindexApiShape",
       ivf_bbc_facade_matches_subindex_api_shape},
      {"RejectsInvalidConfiguration", rejects_invalid_configuration},
  };

  std::size_t failures = 0;
  for (const auto &[name, test] : tests) {
    try {
      test();
      std::cout << "[PASS] " << name << '\n';
    } catch (const std::exception &error) {
      ++failures;
      std::cerr << "[FAIL] " << name << ": " << error.what() << '\n';
    }
  }

  if (failures != 0) {
    std::cerr << failures << " test(s) failed\n";
    return 1;
  }
  return 0;
}
