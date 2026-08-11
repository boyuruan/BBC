#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include <lite/subindex/ivf_bbc/bbc_rerank.h>
#include <lite/subindex/ivf_bbc/topk_buffer_soa.h>

namespace annlite::ivf_bbc {

struct ResultSinkOptions {
  std::size_t candidate_budget;
  std::uint32_t physical_bucket_count = 80;
  std::uint32_t logical_bucket_count = 256;
  std::size_t sample_size = 4096;
  std::size_t threshold_update_interval = 1024;
};

using ExactResultSinkOptions = ResultSinkOptions;

template <typename Value> class ExactResultSink {
public:
  explicit ExactResultSink(ResultSinkOptions options)
      : options_(options),
        buffer_(options.candidate_budget, options.physical_bucket_count,
                options.logical_bucket_count) {
    detail::require(options_.sample_size > 0,
                    "BBC sample size must be positive");
    detail::require(options_.threshold_update_interval > 0,
                    "BBC threshold update interval must be positive");
    pending_.reserve(options_.sample_size);
    values_.reserve(options_.candidate_budget);
  }

  void emplace_back(float distance, const Value &value) {
    if (finalized_) {
      throw std::logic_error(
          "cannot append to a finalized BBC result sink");
    }
    detail::require_finite(distance, "candidate distance must be finite");
    if (!buffer_.calibrated()) {
      pending_.push_back(PendingCandidate{distance, value});
      if (pending_.size() >= options_.sample_size) {
        calibrate_and_replay();
      }
      return;
    }
    insert_candidate(distance, value);
  }

  std::size_t finalize(Value *results, std::size_t final_k) {
    if (finalized_) {
      throw std::logic_error("BBC result sink is already finalized");
    }
    if (final_k == 0) {
      finalized_ = true;
      return 0;
    }
    detail::require(final_k <= options_.candidate_budget,
                    "final k must not exceed candidate budget");

    if (!buffer_.calibrated()) {
      if (pending_.empty()) {
        finalized_ = true;
        return 0;
      }
      calibrate_and_replay();
    }
    buffer_.update_threshold();
    compact_values();

    const auto value_at = [this](std::uint32_t ordinal) -> const Value & {
      if (ordinal >= values_.size()) {
        throw std::out_of_range("BBC candidate ordinal is out of range");
      }
      return values_[ordinal];
    };
    const std::size_t result_count =
        select_exact<Value>(buffer_, final_k, value_at, results);
    finalized_ = true;
    return result_count;
  }

  void reset() {
    pending_.clear();
    values_.clear();
    candidates_since_threshold_update_ = 0;
    finalized_ = false;
    buffer_.reset();
  }

  [[nodiscard]] const TopKBufferSoA &buffer() const {
    return buffer_;
  }

  [[nodiscard]] std::size_t stored_value_count() const {
    return values_.size();
  }

private:
  struct PendingCandidate {
    float distance;
    Value value;
  };

  void calibrate_and_replay() {
    std::vector<float> sample_distances;
    sample_distances.reserve(pending_.size());
    for (const PendingCandidate &candidate : pending_) {
      sample_distances.push_back(candidate.distance);
    }
    buffer_.build_codebook(sample_distances.data(), sample_distances.size());

    std::vector<PendingCandidate> replay;
    replay.swap(pending_);
    for (const PendingCandidate &candidate : replay) {
      insert_candidate(candidate.distance, candidate.value);
    }
  }

  void insert_candidate(float distance, const Value &value) {
    detail::require(values_.size() <
                        static_cast<std::size_t>(
                            std::numeric_limits<std::uint32_t>::max()),
                    "BBC candidate ordinal space is exhausted");

    values_.push_back(value);
    const auto ordinal =
        static_cast<std::uint32_t>(values_.size() - 1);
    if (!buffer_.try_push(distance, ordinal)) {
      values_.pop_back();
    }

    ++candidates_since_threshold_update_;
    if (candidates_since_threshold_update_ >=
        options_.threshold_update_interval) {
      buffer_.update_threshold();
      compact_values();
      candidates_since_threshold_update_ = 0;
    }
  }

  void compact_values() {
    if (values_.size() == buffer_.retained_size()) {
      return;
    }

    const std::uint32_t invalid =
        std::numeric_limits<std::uint32_t>::max();
    std::vector<std::uint32_t> remap(values_.size(), invalid);
    std::vector<Value> retained;
    retained.reserve(buffer_.retained_size());
    for (const Bucket &bucket : buffer_.buckets()) {
      for (std::uint32_t ordinal : bucket.ordinals) {
        if (ordinal >= values_.size() || remap[ordinal] != invalid) {
          throw std::logic_error(
              "BBC retained value ordinal is invalid");
        }
        remap[ordinal] =
            static_cast<std::uint32_t>(retained.size());
        retained.push_back(values_[ordinal]);
      }
    }
    if (retained.size() != buffer_.retained_size()) {
      throw std::logic_error(
          "BBC retained value count does not match the buffer");
    }
    buffer_.remap_ordinals([&remap, invalid](std::uint32_t ordinal) {
      if (ordinal >= remap.size() || remap[ordinal] == invalid) {
        throw std::logic_error(
            "BBC value ordinal cannot be compacted");
      }
      return remap[ordinal];
    });
    values_.swap(retained);
  }

  ResultSinkOptions options_;
  TopKBufferSoA buffer_;
  std::vector<PendingCandidate> pending_;
  std::vector<Value> values_;
  std::size_t candidates_since_threshold_update_ = 0;
  bool finalized_ = false;
};

} // namespace annlite::ivf_bbc
