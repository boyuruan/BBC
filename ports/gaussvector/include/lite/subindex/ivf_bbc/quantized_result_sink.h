#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include <lite/subindex/ivf_bbc/exact_result_sink.h>

namespace annlite::ivf_bbc {

template <typename Value, typename Location, typename ExactDistances>
class QuantizedResultSink {
public:
  QuantizedResultSink(ResultSinkOptions options,
                      ExactDistances exact_distances)
      : options_(options),
        buffer_(options.candidate_budget, options.physical_bucket_count,
                options.logical_bucket_count),
        exact_distances_(std::move(exact_distances)) {
    detail::require(options_.sample_size > 0,
                    "BBC sample size must be positive");
    detail::require(options_.threshold_update_interval > 0,
                    "BBC threshold update interval must be positive");
    pending_.reserve(options_.sample_size);
    candidates_.reserve(options_.candidate_budget);
  }

  void emplace_back(float approximate_distance, const Value &value,
                    const Location &location) {
    if (finalized_) {
      throw std::logic_error(
          "cannot append to a finalized BBC result sink");
    }
    detail::require_finite(approximate_distance,
                           "approximate candidate distance must be finite");

    if (!buffer_.calibrated()) {
      pending_.push_back(
          PendingCandidate{approximate_distance, value, location});
      if (pending_.size() >= options_.sample_size) {
        calibrate_and_replay();
      }
      return;
    }
    insert_candidate(approximate_distance, value, location);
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
    compact_candidates();

    std::vector<ScoredOrdinal> candidates =
        select_bounded_approximate_candidates(buffer_);
    std::vector<Location> locations;
    locations.reserve(candidates.size());
    for (const ScoredOrdinal &candidate : candidates) {
      locations.push_back(candidate_at(candidate.ordinal).location);
    }
    const auto exact_scores = exact_distances_(locations);
    if (exact_scores.size() != candidates.size()) {
      throw std::logic_error(
          "exact distance batch returned a different candidate count");
    }
    for (std::size_t i = 0; i < candidates.size(); ++i) {
      candidates[i].distance = exact_scores[i];
    }

    const auto value_at = [this](std::uint32_t ordinal) -> const Value & {
      return candidate_at(ordinal).value;
    };
    const std::size_t result_count =
        select_scored_candidates<Value>(
            std::move(candidates), final_k, value_at, results);
    finalized_ = true;
    return result_count;
  }

  void update_threshold() {
    if (finalized_) {
      throw std::logic_error(
          "cannot update a finalized BBC result sink");
    }
    if (!buffer_.calibrated()) {
      return;
    }
    buffer_.update_threshold();
    compact_candidates();
    candidates_since_threshold_update_ = 0;
  }

  void reset() {
    pending_.clear();
    candidates_.clear();
    candidates_since_threshold_update_ = 0;
    finalized_ = false;
    buffer_.reset();
  }

  [[nodiscard]] const TopKBufferSoA &buffer() const {
    return buffer_;
  }

  [[nodiscard]] std::size_t stored_candidate_count() const {
    return candidates_.size();
  }

private:
  struct Candidate {
    Value value;
    Location location;
  };

  struct PendingCandidate {
    float approximate_distance;
    Value value;
    Location location;
  };

  [[nodiscard]] const Candidate &
  candidate_at(std::uint32_t ordinal) const {
    if (ordinal >= candidates_.size()) {
      throw std::out_of_range("BBC candidate ordinal is out of range");
    }
    return candidates_[ordinal];
  }

  void calibrate_and_replay() {
    std::vector<float> sample_distances;
    sample_distances.reserve(pending_.size());
    for (const PendingCandidate &candidate : pending_) {
      sample_distances.push_back(candidate.approximate_distance);
    }
    buffer_.build_codebook(sample_distances.data(),
                           sample_distances.size());

    std::vector<PendingCandidate> replay;
    replay.swap(pending_);
    for (const PendingCandidate &candidate : replay) {
      insert_candidate(candidate.approximate_distance, candidate.value,
                       candidate.location);
    }
  }

  void insert_candidate(float approximate_distance, const Value &value,
                        const Location &location) {
    detail::require(candidates_.size() <
                        static_cast<std::size_t>(
                            std::numeric_limits<std::uint32_t>::max()),
                    "BBC candidate ordinal space is exhausted");

    candidates_.push_back(Candidate{value, location});
    const auto ordinal =
        static_cast<std::uint32_t>(candidates_.size() - 1);
    if (!buffer_.try_push(approximate_distance, ordinal)) {
      candidates_.pop_back();
    }

    ++candidates_since_threshold_update_;
    if (candidates_since_threshold_update_ >=
        options_.threshold_update_interval) {
      buffer_.update_threshold();
      compact_candidates();
      candidates_since_threshold_update_ = 0;
    }
  }

  void compact_candidates() {
    if (candidates_.size() == buffer_.retained_size()) {
      return;
    }

    const std::uint32_t invalid =
        std::numeric_limits<std::uint32_t>::max();
    std::vector<std::uint32_t> remap(candidates_.size(), invalid);
    std::vector<Candidate> retained;
    retained.reserve(buffer_.retained_size());
    for (const Bucket &bucket : buffer_.buckets()) {
      for (std::uint32_t ordinal : bucket.ordinals) {
        if (ordinal >= candidates_.size() ||
            remap[ordinal] != invalid) {
          throw std::logic_error(
              "BBC retained candidate ordinal is invalid");
        }
        remap[ordinal] =
            static_cast<std::uint32_t>(retained.size());
        retained.push_back(candidates_[ordinal]);
      }
    }
    if (retained.size() != buffer_.retained_size()) {
      throw std::logic_error(
          "BBC retained candidate count does not match the buffer");
    }
    buffer_.remap_ordinals([&remap, invalid](std::uint32_t ordinal) {
      if (ordinal >= remap.size() || remap[ordinal] == invalid) {
        throw std::logic_error(
            "BBC candidate ordinal cannot be compacted");
      }
      return remap[ordinal];
    });
    candidates_.swap(retained);
  }

  ResultSinkOptions options_;
  TopKBufferSoA buffer_;
  ExactDistances exact_distances_;
  std::vector<PendingCandidate> pending_;
  std::vector<Candidate> candidates_;
  std::size_t candidates_since_threshold_update_ = 0;
  bool finalized_ = false;
};

} // namespace annlite::ivf_bbc
