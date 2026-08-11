#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include <lite/subindex/ivf_bbc/topk_buffer_soa.h>

namespace annlite::ivf_bbc {

struct ScoredOrdinal {
  float distance;
  std::uint32_t ordinal;
};

struct DistanceLess {
  bool operator()(const ScoredOrdinal &left,
                  const ScoredOrdinal &right) const {
    return left.distance < right.distance;
  }
};

inline std::vector<ScoredOrdinal>
select_bounded_approximate_candidates(const TopKBufferSoA &buffer) {
  std::vector<ScoredOrdinal> candidates;
  const auto &buckets = buffer.buckets();
  const std::uint32_t bucket_limit =
      std::min(buffer.physical_threshold(),
               static_cast<std::uint32_t>(buckets.size()));

  std::size_t candidate_count = 0;
  for (std::uint32_t i = 0; i < bucket_limit; ++i) {
    candidate_count += buckets[i].size();
  }
  candidates.reserve(candidate_count);

  for (std::uint32_t i = 0; i < bucket_limit; ++i) {
    const Bucket &bucket = buckets[i];
    if (bucket.distances.size() != bucket.ordinals.size()) {
      throw std::logic_error("BBC bucket arrays have different sizes");
    }
    for (std::size_t j = 0; j < bucket.size(); ++j) {
      candidates.push_back(
          ScoredOrdinal{bucket.distances[j], bucket.ordinals[j]});
    }
  }

  const std::size_t selected_count =
      std::min(buffer.candidate_budget(), candidates.size());
  if (selected_count < candidates.size()) {
    const auto nth =
        candidates.begin() + static_cast<std::ptrdiff_t>(selected_count);
    std::nth_element(candidates.begin(), nth, candidates.end(),
                     DistanceLess{});
    candidates.resize(selected_count);
  }
  return candidates;
}

template <typename Value, typename ValueAt>
std::size_t select_scored_candidates(
    std::vector<ScoredOrdinal> candidates, std::size_t final_k,
    ValueAt &&value_at, Value *results) {
  if (final_k == 0) {
    return 0;
  }

  for (ScoredOrdinal &candidate : candidates) {
    if (!std::isfinite(candidate.distance)) {
      throw std::invalid_argument(
          "reranked candidate distance must be finite");
    }
  }

  const std::size_t result_count = std::min(final_k, candidates.size());
  if (result_count == 0) {
    return 0;
  }
  if (results == nullptr) {
    throw std::invalid_argument("result buffer must not be null");
  }

  if (result_count < candidates.size()) {
    const auto nth =
        candidates.begin() + static_cast<std::ptrdiff_t>(result_count);
    std::nth_element(candidates.begin(), nth, candidates.end(),
                     DistanceLess{});
    candidates.resize(result_count);
  }
  std::sort(candidates.begin(), candidates.end(), DistanceLess{});

  for (std::size_t i = 0; i < result_count; ++i) {
    results[i] = value_at(candidates[i].ordinal);
  }
  return result_count;
}

template <typename Value, typename ScoreAt, typename ValueAt>
std::size_t select_reranked(const TopKBufferSoA &buffer,
                            std::size_t final_k, ScoreAt &&score_at,
                            ValueAt &&value_at, Value *results) {
  std::vector<ScoredOrdinal> candidates =
      select_bounded_approximate_candidates(buffer);
  for (ScoredOrdinal &candidate : candidates) {
    candidate.distance = score_at(candidate.ordinal);
  }
  return select_scored_candidates<Value>(
      std::move(candidates), final_k, std::forward<ValueAt>(value_at),
      results);
}

template <typename Value, typename ValueAt>
std::size_t select_exact(const TopKBufferSoA &buffer, std::size_t final_k,
                         ValueAt &&value_at, Value *results) {
  std::vector<float> distances;
  distances.resize(buffer.retained_size(),
                   std::numeric_limits<float>::quiet_NaN());
  for (const Bucket &bucket : buffer.buckets()) {
    if (bucket.distances.size() != bucket.ordinals.size()) {
      throw std::logic_error("BBC bucket arrays have different sizes");
    }
    for (std::size_t i = 0; i < bucket.size(); ++i) {
      const std::uint32_t ordinal = bucket.ordinals[i];
      if (ordinal >= distances.size()) {
        throw std::logic_error("BBC candidate ordinal is out of range");
      }
      distances[ordinal] = bucket.distances[i];
    }
  }

  const auto score_at = [&distances](std::uint32_t ordinal) {
    if (ordinal >= distances.size()) {
      throw std::out_of_range("BBC candidate ordinal is out of range");
    }
    return distances[ordinal];
  };
  return select_reranked<Value>(buffer, final_k, score_at,
                                std::forward<ValueAt>(value_at), results);
}

} // namespace annlite::ivf_bbc
