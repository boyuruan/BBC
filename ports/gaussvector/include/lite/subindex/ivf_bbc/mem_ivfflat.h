#pragma once

#include <cstddef>
#include <stdexcept>
#include <utility>

#include <lite/subindex/ivf_bbc/quantized_result_sink.h>

namespace annlite::ivf_bbc {

template <typename DocumentID> struct CandidateLocation {
  DocumentID leaf_id;
  std::size_t local_offset;
};

// Query-local in-memory BBC pipeline. The persistent IVF sibling keeps
// storage traversal and iterator ownership; this class owns candidate
// collection, per-leaf threshold updates, and exact rerank.
template <typename ValueType, typename DocumentID,
          typename ExactDistances>
class MemIvfBbc {
public:
  using Location = CandidateLocation<DocumentID>;

  MemIvfBbc(ResultSinkOptions options, ExactDistances exact_distances)
      : sink_(options, std::move(exact_distances)) {}

  template <typename ApproximateDistanceAt, typename ValueAt,
            typename IsValidAt, typename ValueFilter>
  std::size_t compute_all(
      DocumentID leaf_id, std::size_t count,
      ApproximateDistanceAt &&approximate_distance_at,
      ValueAt &&value_at, IsValidAt &&is_valid_at,
      ValueFilter &value_filter) {
    require_collecting();

    std::size_t emitted = 0;
    for (std::size_t local_offset = 0; local_offset < count;
         ++local_offset) {
      if (!is_valid_at(local_offset)) {
        continue;
      }

      const auto &value = value_at(local_offset);
      if (!value_filter(value)) {
        continue;
      }

      emplace_back(approximate_distance_at(local_offset), value,
                   leaf_id, local_offset);
      ++emitted;
    }
    finish_leaf();
    return emitted;
  }

  void emplace_back(float approximate_distance,
                    const ValueType &value, DocumentID leaf_id,
                    std::size_t local_offset) {
    require_collecting();
    sink_.emplace_back(approximate_distance, value,
                       Location{leaf_id, local_offset});
  }

  void finish_leaf() {
    require_collecting();
    sink_.update_threshold();
    ++visited_leaf_count_;
  }

  std::size_t finalize(ValueType *results, std::size_t final_k) {
    require_collecting();
    const std::size_t result_count = sink_.finalize(results, final_k);
    finalized_ = true;
    return result_count;
  }

  void reset() {
    sink_.reset();
    visited_leaf_count_ = 0;
    finalized_ = false;
  }

  [[nodiscard]] std::size_t visited_leaf_count() const {
    return visited_leaf_count_;
  }

  [[nodiscard]] const TopKBufferSoA &buffer() const {
    return sink_.buffer();
  }

private:
  void require_collecting() const {
    if (finalized_) {
      throw std::logic_error(
          "IVF-BBC query must be reset before reuse");
    }
  }

  QuantizedResultSink<ValueType, Location, ExactDistances> sink_;
  std::size_t visited_leaf_count_ = 0;
  bool finalized_ = false;
};

} // namespace annlite::ivf_bbc
