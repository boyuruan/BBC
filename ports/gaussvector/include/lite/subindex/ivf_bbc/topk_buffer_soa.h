#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace annlite::ivf_bbc {

namespace detail {

inline void require(bool condition, const char *message) {
  if (!condition) {
    throw std::invalid_argument(message);
  }
}

inline void require_finite(float value, const char *message) {
  require(std::isfinite(value), message);
}

} // namespace detail

struct Bucket {
  std::vector<float> distances;
  std::vector<std::uint32_t> ordinals;

  void reserve(std::size_t capacity) {
    distances.reserve(capacity);
    ordinals.reserve(capacity);
  }

  void clear() {
    distances.clear();
    ordinals.clear();
  }

  void push(float distance, std::uint32_t ordinal) {
    distances.push_back(distance);
    ordinals.push_back(ordinal);
  }

  void prune_to_best(std::size_t keep) {
    if (keep >= size()) {
      return;
    }
    if (keep == 0) {
      clear();
      return;
    }

    std::vector<std::size_t> indices(size());
    for (std::size_t i = 0; i < indices.size(); ++i) {
      indices[i] = i;
    }
    const auto better = [this](std::size_t left, std::size_t right) {
      if (distances[left] != distances[right]) {
        return distances[left] < distances[right];
      }
      return ordinals[left] < ordinals[right];
    };
    const auto nth =
        indices.begin() + static_cast<std::ptrdiff_t>(keep);
    std::nth_element(indices.begin(), nth, indices.end(), better);
    indices.resize(keep);

    std::vector<float> kept_distances;
    std::vector<std::uint32_t> kept_ordinals;
    kept_distances.reserve(keep);
    kept_ordinals.reserve(keep);
    for (std::size_t index : indices) {
      kept_distances.push_back(distances[index]);
      kept_ordinals.push_back(ordinals[index]);
    }
    distances.swap(kept_distances);
    ordinals.swap(kept_ordinals);
  }

  [[nodiscard]] std::size_t size() const {
    return ordinals.size();
  }
};

class TopKBufferSoA {
public:
  TopKBufferSoA(std::size_t candidate_budget,
                std::uint32_t physical_bucket_count,
                std::uint32_t logical_bucket_count)
      : candidate_budget_(candidate_budget),
        physical_bucket_count_(physical_bucket_count),
        logical_bucket_count_(logical_bucket_count),
        logical_threshold_(logical_bucket_count),
        physical_threshold_(physical_bucket_count),
        logical_to_physical_(logical_bucket_count),
        buckets_(physical_bucket_count) {
    detail::require(candidate_budget_ > 0,
                    "candidate budget must be positive");
    detail::require(physical_bucket_count_ > 0,
                    "physical bucket count must be positive");
    detail::require(logical_bucket_count_ > 0,
                    "logical bucket count must be positive");
    detail::require(physical_bucket_count_ <= logical_bucket_count_,
                    "physical bucket count must not exceed logical buckets");

    const std::size_t reserve_per_bucket =
        candidate_budget_ / physical_bucket_count_ +
        (candidate_budget_ % physical_bucket_count_ != 0 ? 1 : 0);
    for (auto &bucket : buckets_) {
      bucket.reserve(reserve_per_bucket);
    }
  }

  TopKBufferSoA(const TopKBufferSoA &) = delete;
  TopKBufferSoA &operator=(const TopKBufferSoA &) = delete;
  TopKBufferSoA(TopKBufferSoA &&) noexcept = default;
  TopKBufferSoA &operator=(TopKBufferSoA &&) noexcept = default;
  ~TopKBufferSoA() = default;

  void reset() {
    for (auto &bucket : buckets_) {
      bucket.clear();
    }
    std::fill(logical_to_physical_.begin(), logical_to_physical_.end(), 0);
    logical_threshold_ = logical_bucket_count_;
    physical_threshold_ = physical_bucket_count_;
    lower_ = 0.0;
    upper_ = 0.0;
    delta_ = 0.0;
    calibrated_ = false;
    retained_size_ = 0;
  }

  void build_codebook(const float *sample_distances,
                      std::size_t sample_count) {
    detail::require(sample_count > 0, "sample count must be positive");
    detail::require(sample_distances != nullptr,
                    "sample distances must not be null");

    reset();

    std::vector<float> calibration;
    calibration.reserve(sample_count);
    for (std::size_t i = 0; i < sample_count; ++i) {
      detail::require_finite(sample_distances[i],
                             "sample distance must be finite");
      calibration.push_back(sample_distances[i]);
    }

    if (calibration.size() > candidate_budget_) {
      const auto nth =
          calibration.begin() + static_cast<std::ptrdiff_t>(candidate_budget_);
      std::nth_element(calibration.begin(), nth, calibration.end());
      calibration.resize(candidate_budget_);
    }

    const auto [min_it, max_it] =
        std::minmax_element(calibration.begin(), calibration.end());
    lower_ = static_cast<double>(*min_it);

    const double observed_upper = static_cast<double>(*max_it);
    const double scale = std::max(1.0, std::abs(lower_));
    const double minimum_span =
        scale * static_cast<double>(std::numeric_limits<float>::epsilon()) *
        static_cast<double>(logical_bucket_count_);
    const double observed_span = observed_upper - lower_;
    const double span =
        std::max(observed_span > 0.0 ? observed_span : 0.0, minimum_span);

    delta_ = span / static_cast<double>(logical_bucket_count_);
    upper_ = lower_ + span;
    detail::require(std::isfinite(delta_) && delta_ > 0.0,
                    "calibrated bucket width must be finite and positive");
    detail::require(std::isfinite(upper_),
                    "calibrated upper bound must be finite");

    std::vector<std::size_t> logical_counts(logical_bucket_count_, 0);
    for (float distance : calibration) {
      ++logical_counts[logical_bucket_for(distance)];
    }

    const std::size_t target =
        calibration.size() / physical_bucket_count_ +
        (calibration.size() % physical_bucket_count_ != 0 ? 1 : 0);
    std::uint32_t physical_bucket = 0;
    std::size_t accumulated = 0;
    for (std::uint32_t logical_bucket = 0;
         logical_bucket < logical_bucket_count_; ++logical_bucket) {
      logical_to_physical_[logical_bucket] = physical_bucket;
      accumulated += logical_counts[logical_bucket];
      if (accumulated >= target &&
          physical_bucket + 1 < physical_bucket_count_) {
        ++physical_bucket;
        accumulated = 0;
      }
    }

    calibrated_ = true;
  }

  bool try_push(float distance, std::uint32_t ordinal) {
    detail::require(calibrated_, "collector must be calibrated before push");
    detail::require_finite(distance, "candidate distance must be finite");

    const std::uint32_t logical_bucket = logical_bucket_for(distance);
    if (logical_bucket >= logical_threshold_) {
      return false;
    }

    const std::uint32_t physical_bucket =
        logical_to_physical_[logical_bucket];
    buckets_[physical_bucket].push(distance, ordinal);
    ++retained_size_;
    return true;
  }

  void update_threshold() {
    detail::require(calibrated_,
                    "collector must be calibrated before threshold update");

    std::size_t accumulated = 0;
    std::uint32_t logical_boundary = 0;
    for (std::uint32_t physical_bucket = 0;
         physical_bucket < physical_bucket_count_; ++physical_bucket) {
      accumulated += buckets_[physical_bucket].size();
      while (logical_boundary < logical_bucket_count_ &&
             logical_to_physical_[logical_boundary] <= physical_bucket) {
        ++logical_boundary;
      }

      if (accumulated >= candidate_budget_) {
        const std::size_t prior_count =
            accumulated - buckets_[physical_bucket].size();
        buckets_[physical_bucket].prune_to_best(candidate_budget_ -
                                                prior_count);
        for (std::uint32_t i = physical_bucket + 1;
             i < physical_bucket_count_; ++i) {
          buckets_[i].clear();
        }
        retained_size_ = candidate_budget_;
        physical_threshold_ = physical_bucket + 1;
        logical_threshold_ = logical_boundary;
        return;
      }
    }

    retained_size_ = accumulated;
    physical_threshold_ = physical_bucket_count_;
    logical_threshold_ = logical_bucket_count_;
  }

  template <typename RemapOrdinal>
  void remap_ordinals(RemapOrdinal &&remap_ordinal) {
    for (Bucket &bucket : buckets_) {
      for (std::uint32_t &ordinal : bucket.ordinals) {
        ordinal = remap_ordinal(ordinal);
      }
    }
  }

  [[nodiscard]] bool calibrated() const {
    return calibrated_;
  }

  [[nodiscard]] std::size_t candidate_budget() const {
    return candidate_budget_;
  }

  [[nodiscard]] std::uint32_t logical_bucket_count() const {
    return logical_bucket_count_;
  }

  [[nodiscard]] std::uint32_t physical_bucket_count() const {
    return physical_bucket_count_;
  }

  [[nodiscard]] std::uint32_t logical_threshold() const {
    return logical_threshold_;
  }

  [[nodiscard]] std::uint32_t physical_threshold() const {
    return physical_threshold_;
  }

  [[nodiscard]] std::size_t retained_size() const {
    return retained_size_;
  }

  [[nodiscard]] double lower() const {
    return lower_;
  }

  [[nodiscard]] double upper() const {
    return upper_;
  }

  [[nodiscard]] double delta() const {
    return delta_;
  }

  [[nodiscard]] const std::vector<std::uint32_t> &
  logical_to_physical() const {
    return logical_to_physical_;
  }

  [[nodiscard]] const std::vector<Bucket> &buckets() const {
    return buckets_;
  }

private:
  [[nodiscard]] std::uint32_t logical_bucket_for(float distance) const {
    if (static_cast<double>(distance) <= lower_) {
      return 0;
    }
    if (static_cast<double>(distance) >= upper_) {
      return logical_bucket_count_ - 1;
    }

    const double scaled =
        (static_cast<double>(distance) - lower_) / delta_;
    const auto logical_bucket = static_cast<std::uint32_t>(scaled);
    return std::min(logical_bucket, logical_bucket_count_ - 1);
  }

  std::size_t candidate_budget_;
  std::uint32_t physical_bucket_count_;
  std::uint32_t logical_bucket_count_;
  std::uint32_t logical_threshold_;
  std::uint32_t physical_threshold_;
  double lower_ = 0.0;
  double upper_ = 0.0;
  double delta_ = 0.0;
  bool calibrated_ = false;
  std::size_t retained_size_ = 0;
  std::vector<std::uint32_t> logical_to_physical_;
  std::vector<Bucket> buckets_;
};

} // namespace annlite::ivf_bbc
