#pragma once

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <utility>
#include <vector>

#include <lite/subindex/ivf_bbc/mem_ivfflat.h>

namespace annlite::ivf_bbc {

// Persistent IVF traversal expressed against a narrow host storage adapter.
// The adapter performs production-specific centroid selection and iterator
// operations. This class owns the verified open/scan/close leaf lifecycle and
// feeds explicit leaf identities and local offsets into MemIvfBbc.
template <typename KeyBase, typename DocumentID, typename HostStorage>
class PersistentIvfBbc {
public:
  explicit PersistentIvfBbc(HostStorage &storage) : storage_(storage) {}

  template <typename SearchOptions, typename ResultSet,
            typename ValueFilter>
  std::size_t compute_all(const KeyBase *key, std::size_t dim,
                          ResultSet &results,
                          SearchOptions &search_options,
                          ValueFilter &value_filter) {
    storage_.adapt_search_options(search_options);
    const auto leaf_documents =
        storage_.select_leaf_documents(key, dim, search_options);

    std::size_t emitted = 0;
    for (const DocumentID &leaf_id : leaf_documents) {
      auto leaf = storage_.open_leaf(leaf_id);
      auto close_leaf = [this](auto &handle) {
        storage_.close_leaf(handle);
      };
      CloseGuard<decltype(leaf), decltype(close_leaf)> close_guard(
          leaf, close_leaf);

      storage_.scan_leaf(
          leaf, key, dim,
          [&results, &value_filter, &emitted,
           &leaf_id](float approximate_distance,
                     const auto &value, std::size_t local_offset) {
            if (!value_filter(value)) {
              return;
            }
            results.emplace_back(approximate_distance, value, leaf_id,
                                 local_offset);
            ++emitted;
          });
      results.finish_leaf();

      close_guard.close();
    }
    return emitted;
  }

  auto make_exact_distances(const KeyBase *key, std::size_t dim) {
    HostStorage *storage = &storage_;
    return [storage, key, dim](const auto &locations) {
      std::vector<float> distances(locations.size());
      std::vector<std::size_t> order(locations.size());
      std::iota(order.begin(), order.end(), 0);
      std::sort(order.begin(), order.end(),
                [&locations](std::size_t left, std::size_t right) {
                  return locations[left].leaf_id <
                         locations[right].leaf_id;
                });

      std::size_t begin = 0;
      while (begin < order.size()) {
        const DocumentID leaf_id = locations[order[begin]].leaf_id;
        auto leaf = storage->open_exact_leaf(leaf_id);
        auto close_leaf = [storage](auto &handle) {
          storage->close_exact_leaf(handle);
        };
        CloseGuard<decltype(leaf), decltype(close_leaf)> close_guard(
            leaf, close_leaf);

        std::size_t end = begin;
        while (end < order.size() &&
               locations[order[end]].leaf_id == leaf_id) {
          const std::size_t candidate = order[end];
          distances[candidate] = static_cast<float>(
              storage->exact_distance(
                  leaf, key, dim,
                  locations[candidate].local_offset));
          ++end;
        }
        close_guard.close();
        begin = end;
      }
      return distances;
    };
  }

private:
  template <typename Handle, typename Close> class CloseGuard {
  public:
    CloseGuard(Handle &handle, Close close)
        : handle_(&handle), close_(std::move(close)) {}

    CloseGuard(const CloseGuard &) = delete;
    CloseGuard &operator=(const CloseGuard &) = delete;

    ~CloseGuard() {
      if (active_) {
        close_(*handle_);
      }
    }

    void close() {
      if (active_) {
        close_(*handle_);
        active_ = false;
      }
    }

  private:
    Handle *handle_;
    Close close_;
    bool active_ = true;
  };

  HostStorage &storage_;
};

// Company-shaped persistent subindex facade. HostStorage maps only the live
// allocator, document, centroid, and array primitives. BBC query state and the
// open/scan/close traversal remain implemented in this sibling subindex.
template <typename KeyBase, typename ValueType, typename DocumentID,
          typename HostStorage>
class IvfBbc {
public:
  using Options = typename HostStorage::Options;

  template <typename DocumentFactory>
  static bool create(DocumentFactory &factory, DocumentID id,
                     const Options &options, std::size_t count = 0) {
    return HostStorage::create(factory, id, options, count);
  }

  explicit IvfBbc(HostStorage storage)
      : storage_(std::move(storage)), traversal_(storage_) {}

  IvfBbc(const IvfBbc &) = delete;
  IvfBbc &operator=(const IvfBbc &) = delete;
  IvfBbc(IvfBbc &&) = delete;
  IvfBbc &operator=(IvfBbc &&) = delete;

  template <typename OpenOptions>
  void open(const OpenOptions &options) {
    storage_.open(options);
  }

  void close() {
    storage_.close();
  }

  template <typename DataSource, typename ComputeTaskRunner,
            typename MemoryStatistics, typename TimeStatistics>
  std::size_t build_from(DataSource &source, ComputeTaskRunner *runner,
                         MemoryStatistics *memory_statistics,
                         TimeStatistics *time_statistics) {
    return storage_.build_from(source, runner, memory_statistics,
                               time_statistics);
  }

  void emplace_back_in_closest_bucket(const KeyBase *key,
                                      std::size_t dim,
                                      const ValueType &value) {
    storage_.emplace_back_in_closest_bucket(key, dim, value);
  }

  void load_quantization_context() {
    storage_.load_quantization_context();
  }

  void load_transform_context() {
    storage_.load_transform_context();
  }

  template <typename SearchOptions, typename ResultSet,
            typename ValueFilter>
  std::size_t compute_all(const KeyBase *key, std::size_t dim,
                          ResultSet &results,
                          SearchOptions &search_options,
                          ValueFilter &value_filter) {
    return traversal_.compute_all(key, dim, results, search_options,
                                  value_filter);
  }

  auto make_exact_distances(const KeyBase *key, std::size_t dim) {
    return traversal_.make_exact_distances(key, dim);
  }

  [[nodiscard]] decltype(auto) options() const {
    return storage_.options();
  }

  [[nodiscard]] HostStorage &host_storage() {
    return storage_;
  }

  [[nodiscard]] const HostStorage &host_storage() const {
    return storage_;
  }

private:
  HostStorage storage_;
  PersistentIvfBbc<KeyBase, DocumentID, HostStorage> traversal_;
};

} // namespace annlite::ivf_bbc
