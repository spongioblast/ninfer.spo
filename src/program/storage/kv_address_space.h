#pragma once

#include "program/storage/logical_kv_store.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::program {

class KVAddressSpaceStore;

class KVAddressSpaceHandle {
public:
    KVAddressSpaceHandle() noexcept = default;

    [[nodiscard]] bool valid() const noexcept { return owner_ != nullptr; }

    [[nodiscard]] friend bool operator==(KVAddressSpaceHandle,
                                         KVAddressSpaceHandle) noexcept = default;

private:
    KVAddressSpaceHandle(const KVAddressSpaceStore* owner, std::uint32_t index,
                         std::uint32_t generation) noexcept
        : owner_(owner), index_(index), generation_(generation) {}

    const KVAddressSpaceStore* owner_ = nullptr;
    std::uint32_t index_              = 0;
    std::uint32_t generation_         = 0;

    friend class KVAddressSpaceStore;
};

class KVActivationReservation {
public:
    KVActivationReservation() noexcept = default;

    KVActivationReservation(KVActivationReservation&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)), address_(other.address_),
          growth_pages_(other.growth_pages_), activation_frontier_(other.activation_frontier_),
          page_reservation_(std::move(other.page_reservation_)), row_(std::move(other.row_)) {}

    KVActivationReservation& operator=(KVActivationReservation&&)      = delete;
    KVActivationReservation(const KVActivationReservation&)            = delete;
    KVActivationReservation& operator=(const KVActivationReservation&) = delete;

private:
    KVActivationReservation(KVAddressSpaceStore& owner, KVAddressSpaceHandle address,
                            std::uint32_t growth_pages,
                            std::optional<std::uint32_t> activation_frontier,
                            DeviceKVPageReservation&& page_reservation,
                            KVExecutionRowLease&& row) noexcept
        : owner_(&owner), address_(address), growth_pages_(growth_pages),
          activation_frontier_(activation_frontier), page_reservation_(std::move(page_reservation)),
          row_(std::move(row)) {}

    KVAddressSpaceStore* owner_ = nullptr;
    KVAddressSpaceHandle address_;
    std::uint32_t growth_pages_ = 0;
    std::optional<std::uint32_t> activation_frontier_;
    DeviceKVPageReservation page_reservation_;
    std::optional<KVExecutionRowLease> row_;

    friend class KVAddressSpaceStore;
};

class KVPrefixForkReservation {
public:
    KVPrefixForkReservation() noexcept = default;
    ~KVPrefixForkReservation();

    KVPrefixForkReservation(KVPrefixForkReservation&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)), source_(other.source_),
          destination_(other.destination_), frontier_(other.frontier_),
          full_pages_(other.full_pages_), tail_columns_(other.tail_columns_),
          growth_pages_(other.growth_pages_), page_reservation_(std::move(other.page_reservation_)),
          row_(std::move(other.row_)), tail_destination_(other.tail_destination_) {
        other.tail_destination_.reset();
    }

    KVPrefixForkReservation& operator=(KVPrefixForkReservation&&)      = delete;
    KVPrefixForkReservation(const KVPrefixForkReservation&)            = delete;
    KVPrefixForkReservation& operator=(const KVPrefixForkReservation&) = delete;

    [[nodiscard]] bool needs_tail_copy() const noexcept { return tail_columns_ != 0; }

private:
    KVPrefixForkReservation(KVAddressSpaceStore& owner, KVAddressSpaceHandle source,
                            KVAddressSpaceHandle destination, std::uint32_t frontier,
                            std::uint32_t full_pages, std::uint32_t tail_columns,
                            std::uint32_t growth_pages, DeviceKVPageReservation&& page_reservation,
                            KVExecutionRowLease&& row,
                            std::optional<LogicalKVPageHandle> tail_destination) noexcept
        : owner_(&owner), source_(source), destination_(destination), frontier_(frontier),
          full_pages_(full_pages), tail_columns_(tail_columns), growth_pages_(growth_pages),
          page_reservation_(std::move(page_reservation)), row_(std::move(row)),
          tail_destination_(tail_destination) {}

    KVAddressSpaceStore* owner_ = nullptr;
    KVAddressSpaceHandle source_;
    KVAddressSpaceHandle destination_;
    std::uint32_t frontier_     = 0;
    std::uint32_t full_pages_   = 0;
    std::uint32_t tail_columns_ = 0;
    std::uint32_t growth_pages_ = 0;
    DeviceKVPageReservation page_reservation_;
    std::optional<KVExecutionRowLease> row_;
    std::optional<LogicalKVPageHandle> tail_destination_;

    friend class KVAddressSpaceStore;
};

// An immutable prefix view exported from a stopped active history. The history keeps its
// execution row, growth reservation and suffix; only the view's partial tail needs a copy.
class KVActivePrefixViewReservation {
public:
    KVActivePrefixViewReservation() noexcept = default;
    ~KVActivePrefixViewReservation();

    KVActivePrefixViewReservation(KVActivePrefixViewReservation&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)), source_(other.source_),
          destination_(other.destination_), frontier_(other.frontier_),
          sources_(std::move(other.sources_)),
          tail_reservation_(std::move(other.tail_reservation_)),
          tail_destination_(std::exchange(other.tail_destination_, std::nullopt)) {}

    KVActivePrefixViewReservation& operator=(KVActivePrefixViewReservation&&)      = delete;
    KVActivePrefixViewReservation(const KVActivePrefixViewReservation&)            = delete;
    KVActivePrefixViewReservation& operator=(const KVActivePrefixViewReservation&) = delete;

    [[nodiscard]] bool needs_tail_copy() const noexcept {
        return frontier_ % static_cast<std::uint32_t>(kPagedKVPageSize) != 0;
    }

private:
    KVActivePrefixViewReservation(KVAddressSpaceStore& owner, KVAddressSpaceHandle source,
                                  KVAddressSpaceHandle destination, std::uint32_t frontier,
                                  std::vector<LogicalKVPageHandle>&& sources,
                                  DeviceKVPageReservation&& tail_reservation,
                                  std::optional<LogicalKVPageHandle> tail_destination) noexcept
        : owner_(&owner), source_(source), destination_(destination), frontier_(frontier),
          sources_(std::move(sources)), tail_reservation_(std::move(tail_reservation)),
          tail_destination_(tail_destination) {}

    KVAddressSpaceStore* owner_ = nullptr;
    KVAddressSpaceHandle source_;
    KVAddressSpaceHandle destination_;
    std::uint32_t frontier_ = 0;
    std::vector<LogicalKVPageHandle> sources_;
    DeviceKVPageReservation tail_reservation_;
    std::optional<LogicalKVPageHandle> tail_destination_;

    friend class KVAddressSpaceStore;
};

// A logical page occurs once in an address and keeps its position in prefix aliases.
// Growth/COW introduce fresh handles; truncation removes a suffix without moving pages.
class KVAddressSpaceStore {
public:
    KVAddressSpaceStore(LogicalKVPageStore& pages, KVExecutionTablePool& tables,
                        std::uint32_t address_capacity, std::uint32_t page_capacity);


    KVAddressSpaceStore(const KVAddressSpaceStore&)            = delete;
    KVAddressSpaceStore& operator=(const KVAddressSpaceStore&) = delete;
    KVAddressSpaceStore(KVAddressSpaceStore&&)                 = delete;
    KVAddressSpaceStore& operator=(KVAddressSpaceStore&&)      = delete;

    [[nodiscard]] std::uint32_t capacity() const noexcept {
        return static_cast<std::uint32_t>(addresses_.size());
    }

    [[nodiscard]] std::uint32_t occupied() const noexcept { return capacity() - free_count_; }

    [[nodiscard]] std::optional<KVAddressSpaceHandle>
    create_active(std::uint32_t growth_pages, std::int32_t execution_row, cudaStream_t stream);


    [[nodiscard]] std::optional<KVAddressSpaceHandle> create_inactive() noexcept;


    [[nodiscard]] bool valid(KVAddressSpaceHandle handle) const noexcept {
        return handle.owner_ == this && handle.index_ < addresses_.size() &&
               addresses_[handle.index_].occupied &&
               addresses_[handle.index_].generation == handle.generation_;
    }

    void activate(KVAddressSpaceHandle handle, std::uint32_t growth_pages,
                  std::int32_t execution_row, cudaStream_t stream);


    [[nodiscard]] KVActivationReservation
    prepare_activation(KVAddressSpaceHandle handle, std::uint32_t growth_pages,
                       std::int32_t execution_row,
                       std::optional<std::uint32_t> activation_frontier = std::nullopt);


    [[nodiscard]] DeviceKVPageReservation& page_reservation(KVActivationReservation& activation) {
        if (activation.owner_ != this || !valid(activation.address_)) {
            throw std::logic_error("KV activation reservation is stale");
        }
        return activation.page_reservation_;
    }

    void commit_activation(KVActivationReservation&& activation, cudaStream_t stream);


    void deactivate(KVAddressSpaceHandle handle);


    [[nodiscard]] KVPrefixForkReservation
    prepare_prefix_fork(KVAddressSpaceHandle source_handle, KVAddressSpaceHandle destination_handle,
                        std::uint32_t frontier, std::uint32_t growth_pages,
                        std::int32_t execution_row);


    [[nodiscard]] DeviceKVPageHandle
    prefix_fork_tail_source(const KVPrefixForkReservation& fork) const;


    [[nodiscard]] DeviceKVPageHandle
    prefix_fork_tail_destination(const KVPrefixForkReservation& fork) const;


    void commit_prefix_fork(KVPrefixForkReservation&& fork, cudaStream_t stream);


    void abort_prefix_fork(KVPrefixForkReservation& fork) noexcept;


    [[nodiscard]] KVActivePrefixViewReservation
    prepare_active_prefix_view(KVAddressSpaceHandle source_handle,
                               KVAddressSpaceHandle destination_handle, std::uint32_t frontier);


    [[nodiscard]] DeviceKVPageHandle
    active_prefix_view_tail_source(const KVActivePrefixViewReservation& view) const;


    [[nodiscard]] DeviceKVPageHandle
    active_prefix_view_tail_destination(const KVActivePrefixViewReservation& view) const;
    void commit_active_prefix_view(KVActivePrefixViewReservation&& view);


    void abort_active_prefix_view(KVActivePrefixViewReservation& view) noexcept;
    void reserve_growth(KVAddressSpaceHandle handle, std::uint32_t growth_pages);


    void release_growth(KVAddressSpaceHandle handle);


    [[nodiscard]] std::uint32_t growth_pages_for_tokens(KVAddressSpaceHandle handle,
                                                        std::uint32_t tokens) const {
        const Address& address     = require(handle);
        const std::uint32_t target = pages_for_tokens(tokens);
        if (target > page_capacity_) {
            throw std::invalid_argument("KV unit exceeds address capacity");
        }
        return target > address.page_count ? target - address.page_count : 0U;
    }

    void settle_growth(KVAddressSpaceHandle handle, std::uint32_t frontier,
                       std::uint32_t retain_through = 0);
    void ensure_mapped_to_tokens(KVAddressSpaceHandle handle, std::uint32_t tokens,
                                 cudaStream_t stream);


    void commit_frontier(KVAddressSpaceHandle handle, std::uint32_t frontier);


    void destructive_truncate(KVAddressSpaceHandle handle, std::uint32_t frontier);


    [[nodiscard]] bool can_destructive_truncate_inactive(
        KVAddressSpaceHandle handle, std::uint32_t frontier,
        bool tail_host_replica_will_be_released = false) const noexcept;


    void destructive_truncate_inactive(KVAddressSpaceHandle handle, std::uint32_t frontier);


    void set_checkpoint_requirement(KVAddressSpaceHandle handle, std::uint32_t protected_frontier);
    [[nodiscard]] std::optional<std::pair<std::uint32_t, std::uint32_t>>
    inactive_suffix_range(KVAddressSpaceHandle handle, std::uint32_t frontier) const noexcept;
    template <typename Visitor>
    [[nodiscard]] bool visit_releasable_inactive_suffix(KVAddressSpaceHandle handle,
                                                        std::uint32_t frontier,
                                                        Visitor&& visitor) const;


    [[nodiscard]] bool can_truncate_inactive_prefix(KVAddressSpaceHandle handle,
                                                    std::uint32_t frontier) const noexcept;


    void truncate_inactive_prefix(KVAddressSpaceHandle handle, std::uint32_t frontier);


    [[nodiscard]] std::uint32_t mapped_pages(KVAddressSpaceHandle handle) const {
        return require(handle).page_count;
    }

    [[nodiscard]] std::uint32_t reserved_growth_pages(KVAddressSpaceHandle handle) const {
        const Address& address = require(handle);
        return address.reservation.valid() ? address.reservation.pages() : 0U;
    }

    [[nodiscard]] std::uint32_t committed_frontier(KVAddressSpaceHandle handle) const {
        return require(handle).committed_frontier;
    }

    [[nodiscard]] std::int32_t bound_row(KVAddressSpaceHandle handle) const noexcept {
        if (!valid(handle) || !addresses_[handle.index_].row) { return -1; }
        return addresses_[handle.index_].row->row_index();
    }

    [[nodiscard]] bool active(KVAddressSpaceHandle handle) const noexcept {
        return valid(handle) && addresses_[handle.index_].active;
    }

    [[nodiscard]] const KVExecutionRowLease& execution_row(KVAddressSpaceHandle handle) const {
        const Address& address = require(handle);
        if (!address.active || !address.row) {
            throw std::logic_error("KV address space has no execution row");
        }
        return *address.row;
    }

    [[nodiscard]] DeviceKVPageHandle physical_page(KVAddressSpaceHandle handle,
                                                   std::uint32_t logical_page) const {
        const Address& address = require(handle);
        if (logical_page >= address.page_count) {
            throw std::out_of_range("KV logical page is outside the address space");
        }
        return pages_->physical(membership(address, logical_page));
    }

    [[nodiscard]] std::uint64_t content_epoch(KVAddressSpaceHandle handle,
                                              std::uint32_t logical_page) const {
        const Address& address = require(handle);
        if (logical_page >= address.page_count) {
            throw std::out_of_range("KV logical page is outside the address space");
        }
        return pages_->content_epoch(membership(address, logical_page));
    }

    [[nodiscard]] LogicalKVPageHandle logical_page(KVAddressSpaceHandle handle,
                                                   std::uint32_t logical_page) const {
        const Address& address = require(handle);
        if (logical_page >= address.page_count) {
            throw std::out_of_range("KV logical page is outside the address space");
        }
        return membership(address, logical_page);
    }

    [[nodiscard]] bool has_active_reference(LogicalKVPageHandle page) const noexcept {
        return pages_->valid(page) && pages_->active_address_references(page) != 0;
    }

    [[nodiscard]] bool can_release(KVAddressSpaceHandle handle) const noexcept;


    [[nodiscard]] bool can_release_after_deactivate(KVAddressSpaceHandle handle) const noexcept;


    [[nodiscard]] bool release_after_deactivate(KVAddressSpaceHandle handle) noexcept;


    [[nodiscard]] bool release(KVAddressSpaceHandle handle) noexcept;


private:
    // Address roots share immutable chunks. Nodes hold non-owning logical capabilities; the
    // address store, rather than shared_ptr destruction, owns every physical page reference.
    // Thus dropping an ancestor cannot invalidate descendants, and Host replicas keep the same
    // logical identity. Only paths containing changed membership are copied.
    static constexpr std::uint32_t kDirectoryChunkPages = 32;

    struct DirectoryNode {
        std::shared_ptr<DirectoryNode> left;
        std::shared_ptr<DirectoryNode> right;
        std::array<LogicalKVPageHandle, kDirectoryChunkPages> pages{};
    };

    using Directory = std::shared_ptr<DirectoryNode>;

    struct Address {
        Directory directory;
        std::uint32_t generation          = 1;
        std::uint32_t page_count          = 0;
        std::uint32_t committed_frontier  = 0;
        std::uint32_t checkpoint_frontier = 0;
        DeviceKVPageReservation reservation;
        std::optional<KVExecutionRowLease> row;
        bool occupied = false;
        bool active   = false;
    };

    [[nodiscard]] static std::uint32_t pages_for_tokens(std::uint32_t tokens) noexcept {
        return tokens == 0 ? 0U : 1U + (tokens - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize);
    }

    [[nodiscard]] static std::uint32_t next_generation(std::uint32_t generation) noexcept {
        ++generation;
        return generation == 0 ? 1 : generation;
    }

    void rebuild_checkpoint_protection() noexcept;


    [[nodiscard]] Address& require(KVAddressSpaceHandle handle) {
        if (!valid(handle)) { throw std::invalid_argument("KV address-space handle is stale"); }
        return addresses_[handle.index_];
    }

    [[nodiscard]] const Address& require(KVAddressSpaceHandle handle) const {
        if (!valid(handle)) { throw std::invalid_argument("KV address-space handle is stale"); }
        return addresses_[handle.index_];
    }

    void require_prefix_fork(const KVPrefixForkReservation& fork) const;


    void require_active_prefix_view(const KVActivePrefixViewReservation& view) const;


    [[nodiscard]] Address& require_active(KVAddressSpaceHandle handle) {
        Address& address = require(handle);
        if (!address.active || !address.row || !address.reservation.valid()) {
            throw std::logic_error("KV address space is not active");
        }
        return address;
    }

    [[nodiscard]] const Address& require_active(KVAddressSpaceHandle handle) const {
        const Address& address = require(handle);
        if (!address.active || !address.row || !address.reservation.valid()) {
            throw std::logic_error("KV address space is not active");
        }
        return address;
    }

    [[nodiscard]] LogicalKVPageHandle membership(const Address& address,
                                                 std::uint32_t page) const noexcept {
        const DirectoryNode* node = address.directory.get();
        std::uint64_t width       = directory_capacity_;
        while (width > kDirectoryChunkPages) {
            width /= 2;
            if (page < width) {
                node = node->left.get();
            } else {
                page -= static_cast<std::uint32_t>(width);
                node = node->right.get();
            }
        }
        return node->pages[page];
    }

    [[nodiscard]] LogicalKVPageHandle& directory_slot(Directory& root, std::uint32_t page) {
        Directory* node     = &root;
        std::uint64_t width = directory_capacity_;
        for (;;) {
            if (!*node) {
                *node = std::make_shared<DirectoryNode>();
            } else if (node->use_count() != 1) {
                *node = std::make_shared<DirectoryNode>(**node);
            }
            if (width == kDirectoryChunkPages) { return (*node)->pages[page]; }
            width /= 2;
            if (page < width) {
                node = &(*node)->left;
            } else {
                page -= static_cast<std::uint32_t>(width);
                node = &(*node)->right;
            }
        }
    }

    [[nodiscard]] static Directory directory_prefix(const Directory& node, std::uint64_t width,
                                                    std::uint32_t count);


    [[nodiscard]] Directory prefix_directory(const Address& address, std::uint32_t count) const;


    static void trim_unique_suffix(Directory& node, std::uint64_t width,
                                   std::uint32_t count) noexcept;


    LogicalKVPageStore* pages_    = nullptr;
    KVExecutionTablePool* tables_ = nullptr;
    std::uint32_t page_capacity_  = 0;
    std::vector<Address> addresses_;
    std::vector<std::uint32_t> free_;
    std::uint64_t directory_capacity_ = kDirectoryChunkPages;
    std::vector<LogicalKVPageHandle> materialization_scratch_;
    std::vector<DeviceKVPageHandle> publish_scratch_;
    std::uint32_t free_count_ = 0;
};

inline KVPrefixForkReservation::~KVPrefixForkReservation() {
    if (owner_ != nullptr) { owner_->abort_prefix_fork(*this); }
}

inline KVActivePrefixViewReservation::~KVActivePrefixViewReservation() {
    if (owner_ != nullptr) { owner_->abort_active_prefix_view(*this); }
}
} // namespace ninfer::program
