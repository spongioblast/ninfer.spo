#include "program/storage/kv_address_space.h"

namespace ninfer::program {

void KVAddressSpaceStore::destructive_truncate(KVAddressSpaceHandle handle, std::uint32_t frontier) {
    Address& address = require_active(handle);
    if (frontier > address.committed_frontier) {
        throw std::invalid_argument("KV destructive truncate extends the frontier");
    }
    if (frontier < address.checkpoint_frontier) {
        throw std::logic_error("KV truncate would remove protected checkpoint coverage");
    }
    const std::uint32_t target = pages_for_tokens(frontier);
    if (frontier == address.committed_frontier && target == address.page_count) { return; }
    for (std::uint32_t page = target; page < address.page_count; ++page) {
        if (!pages_->can_dematerialize(membership(address, page))) {
            throw std::logic_error("KV truncate would partially release a protected page");
        }
    }
    if (target != 0) {
        const std::uint32_t columns =
            frontier - (target - 1U) * static_cast<std::uint32_t>(kPagedKVPageSize);
        if (columns != pages_->committed_columns(membership(address, target - 1U)) &&
            !pages_->can_destructive_truncate(membership(address, target - 1U), columns)) {
            throw std::logic_error("KV truncate would overwrite protected coverage");
        }
    }
    while (address.page_count > target) {
        const std::uint32_t index = --address.page_count;
        LogicalKVPageHandle page  = membership(address, index);
        pages_->release_active_reference(page);
        pages_->dematerialize(page, address.reservation);
    }
    if (target != 0) {
        const std::uint32_t columns =
            frontier - (target - 1U) * static_cast<std::uint32_t>(kPagedKVPageSize);
        if (columns != pages_->committed_columns(membership(address, target - 1U))) {
            pages_->destructive_truncate(membership(address, target - 1U), columns);
        }
    }
    trim_unique_suffix(address.directory, directory_capacity_, target);
    address.committed_frontier = frontier;
}

[[nodiscard]] bool KVAddressSpaceStore::can_destructive_truncate_inactive(
    KVAddressSpaceHandle handle, std::uint32_t frontier,
    bool tail_host_replica_will_be_released) const noexcept {
    if (!valid(handle)) { return false; }
    const Address& address = addresses_[handle.index_];
    if (address.active || address.row || address.reservation.valid() ||
        frontier > address.committed_frontier) {
        return false;
    }
    const std::uint32_t target = pages_for_tokens(frontier);
    for (std::uint32_t page = target; page < address.page_count; ++page) {
        const LogicalKVPageHandle logical = membership(address, page);
        if (!pages_->can_release_reference(logical, false)) { return false; }
    }
    if (target != 0) {
        const std::uint32_t columns =
            frontier - (target - 1U) * static_cast<std::uint32_t>(kPagedKVPageSize);
        const LogicalKVPageHandle tail = membership(address, target - 1U);
        if (columns != pages_->committed_columns(tail) &&
            !(tail_host_replica_will_be_released
                  ? pages_->can_destructive_truncate_inactive_after_host_release(tail, columns)
                  : pages_->can_destructive_truncate_inactive(tail, columns))) {
            return false;
        }
    }
    return true;
}

void KVAddressSpaceStore::destructive_truncate_inactive(KVAddressSpaceHandle handle, std::uint32_t frontier) {
    if (!can_destructive_truncate_inactive(handle, frontier)) {
        throw std::logic_error("inactive KV address space is not destructively truncatable");
    }
    Address& address           = require(handle);
    const std::uint32_t target = pages_for_tokens(frontier);
    // Full pages before the selected frontier can remain shared. Only removed suffix
    // references and a changed private partial tail need mutation; protection is rebuilt from
    // the surviving address-space requirements after publication.
    auto directory = prefix_directory(address, target);
    while (address.page_count > target) {
        const std::uint32_t index         = --address.page_count;
        const LogicalKVPageHandle logical = membership(address, index);
        if (!pages_->release_reference(logical, false)) { std::terminate(); }
    }
    if (target != 0) {
        const std::uint32_t columns =
            frontier - (target - 1U) * static_cast<std::uint32_t>(kPagedKVPageSize);
        const LogicalKVPageHandle tail = membership(address, target - 1U);
        if (columns != pages_->committed_columns(tail)) {
            pages_->destructive_truncate_inactive(tail, columns);
        }
    }
    address.directory           = std::move(directory);
    address.committed_frontier  = frontier;
    address.checkpoint_frontier = 0;
    rebuild_checkpoint_protection();
}

void KVAddressSpaceStore::set_checkpoint_requirement(KVAddressSpaceHandle handle, std::uint32_t protected_frontier) {
    Address& address = require(handle);
    if (protected_frontier > address.committed_frontier) {
        throw std::invalid_argument("KV checkpoint requirement exceeds committed frontier");
    }
    address.checkpoint_frontier = protected_frontier;
    rebuild_checkpoint_protection();
}

// This checks the address lifecycle and frontier. Each page still needs its own release
// check; callers may cache those facts only within a read-only evaluation.
[[nodiscard]] std::optional<std::pair<std::uint32_t, std::uint32_t>>
KVAddressSpaceStore::inactive_suffix_range(KVAddressSpaceHandle handle, std::uint32_t frontier) const noexcept {
    if (!valid(handle)) { return std::nullopt; }
    const Address& address = addresses_[handle.index_];
    if (address.active || address.row || address.reservation.valid() ||
        frontier > address.committed_frontier) {
        return std::nullopt;
    }
    return std::pair{pages_for_tokens(frontier), address.page_count};
}

// Inspect the suffix while checking the same per-reference release conditions as truncation.
// The visitor may collect read-only facts; it must not change references or residency.
template <typename Visitor>
[[nodiscard]] bool KVAddressSpaceStore::visit_releasable_inactive_suffix(KVAddressSpaceHandle handle,
                                                    std::uint32_t frontier,
                                                    Visitor&& visitor) const {
    const auto range = inactive_suffix_range(handle, frontier);
    if (!range) { return false; }
    const Address& address = addresses_[handle.index_];
    for (auto page = range->first; page < range->second; ++page) {
        const auto logical = membership(address, page);
        if (!pages_->can_release_reference(logical, false)) { return false; }
        visitor(logical);
    }
    return true;
}

[[nodiscard]] bool KVAddressSpaceStore::can_truncate_inactive_prefix(KVAddressSpaceHandle handle,
                                                std::uint32_t frontier) const noexcept {
    return visit_releasable_inactive_suffix(handle, frontier, [](auto) {});
}

void KVAddressSpaceStore::truncate_inactive_prefix(KVAddressSpaceHandle handle, std::uint32_t frontier) {
    if (!can_truncate_inactive_prefix(handle, frontier)) {
        throw std::logic_error("inactive KV checkpoint prefix is not truncatable");
    }
    Address& address           = require(handle);
    const std::uint32_t target = pages_for_tokens(frontier);
    auto directory             = prefix_directory(address, target);
    while (address.page_count > target) {
        const std::uint32_t index         = --address.page_count;
        const LogicalKVPageHandle logical = membership(address, index);
        if (!pages_->release_reference(logical, false)) { std::terminate(); }
    }
    address.directory           = std::move(directory);
    address.committed_frontier  = frontier;
    address.checkpoint_frontier = std::min(address.checkpoint_frontier, frontier);
    rebuild_checkpoint_protection();
}

[[nodiscard]] bool KVAddressSpaceStore::can_release(KVAddressSpaceHandle handle) const noexcept {
    if (!valid(handle)) { return false; }
    const Address& address = addresses_[handle.index_];
    if (address.active || address.row || address.reservation.valid()) { return false; }
    for (std::uint32_t page = 0; page < address.page_count; ++page) {
        if (!pages_->can_release_reference(membership(address, page), false)) { return false; }
    }
    return true;
}

[[nodiscard]] bool KVAddressSpaceStore::can_release_after_deactivate(KVAddressSpaceHandle handle) const noexcept {
    if (!valid(handle)) { return false; }
    const Address& address = addresses_[handle.index_];
    if (!address.active) { return can_release(handle); }
    if (!address.row) { return false; }
    for (std::uint32_t page = 0; page < address.page_count; ++page) {
        if (!pages_->can_release_reference_after_active_reference(membership(address, page))) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool KVAddressSpaceStore::release_after_deactivate(KVAddressSpaceHandle handle) noexcept {
    if (!can_release_after_deactivate(handle)) { return false; }
    try {
        if (addresses_[handle.index_].active) { deactivate(handle); }
    } catch (...) { std::terminate(); }
    if (!release(handle)) { std::terminate(); }
    return true;
}

[[nodiscard]] bool KVAddressSpaceStore::release(KVAddressSpaceHandle handle) noexcept {
    if (!can_release(handle)) { return false; }
    Address& address = addresses_[handle.index_];
    for (std::uint32_t page = 0; page < address.page_count; ++page) {
        if (!pages_->release_reference(membership(address, page), false)) { std::terminate(); }
    }
    const std::uint32_t index      = handle.index_;
    const std::uint32_t generation = next_generation(address.generation);
    address                        = Address{};
    address.generation             = generation;
    free_[free_count_++]           = index;
    rebuild_checkpoint_protection();
    return true;
}

void KVAddressSpaceStore::rebuild_checkpoint_protection() noexcept {
    try {
        for (const Address& address : addresses_) {
            if (!address.occupied) { continue; }
            for (std::uint32_t page = 0; page < address.page_count; ++page) {
                pages_->set_protected_coverage(membership(address, page), 0);
            }
        }
        for (const Address& address : addresses_) {
            if (!address.occupied || address.checkpoint_frontier == 0) { continue; }
            if (address.checkpoint_frontier > address.committed_frontier ||
                pages_for_tokens(address.checkpoint_frontier) > address.page_count) {
                std::terminate();
            }
            for (std::uint32_t page = 0; page < pages_for_tokens(address.checkpoint_frontier);
                 ++page) {
                const std::uint32_t begin = page * static_cast<std::uint32_t>(kPagedKVPageSize);
                pages_->protect_coverage(membership(address, page),
                                         std::min(static_cast<std::uint32_t>(kPagedKVPageSize),
                                                  address.checkpoint_frontier - begin));
            }
        }
    } catch (...) { std::terminate(); }
}

void KVAddressSpaceStore::require_prefix_fork(const KVPrefixForkReservation& fork) const {
    if (fork.owner_ != this || !valid(fork.source_) || !valid(fork.destination_)) {
        throw std::logic_error("KV prefix-fork reservation is stale");
    }
}

void KVAddressSpaceStore::require_active_prefix_view(const KVActivePrefixViewReservation& view) const {
    if (view.owner_ != this || !valid(view.source_) || !valid(view.destination_)) {
        throw std::logic_error("active KV prefix-view reservation is stale");
    }
}

[[nodiscard]] KVAddressSpaceStore::Directory KVAddressSpaceStore::directory_prefix(const Directory& node, std::uint64_t width,
                                                std::uint32_t count) {
    if (count == 0 || !node) { return {}; }
    if (count >= width) { return node; }
    auto result = std::make_shared<DirectoryNode>(*node);
    if (width == kDirectoryChunkPages) {
        std::fill(result->pages.begin() + count, result->pages.end(), LogicalKVPageHandle{});
    } else {
        width /= 2;
        if (count <= width) {
            result->left = directory_prefix(node->left, width, count);
            result->right.reset();
        } else {
            result->right =
                directory_prefix(node->right, width, count - static_cast<std::uint32_t>(width));
        }
    }
    return result;
}

[[nodiscard]] KVAddressSpaceStore::Directory KVAddressSpaceStore::prefix_directory(const Address& address, std::uint32_t count) const {
    if (count == address.page_count) { return address.directory; }
    return directory_prefix(address.directory, directory_capacity_, count);
}

void KVAddressSpaceStore::trim_unique_suffix(Directory& node, std::uint64_t width,
                               std::uint32_t count) noexcept {
    if (!node || count >= width) { return; }
    if (count == 0) {
        node.reset();
        return;
    }
    // A shared node contains only retained prefix pages: appending a suffix made its
    // changed path private. It needs no pruning when all removed pages lived elsewhere.
    if (node.use_count() != 1) { return; }
    if (width == kDirectoryChunkPages) {
        std::fill(node->pages.begin() + count, node->pages.end(), LogicalKVPageHandle{});
    } else {
        width /= 2;
        if (count <= width) {
            trim_unique_suffix(node->left, width, count);
            node->right.reset();
        } else {
            trim_unique_suffix(node->right, width, count - static_cast<std::uint32_t>(width));
        }
    }
}

} // namespace ninfer::program
