#include "program/storage/kv_address_space.h"

namespace ninfer::program {

KVAddressSpaceStore::KVAddressSpaceStore(LogicalKVPageStore& pages, KVExecutionTablePool& tables,
                    std::uint32_t address_capacity, std::uint32_t page_capacity)
    : pages_(&pages), tables_(&tables), page_capacity_(page_capacity),
      addresses_(address_capacity), free_(address_capacity), free_count_(address_capacity) {
    if (address_capacity == 0 || page_capacity == 0 ||
        page_capacity != tables.logical_page_capacity()) {
        throw std::invalid_argument("KV address-space geometry is invalid");
    }
    for (std::uint32_t index = 0; index < address_capacity; ++index) {
        free_[index] = address_capacity - 1U - index;
    }
    publish_scratch_.reserve(page_capacity_);
    materialization_scratch_.reserve(page_capacity_);
    while (directory_capacity_ < page_capacity_) { directory_capacity_ *= 2; }
}

[[nodiscard]] std::optional<KVAddressSpaceHandle>
KVAddressSpaceStore::create_active(std::uint32_t growth_pages, std::int32_t execution_row, cudaStream_t stream) {
    if (growth_pages > page_capacity_) { return std::nullopt; }
    std::optional<KVAddressSpaceHandle> handle = create_inactive();
    if (!handle) { return std::nullopt; }
    try {
        activate(*handle, growth_pages, execution_row, stream);
        return handle;
    } catch (...) {
        (void)release(*handle);
        throw;
    }
}

[[nodiscard]] std::optional<KVAddressSpaceHandle> KVAddressSpaceStore::create_inactive() noexcept {
    if (free_count_ == 0) { return std::nullopt; }
    const std::uint32_t index = free_[--free_count_];
    Address& address          = addresses_[index];
    if (address.occupied) {
        free_[free_count_++] = index;
        return std::nullopt;
    }
    address.occupied = true;
    return KVAddressSpaceHandle(this, index, address.generation);
}

void KVAddressSpaceStore::activate(KVAddressSpaceHandle handle, std::uint32_t growth_pages,
              std::int32_t execution_row, cudaStream_t stream) {
    auto reservation = prepare_activation(handle, growth_pages, execution_row);
    commit_activation(std::move(reservation), stream);
}

[[nodiscard]] KVActivationReservation
KVAddressSpaceStore::prepare_activation(KVAddressSpaceHandle handle, std::uint32_t growth_pages,
                   std::int32_t execution_row,
                   std::optional<std::uint32_t> activation_frontier) {
    Address& address = require(handle);
    if (address.active || address.row || address.reservation.valid() ||
        growth_pages > page_capacity_ ||
        (activation_frontier && *activation_frontier > address.committed_frontier)) {
        throw std::logic_error("KV address space is not reservable for activation");
    }
    const std::uint32_t required_pages =
        activation_frontier ? pages_for_tokens(*activation_frontier) : address.page_count;
    DeviceKVPageReservation reservation = pages_->physical_pool().make_empty_reservation();
    std::uint32_t missing_replicas      = 0;
    for (std::uint32_t page = 0; page < required_pages; ++page) {
        if (!pages_->device_resident(membership(address, page))) { ++missing_replicas; }
    }
    if (growth_pages > page_capacity_ - required_pages) {
        throw std::invalid_argument("KV activation growth exceeds address capacity");
    }
    const std::uint64_t required = static_cast<std::uint64_t>(missing_replicas) + growth_pages;
    if (required > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("KV activation reservation overflow");
    }
    pages_->physical_pool().resize_reservation(reservation,
                                               static_cast<std::uint32_t>(required));
    KVExecutionRowLease row = tables_->acquire(execution_row);
    return KVActivationReservation(*this, handle, growth_pages, activation_frontier,
                                   std::move(reservation), std::move(row));
}

void KVAddressSpaceStore::commit_activation(KVActivationReservation&& activation, cudaStream_t stream) {
    if (activation.owner_ != this) {
        throw std::logic_error("KV activation reservation belongs to another store");
    }
    if (!activation.row_) {
        throw std::logic_error("KV activation reservation has no execution row");
    }
    if (!valid(activation.address_)) {
        throw std::logic_error("KV activation reservation address is stale");
    }
    Address& address = require(activation.address_);
    if (address.active || address.row || address.reservation.valid() ||
        activation.growth_pages_ > page_capacity_ - address.page_count ||
        (activation.activation_frontier_ &&
         address.committed_frontier != *activation.activation_frontier_)) {
        throw std::logic_error("KV activation destination changed after reservation");
    }
    const std::uint32_t expected = activation.growth_pages_;
    if (!activation.page_reservation_.belongs_to(pages_->physical_pool()) ||
        activation.page_reservation_.pages() != expected) {
        throw std::logic_error("KV activation capacity reservation changed");
    }
    for (std::uint32_t page = 0; page < address.page_count; ++page) {
        const LogicalKVPageHandle logical = membership(address, page);
        if (!pages_->device_resident(logical) || (pages_->address_references(logical) == 1 &&
                                                  !pages_->can_set_writer(logical, true))) {
            throw std::logic_error("KV activation has an unavailable Device page");
        }
    }
    publish_scratch_.clear();
    for (std::uint32_t page = 0; page < address.page_count; ++page) {
        publish_scratch_.push_back(pages_->physical(membership(address, page)));
    }
    tables_->publish(activation.row_->handle(), 0, publish_scratch_, stream);
    address.reservation = std::move(activation.page_reservation_);
    address.row.emplace(std::move(*activation.row_));
    activation.row_.reset();
    address.active    = true;
    activation.owner_ = nullptr;
    for (std::uint32_t page = 0; page < address.page_count; ++page) {
        const LogicalKVPageHandle logical = membership(address, page);
        if (pages_->address_references(logical) == 1) { pages_->set_writer(logical, true); }
        pages_->retain_active_reference(logical);
    }
}

void KVAddressSpaceStore::deactivate(KVAddressSpaceHandle handle) {
    Address& address = require_active(handle);
    for (std::uint32_t page = 0; page < address.page_count; ++page) {
        const LogicalKVPageHandle logical = membership(address, page);
        if (pages_->writer_references(logical) != 0 &&
            !pages_->can_set_writer(logical, false)) {
            throw std::logic_error("KV deactivation has an invalid writer reference");
        }
    }
    for (std::uint32_t page = 0; page < address.page_count; ++page) {
        const LogicalKVPageHandle logical = membership(address, page);
        if (pages_->writer_references(logical) != 0) { pages_->set_writer(logical, false); }
        pages_->release_active_reference(logical);
    }
    address.row.reset();
    address.reservation.release();
    address.active = false;
}

[[nodiscard]] KVPrefixForkReservation
KVAddressSpaceStore::prepare_prefix_fork(KVAddressSpaceHandle source_handle, KVAddressSpaceHandle destination_handle,
                    std::uint32_t frontier, std::uint32_t growth_pages,
                    std::int32_t execution_row) {
    Address& source      = require(source_handle);
    Address& destination = require(destination_handle);
    if (source.active || source.row || source.reservation.valid()) {
        throw std::logic_error("KV retained-prefix source is still active");
    }
    if (destination.active || destination.row || destination.reservation.valid() ||
        destination.page_count != 0 || destination.committed_frontier != 0) {
        throw std::logic_error("KV retained-prefix destination is not empty");
    }
    if (frontier == 0 || frontier > source.committed_frontier) {
        throw std::logic_error("KV retained-prefix frontier is unavailable");
    }
    const std::uint32_t required_pages = pages_for_tokens(frontier);
    if (growth_pages > page_capacity_ - required_pages) {
        throw std::invalid_argument("KV retained-prefix growth exceeds address capacity");
    }
    const std::uint32_t page_size    = static_cast<std::uint32_t>(kPagedKVPageSize);
    const std::uint32_t full_pages   = frontier / page_size;
    const std::uint32_t tail_columns = frontier % page_size;
    for (std::uint32_t page = 0; page < required_pages; ++page) {
        const LogicalKVPageHandle logical = membership(source, page);
        const std::uint32_t required      = page < full_pages ? page_size : tail_columns;
        if (!pages_->device_resident(logical) ||
            pages_->committed_columns(logical) < required || !pages_->can_pin_source(logical) ||
            (page < full_pages && !pages_->can_retain_reference(logical, false))) {
            throw std::logic_error("KV retained-prefix source is not stable");
        }
    }

    DeviceKVPageReservation reservation = pages_->physical_pool().make_empty_reservation();
    pages_->physical_pool().resize_reservation(reservation,
                                               growth_pages + (tail_columns != 0 ? 1U : 0U));
    KVExecutionRowLease row = tables_->acquire(execution_row);
    std::optional<LogicalKVPageHandle> tail_destination;
    if (tail_columns != 0) {
        tail_destination = pages_->materialize_transfer_destination(reservation, tail_columns);
    }
    for (std::uint32_t page = 0; page < required_pages; ++page) {
        pages_->pin_source(membership(source, page));
    }
    return KVPrefixForkReservation(*this, source_handle, destination_handle, frontier,
                                   full_pages, tail_columns, growth_pages,
                                   std::move(reservation), std::move(row), tail_destination);
}

[[nodiscard]] DeviceKVPageHandle
KVAddressSpaceStore::prefix_fork_tail_source(const KVPrefixForkReservation& fork) const {
    require_prefix_fork(fork);
    if (fork.tail_columns_ == 0) {
        throw std::logic_error("page-aligned KV prefix fork has no tail source");
    }
    const Address& source = require(fork.source_);
    return pages_->physical(membership(source, fork.full_pages_));
}

[[nodiscard]] DeviceKVPageHandle
KVAddressSpaceStore::prefix_fork_tail_destination(const KVPrefixForkReservation& fork) const {
    require_prefix_fork(fork);
    if (!fork.tail_destination_) {
        throw std::logic_error("page-aligned KV prefix fork has no tail destination");
    }
    return pages_->physical(*fork.tail_destination_);
}

void KVAddressSpaceStore::commit_prefix_fork(KVPrefixForkReservation&& fork, cudaStream_t stream) {
    require_prefix_fork(fork);
    Address& source                    = require(fork.source_);
    Address& destination               = require(fork.destination_);
    const std::uint32_t required_pages = pages_for_tokens(fork.frontier_);
    const std::uint32_t growth         = fork.growth_pages_;
    if (!fork.row_ || destination.active || destination.row ||
        destination.reservation.valid() || destination.page_count != 0 ||
        fork.page_reservation_.pages() != growth) {
        throw std::logic_error("KV prefix-fork destination changed before publication");
    }
    for (std::uint32_t page = 0; page < required_pages; ++page) {
        const LogicalKVPageHandle logical = membership(source, page);
        if (pages_->source_pins(logical) == 0 || !pages_->device_resident(logical) ||
            (page < fork.full_pages_ && !pages_->can_retain_reference(logical, false))) {
            throw std::logic_error("KV prefix-fork source changed before publication");
        }
    }
    if (fork.tail_columns_ != 0 &&
        (!fork.tail_destination_ || !pages_->valid(*fork.tail_destination_))) {
        throw std::logic_error("KV prefix-fork tail destination is stale");
    }

    publish_scratch_.clear();
    for (std::uint32_t page = 0; page < fork.full_pages_; ++page) {
        publish_scratch_.push_back(pages_->physical(membership(source, page)));
    }
    if (fork.tail_destination_) {
        publish_scratch_.push_back(pages_->physical(*fork.tail_destination_));
    }
    auto directory = prefix_directory(source, fork.full_pages_);
    if (fork.tail_destination_) {
        directory_slot(directory, fork.full_pages_) = *fork.tail_destination_;
    }
    tables_->publish(fork.row_->handle(), 0, publish_scratch_, stream);

    for (std::uint32_t page = 0; page < fork.full_pages_; ++page) {
        const LogicalKVPageHandle logical = membership(source, page);
        pages_->retain_reference(logical, false);
        pages_->protect_coverage(logical, static_cast<std::uint32_t>(kPagedKVPageSize));
    }
    if (fork.tail_destination_) {
        pages_->publish_transfer_destination(*fork.tail_destination_, true);
        fork.tail_destination_.reset();
    }
    destination.directory          = std::move(directory);
    destination.page_count         = required_pages;
    destination.committed_frontier = fork.frontier_;
    destination.reservation        = std::move(fork.page_reservation_);
    destination.row.emplace(std::move(*fork.row_));
    fork.row_.reset();
    destination.active = true;
    for (std::uint32_t page = 0; page < required_pages; ++page) {
        pages_->retain_active_reference(membership(destination, page));
    }
    for (std::uint32_t page = 0; page < required_pages; ++page) {
        pages_->unpin_source(membership(source, page));
    }
    fork.owner_ = nullptr;
}

void KVAddressSpaceStore::abort_prefix_fork(KVPrefixForkReservation& fork) noexcept {
    if (fork.owner_ != this) { return; }
    if (valid(fork.source_)) {
        Address& source                    = addresses_[fork.source_.index_];
        const std::uint32_t required_pages = pages_for_tokens(fork.frontier_);
        for (std::uint32_t page = 0; page < required_pages; ++page) {
            const LogicalKVPageHandle logical = membership(source, page);
            if (pages_->valid(logical) && pages_->source_pins(logical) != 0) {
                pages_->unpin_source(logical);
            }
        }
    }
    if (fork.tail_destination_) {
        pages_->abort_transfer_destination(*fork.tail_destination_, fork.page_reservation_);
        fork.tail_destination_.reset();
    }
    fork.page_reservation_.release();
    fork.row_.reset();
    fork.owner_ = nullptr;
}

[[nodiscard]] KVActivePrefixViewReservation
KVAddressSpaceStore::prepare_active_prefix_view(KVAddressSpaceHandle source_handle,
                           KVAddressSpaceHandle destination_handle, std::uint32_t frontier) {
    const Address& source      = require_active(source_handle);
    const Address& destination = require(destination_handle);
    if (destination.active || destination.row || destination.reservation.valid() ||
        destination.page_count != 0 || destination.committed_frontier != 0 || frontier == 0 ||
        frontier > source.checkpoint_frontier || frontier > source.committed_frontier) {
        throw std::logic_error("active KV prefix-view endpoints are invalid");
    }
    const auto page_size    = static_cast<std::uint32_t>(kPagedKVPageSize);
    const auto full_pages   = frontier / page_size;
    const auto tail_columns = frontier % page_size;
    const auto count        = pages_for_tokens(frontier);
    std::vector<LogicalKVPageHandle> sources;
    sources.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        const auto page     = membership(source, i);
        const auto required = i < full_pages ? page_size : tail_columns;
        if (!pages_->device_resident(page) || pages_->committed_columns(page) < required ||
            (!pages_->can_pin_source(page) && !pages_->can_pin_active_source(page)) ||
            (i < full_pages && !pages_->can_retain_reference(page, false))) {
            throw std::logic_error("active KV prefix-view source is not stable");
        }
        sources.push_back(page);
    }
    auto reservation = pages_->physical_pool().make_empty_reservation();
    std::optional<LogicalKVPageHandle> tail;
    if (tail_columns != 0) {
        pages_->physical_pool().resize_reservation(reservation, 1);
        tail = pages_->materialize_transfer_destination(reservation, tail_columns);
    }
    for (const auto page : sources) { pages_->pin_source(page); }
    return KVActivePrefixViewReservation(*this, source_handle, destination_handle, frontier,
                                         std::move(sources), std::move(reservation), tail);
}

[[nodiscard]] DeviceKVPageHandle
KVAddressSpaceStore::active_prefix_view_tail_source(const KVActivePrefixViewReservation& view) const {
    require_active_prefix_view(view);
    if (!view.needs_tail_copy()) {
        throw std::logic_error("page-aligned KV prefix view has no tail source");
    }
    return pages_->physical(
        membership(require(view.source_), view.frontier_ / kPagedKVPageSize));
}

[[nodiscard]] DeviceKVPageHandle
KVAddressSpaceStore::active_prefix_view_tail_destination(const KVActivePrefixViewReservation& view) const {
    require_active_prefix_view(view);
    if (!view.tail_destination_) {
        throw std::logic_error("page-aligned KV prefix view has no tail destination");
    }
    return pages_->physical(*view.tail_destination_);
}

// The caller retires the tail copy before commit or abort, and keeps the source execution
// stopped while the reservation is alive. No execution row is allocated or republished.
void KVAddressSpaceStore::commit_active_prefix_view(KVActivePrefixViewReservation&& view) {
    require_active_prefix_view(view);
    const Address& source = require_active(view.source_);
    Address& destination  = require(view.destination_);
    if (destination.active || destination.row || destination.reservation.valid() ||
        destination.page_count != 0 || destination.committed_frontier != 0 ||
        source.committed_frontier < view.frontier_ || view.tail_reservation_.pages() != 0) {
        throw std::logic_error("active KV prefix-view endpoints changed before publication");
    }
    const auto page_size  = static_cast<std::uint32_t>(kPagedKVPageSize);
    const auto full_pages = view.frontier_ / page_size;
    const auto count      = pages_for_tokens(view.frontier_);
    for (std::uint32_t i = 0; i < count; ++i) {
        const auto page     = membership(source, i);
        const auto required = i < full_pages ? page_size : view.frontier_ % page_size;
        if (page != view.sources_[i] || !pages_->device_resident(page) ||
            pages_->source_pins(page) == 0 || pages_->committed_columns(page) < required ||
            (i < full_pages && !pages_->can_retain_reference(page, false))) {
            throw std::logic_error("active KV prefix-view source changed before publication");
        }
    }
    if (view.needs_tail_copy() &&
        (!view.tail_destination_ || !pages_->valid(*view.tail_destination_))) {
        throw std::logic_error("active KV prefix-view tail destination is stale");
    }

    // Prepare all directory allocations before transferring any physical ownership.
    auto directory = prefix_directory(source, full_pages);
    if (view.tail_destination_) {
        directory_slot(directory, full_pages) = *view.tail_destination_;
    }
    for (std::uint32_t i = 0; i < full_pages; ++i) {
        const auto page = membership(source, i);
        if (pages_->writer_references(page) != 0) { pages_->set_writer(page, false); }
        pages_->retain_reference(page, false);
        pages_->protect_coverage(page, page_size);
    }
    if (view.tail_destination_) {
        pages_->publish_transfer_destination(*view.tail_destination_, false);
        pages_->protect_coverage(*view.tail_destination_, view.frontier_ % page_size);
        view.tail_destination_.reset();
    }
    destination.directory           = std::move(directory);
    destination.page_count          = count;
    destination.committed_frontier  = view.frontier_;
    destination.checkpoint_frontier = view.frontier_;
    for (std::uint32_t i = 0; i < count; ++i) { pages_->unpin_source(membership(source, i)); }
    view.owner_ = nullptr;
}

void KVAddressSpaceStore::abort_active_prefix_view(KVActivePrefixViewReservation& view) noexcept {
    if (view.owner_ != this) { return; }
    for (const auto page : view.sources_) {
        if (pages_->valid(page) && pages_->source_pins(page) != 0) {
            pages_->unpin_source(page);
        }
    }
    if (view.tail_destination_) {
        pages_->abort_transfer_destination(*view.tail_destination_, view.tail_reservation_);
        view.tail_destination_.reset();
    }
    view.tail_reservation_.release();
    view.owner_ = nullptr;
}

// A reservation covers a finite execution or recovery interval. Resizing is atomic at the pool;
// callers combining several addresses retain their old counts until the group is acquired.
void KVAddressSpaceStore::reserve_growth(KVAddressSpaceHandle handle, std::uint32_t growth_pages) {
    Address& address = require_active(handle);
    if (growth_pages > page_capacity_ - address.page_count) {
        throw std::invalid_argument("KV growth exceeds address capacity");
    }
    pages_->physical_pool().resize_reservation(address.reservation, growth_pages);
}

void KVAddressSpaceStore::release_growth(KVAddressSpaceHandle handle) {
    Address& address = require_active(handle);
    pages_->physical_pool().resize_reservation(address.reservation, 0);
}

void KVAddressSpaceStore::settle_growth(KVAddressSpaceHandle handle, std::uint32_t frontier,
                   std::uint32_t retain_through) {
    if (frontier >= committed_frontier(handle)) { commit_frontier(handle, frontier); }
    destructive_truncate(handle, frontier);
    reserve_growth(handle, growth_pages_for_tokens(handle, retain_through));
}

// Coverage is a lower bound. A speculative mapping may already extend beyond this stage's
// needs; only an explicit truncate releases it, and commit_frontier publishes valid tokens.
void KVAddressSpaceStore::ensure_mapped_to_tokens(KVAddressSpaceHandle handle, std::uint32_t tokens,
                             cudaStream_t stream) {
    Address& address           = require_active(handle);
    const std::uint32_t target = pages_for_tokens(tokens);
    if (target > address.page_count + address.reservation.pages()) {
        throw std::invalid_argument(
            "KV coverage exceeds reserved unit growth: tokens=" + std::to_string(tokens) +
            " required_pages=" + std::to_string(target) +
            " mapped_pages=" + std::to_string(address.page_count) +
            " reserved_pages=" + std::to_string(address.reservation.pages()));
    }
    if (target <= address.page_count) { return; }
    const std::uint32_t begin = address.page_count;
    const std::uint32_t count = target - begin;
    // Prepare only the append paths. Existing shared prefix nodes remain immutable.
    for (std::uint32_t page = begin; page < target; ++page) {
        (void)directory_slot(address.directory, page);
    }
    materialization_scratch_.assign(count, LogicalKVPageHandle{});
    std::span<LogicalKVPageHandle> added(materialization_scratch_);
    const std::optional<LogicalKVPageHandle> predecessor =
        begin == 0 ? std::nullopt
                   : std::optional<LogicalKVPageHandle>(membership(address, begin - 1U));
    pages_->materialize(address.reservation, added, predecessor);
    try {
        publish_scratch_.clear();
        for (const LogicalKVPageHandle page : added) {
            publish_scratch_.push_back(pages_->physical(page));
        }
        tables_->publish(address.row->handle(), begin, publish_scratch_, stream);
    } catch (...) {
        for (LogicalKVPageHandle& page : added) {
            pages_->dematerialize(page, address.reservation);
            page = {};
        }
        throw;
    }
    for (std::uint32_t offset = 0; offset < count; ++offset) {
        pages_->retain_active_reference(added[offset]);
        directory_slot(address.directory, begin + offset) = added[offset];
    }
    address.page_count = target;
}

void KVAddressSpaceStore::commit_frontier(KVAddressSpaceHandle handle, std::uint32_t frontier) {
    Address& address = require_active(handle);
    if (frontier < address.committed_frontier ||
        pages_for_tokens(frontier) > address.page_count) {
        throw std::invalid_argument("KV committed frontier is invalid");
    }
    if (frontier == address.committed_frontier) { return; }
    const std::uint32_t page_size          = static_cast<std::uint32_t>(kPagedKVPageSize);
    const std::uint32_t first_changed_page = address.committed_frontier / page_size;
    const std::uint32_t final_changed_page = (frontier - 1U) / page_size;
    for (std::uint32_t page = first_changed_page; page <= final_changed_page; ++page) {
        const std::uint32_t begin   = page * static_cast<std::uint32_t>(kPagedKVPageSize);
        const std::uint32_t columns = std::min(page_size, frontier - begin);
        if (columns > pages_->committed_columns(membership(address, page))) {
            pages_->commit_coverage(membership(address, page), columns);
        }
    }
    address.committed_frontier = frontier;
}

} // namespace ninfer::program
