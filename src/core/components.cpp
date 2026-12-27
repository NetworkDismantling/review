// Part of the Network Dismantling review. SPDX-License-Identifier: GPL-3.0-or-later
#include <ndbench/components.hpp>

#include <limits>
#include <stdexcept>

namespace ndbench {

namespace {
constexpr Node no_node = -1;
constexpr std::size_t detached_search = std::numeric_limits<std::size_t>::max();
}  // namespace

Components::Components(const Graph& graph)
    : graph_(&graph),
      labels_(graph.num_nodes(), removed),
      owner_(graph.num_nodes(), -1),
      next_(graph.num_nodes(), no_node),
      next_edge_(graph.num_nodes(), 0) {
    label_all();
    update_largest();
}

void Components::label_all() {
    std::vector<Node> queue;
    for (std::size_t start = 0; start < labels_.size(); ++start) {
        if (labels_[start] != removed) {
            continue;
        }

        const auto label = static_cast<Label>(sizes_.size());
        labels_[start] = label;
        queue.assign(1, static_cast<Node>(start));
        for (std::size_t i = 0; i < queue.size(); ++i) {
            for (const auto neighbor : graph_->neighbors(queue[i])) {
                if (labels_[neighbor] == removed) {
                    labels_[neighbor] = label;
                    queue.push_back(neighbor);
                }
            }
        }

        sizes_.push_back(0);
        set_size(label, static_cast<std::int64_t>(queue.size()));
    }
}

void Components::remove(Node node) {
    if (node < 0 || static_cast<std::size_t>(node) >= labels_.size()) {
        throw std::invalid_argument("the node to remove does not exist");
    }
    if (labels_[node] == removed) {
        throw std::invalid_argument("the node was already removed");
    }

    const auto label = labels_[node];
    labels_[node] = removed;
    detached_nodes_.clear();
    detached_.clear();

    auto remaining = sizes_[label] - 1;
    start_searches(node);

    const auto is_root = [this](std::size_t search) { return searches_[search].parent == search; };
    while (active_.size() > 1) {
        for (const auto search : active_) {
            if (!is_root(search)) {
                continue;  // Merged into another one in this round
            }
            if (searches_[search].todo_head != no_node) {
                advance(search);
            } else {
                remaining -= detach(searches_[search]);
                searches_[search].parent = detached_search;
            }
        }
        std::erase_if(active_, [&](std::size_t search) { return !is_root(search); });
    }

    first_owner_ += static_cast<std::int64_t>(searches_.size());
    set_size(label, remaining);
    update_largest();
}

std::vector<Components::Fragment> Components::fragments() const {
    std::vector<Fragment> fragments;
    fragments.reserve(detached_.size());
    for (const auto& [label, begin, end] : detached_) {
        fragments.push_back({label, {detached_nodes_.data() + begin, end - begin}});
    }
    return fragments;
}

void Components::start_searches(Node removed_node) {
    searches_.clear();
    active_.clear();
    for (const auto neighbor : graph_->neighbors(removed_node)) {
        if (labels_[neighbor] == removed || owner_[neighbor] >= first_owner_) {
            continue;
        }
        const auto search = searches_.size();
        reach(neighbor, search);
        searches_.push_back({no_node, no_node, neighbor, neighbor, search});
        active_.push_back(search);
    }
}

std::size_t Components::find(std::size_t search) noexcept {
    while (searches_[search].parent != search) {
        searches_[search].parent = searches_[searches_[search].parent].parent;
        search = searches_[search].parent;
    }
    return search;
}

void Components::merge(std::size_t a, std::size_t b) noexcept {
    const auto append = [this](Node& head, Node& tail, Node other_head, Node other_tail) {
        if (other_head == no_node) {
            return;
        }
        (head == no_node ? head : next_[tail]) = other_head;
        tail = other_tail;
    };

    auto& into = searches_[a];
    auto& from = searches_[b];
    append(into.done_head, into.done_tail, from.done_head, from.done_tail);
    append(into.todo_head, into.todo_tail, from.todo_head, from.todo_tail);
    from.parent = a;
}

void Components::advance(std::size_t search) {
    const auto node = searches_[search].todo_head;
    const auto neighbors = graph_->neighbors(node);

    if (next_edge_[node] == neighbors.size()) {
        // All the edges of the node were followed: move it to the other list
        auto& current = searches_[search];
        current.todo_head = next_[node];
        next_[node] = no_node;
        (current.done_head == no_node ? current.done_head : next_[current.done_tail]) = node;
        current.done_tail = node;
        return;
    }

    const auto neighbor = neighbors[next_edge_[node]++];
    if (labels_[neighbor] == removed) {
        return;
    }
    if (owner_[neighbor] >= first_owner_) {
        const auto other = find(static_cast<std::size_t>(owner_[neighbor] - first_owner_));
        if (other != search) {
            merge(search, other);
        }
        return;
    }

    reach(neighbor, search);
    next_[searches_[search].todo_tail] = neighbor;
    searches_[search].todo_tail = neighbor;
}

void Components::reach(Node node, std::size_t search) noexcept {
    owner_[node] = first_owner_ + static_cast<std::int64_t>(search);
    next_[node] = no_node;
    next_edge_[node] = 0;
}

std::int64_t Components::detach(const Search& search) {
    const auto label = static_cast<Label>(sizes_.size());
    const auto begin = detached_nodes_.size();
    for (auto node = search.done_head; node != no_node; node = next_[node]) {
        labels_[node] = label;
        detached_nodes_.push_back(node);
    }

    const auto size = static_cast<std::int64_t>(detached_nodes_.size() - begin);
    detached_.push_back({label, begin, detached_nodes_.size()});
    sizes_.push_back(0);
    set_size(label, size);
    return size;
}

void Components::set_size(Label label, std::int64_t size) {
    sizes_[label] = size;
    if (size > 0) {
        by_size_.emplace(size, label);
    }
}

void Components::update_largest() {
    const auto drop_stale_entries = [this] {
        while (!by_size_.empty() && sizes_[by_size_.top().second] != by_size_.top().first) {
            by_size_.pop();
        }
    };

    lcc_size_ = 0;
    slcc_size_ = 0;
    drop_stale_entries();
    if (by_size_.empty()) {
        return;
    }

    const auto largest = by_size_.top();
    by_size_.pop();
    drop_stale_entries();
    lcc_size_ = largest.first;
    slcc_size_ = by_size_.empty() ? 0 : by_size_.top().first;
    by_size_.push(largest);
}

}  // namespace ndbench
