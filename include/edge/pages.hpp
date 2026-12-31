#pragma once
#include <memory>
#include <stdexcept>
#include <vector>
#include <numeric>

namespace edge {
// Single scheduler thread. Release only after completion of the last GPU read.
class PagePool {
    struct State {
        std::vector<int> free, refs;
        int size;
        State(int n, int width) : size(width) {
            if (n <= 0 || width <= 0)
                throw std::invalid_argument("invalid KV capacity");
            free.resize(n);
            refs.resize(n);
            std::iota(free.begin(), free.end(), 0);
        }
    };
    std::shared_ptr<State> state;

  public:
    class Lease {
        std::shared_ptr<State> owner;
        std::vector<int> ids;
        friend class PagePool;
        explicit Lease(std::shared_ptr<State> p) : owner(std::move(p)) {}

      public:
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease(Lease&&) noexcept = default;
        ~Lease() {
            if (owner)
                for (int id : ids)
                    if (--owner->refs[id] == 0)
                        owner->free.push_back(id);
        }
        Lease fork() const {
            if (!owner)
                throw std::logic_error("retired request");
            Lease result(owner);
            result.ids = ids;
            for (int id : ids)
                ++owner->refs[id];
            return result;
        }
        int references(size_t index) const {
            if (!owner)
                throw std::logic_error("retired request");
            return owner->refs.at(ids.at(index));
        }
        bool shared(size_t index) const { return references(index) > 1; }
        // Publish the replacement only after the copy succeeds.
        template <class Copy> void detach(size_t index, Copy copy) {
            if (!shared(index))
                return;
            if (owner->free.empty())
                throw std::length_error("KV exhausted");
            int old = ids[index], fresh = owner->free.back();
            copy(old, fresh);
            owner->free.pop_back();
            --owner->refs[old];
            owner->refs[fresh] = 1;
            ids[index] = fresh;
        }
        void ensure(size_t tokens) {
            if (!owner)
                throw std::logic_error("retired request");
            size_t width = owner->size;
            size_t count = tokens / width + (tokens % width != 0);
            if (count <= ids.size())
                return;
            auto& free = owner->free;
            if (count - ids.size() > free.size())
                throw std::length_error("KV exhausted");
            ids.reserve(count);
            while (ids.size() < count) {
                ids.push_back(free.back());
                owner->refs[free.back()] = 1;
                free.pop_back();
            }
        }
        const std::vector<int>& table() const noexcept { return ids; }
    };
    PagePool(int n, int width) : state(std::make_shared<State>(n, width)) {}
    Lease acquire() { return Lease(state); }
    size_t available() const { return state->free.size(); }
};
} // namespace edge
