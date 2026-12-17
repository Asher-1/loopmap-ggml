#include "sp_comm.hpp"

#include "common.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <thread>

namespace loopmap {

bool sp_split_views(int num_views, int world_size, std::vector<int>& counts) {
    if (world_size < 2) {
        log_error("sequence parallelism needs at least 2 ranks, got %d",
                  world_size);
        return false;
    }
    if (num_views < world_size) {
        log_error("sequence parallelism over %d ranks needs at least %d "
                  "views, got %d",
                  world_size, world_size, num_views);
        return false;
    }
    const int base = num_views / world_size;
    const int rem = num_views % world_size;
    counts.resize(world_size);
    for (int r = 0; r < world_size; r++) counts[r] = base + (r < rem);
    return true;
}

namespace {

constexpr int kHandshakeTimeoutMs = 120000;
constexpr int kInitTimeoutMs = 600000;

void set_socket_opts(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

bool wait_fd(int fd, short events, int timeout_ms) {
    pollfd p{fd, events, 0};
    int rc = 0;
    do {
        rc = poll(&p, 1, timeout_ms);
    } while (rc < 0 && errno == EINTR);
    return rc > 0 && (p.revents & events);
}

}  // namespace

SpComm::~SpComm() { close(); }

void SpComm::close() {
    for (int fd : fds_) {
        if (fd >= 0) ::close(fd);
    }
    fds_.clear();
}

bool SpComm::write_all(int fd, const void* p, size_t n) {
    const char* cur = (const char*)p;
    size_t left = n;
    while (left > 0) {
        ssize_t w = ::send(fd, cur, left, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        cur += w;
        left -= (size_t)w;
    }
    return true;
}

bool SpComm::read_all(int fd, void* p, size_t n) {
    char* cur = (char*)p;
    size_t left = n;
    while (left > 0) {
        ssize_t r = ::recv(fd, cur, left, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;  // peer closed
        cur += r;
        left -= (size_t)r;
    }
    return true;
}

int SpComm::create_listener(uint16_t* port_out) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        log_error("sp_comm: socket failed: %s", strerror(errno));
        return -1;
    }
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (::bind(fd, (sockaddr*)&addr, sizeof(addr)) != 0) {
        log_error("sp_comm: bind failed: %s", strerror(errno));
        ::close(fd);
        return -1;
    }
    socklen_t len = sizeof(addr);
    if (::getsockname(fd, (sockaddr*)&addr, &len) != 0) {
        log_error("sp_comm: getsockname failed: %s", strerror(errno));
        ::close(fd);
        return -1;
    }
    if (::listen(fd, 64) != 0) {
        log_error("sp_comm: listen failed: %s", strerror(errno));
        ::close(fd);
        return -1;
    }
    if (port_out) *port_out = ntohs(addr.sin_port);
    return fd;
}

std::unique_ptr<SpComm> SpComm::accept_workers(int listen_fd,
                                               int world_size) {
    if (world_size < 2) {
        log_error("sp_comm: world_size must be >= 2, got %d", world_size);
        ::close(listen_fd);
        return nullptr;
    }
    auto comm = std::unique_ptr<SpComm>(new SpComm());
    comm->root_ = true;
    comm->rank_ = 0;
    comm->size_ = world_size;
    comm->fds_.assign(world_size, -1);
    for (int got = 1; got < world_size; got++) {
        if (!wait_fd(listen_fd, POLLIN, kHandshakeTimeoutMs)) {
            log_error("sp_comm: timed out waiting for %d worker(s)",
                      world_size - got);
            ::close(listen_fd);
            return nullptr;
        }
        int fd = ::accept(listen_fd, nullptr, nullptr);
        if (fd < 0) {
            if (errno == EINTR) {
                got--;
                continue;
            }
            log_error("sp_comm: accept failed: %s", strerror(errno));
            ::close(listen_fd);
            return nullptr;
        }
        set_socket_opts(fd);
        int32_t rank = -1;
        if (!read_all(fd, &rank, sizeof(rank)) || rank < 1 ||
            rank >= world_size || comm->fds_[rank] >= 0) {
            log_error("sp_comm: bad worker handshake (rank=%d)", (int)rank);
            ::close(fd);
            ::close(listen_fd);
            return nullptr;
        }
        comm->fds_[rank] = fd;
    }
    ::close(listen_fd);
    return comm;
}

std::unique_ptr<SpComm> SpComm::connect_worker(uint16_t port, int rank,
                                               int world_size) {
    if (rank < 1 || rank >= world_size) {
        log_error("sp_comm: invalid worker rank %d for world %d", rank,
                  world_size);
        return nullptr;
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(120);
    int fd = -1;
    while (std::chrono::steady_clock::now() < deadline) {
        fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) {
            log_error("sp_comm: socket failed: %s", strerror(errno));
            return nullptr;
        }
        if (::connect(fd, (sockaddr*)&addr, sizeof(addr)) == 0) break;
        ::close(fd);
        fd = -1;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (fd < 0) {
        log_error("sp_comm: could not connect to rank 0 on port %u", port);
        return nullptr;
    }
    set_socket_opts(fd);
    int32_t r = rank;
    if (!write_all(fd, &r, sizeof(r))) {
        log_error("sp_comm: worker %d failed to send handshake", rank);
        ::close(fd);
        return nullptr;
    }
    auto comm = std::unique_ptr<SpComm>(new SpComm());
    comm->root_ = false;
    comm->rank_ = rank;
    comm->size_ = world_size;
    comm->fds_.assign(1, fd);
    return comm;
}

bool SpComm::bcast_root(void* data, size_t bytes) {
    if (root_) {
        for (int r = 1; r < size_; r++)
            if (!write_all(fds_[r], data, bytes)) return false;
        return true;
    }
    return read_all(fds_[0], data, bytes);
}

bool SpComm::worker_send_status(int32_t status) {
    if (root_) return false;
    return write_all(fds_[0], &status, sizeof(status));
}

bool SpComm::root_recv_statuses(std::vector<int32_t>& statuses) {
    if (!root_) return false;
    statuses.assign(size_, 0);
    statuses[0] = 1;
    for (int r = 1; r < size_; r++) {
        if (!wait_fd(fds_[r], POLLIN, kInitTimeoutMs)) {
            log_error("sp_comm: timed out waiting for worker %d init", r);
            return false;
        }
        if (!read_all(fds_[r], &statuses[r], sizeof(int32_t))) return false;
    }
    return true;
}

bool SpComm::allgather(const void* local,
                       const std::vector<size_t>& counts,
                       std::vector<char>& all) {
    if ((int)counts.size() != size_) return false;
    size_t total = 0;
    for (size_t c : counts) total += c;
    if (root_) {
        all.assign(total, 0);
        size_t off = 0;
        if (counts[0] > 0) {
            if (!local) return false;
            memcpy(all.data(), local, counts[0]);
        }
        off = counts[0];
        for (int r = 1; r < size_; r++) {
            if (counts[r] > 0 &&
                !read_all(fds_[r], all.data() + off, counts[r]))
                return false;
            off += counts[r];
        }
        for (int r = 1; r < size_; r++) {
            if (!write_all(fds_[r], all.data(), total)) return false;
        }
        return true;
    }
    if (counts[rank_] > 0 &&
        !write_all(fds_[0], local, counts[rank_]))
        return false;
    all.resize(total);
    return read_all(fds_[0], all.data(), total);
}

bool SpComm::gather_to_root(const void* local,
                            const std::vector<size_t>& counts,
                            std::vector<char>& all) {
    if ((int)counts.size() != size_) return false;
    if (root_) {
        size_t total = 0;
        for (size_t c : counts) total += c;
        all.assign(total, 0);
        if (counts[0] > 0) {
            if (!local) return false;
            memcpy(all.data(), local, counts[0]);
        }
        size_t off = counts[0];
        for (int r = 1; r < size_; r++) {
            if (counts[r] > 0 &&
                !read_all(fds_[r], all.data() + off, counts[r]))
                return false;
            off += counts[r];
        }
        return true;
    }
    return counts[rank_] == 0 ||
           write_all(fds_[0], local, counts[rank_]);
}

bool SpComm::scatter_from_root(const void* all,
                               const std::vector<size_t>& counts,
                               void* local) {
    if ((int)counts.size() != size_) return false;
    if (root_) {
        if (!all) return false;
        const char* base = (const char*)all;
        if (counts[0] > 0) {
            if (!local) return false;
            memcpy(local, base, counts[0]);
        }
        size_t off = counts[0];
        for (int r = 1; r < size_; r++) {
            if (counts[r] > 0 &&
                !write_all(fds_[r], base + off, counts[r]))
                return false;
            off += counts[r];
        }
        return true;
    }
    return counts[rank_] == 0 ||
           read_all(fds_[0], local, counts[rank_]);
}

bool SpComm::allreduce_sum2(const float in[2], float out[2]) {
    if (root_) {
        float sum[2] = {0.0f, 0.0f};
        sum[0] += in[0];
        sum[1] += in[1];
        for (int r = 1; r < size_; r++) {
            float v[2] = {0.0f, 0.0f};
            if (!read_all(fds_[r], v, sizeof(v))) return false;
            sum[0] += v[0];
            sum[1] += v[1];
        }
        for (int r = 1; r < size_; r++) {
            if (!write_all(fds_[r], sum, sizeof(sum))) return false;
        }
        out[0] = sum[0];
        out[1] = sum[1];
        return true;
    }
    if (!write_all(fds_[0], in, 2 * sizeof(float))) return false;
    return read_all(fds_[0], out, 2 * sizeof(float));
}

// Variable-length blob helpers. A uint64 byte count prefixes each payload; a
// 4 GiB cap catches a desynchronised peer instead of allocating its garbage.
bool SpComm::send_blob_root_to_rank(int rank, const void* data, size_t bytes) {
    if (!root_ || rank <= 0 || rank >= size_) return false;
    const uint64_t n = (uint64_t)bytes;
    if (!write_all(fds_[rank], &n, sizeof(n))) return false;
    return bytes == 0 || write_all(fds_[rank], data, bytes);
}

bool SpComm::recv_blob_from_root(std::vector<char>& out) {
    if (root_) return false;
    uint64_t n = 0;
    if (!read_all(fds_[0], &n, sizeof(n))) return false;
    if (n > (uint64_t{1} << 32)) {
        log_error("sp_comm: sparse session blob too large (%llu bytes)",
                  (unsigned long long)n);
        return false;
    }
    out.resize((size_t)n);
    return n == 0 || read_all(fds_[0], out.data(), (size_t)n);
}

bool SpComm::send_blob_to_root(const void* data, size_t bytes) {
    if (root_) return false;
    const uint64_t n = (uint64_t)bytes;
    if (!write_all(fds_[0], &n, sizeof(n))) return false;
    return bytes == 0 || write_all(fds_[0], data, bytes);
}

bool SpComm::recv_blob_from_rank(int rank, std::vector<char>& out) {
    if (!root_ || rank <= 0 || rank >= size_) return false;
    uint64_t n = 0;
    if (!read_all(fds_[rank], &n, sizeof(n))) return false;
    if (n > (uint64_t{1} << 32)) {
        log_error("sp_comm: sparse session blob too large (%llu bytes)",
                  (unsigned long long)n);
        return false;
    }
    out.resize((size_t)n);
    return n == 0 || read_all(fds_[rank], out.data(), (size_t)n);
}

}  // namespace loopmap
