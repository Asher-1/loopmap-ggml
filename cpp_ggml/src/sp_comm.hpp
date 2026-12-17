// Multi-process sequence-parallel transport (single-host TCP option).
//
// The C++ sequence-parallel schedule was originally driven from one process
// holding P ggml backends.  The multi-process path mirrors the Python
// ParallelLoopMapper: rank 0 stays in the parent process and spawns P-1 worker
// processes; every rank owns its views, its backend and its staged weights,
// and the ranks exchange slices over a small TCP collective layer.  This is
// transport-only: no NCCL or MPI dependency is required, so it works on CPU,
// CUDA and Vulkan processes and can also exercise multi-processing on a
// single-GPU host (explicit device reuse).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace loopmap {

// Same contiguous split as loopmap.models.sequence_parallel_inference
// .split_views: earlier ranks take the remainder; needs >= 2 ranks and at
// least one view per rank.
bool sp_split_views(int num_views, int world_size, std::vector<int>& counts);

class SpComm {
   public:
    ~SpComm();
    SpComm(const SpComm&) = delete;
    SpComm& operator=(const SpComm&) = delete;

    // Rank 0 binds 127.0.0.1:0 and returns the listening socket + port.
    // Returns -1 on failure (and logs).
    static int create_listener(uint16_t* port_out);
    // Rank 0: accept world_size-1 worker connections. Each worker sends its
    // int32 rank immediately after connecting. Closes listen_fd.
    static std::unique_ptr<SpComm> accept_workers(int listen_fd,
                                                  int world_size);
    // Worker: connect to rank 0's listening port and announce this rank.
    static std::unique_ptr<SpComm> connect_worker(uint16_t port, int rank,
                                                  int world_size);

    int rank() const { return rank_; }
    int world_size() const { return size_; }
    bool is_root() const { return root_; }

    // Rank 0 -> every other rank (or every worker receiving from rank 0).
    // All ranks call this with the same byte count.
    bool bcast_root(void* data, size_t bytes);

    // Worker reports load/init status (1 ok, 0 failed) after constructing its
    // runtime; root waits for every rank in rank order.
    bool worker_send_status(int32_t status);
    bool root_recv_statuses(std::vector<int32_t>& statuses);

    // All-gather rank-indexed byte slices. `counts` has world_size entries;
    // `local` is this rank's slice. On return `all` is the concatenation in
    // rank order (fits the contiguous [.., views] layout of the model state
    // and of the per-view output buffers).
    bool allgather(const void* local, const std::vector<size_t>& counts,
                   std::vector<char>& all);

    // Gather to rank 0 only: root fills `all` (concatenation in rank order,
    // including its own local slice); workers only send.
    bool gather_to_root(const void* local, const std::vector<size_t>& counts,
                        std::vector<char>& all);

    // Scatter from rank 0: root holds the concatenation in `all` and copies
    // rank r's slice into `local`; workers receive their slice.
    bool scatter_from_root(const void* all, const std::vector<size_t>& counts,
                           void* local);

    // Sum two floats across ranks in rank order (rank 0 first) and broadcast
    // the result; mirrors the in-process driver's accumulation order.
    bool allreduce_sum2(const float in[2], float out[2]);

    // Variable-length rank-targeted blobs, used by the accelerated sparse
    // session (centroid tensors have per-layer/per-rank sizes). The length is
    // a uint64 prefix; rank 0 sends/receives one blob per worker.
    bool send_blob_root_to_rank(int rank, const void* data, size_t bytes);
    bool recv_blob_from_root(std::vector<char>& out);
    bool send_blob_to_root(const void* data, size_t bytes);
    bool recv_blob_from_rank(int rank, std::vector<char>& out);

    // Close sockets (idempotent; safe from destructor).
    void close();

   private:
    SpComm() = default;
    static bool write_all(int fd, const void* p, size_t n);
    static bool read_all(int fd, void* p, size_t n);

    bool root_ = false;
    int rank_ = 0;
    int size_ = 1;
    // Root: index r -> socket to worker r (fds_[0] = -1). Worker: fds_[0] is
    // the socket to rank 0.
    std::vector<int> fds_;
};

}  // namespace loopmap
