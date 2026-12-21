// NVMe expert tier for the MoE offload cache (--moe-expert-source nvme): the checkpoint's expert
// tensors stay on disk and host RAM holds a fixed pool of expert slots in the bank row layout the
// GPU copy kernels read. A doorbell thread maps each GPU slot-cache miss to a RAM slot, reading the
// misses from disk through a reader pool; predicted experts are read ahead at low priority.
//
// Demand protocol (one channel: resolve calls run one after another on the compute stream). Every word has
// one writer and carries the request's sequence number in its high half, so nothing is reset and a stale
// copy of a word (a late write-back, a cached read) shows an old tag instead of passing for the current one:
//   GPU   seq += 1; req := [layer, n, ids...] tagged seq; ready := seq
//   host  once every req word carries ready's seq: resp[i] := RAM slot of (layer, id i) tagged seq,
//         reading misses; done := seq
//   GPU   spin until done >= seq and every resp word carries seq (kernel/triton/expert_tier.py)
// With early answers (set_early_answer, when the GPU copy waits per row) done goes out as soon as the slots
// are claimed and rows[i] := 1 tagged seq once expert i is in RAM, so RAM hits cross PCIe while the disk
// is still reading the rest.
// The GPU only rings again after its copies from the previous response finished (same stream), so
// between doorbells only the last response's slots are protected from eviction.
//
// Eviction: LRU, or (default) LFU with exponential decay. The pool only sees GPU-cache misses, so an expert
// that stays hot on the GPU stops touching RAM and ages out of an LRU while it is still in use; the decayed
// demand count keeps it (on a recorded DeepSeek-V4.1 stream: 23% of demands read from disk against LRU's 30%).
// "learned" evicts the lowest hint[key] + (w_lfu + w_pos_lfu * pos[layer]) * log(decayed count): the GPU writes
// hint and pos (log tokens since the prompt) per layer from the router's scores (kernel/triton/expert_hint.py), a
// reuse model fitted offline that trusts the count more as a reply goes on; LFU until set_hints.
//
// Prefetch: the GPU writes predicted ids to pf_ids[l] and bumps pf_flag[l] without waiting; the host reads
// them when the flag moves on. Queued prefetches for a layer the GPU has already passed are dropped at the
// next demand doorbell.
//
// Oracle (research): record_to(path) appends every request's GPU misses; set_oracle(...) replays such a record
// of the same requests as prefetch -- serving request seq queues the misses of seq + 1 .. seq + ahead and keeps
// their RAM-resident experts from eviction -- the ceiling of any predictor at that lookahead. recall < 1 skips
// that share of the right reads and waste adds that many wrong ones per request (a predictor's misses and false
// positives), both drawn from a hash of (seq, expert) so every lookahead round makes the same choices.

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <torch/extension.h>

#if defined(FREETOKEN_ROW_STORE_HIP)
#include <hip/hip_runtime_api.h>
#endif

namespace py = pybind11;

namespace {

constexpr int64_t kPage = 4096;

int64_t load_acquire(const int64_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
void store_release(int64_t *p, int64_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }

// A doorbell word: the low 31 bits of the sequence number above a 32-bit value.
int64_t tagged(int64_t seq, int64_t value) {
  return (int64_t)(((uint64_t)(seq & 0x7fffffff) << 32) | (uint32_t)value);
}
bool has_tag(int64_t word, int64_t seq) { return ((uint64_t)word >> 32) == (uint64_t)(seq & 0x7fffffff); }
int64_t untag(int64_t word) { return (int32_t)(uint32_t)word; }

int64_t round_up(int64_t v, int64_t a) { return (v + a - 1) / a * a; }

// Read at least need bytes into buf; len is the aligned span the request may cover past EOF.
void read_at_least(int fd, uint8_t *buf, int64_t len, int64_t need, int64_t off) {
  int64_t done = 0;
  while (done < need) {
    ssize_t got = ::pread(fd, buf + done, len - done, off + done);
    if (got < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error(std::string("expert tier pread: ") + std::strerror(errno));
    }
    if (got == 0) break;
    done += got;
  }
  if (done < need)
    throw std::runtime_error("expert tier: short read at offset " + std::to_string(off) + ": got " +
                             std::to_string(done) + " of " + std::to_string(need));
}

struct TierFile {
  int fd = -1;
  bool direct = false;
};

class ExpertTier {
  enum State : uint8_t { kFree, kLoading, kReady };

  // One chunk of one piece: small chunks keep many readers on one expert and the trailing bounce copy short.
  struct Job {
    int32_t slot;
    int32_t piece;
    int32_t chunk;
  };

 public:
  ExpertTier(std::vector<std::string> paths, int64_t num_layers, int64_t num_experts, int64_t num_slots,
             std::vector<int64_t> piece_bank, std::vector<int64_t> piece_dst, std::vector<int64_t> piece_bytes,
             std::vector<uintptr_t> bank_base, std::vector<int64_t> bank_row_bytes, torch::Tensor piece_file,
             torch::Tensor piece_offset, uintptr_t ready, uintptr_t done, uintptr_t req, uintptr_t resp,
             uintptr_t rows, int64_t req_cap, std::vector<uintptr_t> pf_flags,
             uintptr_t pf_ids, int64_t pf_cap, int64_t readers, int64_t max_prefetch,
             int64_t prefetch_readers, int64_t chunk_bytes, bool direct_io, std::string policy,
             int64_t lfu_half_life)
      : L_(num_layers), E_(num_experts), S_(num_slots), P_((int64_t)piece_bank.size()),
        piece_bank_(std::move(piece_bank)), piece_dst_(std::move(piece_dst)), piece_bytes_(std::move(piece_bytes)),
        bank_base_(std::move(bank_base)), bank_row_bytes_(std::move(bank_row_bytes)),
        ready_(reinterpret_cast<int64_t *>(ready)), done_(reinterpret_cast<int64_t *>(done)),
        req_(reinterpret_cast<int64_t *>(req)), resp_(reinterpret_cast<int64_t *>(resp)),
        rows_(reinterpret_cast<int64_t *>(rows)), req_cap_(req_cap),
        pf_ids_(reinterpret_cast<int32_t *>(pf_ids)), pf_cap_(pf_cap), max_prefetch_(max_prefetch),
        prefetch_readers_(std::max<int64_t>(1, prefetch_readers)),
        chunk_(std::max<int64_t>(kPage, chunk_bytes / kPage * kPage)), lfu_(policy == "lfu" || policy == "learned"),
        learned_(policy == "learned") {
    if (L_ <= 0 || E_ <= 0 || P_ <= 0) throw std::runtime_error("expert tier: empty geometry");
    if (policy != "lfu" && policy != "lru" && policy != "learned") throw std::runtime_error("expert tier: unknown RAM policy " + policy);
    // half-life in demands; ~5x the pool sat at the optimum of the recorded stream (10x-20x flat beside it)
    lam_ = std::log(2.0) / (double)(lfu_half_life > 0 ? lfu_half_life : 5 * S_);
    if (piece_dst_.size() != (size_t)P_ || piece_bytes_.size() != (size_t)P_)
      throw std::runtime_error("expert tier: piece_bank, piece_dst and piece_bytes differ in length");
    if (bank_base_.size() != bank_row_bytes_.size()) throw std::runtime_error("expert tier: bank arrays differ in length");
    for (int64_t p = 0; p < P_; p++) {
      const int64_t b = piece_bank_[p];
      if (b < 0 || b >= (int64_t)bank_base_.size() || piece_dst_[p] < 0 || piece_bytes_[p] <= 0 ||
          piece_dst_[p] + piece_bytes_[p] > bank_row_bytes_[b])
        throw std::runtime_error("expert tier: piece " + std::to_string(p) + " falls outside its bank row");
    }
    // a slot must never be evicted while a request still needs it: one layer's demand plus the last response
    if (S_ < 2 * std::min(req_cap_, E_) + max_prefetch_ + 1)
      throw std::runtime_error("expert tier: " + std::to_string(S_) + " RAM slots cannot hold two layers' demand (" +
                               std::to_string(2 * std::min(req_cap_, E_)) + ") plus " + std::to_string(max_prefetch_) +
                               " prefetches");
    const int64_t n = L_ * E_ * P_;
    piece_file = piece_file.contiguous().to(torch::kInt64);
    piece_offset = piece_offset.contiguous().to(torch::kInt64);
    if (piece_file.numel() != n || piece_offset.numel() != n)
      throw std::runtime_error("expert tier: piece_file / piece_offset want " + std::to_string(n) + " entries");
    file_of_.assign(piece_file.data_ptr<int64_t>(), piece_file.data_ptr<int64_t>() + n);
    offset_of_.assign(piece_offset.data_ptr<int64_t>(), piece_offset.data_ptr<int64_t>() + n);
    for (const std::string &path : paths) {
      TierFile f;
      if (direct_io) f.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
      f.direct = f.fd >= 0;
      if (f.fd < 0) f.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
      if (f.fd < 0) throw std::runtime_error(path + ": " + std::strerror(errno));
      if (!f.direct && !page_cache_) posix_fadvise(f.fd, 0, 0, POSIX_FADV_RANDOM);
      files_.push_back(f);
    }
    for (int64_t i = 0; i < n; i++)
      if (file_of_[i] < 0 || file_of_[i] >= (int64_t)files_.size() || offset_of_[i] < 0)
        throw std::runtime_error("expert tier: piece source " + std::to_string(i) + " is out of range");
    for (uintptr_t a : pf_flags) pf_flags_.push_back(reinterpret_cast<int64_t *>(a));
    if (!pf_flags_.empty() && (int64_t)pf_flags_.size() != L_)
      throw std::runtime_error("expert tier: want one prefetch flag per layer");
    pf_last_.assign(pf_flags_.size(), 0);

    key_slot_.assign(L_ * E_, -1);
    slot_key_.assign(S_, -1);
    state_.assign(S_, kFree);
    pending_.assign(S_, 0);
    started_.assign(S_, 0);
    speculative_.assign(S_, 0);
    protected_.assign(S_, 0);
    prev_.assign(S_, -1);
    next_.assign(S_, -1);
    slot_ver_.assign(S_, 0);
    key_score_.assign(L_ * E_, 0.0);
    key_stamp_.assign(L_ * E_, 0);
    log_count_.assign(L_ * E_, 0.0);
    for (int64_t s = S_ - 1; s >= 0; s--) free_.push_back((int32_t)s);

    for (int64_t p = 0; p < P_; p++) {
      const int32_t chunks = (int32_t)((piece_bytes_[p] + chunk_ - 1) / chunk_);
      chunk_base_.push_back((int32_t)chunks_.size());
      for (int32_t c = 0; c < chunks; c++) chunks_.push_back({(int32_t)p, c});
    }
    const int64_t nreaders = std::max<int64_t>(1, readers);
    for (int64_t i = 0; i < nreaders; i++) {
      void *p = nullptr;
      if (posix_memalign(&p, kPage, (size_t)(chunk_ + 2 * kPage)) != 0) throw std::bad_alloc();
      bounce_.push_back(static_cast<uint8_t *>(p));
    }
    for (int64_t i = 0; i < nreaders; i++) workers_.emplace_back([this, i] { reader_loop(bounce_[i]); });
    coordinator_ = std::thread([this] { coordinator_loop(); });
  }

  ~ExpertTier() { close(); }

  ExpertTier(const ExpertTier &) = delete;
  ExpertTier &operator=(const ExpertTier &) = delete;

  void close() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stop_) return;
      stop_ = true;
      stopping_.store(true, std::memory_order_relaxed);
    }
    work_cv_.notify_all();
    ready_cv_.notify_all();
    if (coordinator_.joinable()) coordinator_.join();
    for (auto &w : workers_) w.join();
#if defined(FREETOKEN_ROW_STORE_HIP)
    if (dma_stream_) (void)hipStreamDestroy(dma_stream_);
#endif
    workers_.clear();
    for (uint8_t *b : bounce_) free(b);
    bounce_.clear();
    for (const TierFile &f : files_) ::close(f.fd);
    files_.clear();
    if (rec_ != nullptr) {
      std::fclose(rec_);
      rec_ = nullptr;
    }
  }

  // policy "learned": hint (float[L * E]) and pos (float[L]) are pinned, written by the GPU.
  void set_hints(uintptr_t hint, double w_lfu, uintptr_t pos, double w_pos_lfu) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!learned_) throw std::runtime_error("expert tier: set_hints needs the learned RAM policy");
    hint_ = reinterpret_cast<const float *>(hint);
    pos_ = reinterpret_cast<const float *>(pos);
    w_lfu_ = w_lfu;
    w_pos_lfu_ = w_pos_lfu;
  }

  std::string error() {
    std::lock_guard<std::mutex> lk(mu_);
    return error_;
  }

  int64_t slot_of(int64_t layer, int64_t expert) {
    std::lock_guard<std::mutex> lk(mu_);
    const int32_t s = key_slot_.at(layer * E_ + expert);
    return s >= 0 && state_[s] == kReady ? s : -1;
  }

  std::string io_backend() const {
    size_t direct = 0;
    for (const TierFile &f : files_) direct += f.direct ? 1 : 0;
    return std::string(learned_ ? "learned" : lfu_ ? "LFU" : "LRU") + ", " + std::to_string(workers_.size()) + " pread readers, " +
           (direct == files_.size() ? std::string("O_DIRECT")
                                    : "buffered " + std::to_string(files_.size() - direct) + "/" +
                                          std::to_string(files_.size()) + " files");
  }

  py::dict stats() {
    std::lock_guard<std::mutex> lk(mu_);
    py::dict d;
    d["requests"] = requests_;
    d["experts"] = experts_;
    d["ram_hits"] = ram_hits_;
    d["disk_reads"] = disk_reads_;
#if defined(FREETOKEN_ROW_STORE_HIP)
    d["dma_experts"] = dma_experts_;
#endif
    d["waited_on_prefetch"] = waited_on_prefetch_;
    d["prefetch_issued"] = prefetch_issued_;
    d["staged"] = staged_;
    d["prefetch_used"] = prefetch_used_;
    d["prefetch_evicted_unused"] = prefetch_wasted_;
    d["sweep_evictions"] = sweep_evictions_;
    d["prefetch_dropped"] = prefetch_dropped_;
    d["prefetch_cancelled"] = prefetch_cancelled_;
    d["prefetch_no_cold"] = prefetch_no_cold_;
    if (!victim_values_.empty()) {
      std::vector<double> v(victim_values_);
      std::sort(v.begin(), v.end());
      d["victim_p10_50_90"] = std::to_string(v[v.size() / 10]) + "/" + std::to_string(v[v.size() / 2]) + "/" +
                              std::to_string(v[v.size() * 9 / 10]);
    }
    d["oracle_mismatches"] = oracle_mismatch_;
    d["bytes_read"] = bytes_read_;
    d["wait_seconds"] = (double)wait_ns_ / 1e9;
    d["max_wait_seconds"] = (double)max_wait_ns_ / 1e9;
    d["resident"] = S_ - (int64_t)free_.size();
    d["slots"] = S_;
    return d;
  }

  // The last kTrace requests in order: [seq, layer, n, disk reads, seen ns, answered ns] (steady clock).
  torch::Tensor trace() {
    std::lock_guard<std::mutex> lk(mu_);
    const int64_t count = trace_full_ ? kTrace : (int64_t)trace_pos_;
    auto out = torch::empty({count, 6}, torch::kInt64);
    int64_t *o = out.data_ptr<int64_t>();
    const size_t first = trace_full_ ? trace_pos_ : 0;
    for (int64_t i = 0; i < count; i++) {
      const TraceRec &r = trace_[(first + i) % kTrace];
      const int64_t row[6] = {r.seq, r.layer, r.n, r.disk, r.seen_ns, r.done_ns};
      std::memcpy(o + i * 6, row, sizeof(row));
    }
    trace_pos_ = 0;
    trace_full_ = false;
    return out;
  }

  // Demand keys (layer * E + expert) in arrival order since the last call, when recording (set_record_ids).
  torch::Tensor id_trace() {
    std::lock_guard<std::mutex> lk(mu_);
    auto out = torch::empty({ids_count_}, torch::kInt32);
    const int64_t first = (ids_pos_ - ids_count_ + kIds) % kIds;
    for (int64_t i = 0; i < ids_count_; i++) out.data_ptr<int32_t>()[i] = ids_[(first + i) % kIds];
    ids_count_ = 0;
    return out;
  }

  // The GPU copy waits on rows[i]: answer before the disk reads finish.
  void set_early_answer(bool on) { early_.store(on, std::memory_order_relaxed); }

  void set_decode_dma(int device, uintptr_t done, std::vector<std::vector<uintptr_t>> layer_banks,
                      std::vector<int64_t> layer_slots, std::vector<int64_t> bank_stages) {
#if defined(FREETOKEN_ROW_STORE_HIP)
    std::lock_guard<std::mutex> lk(mu_);
    if (!done || layer_banks.size() != L_ || layer_slots.size() != L_ || bank_stages.size() != bank_base_.size() ||
        std::any_of(bank_stages.begin(), bank_stages.end(), [](int64_t s) { return s < 0 || s > 1; }))
      throw std::runtime_error("expert tier: invalid SDMA bank layout");
    for (int64_t l = 0; l < L_; l++) {
      if (layer_slots[l] <= 0 || layer_banks[l].size() != bank_base_.size() ||
          std::any_of(layer_banks[l].begin(), layer_banks[l].end(), [](uintptr_t p) { return p == 0; }))
        throw std::runtime_error("expert tier: invalid SDMA destination banks");
    }
    if (!dma_stream_) {
      hip_check(hipSetDevice(device), "select device");
      hip_check(hipStreamCreateWithFlags(&dma_stream_, hipStreamNonBlocking), "create copy stream");
      bank_chunks_.assign(bank_base_.size(), 0);
      for (const auto &pc : chunks_) ++bank_chunks_[piece_bank_[pc.first]];
      pending_banks_.assign(S_ * bank_base_.size(), 0);
    }
    dma_device_ = device;
    if (!dma_done_) dma_done_ = reinterpret_cast<int64_t *>(done);
    dma_layer_banks_ = std::move(layer_banks);
    dma_layer_slots_ = std::move(layer_slots);
    dma_bank_stages_ = std::move(bank_stages);
#else
    throw std::runtime_error("expert tier: decode SDMA requires ROCm");
#endif
  }

  // Research: stripe every expert over two drives. twin_file[src] is the file index of a byte-identical copy (-1:
  // none); of each expert's chunks (in queue order) `fraction` are read from the twin, spread evenly so both drives
  // work from the expert's first chunk on. Call before the first request.
  void set_stripe(torch::Tensor twin_file, double fraction) {
    const int64_t n = L_ * E_ * P_;
    twin_file = twin_file.contiguous().to(torch::kInt64);
    if (twin_file.numel() != n) throw std::runtime_error("expert tier: twin_file wants " + std::to_string(n) + " entries");
    if (fraction < 0.0 || fraction > 1.0) throw std::runtime_error("expert tier: stripe fraction must be in [0, 1]");
    std::vector<int64_t> twin(twin_file.data_ptr<int64_t>(), twin_file.data_ptr<int64_t>() + n);
    for (int64_t i = 0; i < n; i++)
      if (twin[i] < -1 || twin[i] >= (int64_t)files_.size())
        throw std::runtime_error("expert tier: twin source " + std::to_string(i) + " is out of range");
    std::vector<uint8_t> on_twin(chunks_.size(), 0);
    for (size_t k = 0; k < chunks_.size(); k++)
      on_twin[k] = (int64_t)std::floor((double)(k + 1) * fraction) > (int64_t)std::floor((double)k * fraction);
    std::lock_guard<std::mutex> lk(mu_);
    twin_of_ = std::move(twin);
    chunk_on_twin_ = std::move(on_twin);
  }

  // Prefill: a request for at least half of a layer's experts (a prefill piece; decode asks for a handful) is
  // followed by the next layer, which a prefill also sweeps, while the disks idle under this layer's compute (a
  // layer-major prefill's later pieces run from the GPU cache). With this on, the first such request of a layer
  // queues the next `depth` layers' missing experts as prefetches, behind every demand read, so they are in RAM by
  // then.
  void set_sweep_evict(bool on) {
    std::lock_guard<std::mutex> lk(mu_);
    sweep_evict_ = on;
  }

  void set_stage_ahead(bool on, int64_t depth) {
    std::lock_guard<std::mutex> lk(mu_);
    stage_ahead_ = on && depth > 0;
    stage_depth_ = std::max<int64_t>(1, depth);
    staged_for_ = -1;
  }

  void set_record_ids(bool on) {
    std::lock_guard<std::mutex> lk(mu_);
    record_ids_ = on;
    if (on && ids_.empty()) ids_.assign(kIds, 0);
  }

  // Append every request's GPU misses to path: int64 seq, int32 layer, int32 n, int32 keys[n] (layer * E + expert).
  void record_to(const std::string &path) {
    std::lock_guard<std::mutex> lk(mu_);
    if (rec_ != nullptr) std::fclose(rec_);
    rec_ = std::fopen(path.c_str(), "wb");
    if (rec_ == nullptr) throw std::runtime_error(path + ": " + std::strerror(errno));
  }

  // Replay a record of the same requests as prefetch: request seq is on layers[seq] and its misses are
  // keys[offsets[seq] .. offsets[seq + 1]) (seq 0 unused); serving seq queues those of seq + 1 .. seq + ahead.
  void set_oracle(torch::Tensor offsets, torch::Tensor keys, torch::Tensor layers, int64_t ahead, int64_t max_prefetch,
                  double recall, double waste) {
    std::lock_guard<std::mutex> lk(mu_);
    offsets = offsets.contiguous().to(torch::kInt64);
    keys = keys.contiguous().to(torch::kInt32);
    layers = layers.contiguous().to(torch::kInt32);
    if (S_ < 2 * std::min(req_cap_, E_) + max_prefetch + 1)
      throw std::runtime_error("expert tier: too few RAM slots for " + std::to_string(max_prefetch) + " oracle prefetches");
    oracle_off_.assign(offsets.data_ptr<int64_t>(), offsets.data_ptr<int64_t>() + offsets.numel());
    oracle_keys_.assign(keys.data_ptr<int32_t>(), keys.data_ptr<int32_t>() + keys.numel());
    oracle_layer_.assign(layers.data_ptr<int32_t>(), layers.data_ptr<int32_t>() + layers.numel());
    oracle_ahead_ = ahead;
    oracle_recall_ = recall;
    oracle_waste_ = waste;
    max_prefetch_ = max_prefetch;
  }

  void reset_stats() {
    std::lock_guard<std::mutex> lk(mu_);
    requests_ = experts_ = ram_hits_ = disk_reads_ = waited_on_prefetch_ = oracle_mismatch_ = 0;
    prefetch_issued_ = prefetch_used_ = prefetch_wasted_ = prefetch_dropped_ = prefetch_cancelled_ = staged_ = 0;
    sweep_evictions_ = 0;
    bytes_read_ = wait_ns_ = max_wait_ns_ = 0;
#if defined(FREETOKEN_ROW_STORE_HIP)
    dma_experts_ = 0;
#endif
  }

 private:
  // ---- slot bookkeeping (mu_ held) ----

  void lru_unlink(int32_t s) {
    if (prev_[s] >= 0) next_[prev_[s]] = next_[s]; else head_ = next_[s];
    if (next_[s] >= 0) prev_[next_[s]] = prev_[s]; else tail_ = prev_[s];
    prev_[s] = next_[s] = -1;
  }

  void lru_push_front(int32_t s) {
    prev_[s] = -1;
    next_[s] = head_;
    if (head_ >= 0) prev_[head_] = s; else tail_ = s;
    head_ = s;
  }

  // LFU: the log of a key's decayed demand count, plus lam * stamp so ranks taken at different times compare.
  double key_rank(int64_t key, double extra = 0.0) const {
    const double decayed = key_score_[key] * std::exp(-lam_ * (double)(demand_t_ - key_stamp_[key]));
    return std::log(decayed + extra + 1e-12) + lam_ * (double)demand_t_;
  }

  void count_demand(int64_t key) {
    key_score_[key] = key_score_[key] * std::exp(-lam_ * (double)(demand_t_ - key_stamp_[key])) + 1.0;
    key_stamp_[key] = demand_t_;
    log_count_[key] = std::log(key_score_[key]) + lam_ * (double)demand_t_;
  }

  // The resident with the lowest predicted reuse outside the protected set (mu_ held); -1 if none.
  // below_layer >= 0: only residents of layers below it.
  int32_t learned_victim(double *value = nullptr, int64_t below_layer = -1) const {
    const double now = lam_ * (double)demand_t_, floor = std::log(1e-3);
    int32_t victim = -1;
    double best = 0.0;
    for (int32_t s = 0; s < (int32_t)S_; s++) {
      if (state_[s] != kReady || protected_[s]) continue;
      const int64_t key = slot_key_[s];
      if (below_layer >= 0 && key / E_ >= below_layer) continue;
      const double w = w_lfu_ + w_pos_lfu_ * (double)pos_[key / E_];
      const double v = (double)hint_[key] + w * std::max(log_count_[key] - now, floor);
      if (victim < 0 || v < best) {
        victim = s;
        best = v;
      }
    }
    if (value != nullptr) *value = best;
    return victim;
  }

  // (Re)rank a ready slot; older heap entries for it go stale.
  void rank(int32_t s, double extra = 0.0) {
    heap_.push({key_rank(slot_key_[s], extra), ++slot_ver_[s], s});
    if ((int64_t)heap_.size() > 8 * S_) {  // drop the stale entries
      decltype(heap_) fresh;
      for (int32_t x = 0; x < (int32_t)S_; x++)
        if (state_[x] == kReady) fresh.push({key_rank(slot_key_[x]), ++slot_ver_[x], x});
      heap_.swap(fresh);
    }
  }

  void touch(int32_t s) {
    if (lfu_) {
      rank(s);
      return;
    }
    if (head_ == s) return;
    lru_unlink(s);
    lru_push_front(s);
  }

  void unmap(int32_t s) {
    key_slot_[slot_key_[s]] = -1;
    slot_key_[s] = -1;
    state_[s] = kFree;
    speculative_[s] = 0;
    slot_ver_[s]++;
  }

  // A free slot, else the lowest-ranked (LFU) or least recently used (LRU) ready slot outside the protected
  // set; -1 if none.
  int32_t take_slot() {
    if (!free_.empty()) {
      const int32_t s = free_.back();
      free_.pop_back();
      return s;
    }
    if (sweep_evict_ && sweep_layer_ > 0 && hint_ != nullptr) {
      // a prefill pass: the layers it has finished are not read again before it ends, the ones ahead are
      double v = 0.0;
      const int32_t victim = learned_victim(&v, sweep_layer_);
      if (victim >= 0) {
        sweep_evictions_++;
        if (speculative_[victim]) prefetch_wasted_++;
        unmap(victim);
        return victim;
      }
    }
    if (hint_ != nullptr) {
      double v = 0.0;
      const int32_t victim = learned_victim(&v);
      if (victim >= 0) {
        victim_values_.push_back(v);
        if (speculative_[victim]) prefetch_wasted_++;
        unmap(victim);
      }
      return victim;
    }
    if (lfu_) {
      std::vector<int32_t> skipped;
      int32_t victim = -1;
      while (!heap_.empty()) {
        const Rank r = heap_.top();
        heap_.pop();
        if (r.ver != slot_ver_[r.slot] || state_[r.slot] != kReady) continue;  // stale
        if (protected_[r.slot]) {
          skipped.push_back(r.slot);
          continue;
        }
        victim = r.slot;
        break;
      }
      for (int32_t x : skipped) rank(x);
      if (victim >= 0) {
        if (speculative_[victim]) prefetch_wasted_++;
        unmap(victim);
      }
      return victim;
    }
    for (int32_t s = tail_; s >= 0; s = prev_[s]) {
      if (protected_[s]) continue;
      lru_unlink(s);
      if (speculative_[s]) prefetch_wasted_++;
      unmap(s);
      return s;
    }
    return -1;
  }

  void start_load(int32_t s, int64_t key, bool demand) {
    key_slot_[key] = s;
    slot_key_[s] = key;
    state_[s] = kLoading;
    pending_[s] = (int32_t)chunks_.size();
#if defined(FREETOKEN_ROW_STORE_HIP)
    if (!bank_chunks_.empty())
      std::copy(bank_chunks_.begin(), bank_chunks_.end(), pending_banks_.begin() + s * bank_chunks_.size());
#endif
    started_[s] = 0;
    speculative_[s] = demand ? 0 : 1;
    auto &q = demand ? demand_q_ : prefetch_q_;
    for (const auto &pc : chunks_) q.push_back(Job{s, pc.first, pc.second});
    if (!demand) prefetch_loading_++;
  }

  // Move a loading prefetch's queued pieces ahead of every other prefetch: a request now waits on it.
  void promote(int32_t s) {
    for (auto it = prefetch_q_.begin(); it != prefetch_q_.end();) {
      if (it->slot == s) {
        demand_q_.push_back(*it);
        it = prefetch_q_.erase(it);
      } else {
        ++it;
      }
    }
  }

  // Drop unclaimed prefetches for layers at or below `layer` whose reads have not started: the GPU is past them.
  void cancel_stale_prefetches(int64_t layer) {
    if (prefetch_q_.empty()) return;
    std::vector<int32_t> stale;
    for (const Job &j : prefetch_q_) {
      const int32_t s = j.slot;
      if (started_[s] == 0 && slot_key_[s] / E_ <= layer && speculative_[s] == 1) {
        speculative_[s] = 2;  // marked for cancellation
        stale.push_back(s);
      }
    }
    if (stale.empty()) return;
    prefetch_q_.erase(std::remove_if(prefetch_q_.begin(), prefetch_q_.end(),
                                     [&](const Job &j) { return speculative_[j.slot] == 2; }),
                      prefetch_q_.end());
    for (int32_t s : stale) {
      unmap(s);
      free_.push_back(s);
      prefetch_loading_--;
      prefetch_cancelled_++;
    }
  }

  void finish_slot(int32_t s) {
    state_[s] = kReady;
    if (speculative_[s]) prefetch_loading_--;
    if (lfu_)
      rank(s, speculative_[s] ? 1.0 : 0.0);  // a prediction ranks as one demand now, until it is used
    else
      lru_push_front(s);
  }

  // ---- reader pool ----

  void read_chunk(int32_t s, int64_t key, int32_t p, int32_t c, uint8_t *bounce) {
    const int64_t src = key * P_ + p;
    int64_t fi = file_of_[src];
    if (!twin_of_.empty() && twin_of_[src] >= 0 && chunk_on_twin_[chunk_base_[p] + c]) fi = twin_of_[src];
    const TierFile &f = files_[fi];
    const int64_t at = (int64_t)c * chunk_;
    const int64_t off = offset_of_[src] + at;
    const int64_t len = std::min(chunk_, piece_bytes_[p] - at);
    const int64_t bank = piece_bank_[p];
    uint8_t *dst = reinterpret_cast<uint8_t *>(bank_base_[bank]) + s * bank_row_bytes_[bank] + piece_dst_[p] + at;
    if (!f.direct) {
      read_at_least(f.fd, dst, len, len, off);
      if (!page_cache_) posix_fadvise(f.fd, off, len, POSIX_FADV_DONTNEED);
      return;
    }
    if (off % kPage == 0 && len % kPage == 0 && reinterpret_cast<uintptr_t>(dst) % kPage == 0) {
      read_at_least(f.fd, dst, len, len, off);
      return;
    }
    // unaligned source: read the covering aligned span, then copy the piece out of it
    const int64_t start = off & ~(kPage - 1);
    const int64_t head = off - start;
    read_at_least(f.fd, bounce, round_up(head + len, kPage), head + len, start);
    std::memcpy(dst, bounce + head, (size_t)len);
  }

  void reader_loop(uint8_t *bounce) {
    for (;;) {
      Job j{};
      int64_t key = -1;
      bool speculative = false;
      {
        std::unique_lock<std::mutex> lk(mu_);
        work_cv_.wait(lk, [&] {
          return stop_ || !demand_q_.empty() ||
                 (!prefetch_q_.empty() && prefetch_running_ < prefetch_readers_ && (!strict_ || demand_running_ == 0));
        });
        if (stop_) return;
        if (!demand_q_.empty()) {
          j = demand_q_.front();
          demand_q_.pop_front();
          demand_running_++;
        } else {
          j = prefetch_q_.front();
          prefetch_q_.pop_front();
          speculative = true;
          prefetch_running_++;
        }
        started_[j.slot]++;
        key = slot_key_[j.slot];  // fixed until the slot's last piece lands: loading slots are never remapped
      }
      std::string err;
      try {
        read_chunk(j.slot, key, j.piece, j.chunk, bounce);
      } catch (const std::exception &e) {
        err = e.what();
      }
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (speculative) prefetch_running_--;
        else demand_running_--;
        bytes_read_ += std::min(chunk_, piece_bytes_[j.piece] - (int64_t)j.chunk * chunk_);
        if (!err.empty() && error_.empty()) error_ = err;
#if defined(FREETOKEN_ROW_STORE_HIP)
        if (!bank_chunks_.empty()) --pending_banks_[j.slot * bank_chunks_.size() + piece_bank_[j.piece]];
#endif
        if (--pending_[j.slot] == 0) finish_slot(j.slot);
      }
      ready_cv_.notify_all();
      if (speculative || (strict_ && demand_running_ == 0)) work_cv_.notify_all();
    }
  }

  // ---- doorbell thread ----

#if defined(FREETOKEN_ROW_STORE_HIP)
  static void hip_check(hipError_t err, const char *operation) {
    if (err != hipSuccess) throw std::runtime_error(std::string("expert tier SDMA: ") + operation + ": " + hipGetErrorString(err));
  }

  void copy_dma(int64_t seq, int64_t layer, const std::vector<int32_t> &slots, std::unique_lock<std::mutex> &lk) {
    struct Copy { uintptr_t dst, src; int64_t bytes; };
    const int64_t banks = bank_base_.size();
    try {
      hip_check(hipSetDevice(dma_device_), "select device");
      for (int stage = 0; stage < 2; stage++) {
        std::vector<uint8_t> issued(slots.size() * banks, 0);
        for (;;) {
          if (stop_ || !error_.empty()) throw std::runtime_error("expert tier SDMA: interrupted demand");
          std::vector<Copy> ready;
          bool pending = false;
          for (size_t i = 0; i < slots.size(); i++) {
            const int32_t s = slots[i];
            const int64_t d = untag(req_[2 + req_cap_ + i]);
            if (s < 0 || d < 0 || d >= dma_layer_slots_[layer])
              throw std::runtime_error("expert tier SDMA: invalid cache slot");
            for (int64_t b = 0; b < banks; b++) {
              if (dma_bank_stages_[b] != stage || issued[i * banks + b]) continue;
              if (pending_banks_[s * banks + b] != 0) {
                pending = true;
                continue;
              }
              const int64_t bytes = bank_row_bytes_[b];
              ready.push_back({dma_layer_banks_[layer][b] + d * bytes, bank_base_[b] + s * bytes, bytes});
              issued[i * banks + b] = 1;
            }
          }
          if (ready.empty() && pending) {
            ready_cv_.wait(lk);
            continue;
          }
          lk.unlock();
          for (const auto &copy : ready)
            hip_check(hipMemcpyAsync(reinterpret_cast<void *>(copy.dst), reinterpret_cast<const void *>(copy.src),
                                     copy.bytes, hipMemcpyHostToDevice, dma_stream_), "submit bank copy");
          lk.lock();
          if (!pending) break;
        }
        if (!slots.empty()) {
          lk.unlock();
          hip_check(hipStreamSynchronize(dma_stream_), "complete bank copies");
          lk.lock();
        }
        store_release(&dma_done_[stage], seq);
      }
    } catch (const std::exception &e) {
      if (lk.owns_lock()) lk.unlock();
      (void)hipStreamSynchronize(dma_stream_);
      lk.lock();
      if (error_.empty()) error_ = e.what();
      store_release(&dma_done_[0], seq);
      store_release(&dma_done_[1], seq);
    }
  }
#endif

  // Answer every slot of a request the tier cannot serve, so the GPU moves on (the error fails the step).
  void answer_empty(int64_t seq) {
    for (int64_t i = 0; i < req_cap_; i++) resp_[i] = tagged(seq, 0);
    for (int64_t i = 0; i < req_cap_; i++) store_release(&rows_[i], tagged(seq, 1));
    store_release(done_, seq);
#if defined(FREETOKEN_ROW_STORE_HIP)
    if (dma_done_) {
      store_release(&dma_done_[0], seq);
      store_release(&dma_done_[1], seq);
    }
#endif
  }

  // The flag can land before the rest of the request: wait until the layer, the count and every id carry seq.
  bool await_request(int64_t seq, int64_t &layer, int64_t &n) {
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
      const int64_t wl = load_acquire(&req_[0]), wn = load_acquire(&req_[1]);
      if (has_tag(wl, seq) && has_tag(wn, seq)) {
        layer = untag(wl);
        n = untag(wn);
        if (n < 0 || n > req_cap_) return true;  // fully arrived, and bad: serve_demand reports it
        bool all = true;
        for (int64_t i = 0; all && i < n; i++) all = has_tag(load_acquire(&req_[2 + i]), seq);
#if defined(FREETOKEN_ROW_STORE_HIP)
        if (layer < 0 && dma_done_)
          for (int64_t i = 0; all && i < n; i++) all = has_tag(load_acquire(&req_[2 + req_cap_ + i]), seq);
#endif
        if (all) return true;
      }
      if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) return false;
#if defined(__x86_64__)
      __builtin_ia32_pause();
#endif
    }
  }

  void serve_demand(int64_t seq) {
    const auto t0 = std::chrono::steady_clock::now();
    int64_t layer = -1, n = -1;
    const bool arrived = await_request(seq, layer, n);
    std::unique_lock<std::mutex> lk(mu_);
#if defined(FREETOKEN_ROW_STORE_HIP)
    const bool dma = layer < 0 && dma_done_;
    if (dma) layer = -1 - layer;
    std::vector<int32_t> dma_slots(dma && n >= 0 && n <= req_cap_ ? n : 0, -1);
#endif
    served_layer_ = layer;
    served_n_ = n;
    const bool early = early_.load(std::memory_order_relaxed);
    if (!arrived || layer < 0 || layer >= L_ || n < 0 || n > req_cap_) {
      if (error_.empty())
        error_ = arrived ? "expert tier: bad request (layer " + std::to_string(layer) + ", " + std::to_string(n) + " experts)"
                         : "expert tier: request " + std::to_string(seq) + " never fully reached host memory";
      answer_empty(seq);
      return;
    }
    for (int32_t s : protected_list_) protected_[s] = 0;
    protected_list_.clear();
    // a prefill pass starts with a prefill-sized request and runs while the layers ascend (the decoder tail's
    // small requests included); a step back to an earlier layer -- the next decode step -- ends it
    if (2 * n >= E_) sweep_layer_ = layer;
    else if (sweep_layer_ >= 0 && layer >= sweep_layer_) sweep_layer_ = layer;
    else sweep_layer_ = -1;
    std::vector<std::pair<int64_t, int32_t>> waits;  // (row, loading slot)
    std::vector<int32_t> served;
    for (int64_t i = 0; i < n; i++) {
      const int64_t e = untag(req_[2 + i]);
      if (e < 0 || e >= E_) {
        if (error_.empty()) error_ = "expert tier: expert id " + std::to_string(e) + " out of range (layer " + std::to_string(layer) + ", n " + std::to_string(n) + ", i " + std::to_string(i) + ", seq " + std::to_string(seq) + ", raw " + std::to_string(req_[2 + i]) + ")";
        resp_[i] = tagged(seq, 0);
        continue;
      }
      const int64_t key = layer * E_ + e;
      served.push_back((int32_t)key);
      int32_t s = key_slot_[key];
      count_demand(key);
      demand_t_++;
      if (record_ids_) {
        ids_[ids_pos_] = (int32_t)key;
        ids_pos_ = (ids_pos_ + 1) % kIds;
        ids_count_ = std::min<int64_t>(ids_count_ + 1, kIds);
      }
      if (s >= 0) {
        if (state_[s] == kReady) {
          touch(s);
          ram_hits_++;
        } else {
          promote(s);
          waits.push_back({i, s});
          waited_on_prefetch_++;
        }
        if (speculative_[s]) {
          speculative_[s] = 0;
          if (state_[s] == kLoading) prefetch_loading_--;
          prefetch_used_++;
        }
      } else {
        s = take_slot();
        if (s < 0) {
          if (error_.empty()) error_ = "expert tier: no evictable RAM slot (pool too small)";
          resp_[i] = tagged(seq, 0);
          continue;
        }
        start_load(s, key, true);
        waits.push_back({i, s});
        disk_reads_++;
      }
      if (!protected_[s]) {
        protected_[s] = 1;
        protected_list_.push_back(s);
      }
      resp_[i] = tagged(seq, s);
#if defined(FREETOKEN_ROW_STORE_HIP)
      if (dma) dma_slots[i] = s;
#endif
    }
    if (rec_ != nullptr) {
      const int32_t count = (int32_t)served.size(), on = (int32_t)layer;
      std::fwrite(&seq, sizeof(seq), 1, rec_);
      std::fwrite(&on, sizeof(on), 1, rec_);
      std::fwrite(&count, sizeof(count), 1, rec_);
      std::fwrite(served.data(), sizeof(int32_t), served.size(), rec_);
      std::fflush(rec_);  // a killed server keeps its record (recording runs are not timed)
    }
    if (oracle_ahead_ > 0) {
      oracle_prefetch(seq, served);
    } else {
      // after the request claimed its predicted experts: the rest of this layer's are wrong guesses
      cancel_stale_prefetches(layer);
    }
    if (stage_ahead_ && layer != staged_for_ && 2 * n >= E_) {  // a prefill-sized request, never a decode step's
      staged_for_ = layer;
      // after this request claimed (and protected) its own slots; nearer layers queue first
      for (int64_t d = 1; d <= stage_depth_; d++) stage_layer(layer + d);
    }
    requests_++;
    experts_ += n;
#if defined(FREETOKEN_ROW_STORE_HIP)
    if (dma) {
      // Start the gate/up reads first even when several experts missed together.
      std::stable_partition(demand_q_.begin(), demand_q_.end(),
                            [&](const Job &j) { return dma_bank_stages_[piece_bank_[j.piece]] == 0; });
      work_cv_.notify_all();
      copy_dma(seq, layer, dma_slots, lk);
      if (error_.empty()) dma_experts_ += n;
    }
#endif
    // rows already in RAM are ready now; the loading ones as their last chunk lands
    std::vector<char> pending(n, 0);
    for (const auto &w : waits) pending[w.first] = 1;
    for (int64_t i = 0; i < n; i++)
      if (!pending[i]) store_release(&rows_[i], tagged(seq, 1));
    if (early) store_release(done_, seq);
    if (!waits.empty()) {
      lk.unlock();
      work_cv_.notify_all();
      lk.lock();
      size_t left = waits.size();
      for (;;) {
        for (const auto &w : waits) {
          if (pending[w.first] && (state_[w.second] == kReady || stop_)) {
            store_release(&rows_[w.first], tagged(seq, 1));
            pending[w.first] = 0;
            left--;
          }
        }
        if (left == 0) break;
        ready_cv_.wait(lk);
      }
    }
    if (!early) store_release(done_, seq);
    const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    wait_ns_ += ns;
    max_wait_ns_ = std::max(max_wait_ns_, ns);
  }

  // Queue every expert of `layer` that is not in RAM as a prefetch (mu_ held); stops when no slot is evictable.
  void stage_layer(int64_t layer) {
    if (layer < 0 || layer >= L_) return;
    bool queued = false;
    for (int64_t e = 0; e < E_; e++) {
      const int64_t key = layer * E_ + e;
      if (key_slot_[key] >= 0) continue;
      const int32_t s = take_slot();
      if (s < 0) break;
      start_load(s, key, false);
      prefetch_issued_++;
      staged_++;
      queued = true;
    }
    if (queued) work_cv_.notify_all();
  }

  // Oracle: check this request against the record, protect the next requests' RAM-resident experts and read
  // their misses ahead (mu_ held). Every prediction is right, so nothing is cancelled.
  void oracle_prefetch(int64_t seq, const std::vector<int32_t> &served) {
    auto span = [&](int64_t r, const int32_t *&b, const int32_t *&e) {
      if (r <= 0 || r + 1 >= (int64_t)oracle_off_.size()) return false;
      b = oracle_keys_.data() + oracle_off_[r];
      e = oracle_keys_.data() + oracle_off_[r + 1];
      return true;
    };
    const int32_t *b = nullptr, *e = nullptr;
    if (!span(seq, b, e) || (size_t)(e - b) != served.size() || !std::equal(b, e, served.begin())) oracle_mismatch_++;
    for (int64_t r = seq + 1; r <= seq + oracle_ahead_; r++) {
      if (!span(r, b, e)) break;
      for (const int32_t *k = b; k != e; k++) {
        const int32_t s = key_slot_[*k];
        if (s >= 0 && !protected_[s]) {
          protected_[s] = 1;
          protected_list_.push_back(s);
        }
      }
    }
    bool queued = false;
    auto load = [&](int32_t key) {
      if (key_slot_[key] >= 0) return true;
      if (prefetch_loading_ >= max_prefetch_) {
        prefetch_dropped_++;
        return true;
      }
      const int32_t s = take_slot();
      if (s < 0) return false;
      start_load(s, key, false);
      protected_[s] = 1;
      protected_list_.push_back(s);
      prefetch_issued_++;
      queued = true;
      return true;
    };
    auto mix = [](uint64_t x) {
      x ^= x >> 33;
      x *= 0xff51afd7ed558ccdULL;
      x ^= x >> 33;
      x *= 0xc4ceb9fe1a85ec53ULL;
      return x ^ (x >> 33);
    };
    auto unit = [&](uint64_t a, uint64_t b) { return (double)(mix(a * 0x9E3779B97F4A7C15ULL + b) >> 11) * 0x1.0p-53; };
    for (int64_t r = seq + 1; r <= seq + oracle_ahead_; r++) {
      if (!span(r, b, e)) break;
      bool room = true;
      for (const int32_t *k = b; room && k != e; k++)
        if (oracle_recall_ >= 1.0 || unit((uint64_t)r, (uint64_t)*k) < oracle_recall_) room = load(*k);
      // wrong guesses: experts of the request's layer it does not use
      const int64_t on = r < (int64_t)oracle_layer_.size() ? oracle_layer_[r] : -1;
      const int64_t wrong = (int64_t)oracle_waste_ + (unit((uint64_t)r, ~0ULL) < oracle_waste_ - std::floor(oracle_waste_));
      for (int64_t j = 0, tries = 0; room && on >= 0 && j < wrong && tries < 8 * wrong; tries++) {
        const int32_t key = (int32_t)(on * E_ + (int64_t)(mix((uint64_t)r * 1315423911ULL + (uint64_t)tries) % (uint64_t)E_));
        if (std::find(b, e, key) != e || key_slot_[key] >= 0) continue;  // only guesses that cost a read count
        room = load(key);
        j++;
      }
    }
    if (queued) work_cv_.notify_all();
  }

  void queue_prefetch(int64_t layer) {
    std::unique_lock<std::mutex> lk(mu_);
    bool queued = false;
    for (int64_t i = 0; i < pf_cap_; i++) {
      const int64_t e = pf_ids_[layer * pf_cap_ + i];
      if (e < 0 || e >= E_) continue;
      const int64_t key = layer * E_ + e;
      if (key_slot_[key] >= 0) continue;
      if (prefetch_loading_ >= max_prefetch_) {
        prefetch_dropped_++;
        continue;
      }
      const int32_t s = take_prefetch_slot();
      if (s < 0) break;
      start_load(s, key, false);
      prefetch_issued_++;
      queued = true;
    }
    lk.unlock();
    if (queued) work_cv_.notify_all();
  }

  // A prefetch only takes a free slot or, with a cold limit, a learned victim valued below it (mu_ held).
  int32_t take_prefetch_slot() {
    if (std::isnan(cold_limit_) || hint_ == nullptr || !free_.empty()) return take_slot();
    double v = 0.0;
    const int32_t victim = learned_victim(&v);
    if (victim < 0 || v > cold_limit_) {
      prefetch_no_cold_++;
      return -1;
    }
    if (speculative_[victim]) prefetch_wasted_++;
    unmap(victim);
    return victim;
  }

  void coordinator_loop() {
    // spin while traffic flows; after 50 ms of silence back off to sleeps capped at 2 ms
    using clock = std::chrono::steady_clock;
    auto last = clock::now();
    unsigned empty = 0;
    int64_t sleep_us = 50;
    bool dozing = false;
    while (!stopping_.load(std::memory_order_relaxed)) {
      bool any = false;
      // prefetches first: queueing is cheap and the demand reads still go ahead of them
      for (int64_t l = 0; l < (int64_t)pf_flags_.size(); l++) {
        const int64_t f = load_acquire(pf_flags_[l]);
        if (f > pf_last_[l]) {
          pf_last_[l] = f;
          queue_prefetch(l);
          any = true;
        }
      }
      const int64_t r = load_acquire(ready_);
      if (r > last_seq_) {
        const int64_t seen = now_ns(), disk = disk_reads_;
        serve_demand(r);  // answers: done := r
        last_seq_ = r;
        std::lock_guard<std::mutex> lk(mu_);
        trace_[trace_pos_] = {r, served_layer_, served_n_, disk_reads_ - disk, seen, now_ns()};
        if (++trace_pos_ == kTrace) {
          trace_pos_ = 0;
          trace_full_ = true;
        }
        any = true;
      }
      if (any) {
        last = clock::now();
        empty = 0;
        sleep_us = 50;
        dozing = false;
        continue;
      }
      if (!dozing) {
        if ((++empty & 1023u) != 0 || clock::now() - last < std::chrono::milliseconds(50)) {
#if defined(__x86_64__)
          __builtin_ia32_pause();
#endif
          continue;
        }
        dozing = true;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
      sleep_us = std::min<int64_t>(sleep_us * 2, 2000);
    }
    // never leave the GPU spinning on a request posted as the tier shut down
    const int64_t r = load_acquire(ready_);
    if (r > last_seq_) answer_empty(r);
  }

  struct TraceRec {
    int64_t seq, layer, n, disk, seen_ns, done_ns;
  };
  static constexpr int64_t kTrace = 1 << 16;
  static constexpr int64_t kIds = 1 << 22;

  static int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }

  struct Rank {
    double rank;
    uint32_t ver;
    int32_t slot;
    bool operator>(const Rank &o) const { return rank > o.rank; }
  };

  const int64_t L_, E_, S_, P_;
  std::vector<int64_t> piece_bank_, piece_dst_, piece_bytes_;
  std::vector<uintptr_t> bank_base_;
  std::vector<int64_t> bank_row_bytes_;
  std::vector<int64_t> file_of_, offset_of_;
  std::vector<TierFile> files_;

  int64_t *ready_, *done_, *req_, *resp_, *rows_;
  int64_t req_cap_;
  int64_t last_seq_ = 0;
  std::vector<int64_t *> pf_flags_;
  std::vector<int64_t> pf_last_;
  int32_t *pf_ids_;
  int64_t pf_cap_, max_prefetch_, prefetch_readers_, chunk_;
  const bool lfu_;
  const bool learned_;
  // research (FREETOKEN_NVME_PREFETCH_STRICT / _COLD): prefetch reads start only with no demand read out;
  // prefetches evict only learned victims valued at most cold_limit_
  bool strict_ = std::getenv("FREETOKEN_NVME_PREFETCH_STRICT") != nullptr;
  double cold_limit_ = std::getenv("FREETOKEN_NVME_PREFETCH_COLD") ? std::atof(std::getenv("FREETOKEN_NVME_PREFETCH_COLD")) : NAN;
  int64_t demand_running_ = 0, prefetch_no_cold_ = 0;
  std::vector<double> victim_values_;
  const float *hint_ = nullptr, *pos_ = nullptr;
  double w_lfu_ = 0.0, w_pos_lfu_ = 0.0;
  std::vector<double> log_count_;
  double lam_ = 0.0;
  int64_t demand_t_ = 0;
  std::vector<double> key_score_;
  std::vector<int64_t> key_stamp_;
  std::vector<uint32_t> slot_ver_;
  std::priority_queue<Rank, std::vector<Rank>, std::greater<Rank>> heap_;
  std::vector<std::pair<int32_t, int32_t>> chunks_;  // (piece, chunk) of one expert
  std::vector<int32_t> chunk_base_;      // piece -> its first chunk's index in chunks_
  std::vector<int64_t> twin_of_;         // set_stripe: src -> twin file index (-1 none); empty = no striping
  std::vector<uint8_t> chunk_on_twin_;   // set_stripe: chunk index -> read from the twin

#if defined(FREETOKEN_ROW_STORE_HIP)
  hipStream_t dma_stream_ = nullptr;
  int dma_device_ = 0;
  int64_t dma_experts_ = 0;
  int64_t *dma_done_ = nullptr;
  std::vector<std::vector<uintptr_t>> dma_layer_banks_;
  std::vector<int64_t> dma_layer_slots_, dma_bank_stages_;
  std::vector<int32_t> bank_chunks_, pending_banks_;
#endif

  std::mutex mu_;
  std::condition_variable work_cv_, ready_cv_;
  bool stop_ = false;
  std::atomic<bool> early_{false};
  std::atomic<bool> stopping_{false};
  std::string error_;

  std::vector<int32_t> key_slot_;
  std::vector<int64_t> slot_key_;
  std::vector<uint8_t> state_, speculative_, protected_;
  std::vector<int32_t> pending_, started_, prev_, next_, free_, protected_list_;
  int32_t head_ = -1, tail_ = -1;
  bool sweep_evict_ = false;
  int64_t sweep_layer_ = -1, sweep_evictions_ = 0;
  std::deque<Job> demand_q_, prefetch_q_;
  int64_t prefetch_loading_ = 0, prefetch_running_ = 0;

  int64_t requests_ = 0, experts_ = 0, ram_hits_ = 0, disk_reads_ = 0, waited_on_prefetch_ = 0;
  int64_t prefetch_issued_ = 0, prefetch_used_ = 0, prefetch_wasted_ = 0, prefetch_dropped_ = 0, prefetch_cancelled_ = 0;
  int64_t bytes_read_ = 0, wait_ns_ = 0, max_wait_ns_ = 0;
  int64_t served_layer_ = -1, served_n_ = -1;
  std::vector<TraceRec> trace_ = std::vector<TraceRec>(kTrace);
  size_t trace_pos_ = 0;
  bool trace_full_ = false;
  bool record_ids_ = false;
  bool stage_ahead_ = false;
  int64_t staged_for_ = -1, staged_ = 0, stage_depth_ = 1;
  // research baseline (FREETOKEN_NVME_PAGE_CACHE=1): buffered reads stay in the OS page cache, default readahead
  const bool page_cache_ = [] { const char *v = std::getenv("FREETOKEN_NVME_PAGE_CACHE"); return v && v[0] == '1'; }();
  std::FILE *rec_ = nullptr;
  std::vector<int64_t> oracle_off_;
  std::vector<int32_t> oracle_keys_, oracle_layer_;
  int64_t oracle_ahead_ = 0, oracle_mismatch_ = 0;
  double oracle_recall_ = 1.0, oracle_waste_ = 0.0;
  std::vector<int32_t> ids_;
  int64_t ids_pos_ = 0, ids_count_ = 0;

  std::vector<uint8_t *> bounce_;
  std::vector<std::thread> workers_;
  std::thread coordinator_;
};

}  // namespace

void register_expert_tier(py::module &m) {
  py::class_<ExpertTier>(m, "ExpertTier")
      .def(py::init<std::vector<std::string>, int64_t, int64_t, int64_t, std::vector<int64_t>, std::vector<int64_t>,
                    std::vector<int64_t>, std::vector<uintptr_t>, std::vector<int64_t>, torch::Tensor, torch::Tensor,
                    uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, int64_t, std::vector<uintptr_t>,
                    uintptr_t, int64_t, int64_t, int64_t, int64_t, int64_t, bool, std::string, int64_t>(),
           py::arg("paths"), py::arg("num_layers"), py::arg("num_experts"), py::arg("num_slots"),
           py::arg("piece_bank"), py::arg("piece_dst"), py::arg("piece_bytes"), py::arg("bank_base"),
           py::arg("bank_row_bytes"), py::arg("piece_file"), py::arg("piece_offset"), py::arg("ready"),
           py::arg("done"), py::arg("req"), py::arg("resp"), py::arg("rows"),
           py::arg("req_cap"), py::arg("pf_flags"), py::arg("pf_ids"), py::arg("pf_cap"), py::arg("readers"),
           py::arg("max_prefetch"), py::arg("prefetch_readers"), py::arg("chunk_bytes") = 1 << 20,
           py::arg("direct_io") = true, py::arg("policy") = "lfu", py::arg("lfu_half_life") = 0)
      .def("close", &ExpertTier::close, py::call_guard<py::gil_scoped_release>())
      .def("error", &ExpertTier::error)
      .def("slot_of", &ExpertTier::slot_of, py::arg("layer"), py::arg("expert"))
      .def("io_backend", &ExpertTier::io_backend)
      .def("stats", &ExpertTier::stats)
      .def("reset_stats", &ExpertTier::reset_stats)
      .def("trace", &ExpertTier::trace)
      .def("id_trace", &ExpertTier::id_trace)
      .def("set_record_ids", &ExpertTier::set_record_ids, py::arg("on"))
      .def("record_to", &ExpertTier::record_to, py::arg("path"))
      .def("set_oracle", &ExpertTier::set_oracle, py::arg("offsets"), py::arg("keys"), py::arg("layers"),
           py::arg("ahead"), py::arg("max_prefetch"), py::arg("recall") = 1.0, py::arg("waste") = 0.0)
      .def("set_hints", &ExpertTier::set_hints, py::arg("hint"), py::arg("w_lfu"), py::arg("pos"), py::arg("w_pos_lfu"))
      .def("set_early_answer", &ExpertTier::set_early_answer, py::arg("on"))
      .def("set_decode_dma", &ExpertTier::set_decode_dma)
      .def("set_stripe", &ExpertTier::set_stripe, py::arg("twin_file"), py::arg("fraction"))
      .def("set_stage_ahead", &ExpertTier::set_stage_ahead, py::arg("on"), py::arg("depth") = 1)
      .def("set_sweep_evict", &ExpertTier::set_sweep_evict, py::arg("on"));
}
