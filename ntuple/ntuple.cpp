// n-tuple network for 2048, trained by afterstate TD(0) with temporal-coherence learning rates.
//
//   g++ -O3 -march=native -pthread -std=c++17 ntuple/ntuple.cpp -o ntuple/ntuple
//   ntuple/ntuple train <games> <weights.bin> [threads] [alpha] [minutes]   # resumes if weights.bin exists
//   ntuple/ntuple value @test [big]                                  # parity check for web/ntuple.js
//
// `train ... [minutes] big` selects the strong layout: 8 patterns and a second set of tables for boards
// holding 16384+. Existing files are recognised by their size.
//   ntuple/ntuple eval  <weights.bin> <games> [depth] [threads] [downgrade] [minutes]
//        depth 0 = greedy, 1+ = expectimax, -1 = like the web page (1 to 3, deeper on crowded boards)
//        downgrade: see downgrade() below, 0 = off
//
// `train ... <minutes> big <late>` (late = a tile exponent, e.g. 14) also practises the endgame: most
// games start from saved positions between tile 2^late and a little past 2^(late+1).
//
// V(afterstate) = sum of lookup-table entries: 4 patterns of 6 cells, read under all 8 board
// symmetries (shared weights); `big` uses 8 patterns and 2 stages. A board is 16 tile exponents packed into a uint64, cell i in bits 4i.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

typedef uint64_t Board;

static uint16_t ROW[2][65536];  // [left, right]
static uint32_t REW[2][65536];

static uint16_t reverse_row(uint16_t c) {
  return (uint16_t)(((c & 15) << 12) | (((c >> 4) & 15) << 8) | (((c >> 8) & 15) << 4) | (c >> 12));
}

static void init_rows() {
  for (int code = 0; code < 65536; code++) {
    int out[4] = {0, 0, 0, 0}, n = 0, score = 0, pending = 0;
    for (int i = 0; i < 4; i++) {
      int v = (code >> (4 * i)) & 15;
      if (!v) continue;
      if (pending == v) {
        out[n - 1] = std::min(v + 1, 15);
        score += 1 << (v + 1);
        pending = 0;
      } else {
        out[n++] = v;
        pending = v;
      }
    }
    ROW[0][code] = (uint16_t)(out[0] | (out[1] << 4) | (out[2] << 8) | (out[3] << 12));
    REW[0][code] = score;
  }
  for (int code = 0; code < 65536; code++) {
    uint16_t r = reverse_row((uint16_t)code);
    ROW[1][code] = reverse_row(ROW[0][r]);
    REW[1][code] = REW[0][r];
  }
}

static inline Board transpose(Board x) {
  Board a1 = x & 0xF0F00F0FF0F00F0FULL, a2 = x & 0x0000F0F00000F0F0ULL, a3 = x & 0x0F0F00000F0F0000ULL;
  Board a = a1 | (a2 << 12) | (a3 >> 12);
  Board b1 = a & 0xFF00FF0000FF00FFULL, b2 = a & 0x00FF00FF00000000ULL, b3 = a & 0x00000000FF00FF00ULL;
  return b1 | (b2 >> 24) | (b3 << 24);
}

// moves: 0 left, 1 right, 2 up, 3 down
static inline Board do_move(Board b, int d, int &reward) {
  int side = d & 1;
  Board x = d >= 2 ? transpose(b) : b, out = 0;
  reward = 0;
  for (int r = 0; r < 4; r++) {
    uint16_t row = (uint16_t)(x >> (16 * r));
    out |= (Board)ROW[side][row] << (16 * r);
    reward += REW[side][row];
  }
  return d >= 2 ? transpose(out) : out;
}

static inline Board spawn(Board b, std::mt19937_64 &rng) {
  int empty[16], n = 0;
  for (int i = 0; i < 16; i++)
    if (!((b >> (4 * i)) & 15)) empty[n++] = i;
  if (!n) return b;
  int cell = empty[rng() % n];
  Board v = (rng() % 10 == 0) ? 2 : 1;
  return b | (v << (4 * cell));
}

static int max_exp(Board b) {
  int m = 0;
  for (int i = 0; i < 16; i++) m = std::max(m, (int)((b >> (4 * i)) & 15));
  return m;
}

// Tile downgrading: while the biggest tile is 2^limit or more, halve every tile above the largest
// missing one. Equal tiles stay equal and different ones different, so the legal moves are the same,
// but the network sees a kind of board it has met far more often.
static Board downgrade(Board b, int limit) {
  while (limit > 0) {
    int m = max_exp(b), gap = m - 1;
    if (m < limit) break;
    unsigned seen = 0;
    for (int i = 0; i < 16; i++) seen |= 1u << ((b >> (4 * i)) & 15);
    while (gap > 0 && (seen >> gap & 1)) gap--;
    if (gap == 0) break;
    for (int i = 0; i < 16; i++)
      if ((int)((b >> (4 * i)) & 15) > gap) b -= (Board)1 << (4 * i);
  }
  return b;
}

static int count_empty(Board b) {
  int n = 0;
  for (int i = 0; i < 16; i++) n += !((b >> (4 * i)) & 15);
  return n;
}

// Saved positions for endgame practice, one ring per milestone. The sum of all tiles only ever grows,
// so "sum reached 1.75 x 16384" marks how close a game is to the next big tile.
struct Practice {
  static constexpr int N = 9;
  static constexpr size_t CAP = 20000;
  const double at[N] = {1, 1.25, 1.5, 1.75, 1.875, 1.9375, 2, 2.5, 3};
  double unit = 0;  // 2^late, 0 = practice off
  std::mutex m;
  std::vector<Board> ring[N];
  size_t pos[N] = {0};
  int next_after(double sum) const {
    int k = 0;
    while (k < N && sum >= at[k] * unit) k++;
    return k;
  }
  void put(int k, Board b) {
    std::lock_guard<std::mutex> g(m);
    if (ring[k].size() < CAP) ring[k].push_back(b);
    else ring[k][pos[k]++ % CAP] = b;
  }
  bool get(std::mt19937_64 &rng, Board &b) {
    std::lock_guard<std::mutex> g(m);
    int ok[N], n = 0;
    for (int k = 0; k < N; k++)
      if (ring[k].size() >= 20) ok[n++] = k;
    if (!n) return false;
    auto &r = ring[ok[rng() % n]];
    b = r[rng() % r.size()];
    return true;
  }
};

static double tile_sum(Board b) {
  double s = 0;
  for (int i = 0; i < 16; i++)
    if (int e = (b >> (4 * i)) & 15) s += 1 << e;
  return s;
}

// ---------------------------------------------------------------- network
constexpr int MAXPAT = 8, NSYM = 8, LEN = 6;
constexpr size_t TABLE = 1u << (4 * LEN);
// small: the classic 4 patterns. big: Matsuzaki's 8 patterns.
static const int SMALL_PATTERNS[4][LEN] = {
    {0, 1, 2, 3, 4, 5}, {4, 5, 6, 7, 8, 9}, {0, 1, 2, 4, 5, 6}, {4, 5, 6, 8, 9, 10}};
static const int BIG_PATTERNS[8][LEN] = {
    {0, 1, 2, 4, 5, 6},  {1, 2, 5, 6, 9, 13},   {0, 1, 2, 3, 4, 5},  {0, 1, 5, 6, 7, 10},
    {0, 1, 2, 5, 9, 10}, {0, 1, 5, 9, 13, 14},  {0, 1, 5, 8, 9, 13}, {0, 1, 2, 4, 6, 10}};
static int NPAT = 4, NSTAGE = 1;
static bool PROMOTE = false;  // while training: an untouched late-stage weight reads its early-stage twin
static int SHIFT[MAXPAT][NSYM][LEN];
static std::vector<float> W, E, A;  // weights, accumulated error, accumulated |error|

static size_t stage_size() { return NPAT * TABLE; }
static size_t n_weights() { return NSTAGE * stage_size(); }
static void set_layout(bool big) { NPAT = big ? 8 : 4, NSTAGE = big ? 2 : 1; }

static void init_syms() {
  int s = 0;
  for (int flip = 0; flip < 2; flip++)
    for (int rot = 0; rot < 4; rot++, s++) {
      int g[4][4];
      for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++) g[r][c] = r * 4 + (flip ? 3 - c : c);
      for (int k = 0; k < rot; k++) {
        int t[4][4];
        for (int r = 0; r < 4; r++)
          for (int c = 0; c < 4; c++) t[r][c] = g[c][3 - r];
        std::memcpy(g, t, sizeof g);
      }
      for (int p = 0; p < NPAT; p++)
        for (int i = 0; i < LEN; i++) {
          int cell = NPAT == 8 ? BIG_PATTERNS[p][i] : SMALL_PATTERNS[p][i];
          SHIFT[p][s][i] = 4 * g[cell / 4][cell % 4];
        }
    }
}

static inline int stage_of(Board b) {  // 1 once any tile is 16384 or more (exponent bits 111x)
  return NSTAGE > 1 && ((b >> 1) & (b >> 2) & (b >> 3) & 0x1111111111111111ULL) ? 1 : 0;
}

static inline int indices(Board b, uint32_t *idx) {
  int k = 0;
  size_t base = stage_of(b) * stage_size();
  for (int p = 0; p < NPAT; p++)
    for (int s = 0; s < NSYM; s++) {
      uint32_t x = 0;
      for (int i = 0; i < LEN; i++) x |= (uint32_t)((b >> SHIFT[p][s][i]) & 15) << (4 * i);
      idx[k++] = (uint32_t)(base + p * TABLE + x);
    }
  return k;
}

static inline float weight(uint32_t i) {
  if (PROMOTE && i >= stage_size() && A[i] == 0) return W[i - stage_size()];
  return W[i];
}

static inline float value(Board b) {
  uint32_t idx[MAXPAT * NSYM];
  int n = indices(b, idx);
  float v = 0;
  for (int k = 0; k < n; k++) v += weight(idx[k]);
  return v;
}

// TD update with temporal coherence: each weight's step shrinks as its errors start to disagree in sign.
static inline float update(Board b, float target, float alpha) {
  uint32_t idx[MAXPAT * NSYM];
  int n = indices(b, idx);
  float v = 0;
  for (int k = 0; k < n; k++) v += weight(idx[k]);
  float delta = target - v, step = alpha * delta / n, after = 0;
  for (int k = 0; k < n; k++) {
    uint32_t i = idx[k];
    if (PROMOTE && i >= stage_size() && A[i] == 0) W[i] = W[i - stage_size()];
    float rate = A[i] > 0 ? std::fabs(E[i]) / A[i] : 1.0f;
    W[i] += step * rate;
    E[i] += delta;
    A[i] += std::fabs(delta);
    after += W[i];
  }
  return after;
}

// ---------------------------------------------------------------- play
static float expectimax_value(Board after, int depth) {  // average over spawns of the best follow-up
  float total = 0;
  int n = 0;
  for (int i = 0; i < 16; i++) {
    if ((after >> (4 * i)) & 15) continue;
    n++;
    for (int tile = 1; tile <= 2; tile++) {
      Board s = after | ((Board)tile << (4 * i));
      float best = 0;
      bool any = false;
      for (int d = 0; d < 4; d++) {
        int r;
        Board a = do_move(s, d, r);
        if (a == s) continue;
        float q = r + (depth > 1 ? expectimax_value(a, depth - 1) : value(a));
        if (!any || q > best) best = q, any = true;
      }
      total += (tile == 1 ? 0.9f : 0.1f) * (any ? best : 0.0f);
    }
  }
  return n ? total / n : value(after);
}

// Picks the move for b. `real` is the actual board when b is its downgraded twin.
static bool choose(Board b, int depth, Board &best_after, int &best_reward, Board real = 0) {
  int best_d = 0;
  float best = 0;
  bool any = false;
  for (int d = 0; d < 4; d++) {
    int r;
    Board a = do_move(b, d, r);
    if (a == b) continue;
    float q = r + (depth ? expectimax_value(a, depth) : value(a));
    if (!any || q > best) best = q, best_after = a, best_reward = r, best_d = d, any = true;
  }
  if (any && real && real != b) best_after = do_move(real, best_d, best_reward);
  return any;
}

struct Stats {
  std::mutex m;
  long games = 0;
  double score = 0, top = 0, moves = 0;
  long reach[16] = {0};
  void add(double s, int mx, long mv) {
    std::lock_guard<std::mutex> g(m);
    games++, score += s, top = std::max(top, s), moves += mv;
    for (int e = 0; e <= mx; e++) reach[e]++;
  }
  std::string line() {
    char buf[300];
    double n = std::max(games, 1L);
    std::snprintf(buf, sizeof buf, "mean %.0f max %.0f | 2048 %.1f%% 4096 %.1f%% 8192 %.1f%% 16384 %.1f%% 32768 %.2f%%",
                  score / n, top, 100 * reach[11] / n, 100 * reach[12] / n, 100 * reach[13] / n,
                  100 * reach[14] / n, 100 * reach[15] / n);
    return buf;
  }
  void reset() { games = 0, score = top = moves = 0, std::memset(reach, 0, sizeof reach); }
};

// Picks the layout from the size: small (weights, or weights+coherence) or big (weights+coherence).
static bool detect(const std::string &path) {
  FILE *f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  std::fseek(f, 0, SEEK_END);
  size_t floats = (size_t)std::ftell(f) / sizeof(float);
  std::fclose(f);
  if (floats == 4 * TABLE || floats == 12 * TABLE) set_layout(false);
  else if (floats == 48 * TABLE) set_layout(true);
  else { std::fprintf(stderr, "%s is not an n-tuple weights file\n", path.c_str()); std::exit(1); }
  return true;
}

static void load(const std::string &path, bool with_tc) {
  FILE *f = std::fopen(path.c_str(), "rb");
  if (!f) { std::fprintf(stderr, "cannot read %s\n", path.c_str()); std::exit(1); }
  if (std::fread(W.data(), sizeof(float), W.size(), f) != W.size()) { std::fprintf(stderr, "short file\n"); std::exit(1); }
  if (with_tc) {  // coherence accumulators, if present
    std::vector<float> *v[2] = {&E, &A};
    for (auto *x : v)
      if (std::fread(x->data(), sizeof(float), x->size(), f) != x->size()) break;
  }
  std::fclose(f);
}

static void save(const std::string &path) {
  std::string tmp = path + ".tmp";
  FILE *f = std::fopen(tmp.c_str(), "wb");
  if (!f) { std::perror("save"); std::exit(1); }
  for (auto *x : {&W, &E, &A})
    if (std::fwrite(x->data(), sizeof(float), x->size(), f) != x->size()) { std::perror("save"); std::exit(1); }
  std::fclose(f);
  std::rename(tmp.c_str(), path.c_str());
}

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s train <games> <weights> [threads] [alpha] | eval <weights> <games> [depth] [threads]\n", argv[0]);
    return 2;
  }
  init_rows();
  std::string mode = argv[1];
  if (mode == "value") set_layout(argc > 3 && std::string(argv[3]) == "big");
  if (mode == "train") {
    if (argc < 4) return 2;
    set_layout(argc > 7 && std::string(argv[7]) == "big");
    detect(argv[3]);  // an existing checkpoint decides
  }
  if (mode == "eval" && !detect(argv[2])) { std::fprintf(stderr, "cannot read %s\n", argv[2]); return 1; }
  init_syms();
  W.assign(n_weights(), 0);
  if (mode == "value") {  // boards (decimal uint64) on stdin -> V, with fixed pseudo-random weights
    for (size_t i = 0; i < W.size(); i++) W[i] = (float)(int)((uint32_t)(i * 2654435761u) % 201u) - 100.0f;
    unsigned long long b;
    while (std::scanf("%llu", &b) == 1) std::printf("%.0f\n", value((Board)b));
    return 0;
  }
  if (mode == "downgrade") {  // parity check for web/ntuple.js: downgrade @test <limit>, boards on stdin
    unsigned long long b;
    while (std::scanf("%llu", &b) == 1) std::printf("%llu\n", (unsigned long long)downgrade((Board)b, std::atoi(argv[3])));
    return 0;
  }
  if (argc < 4) return 2;
  auto start = std::chrono::steady_clock::now();
  auto minutes = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / 60; };
  unsigned hw = std::max(1u, std::thread::hardware_concurrency());

  if (mode == "train") {
    long total = std::atol(argv[2]);
    std::string path = argv[3];
    int threads = argc > 4 ? std::atoi(argv[4]) : (int)hw;
    float alpha = argc > 5 ? (float)std::atof(argv[5]) : 1.0f;
    double limit = argc > 6 ? std::atof(argv[6]) : 0;  // wall-clock budget, 0 = none
    double saved_at = 0;
    E.assign(W.size(), 0), A.assign(W.size(), 0);
    PROMOTE = NSTAGE > 1;
    if (FILE *f = std::fopen(path.c_str(), "rb")) {
      std::fclose(f);
      load(path, true);
      std::printf("resumed from %s\n", path.c_str());
    }
    std::printf("%d patterns, %d stage(s), %zu weights\n", NPAT, NSTAGE, W.size());
    int late = argc > 8 ? std::atoi(argv[8]) : 0;
    Practice practice;
    if (late > 0) {
      practice.unit = 1 << late;
      // Long training has frozen the late tables' learning rates. Shrinking both accumulators keeps
      // each rate where it is but lets new evidence move it again.
      if (NSTAGE > 1)
        for (size_t i = stage_size(); i < W.size(); i++) E[i] *= 0.01f, A[i] *= 0.01f;
      std::printf("endgame practice from tile %d on\n", 1 << late);
    }
    std::atomic<long> next{0};
    Stats st, pst;  // full games, practice games that started below the target tile
    std::mutex io;
    long every = std::max(1L, std::min(5000L, total / 20));
    std::atomic<long> done{0};
    auto worker = [&](int id) {
      std::mt19937_64 rng(std::random_device{}() + id);
      std::vector<std::pair<Board, int>> path_;  // (afterstate, reward of the move that made it)
      while (next.fetch_add(1) < total && !(limit > 0 && minutes() >= limit)) {
        Board b, a;
        int r;
        bool drill = practice.unit > 0 && rng() % 10 < 7 && practice.get(rng, b);
        if (!drill) b = spawn(spawn(0, rng), rng);
        bool counts = !drill || max_exp(b) <= late;
        double score = 0, sum = tile_sum(b);
        int mark = practice.unit > 0 ? practice.next_after(sum) : Practice::N;
        path_.clear();
        while (choose(b, 0, a, r)) {
          path_.push_back({a, r});
          score += r;
          b = spawn(a, rng);
          sum += (b ^ a) & 0x1111111111111111ULL ? 2 : 4;
          if (mark < Practice::N && sum >= practice.at[mark] * practice.unit) practice.put(mark++, b);
        }
        float target = 0;  // learn backwards: the end of the game informs the whole game at once
        for (size_t t = path_.size(); t-- > 0;) target = path_[t].second + update(path_[t].first, target, alpha);
        if (counts) (drill ? pst : st).add(score, max_exp(b), (long)path_.size());
        long n = ++done;
        if (n % every == 0) {
          std::lock_guard<std::mutex> g(io);
          std::lock_guard<std::mutex> g2(st.m);
          std::printf("[%6.1fm] games %8ld | %s\n", minutes(), n, st.line().c_str());
          if (late > 0) {
            std::lock_guard<std::mutex> g3(pst.m);
            std::printf("          practice: %ld games, %.2f%% made the %d tile\n", pst.games,
                        100.0 * pst.reach[late + 1] / std::max(pst.games, 1L), 1 << (late + 1));
            pst.reset();
          }
          std::fflush(stdout);
          st.reset();
          if (minutes() - saved_at > (NSTAGE > 1 ? 30 : 10)) save(path), saved_at = minutes();  // survive a killed session
        }
      }
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < threads; i++) pool.emplace_back(worker, i);
    for (auto &t : pool) t.join();
    save(path);
    std::printf("saved %s\n", path.c_str());
  } else if (mode == "eval") {
    std::string path = argv[2];
    long total = std::atol(argv[3]);
    int depth = argc > 4 ? std::atoi(argv[4]) : 0;
    int threads = argc > 5 && std::atoi(argv[5]) > 0 ? std::atoi(argv[5]) : (int)hw;
    int limit = argc > 6 ? std::atoi(argv[6]) : 0;
    double budget = argc > 7 ? std::atof(argv[7]) : 0;  // no new games after this many minutes
    if (NSTAGE > 1) {  // fill late-stage weights that training never touched
      E.assign(W.size(), 0), A.assign(W.size(), 0);
      load(path, true);
      for (size_t i = stage_size(); i < W.size(); i++)
        if (A[i] == 0) W[i] = W[i - stage_size()];
      std::vector<float>().swap(E), std::vector<float>().swap(A);
    } else {
      load(path, false);
    }
    std::atomic<long> next{0};
    Stats st;
    auto worker = [&](int id) {
      std::mt19937_64 rng(12345 + id);
      while (next.fetch_add(1) < total && !(budget > 0 && minutes() >= budget)) {
        Board b = spawn(spawn(0, rng), rng), a;
        int r;
        double score = 0;
        long mv = 0;
        while (true) {
          int e = count_empty(b), d = depth >= 0 ? depth : e <= 2 ? 3 : e <= 7 ? 2 : 1;
          Board seen = downgrade(b, limit);
          if (!choose(seen, d, a, r, b)) break;
          score += r, mv++, b = spawn(a, rng);
        }
        st.add(score, max_exp(b), mv);
      }
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < threads; i++) pool.emplace_back(worker, i);
    for (auto &t : pool) t.join();
    std::printf("games %ld depth %d downgrade %d | %s | %.1f min\n", st.games, depth, limit, st.line().c_str(), minutes());
  } else {
    return 2;
  }
  return 0;
}
