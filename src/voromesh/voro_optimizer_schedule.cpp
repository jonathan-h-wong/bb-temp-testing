// VoroOptimizer schedule: VoroLoss over the active targets, its gradient, and
// Adam with a MultiStepLR schedule. See voro_optimizer.h.

#include "voromesh/voro_optimizer.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>

namespace voromesh {

using tuning::kGridCellScale;
using tuning::kLossK;

namespace {

// Stateless hash: which targets a step subsamples depends only on (target,
// iteration, seed), never on which thread evaluates them.
unsigned PcgHash(unsigned v)
{
    unsigned state = v * 747796405u + 2891336453u;
    unsigned word  = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float Rand01(unsigned index, unsigned iter, unsigned seed)
{
    unsigned h = PcgHash(index ^ PcgHash(iter * 2654435761u ^ PcgHash(seed)));
    return (h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

} // namespace

void VoroOptimizer::BeginSchedule(int iterations, const CellRect &cells)
{
    const CellRect active = cells.Clamped(mGridW, mGridH);

    mLr = mParams.lrPerSpacing * mSpacing;
    for (int k = 0; k < 4; ++k)
        mMilestones[k] = (int)std::lround(double(mParams.milestones[k]) * iterations / mParams.iterations);

    // Split live generators into active (reset Adam) and frozen (binned once).
    int              n = NumCells();
    std::vector<int> frozen;
    mActiveIndex.assign(n, -1);
    mActiveCells.clear();
    for (int i = 0; i < n; ++i) {
        if (mGenerators[i].x < 0.0f)
            continue;
        if (active.Contains(i % mGridW, i / mGridW)) {
            mActiveIndex[i] = (int)mActiveCells.size();
            mActiveCells.push_back(i);
            mAdamM[i] = mAdamV[i] = Vec2{0, 0};
        } else {
            frozen.push_back(i);
        }
    }
    mFrozenGrid.Build(frozen, mGenerators, kGridCellScale * mSpacing);

    // Targets within reach of the active generators.
    const Box activeBox = CellsBox(active, mGridCellSize);
    const Box targetBox = activeBox.Expanded(reach::kTargets * mSpacing);
    mActiveTargets.clear();
    for (int t = 0; t < (int)mTargets.size(); ++t) {
        Vec2 p = mTargets[t];
        if (p.x >= 0.0f && targetBox.Contains(p))
            mActiveTargets.push_back(t);
    }
    mTargetsPerChunk = std::max(tuning::kMinTargetsPerChunk,
                                (mActiveTargets.size() + tuning::kMaxLossChunks - 1) / tuning::kMaxLossChunks);
    int chunks       = int((mActiveTargets.size() + mTargetsPerChunk - 1) / mTargetsPerChunk);
    mChunkGrad.assign(size_t(chunks) * mActiveCells.size(), Vec2{0, 0});
    mChunkLoss.assign(chunks, 0.0f);
    mChunkCount.assign(chunks, 0);

    mDirty.Add(activeBox);
    mScheduleLength = iterations;
    mIteration      = 0;
    mLastBatchLoss  = 0.0f;
}

// VoroLoss and its gradient for one chunk of the active targets. With
// u = p - c0, e = cj - c0, l = |e|, n = e / l:
//   d        = <u, n> - l / 2
//   dd/dcj   = (u - <u, n> n) / l - n / 2
//   dd/dc0   = -n - dd/dcj
// and dL/dc = 2 d dd/dc, summed here and divided by the number of contributing
// targets in FinishIteration (loss.mean() in the reference). Gradients go to
// the chunk's own buffer, so chunks can run concurrently; frozen generators
// ignore theirs.
void VoroOptimizer::LossChunk(int chunk, int iteration)
{
    const size_t A     = mActiveCells.size();
    Vec2        *grad  = mChunkGrad.data() + size_t(chunk) * A;
    const float  frac  = mParams.sampleFraction;
    const size_t begin = size_t(chunk) * mTargetsPerChunk;
    const size_t end   = std::min(begin + mTargetsPerChunk, mActiveTargets.size());
    float        lossSum = 0.0f;
    int          count   = 0;
    for (size_t a = begin; a < end; ++a) {
        int ti = mActiveTargets[a];
        if (frac < 1.0f && Rand01(unsigned(ti), unsigned(iteration), mParams.seed) >= frac)
            continue;
        Vec2        p = mTargets[ti];
        Knn<kLossK> knn;
        mActiveGrid.Search(p, knn);
        mFrozenGrid.Search(p, knn);
        int i0 = knn.idx[0];
        if (i0 < 0)
            continue;

        Vec2  c0 = mGenerators[i0];
        Vec2  u{p.x - c0.x, p.y - c0.y};
        float best = FLT_MAX, bestD = 0.0f;
        int   bestJ = -1;
        for (int k = 1; k < kLossK; ++k) {
            int j = knn.idx[k];
            if (j < 0)
                break;
            Vec2  e{mGenerators[j].x - c0.x, mGenerators[j].y - c0.y};
            float l = std::sqrt(Dot(e, e));
            if (l < 1e-12f)
                continue;
            float d = Dot(u, e) / l - 0.5f * l;
            if (d * d < best) {
                best  = d * d;
                bestD = d;
                bestJ = j;
            }
        }
        if (bestJ < 0)
            continue;
        lossSum += best;
        ++count;

        Vec2  e{mGenerators[bestJ].x - c0.x, mGenerators[bestJ].y - c0.y};
        float l = std::sqrt(Dot(e, e));
        Vec2  n{e.x / l, e.y / l};
        float un = Dot(u, n);
        Vec2  dcj{(u.x - un * n.x) / l - 0.5f * n.x, (u.y - un * n.y) / l - 0.5f * n.y};
        float s = 2.0f * bestD;
        if (int lj = mActiveIndex[bestJ]; lj >= 0) {
            grad[lj].x += s * dcj.x;
            grad[lj].y += s * dcj.y;
        }
        if (int l0 = mActiveIndex[i0]; l0 >= 0) {
            grad[l0].x -= s * (n.x + dcj.x);
            grad[l0].y -= s * (n.y + dcj.y);
        }
    }
    mChunkLoss[chunk]  = lossSum;
    mChunkCount[chunk] = count;
}

// Serial start of an iteration: re-bin the active generators.
void VoroOptimizer::BeginIteration()
{
    ++mIteration;
    mActiveGrid.Build(mActiveCells, mGenerators, kGridCellScale * mSpacing);
}

// Serial end of an iteration: sum the loss chunks in chunk order, then Adam
// with the MultiStepLR schedule, then clamp to the domain.
void VoroOptimizer::FinishIteration()
{
    const int t      = mIteration;
    const int chunks = (int)mChunkLoss.size();
    float lossSum = 0.0f;
    int   count   = 0;
    for (int c = 0; c < chunks; ++c) {
        lossSum += mChunkLoss[c];
        count += mChunkCount[c];
    }
    mLastBatchLoss = count > 0 ? lossSum / count : 0.0f;

    // Adam + MultiStepLR + clamp.
    const float  b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    const size_t A  = mActiveCells.size();
    float        lr = mLr;
    for (int k = 0; k < 4; ++k)
        if (t - 1 >= mMilestones[k])
            lr *= mParams.gamma;
    float bc1 = 1.0f - std::pow(b1, float(t)), bc2 = 1.0f - std::pow(b2, float(t));
    float inv = 1.0f / float(std::max(count, 1));
    for (size_t a = 0; a < A; ++a) {
        Vec2 g{0.0f, 0.0f};
        for (int c = 0; c < chunks; ++c) {
            Vec2 &cg = mChunkGrad[size_t(c) * A + a];
            g.x += cg.x;
            g.y += cg.y;
            cg = Vec2{0.0f, 0.0f};
        }
        g.x *= inv;
        g.y *= inv;
        int   i = mActiveCells[a];
        Vec2 &m = mAdamM[i], &v = mAdamV[i], &p = mGenerators[i];
        m.x = b1 * m.x + (1.0f - b1) * g.x;
        m.y = b1 * m.y + (1.0f - b1) * g.y;
        v.x = b2 * v.x + (1.0f - b2) * g.x * g.x;
        v.y = b2 * v.y + (1.0f - b2) * g.y * g.y;
        p.x -= lr * (m.x / bc1) / (std::sqrt(v.x / bc2) + eps);
        p.y -= lr * (m.y / bc1) / (std::sqrt(v.y / bc2) + eps);
        p.x = std::clamp(p.x, 0.0f, mWidth);
        p.y = std::clamp(p.y, 0.0f, mHeight);
    }
}

float VoroOptimizer::Step(int iterations)
{
    if (iterations <= 0 || NumCells() == 0)
        return 0.0f;
    auto t0 = std::chrono::steady_clock::now();
    // Each iteration is one round: re-bin, loss chunks in parallel, Adam.
    RunRounds(
        mExec, iterations, (int)mChunkLoss.size(), [this](int) { BeginIteration(); },
        [this](int, int c) { LossChunk(c, mIteration); }, [this](int) { FinishIteration(); });
    return std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

float VoroOptimizer::EvaluateLoss()
{
    BinLiveGenerators();

    double sum   = 0.0;
    int    count = 0;
    for (Vec2 p : mTargets) {
        if (!(p.x >= 0.0f))
            continue;
        Knn<kLossK> knn;
        mAllGrid.Search(p, knn);
        int i0 = knn.idx[0];
        if (i0 < 0)
            continue;
        Vec2  c0 = mGenerators[i0];
        Vec2  u{p.x - c0.x, p.y - c0.y};
        float best = FLT_MAX;
        for (int k = 1; k < kLossK && knn.idx[k] >= 0; ++k) {
            Vec2  e{mGenerators[knn.idx[k]].x - c0.x, mGenerators[knn.idx[k]].y - c0.y};
            float l = std::sqrt(Dot(e, e));
            if (l < 1e-12f)
                continue;
            float d = Dot(u, e) / l - 0.5f * l;
            best    = std::min(best, d * d);
        }
        if (best < FLT_MAX) {
            sum += best;
            ++count;
        }
    }
    return count > 0 ? float(sum / count) : 0.0f;
}

} // namespace voromesh
