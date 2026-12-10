#include "voromesh/uniform_grid.h"

namespace voromesh {

void UniformGrid::Build(const std::vector<int> &ids, const std::vector<Vec2> &positions, float cellSize)
{
    mCellSize = cellSize;
    mIdx.resize(ids.size());
    mPos.resize(ids.size());
    if (ids.empty()) {
        mW = mH = 0;
        mStart.assign(1, 0);
        return;
    }
    float minX = FLT_MAX, minY = FLT_MAX, maxX = -FLT_MAX, maxY = -FLT_MAX;
    for (int i : ids) {
        minX = std::min(minX, positions[i].x), maxX = std::max(maxX, positions[i].x);
        minY = std::min(minY, positions[i].y), maxY = std::max(maxY, positions[i].y);
    }
    mX0 = minX;
    mY0 = minY;
    mW  = int((maxX - minX) / cellSize) + 1;
    mH  = int((maxY - minY) / cellSize) + 1;

    // Counting sort by cell.
    float inv = 1.0f / cellSize;
    mStart.assign(size_t(mW) * mH + 1, 0);
    mCellOf.resize(ids.size());
    for (size_t k = 0; k < ids.size(); ++k) {
        Vec2 p = positions[ids[k]];
        int  c = std::min(int((p.y - mY0) * inv), mH - 1) * mW + std::min(int((p.x - mX0) * inv), mW - 1);
        mCellOf[k] = c;
        ++mStart[c + 1];
    }
    for (size_t c = 0; c + 1 < mStart.size(); ++c)
        mStart[c + 1] += mStart[c];
    mCursor.assign(mStart.begin(), mStart.end() - 1);
    for (size_t k = 0; k < ids.size(); ++k) {
        int s   = mCursor[mCellOf[k]]++;
        mIdx[s] = ids[k];
        mPos[s] = positions[ids[k]];
    }
}

} // namespace voromesh
