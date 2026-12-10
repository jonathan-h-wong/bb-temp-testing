// Connected components with persistent IDs; see components.h for the design.

#include "voromesh/components.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <unordered_map>

namespace voromesh {

namespace {

// Green's theorem over directed boundary edges: the integrals of 1, x, y, x^2
// and y^2 over the region the edges bound (holes subtract themselves).
struct Moments
{
    double a = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0;

    void AddEdge(Vec2 p, Vec2 q)
    {
        double px = p.x, py = p.y, qx = q.x, qy = q.y;
        double cr = px * qy - qx * py;
        a += cr / 2.0;
        sx += (px + qx) * cr / 6.0;
        sy += (py + qy) * cr / 6.0;
        sxx += (px * px + px * qx + qx * qx) * cr / 12.0;
        syy += (py * py + py * qy + qy * qy) * cr / 12.0;
    }
    void Add(const Moments &o)
    {
        a += o.a, sx += o.sx, sy += o.sy, sxx += o.sxx, syy += o.syy;
    }
    MassProps Props() const
    {
        MassProps m;
        if (std::fabs(a) < 1e-12)
            return m;
        double cx = sx / a, cy = sy / a;
        m.area    = float(a);
        m.com     = {float(cx), float(cy)};
        m.inertia = float(sxx + syy - a * (cx * cx + cy * cy));
        return m;
    }
};

bool SameProps(const MassProps &a, const MassProps &b)
{
    return a.area == b.area && a.com.x == b.com.x && a.com.y == b.com.y && a.inertia == b.inertia;
}

// Even-odd crossing test of p against a set of closed loops.
template <class EdgeFn>
bool Contains(Vec2 p, int count, const EdgeFn &edge)
{
    bool in = false;
    for (int k = 0; k < count; ++k) {
        auto [a, b] = edge(k);
        if ((a.y > p.y) != (b.y > p.y) && p.x < a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y))
            in = !in;
    }
    return in;
}

} // namespace

// ---------------------------------------------------------------------------
// Mass properties and kinematics
// ---------------------------------------------------------------------------
MassProps Combine(const MassProps *parts, int count)
{
    double a = 0.0, sx = 0.0, sy = 0.0;
    for (int k = 0; k < count; ++k) {
        a += parts[k].area;
        sx += double(parts[k].area) * parts[k].com.x;
        sy += double(parts[k].area) * parts[k].com.y;
    }
    MassProps m;
    if (a <= 0.0)
        return m;
    double cx = sx / a, cy = sy / a, inertia = 0.0;
    for (int k = 0; k < count; ++k) {
        double dx = parts[k].com.x - cx, dy = parts[k].com.y - cy;
        inertia += parts[k].inertia + parts[k].area * (dx * dx + dy * dy);
    }
    m.area    = float(a);
    m.com     = {float(cx), float(cy)};
    m.inertia = float(inertia);
    return m;
}

Kinematics InheritKinematics(const Kinematics &body, Vec2 bodyCom, Vec2 pieceCom)
{
    float rx = pieceCom.x - bodyCom.x, ry = pieceCom.y - bodyCom.y;
    return {{body.v.x - body.w * ry, body.v.y + body.w * rx}, body.w};
}

Kinematics MergeKinematics(const MassProps *parts, const Kinematics *kin, int count, const MassProps &merged)
{
    // The rigid motion of the parts taken together, about their combined
    // centre of mass, then moved to the merged body's centre of mass.
    MassProps whole = Combine(parts, count);
    if (whole.area <= 0.0f)
        return {};
    double px = 0.0, py = 0.0, l = 0.0;
    for (int k = 0; k < count; ++k) {
        double m = parts[k].area;
        px += m * kin[k].v.x;
        py += m * kin[k].v.y;
        double rx = parts[k].com.x - whole.com.x, ry = parts[k].com.y - whole.com.y;
        l += double(parts[k].inertia) * kin[k].w + m * (rx * kin[k].v.y - ry * kin[k].v.x);
    }
    Kinematics k;
    k.v = {float(px / whole.area), float(py / whole.area)};
    k.w = whole.inertia > 0.0f ? float(l / whole.inertia) : 0.0f;
    return InheritKinematics(k, whole.com, merged.com);
}

// ---------------------------------------------------------------------------
// Tracker
// ---------------------------------------------------------------------------

// Shell cells grouped two ways: groups are the union-find sets (one per
// connected set of shell cells), components are outer groups with the hole
// groups attached to them.
struct ComponentTracker::Partition
{
    const std::vector<int> *root = nullptr; // per cell index: union-find root

    // Groups, ordered by root.
    std::vector<int>              groupOfRoot, groupRoot;
    int                           G = 0;
    std::vector<Moments>          groupMom;
    std::vector<int>              groupLoops;
    std::vector<int>              outerLoop; // per group: its largest positive loop, or -1 (holes only)
    std::vector<int>              parentGroup; // per group: itself, or the group whose hole it is

    // Boundary loops (only when the mesh is watertight).
    int                           L = 0;
    std::vector<Moments>          loopMom;
    std::vector<int>              loopGroup;
    std::vector<std::vector<int>> loopEdges;

    // Components.
    int                    K = 0;
    std::vector<int>       compOfGroup;
    std::vector<MassProps> compProps;
    std::vector<int>       compLoops;

    int GroupOf(int cell) const { return groupOfRoot[(*root)[cell]]; }
    int CompOf(int cell) const { return compOfGroup[GroupOf(cell)]; }
};

void ComponentTracker::Clear()
{
    mNextId = 0;
    mCellLabel.clear();
    mPointLabel.clear();
    mComponents.clear();
    mRegions.clear();
    mEvents.clear();
}

void ComponentTracker::ForgetCells()
{
    std::fill(mCellLabel.begin(), mCellLabel.end(), -1);
}

const ComponentTracker::Component *ComponentTracker::Find(int id) const
{
    auto it = std::lower_bound(mComponents.begin(), mComponents.end(), id,
                               [](const Component &c, int v) { return c.id < v; });
    return it != mComponents.end() && it->id == id ? &*it : nullptr;
}

int ComponentTracker::Locate(const std::vector<Region> &regions, Vec2 p)
{
    for (const Region &r : regions) {
        if (p.x < r.lo.x || p.y < r.lo.y || p.x > r.hi.x || p.y > r.hi.y)
            continue;
        if (Contains(p, (int)r.edges.size(), [&](int k) { return std::pair(r.edges[k][0], r.edges[k][1]); }))
            return r.id;
    }
    return -1;
}

// Lock-free union-find. Parents only ever point to smaller cell indices, so a
// root is the smallest index of its set whatever order the unions ran in.
// Find halves paths with a CAS that only shortcuts to an ancestor.
int ComponentTracker::Find(int x)
{
    for (;;) {
        int p = mParent[x].load(std::memory_order_acquire);
        if (p == x)
            return x;
        int g = mParent[p].load(std::memory_order_acquire);
        if (g != p)
            mParent[x].compare_exchange_weak(p, g, std::memory_order_acq_rel);
        x = g;
    }
}

void ComponentTracker::Union(int a, int b)
{
    for (;;) {
        a = Find(a);
        b = Find(b);
        if (a == b)
            return;
        if (a < b)
            std::swap(a, b);
        int expected = a; // link the larger root under the smaller, if it is still a root
        if (mParent[a].compare_exchange_strong(expected, b, std::memory_order_acq_rel))
            return;
    }
}

float ComponentTracker::Update(const VoroMesh2D &mesh, const std::vector<Vec2> &points)
{
    auto      t0 = std::chrono::steady_clock::now();
    const int n  = (int)mesh.generators.size();
    mEvents.clear();
    mInheritedCells = mAttachedHoles = mUnattachedHoles = mOrphanPoints = 0;
    if ((int)mCellLabel.size() != n)
        mCellLabel.assign(n, -1);
    if (mParentSize != n) {
        mParent.reset(new std::atomic<int>[n]);
        mParentSize = n;
    }
    mRoot.resize(n);

    std::vector<int> shell = LinkShellCells(mesh);
    mUnionFindMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();

    Partition part;
    part.root = &mRoot;
    GroupShellCells(mesh, shell, part);
    AttachHoles(mesh, part);
    FormComponents(part);

    std::vector<std::vector<int>> compOld = OldLabels(mesh, shell, part);
    std::vector<int>              newId   = AssignIds(compOld, part);
    Commit(mesh, shell, part, newId);
    LabelPoints(mesh, points);
    return std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// 1. Union-find over shell cells sharing an edge. Returns the shell cells in
//    index order; mRoot holds each one's root.
std::vector<int> ComponentTracker::LinkShellCells(const VoroMesh2D &mesh)
{
    const int        n = (int)mesh.generators.size();
    std::vector<int> shell;
    for (int i = 0; i < n; ++i)
        if (mesh.shell[i]) {
            shell.push_back(i);
            mParent[i].store(i, std::memory_order_relaxed);
        }
    const size_t per    = tuning::kShellCellsPerTask;
    const int    chunks = int((shell.size() + per - 1) / per);
    auto         chunk  = [&](int c, auto &&fn) {
        const size_t end = std::min(shell.size(), size_t(c + 1) * per);
        for (size_t k = size_t(c) * per; k < end; ++k)
            fn(shell[k]);
    };
    RunTasks(mExec, chunks, [&](int c) {
        chunk(c, [&](int i) {
            for (int k = mesh.cellStart[i]; k < mesh.cellStart[i + 1]; ++k) {
                int l = mesh.cellNeighbors[k];
                if (l >= 0 && l != i && mesh.shell[l])
                    Union(i, l);
            }
        });
    });
    RunTasks(mExec, chunks, [&](int c) { chunk(c, [&](int i) { mRoot[i] = Find(i); }); });
    return shell;
}

// 2. Groups, their moments and loops. Shell cells are visited in index order
//    and a root is its set's smallest index, so groups come out ordered by root.
void ComponentTracker::GroupShellCells(const VoroMesh2D &mesh, const std::vector<int> &shell, Partition &p)
{
    const int n = (int)mesh.generators.size();
    p.groupOfRoot.assign(n, -1);
    p.groupRoot.clear();
    for (int i : shell)
        if (p.groupOfRoot[(*p.root)[i]] < 0) {
            p.groupOfRoot[(*p.root)[i]] = (int)p.groupRoot.size();
            p.groupRoot.push_back((*p.root)[i]);
        }
    p.G = (int)p.groupRoot.size();

    p.L = mesh.watertight ? mesh.loops : 0;
    p.groupMom.assign(p.G, Moments{});
    p.loopMom.assign(p.L, Moments{});
    p.loopGroup.assign(p.L, -1);
    p.groupLoops.assign(p.G, 0);
    p.loopEdges.assign(p.L, {});
    for (size_t e = 0; e < mesh.edges.size(); ++e) {
        Vec2 a = mesh.vertices[mesh.edges[e][0]], b = mesh.vertices[mesh.edges[e][1]];
        int  g = p.GroupOf(mesh.edgeCell[e]);
        p.groupMom[g].AddEdge(a, b);
        if (int l = mesh.edgeLoop[e]; l >= 0 && l < p.L) {
            p.loopMom[l].AddEdge(a, b);
            p.loopGroup[l] = g;
            p.loopEdges[l].push_back((int)e);
        }
    }
    p.outerLoop.assign(p.G, -1);
    for (int l = 0; l < p.L; ++l) {
        int g = p.loopGroup[l];
        ++p.groupLoops[g];
        if (p.loopMom[l].a > 0.0 && (p.outerLoop[g] < 0 || p.loopMom[l].a > p.loopMom[p.outerLoop[g]].a))
            p.outerLoop[g] = l;
    }
}

// 3. Attach hole-only groups to the smallest outer loop around them.
void ComponentTracker::AttachHoles(const VoroMesh2D &mesh, Partition &p)
{
    p.parentGroup.resize(p.G);
    for (int g = 0; g < p.G; ++g)
        p.parentGroup[g] = g;
    if (!mesh.watertight)
        return;
    for (int g = 0; g < p.G; ++g) {
        if (p.outerLoop[g] >= 0)
            continue;
        Vec2 inner = mesh.generators[p.groupRoot[g]]; // inside the material next to the hole
        int  best  = -1;
        for (int h = 0; h < p.G; ++h) {
            int l = p.outerLoop[h];
            if (l < 0 || (best >= 0 && p.loopMom[l].a >= p.loopMom[p.outerLoop[best]].a))
                continue;
            const std::vector<int> &le = p.loopEdges[l];
            if (Contains(inner, (int)le.size(), [&](int k) {
                    auto [a, b] = mesh.edges[le[k]];
                    return std::pair(mesh.vertices[a], mesh.vertices[b]);
                }))
                best = h;
        }
        if (best >= 0) {
            p.parentGroup[g] = best;
            ++mAttachedHoles;
        } else {
            ++mUnattachedHoles;
        }
    }
}

// 4. Components: outer groups with their holes, and their mass properties.
void ComponentTracker::FormComponents(Partition &p)
{
    p.compOfGroup.assign(p.G, -1);
    p.K = 0;
    for (int g = 0; g < p.G; ++g)
        if (p.parentGroup[g] == g)
            p.compOfGroup[g] = p.K++;
    std::vector<Moments> compMom(p.K);
    p.compLoops.assign(p.K, 0);
    for (int g = 0; g < p.G; ++g) {
        p.compOfGroup[g] = p.compOfGroup[p.parentGroup[g]];
        compMom[p.compOfGroup[g]].Add(p.groupMom[g]);
        p.compLoops[p.compOfGroup[g]] += p.groupLoops[g];
    }
    p.compProps.resize(p.K);
    for (int k = 0; k < p.K; ++k)
        p.compProps[k] = compMom[k].Props();
}

// 5. The old labels found in each new component. A cell that was a shell cell
//    keeps its label; one that just became a shell cell takes the old
//    component whose region contains its generator.
std::vector<std::vector<int>> ComponentTracker::OldLabels(const VoroMesh2D &mesh, const std::vector<int> &shell,
                                                          const Partition &p)
{
    std::vector<std::vector<int>> compOld(p.K);
    for (int i : shell) {
        int lab = mCellLabel[i];
        if (lab < 0) {
            lab = Locate(mRegions, mesh.generators[i]);
            mInheritedCells += lab >= 0;
        }
        if (lab >= 0)
            compOld[p.CompOf(i)].push_back(lab);
    }
    return compOld;
}

// 6. IDs for the new components, and the events that explain them. Returns
//    the ID of each new component.
std::vector<int> ComponentTracker::AssignIds(std::vector<std::vector<int>> &compOld, const Partition &p)
{
    const int                    K = p.K;
    std::unordered_map<int, int> prevIndex; // old ID -> index in mComponents
    for (int q = 0; q < (int)mComponents.size(); ++q)
        prevIndex[mComponents[q].id] = q;
    const int P = (int)mComponents.size();

    // Clusters of components and old IDs linked by a shared label (serial: a
    // handful of nodes). Nodes 0..K-1 are components, K..K+P-1 old IDs.
    std::vector<int> cl(K + P);
    for (int k = 0; k < K + P; ++k)
        cl[k] = k;
    auto clFind = [&](int x) {
        while (cl[x] != x)
            x = cl[x] = cl[cl[x]];
        return x;
    };
    for (int k = 0; k < K; ++k) {
        std::sort(compOld[k].begin(), compOld[k].end());
        compOld[k].erase(std::unique(compOld[k].begin(), compOld[k].end()), compOld[k].end());
        for (int id : compOld[k]) {
            auto it = prevIndex.find(id);
            if (it == prevIndex.end())
                continue;
            int a = clFind(k), b = clFind(K + it->second);
            if (a != b)
                cl[std::max(a, b)] = std::min(a, b);
        }
    }
    std::vector<std::vector<int>> clComps(K + P), clOld(K + P);
    for (int k = 0; k < K; ++k)
        clComps[clFind(k)].push_back(k);
    for (int q = 0; q < P; ++q)
        clOld[clFind(K + q)].push_back(q);

    std::vector<int> newId(K, -1);
    for (int c = 0; c < K + P; ++c) {
        const std::vector<int> &N = clComps[c], &O = clOld[c];
        if (N.empty())
            continue; // destroyed old IDs are reported below
        if (O.empty()) {
            for (int k : N) {
                newId[k] = mNextId++;
                mEvents.push_back({ComponentEvent::Type::Created, newId[k], {}, {}, {}});
            }
            continue;
        }
        // The largest old component survives a merge (ties: lowest ID, as O is
        // in ID order) ...
        int survivor = O[0];
        for (int q : O)
            if (mComponents[q].mass.area > mComponents[survivor].mass.area)
                survivor = q;
        const int sid    = mComponents[survivor].id;
        MassProps parent = mComponents[survivor].mass;
        if (O.size() > 1) {
            ComponentEvent ev{ComponentEvent::Type::Merged, sid, parent, {}, {}};
            std::vector<MassProps> all;
            for (int q : O) {
                all.push_back(mComponents[q].mass);
                if (q == survivor)
                    continue;
                ev.others.push_back(mComponents[q].id);
                ev.othersBefore.push_back(mComponents[q].mass);
            }
            mEvents.push_back(std::move(ev));
            parent = Combine(all.data(), (int)all.size());
        }
        // ... and the largest new piece keeps its ID.
        int largest = N[0];
        for (int k : N)
            if (p.compProps[k].area > p.compProps[largest].area)
                largest = k;
        newId[largest] = sid;
        if (N.size() > 1) {
            ComponentEvent ev{ComponentEvent::Type::Split, sid, parent, {}, {}};
            for (int k : N)
                if (k != largest) {
                    newId[k] = mNextId++;
                    ev.others.push_back(newId[k]);
                }
            mEvents.push_back(std::move(ev));
        } else if (O.size() == 1 && (!SameProps(p.compProps[largest], parent) ||
                                     p.compLoops[largest] != mComponents[survivor].loops)) {
            mEvents.push_back({ComponentEvent::Type::Changed, sid, parent, {}, {}});
        }
    }
    for (int c = 0; c < K + P; ++c)
        if (clComps[c].empty())
            for (int q : clOld[c])
                mEvents.push_back({ComponentEvent::Type::Destroyed, mComponents[q].id, mComponents[q].mass, {}, {}});
    return newId;
}

// 7. The new state: components, shell cell labels, and regions.
void ComponentTracker::Commit(const VoroMesh2D &mesh, const std::vector<int> &shell, const Partition &p,
                              const std::vector<int> &newId)
{
    const int K = p.K;
    mComponents.resize(K);
    for (int k = 0; k < K; ++k)
        mComponents[k] = {newId[k], p.compProps[k], p.compLoops[k]};
    std::sort(mComponents.begin(), mComponents.end(), [](const Component &a, const Component &b) { return a.id < b.id; });

    std::fill(mCellLabel.begin(), mCellLabel.end(), -1);
    for (int i : shell)
        mCellLabel[i] = newId[p.CompOf(i)];

    mRegions.assign(K, Region{});
    for (int k = 0; k < K; ++k) {
        mRegions[k].id = newId[k];
        mRegions[k].lo = {FLT_MAX, FLT_MAX};
        mRegions[k].hi = {-FLT_MAX, -FLT_MAX};
    }
    for (size_t e = 0; e < mesh.edges.size(); ++e) {
        Region &r = mRegions[p.CompOf(mesh.edgeCell[e])];
        Vec2    a = mesh.vertices[mesh.edges[e][0]], b = mesh.vertices[mesh.edges[e][1]];
        r.edges.push_back({a, b});
        r.lo = {std::min({r.lo.x, a.x, b.x}), std::min({r.lo.y, a.y, b.y})};
        r.hi = {std::max({r.hi.x, a.x, b.x}), std::max({r.hi.y, a.y, b.y})};
    }
}

// 8. Surface points: their owner's label, or the region around a non-shell owner.
void ComponentTracker::LabelPoints(const VoroMesh2D &mesh, const std::vector<Vec2> &points)
{
    mPointLabel.assign(points.size(), -1);
    for (size_t t = 0; t < points.size(); ++t) {
        if (!(points[t].x >= 0.0f))
            continue;
        int owner = t < mesh.pointOwner.size() ? mesh.pointOwner[t] : -1;
        int lab   = owner < 0 ? -1 : mCellLabel[owner] >= 0 ? mCellLabel[owner] : Locate(mesh.generators[owner]);
        mPointLabel[t] = lab;
        mOrphanPoints += lab < 0;
    }
}

} // namespace voromesh
