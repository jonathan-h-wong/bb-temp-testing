#include "script.h"

#include <algorithm>
#include <cmath>

namespace demo {

const std::vector<Drag> &ScriptedDrags()
{
    static const std::vector<Drag> drags = {
        {"bite the right lobe", {640, 120}, {830, 230}, 48, false},
        {"punch a hole (one component, two loops)", {512, 560}, {512, 560}, 70, false},
        {"add a bump on the left", {120, 300}, {80, 440}, 40, true},
        {"cut off the tip (chip: newly exposed cells)", {300, 740}, {724, 740}, 20, false},
        {"cut top to bottom (split)", {512, 60}, {512, 730}, 24, false},
        {"bridge the halves (merge)", {380, 420}, {644, 420}, 36, true},
        {"remove the chip (destroy)", {512, 830}, {512, 830}, 80, false},
    };
    return drags;
}

std::vector<Vec2> StampCentres(const Drag &d)
{
    float len = std::hypot(d.to.x - d.from.x, d.to.y - d.from.y);
    if (len == 0.0f)
        return {d.from};
    int               n = std::max(1, int(std::ceil(len / (0.25f * d.r))));
    std::vector<Vec2> centres;
    for (int k = 0; k <= n; ++k) {
        float t = float(k) / n;
        centres.push_back({d.from.x + t * (d.to.x - d.from.x), d.from.y + t * (d.to.y - d.from.y)});
    }
    return centres;
}

} // namespace demo
