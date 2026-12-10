#pragma once

// ---------------------------------------------------------------------------
// script.h – the scripted edit sequence of the demo's --shot mode and the
// tests: a split, a chip, a merge and a removal, among others. Each drag
// exercises part of the pipeline.
// ---------------------------------------------------------------------------
#include "editor.h"

#include <vector>

namespace demo {

/// A brush drag from `from` to `to` (a single stamp if they are equal).
struct Drag
{
    const char *what;
    Vec2        from, to;
    float       r;
    bool        add;
};

/// The scripted drags, in order.
const std::vector<Drag> &ScriptedDrags();

/// Where a drag stamps: every quarter brush radius from `from` to `to`, both
/// ends included, as the interactive brush does.
std::vector<Vec2> StampCentres(const Drag &d);

} // namespace demo
