"""Run the production loop scheduler and prefill stream indices on the CPU.

Run from a C++17 compiler prompt with:
    python tests/prefill/loop_schedule_test.py --cxx cl
    python tests/prefill/loop_schedule_test.py --cxx c++
"""

import argparse
from pathlib import Path
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]


def statements(source, pattern):
    matches = set(re.findall(pattern, source))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one prefill statement matching {pattern!r}, found {matches}")
    return matches.pop()


def translation_unit():
    adapter = (ROOT / "src/kernels/cuda/loop_adapter.cu").read_text(encoding="utf-8")
    start = adapter.index("int64_t loop_extra_gdn_slots(")
    end = adapter.index("static void check_loop_blas(", start)
    # Compile the actual host-only scheduler without linking adapter uploads or CUDA kernels.
    schedule = adapter[start:end]
    prefill = (ROOT / "src/prefill/prefill.cpp").read_text(encoding="utf-8")
    prefill = prefill[prefill.index("bool Prefill::run_impl("):prefill.index("bool Prefill::run_layer_major(")]
    # The first and terminal offsets share the same assignment shape.
    start_lines = re.findall(r"(?m)^\s*(seq_start\[.+?\] = seq\.size\(\);)", prefill)
    peer_lines = re.findall(r"if \(ps_on\) (m\.pp->pseq_start\[.+?\] = m\.pp->pseq\.size\(\);)", prefill)
    if len(start_lines) != 2 or len(peer_lines) != 2:
        raise RuntimeError("Expected initial and terminal offsets for both expert streams")
    read_start = statements(prefill, r"(?m)^\s*(size_t k = seq_start\[.+?\];)")
    read_stop = statements(prefill, r"(?m)^\s*(const size_t kend = seq_start\[.+?\];)")
    peer_write = statements(prefill, r"(m\.pp->ps_flag\[.+?\] = 1;)")
    peer_read = statements(prefill, r"(m\.pp->ps_flag\[[^\n]+?\])\) \{ +// peer-streamed")
    template = r"""
#include "strata/kernels/loop_adapter.hpp"

#include <algorithm>
#include <cassert>
#include <iostream>
#include <set>
#include <utility>
#include <vector>

namespace strata::kernels {
LoopAdapter g_pub;
@SCHEDULE@
}
using namespace strata::kernels;

using Sequence = std::vector<std::pair<int64_t, int>>;
void check_streams(const std::vector<LoopStep>& loop_plan) {
    constexpr int n_expert = 2;
    struct Peer { Sequence pseq; std::vector<size_t> pseq_start; std::vector<char> ps_flag; } peer;
    struct Geometry { int n_expert; } geometry{n_expert};
    struct { Geometry* g; Peer* pp; } m{&geometry, &peer};
    Sequence seq;
    std::vector<size_t> seq_start(loop_plan.size() + 1);
    peer.pseq_start.resize(loop_plan.size() + 1);
    peer.ps_flag.resize(loop_plan.size() * n_expert);
    for (size_t si = 0; si < loop_plan.size(); ++si) {
        const auto& [l, pass] = std::pair{loop_plan[si].layer, loop_plan[si].pass};
        @START@
        @PEER_START@
        seq.emplace_back(l, pass);
        peer.pseq.emplace_back(l, pass);
        const int e = pass % n_expert;
        @PEER_WRITE@
    }
    @END@
    @PEER_END@
    for (size_t sidx = 0; sidx < loop_plan.size(); ++sidx) {
        const auto& step = loop_plan[sidx];
        [[maybe_unused]] const int64_t l = step.layer;
        const auto key = std::pair{l, step.pass};
        @READ_START@
        @READ_STOP@
        assert(kend == k + 1 && seq.at(k) == key);
        const size_t p = peer.pseq_start.at(sidx);
        assert(peer.pseq_start.at(sidx + 1) == p + 1 && peer.pseq.at(p) == key);
        for (int e = 0; e < n_expert; ++e)
            assert(bool(@PEER_READ@) == (e == step.pass % n_expert));
    }
}

using Slots = std::set<std::pair<bool, int64_t>>;
void check_step(const LoopStep& step, int64_t layer, int pass, Slots& slots) {
    assert(step.layer == layer && step.pass == pass);
    const bool qsa = layer % 4 == 3;
    assert((step.gdn_slot == -1) == qsa && (step.qsa_slot != -1) == qsa);
    assert(slots.emplace(qsa, qsa ? step.qsa_slot : step.gdn_slot).second);
}

int main() {
    g_pub.is_loaded = true;
    for (int passes : {1, 2}) {
        g_pub.num_passes = passes;
        const auto steps = build_loop_schedule(48, 4, 0, 48);
        assert(steps.size() == (passes == 1 ? 48 : 64));
        Slots slots;
        for (size_t i = 0; i < steps.size(); ++i) {
            const bool recurrent = passes == 2 && i >= 32 && i < 48;
            const int64_t layer = passes == 2 && i >= 32 ? int64_t(i) - 16 : int64_t(i);
            check_step(steps[i], layer, recurrent ? 1 : 0, slots);
        }
        check_streams(steps);
        if (passes == 1) {
            assert(!loop_split_cyclic({0, 24}));
            const auto upper_stage = build_loop_schedule(48, 4, 24, 48);
            assert(upper_stage.size() == 24);
            Slots upper_slots;
            for (size_t i = 0; i < upper_stage.size(); ++i)
                check_step(upper_stage[i], int64_t(i) + 24, 0, upper_slots);
            check_streams(upper_stage);
        }
    }
    const std::vector<int64_t> split{0, 24};
    assert(loop_split_cyclic(split));
    const auto visits = build_loop_itinerary(48, 4, split);
    assert(visits.size() == 4 && visits.front().embed && visits.back().head);
    assert(visits[2].mprev_in == 1);
    const auto full = build_loop_schedule(48, 4, 0, 48);
    Slots owners[2];
    size_t i = 0;
    for (size_t v = 0; v < visits.size(); ++v) {
        const auto& visit = visits[v];
        assert(visit.owner == int(v % 2) && visit.owner_first == (v < 2));
        assert(visit.owner_last == (v >= 2));
        for (const auto& step : visit.steps) {
            const auto& expected = full.at(i++);
            assert(visit.owner == (step.layer >= 24 ? 1 : 0));
            check_step(step, expected.layer, expected.pass, owners[visit.owner]);
        }
        check_streams(visit.steps);
    }
    assert(i == 64);
    std::cout << "T1 48 visits, T2 64 visits, split 4 visits: OK\n";
}
"""
    replacements = {
        "SCHEDULE": schedule,
        "START": start_lines[0],
        "END": start_lines[1],
        "PEER_START": peer_lines[0],
        "PEER_END": peer_lines[1],
        "READ_START": read_start,
        "READ_STOP": read_stop,
        "PEER_WRITE": peer_write,
        "PEER_READ": peer_read,
    }
    return re.sub(r"@([A-Z_]+)@", lambda match: replacements[match[1]], template)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="c++", help="C++17 compiler executable")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        source = temp / "loop_schedule_test.cpp"
        binary = temp / "loop_schedule_test.exe"
        source.write_text(translation_unit(), encoding="utf-8")
        include = ROOT / "include"
        if Path(args.cxx).stem.lower() in {"cl", "clang-cl"}:
            flags = ["/nologo", "/std:c++17", "/EHsc", f"/I{include}", f"/Fe{binary}"]
        else:
            flags = ["-std=c++17", "-I", str(include), "-o", str(binary)]
        subprocess.run([args.cxx, *flags, str(source)], cwd=temp, check=True)
        subprocess.run([str(binary)], cwd=temp, check=True)


if __name__ == "__main__":
    main()
