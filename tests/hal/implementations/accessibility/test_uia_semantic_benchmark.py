"""Benchmark tests for the progressive ratio sieve in fuzzy_match_nodes().

The three-pass sieve (real_quick_ratio → quick_ratio → ratio) short-circuits
expensive full-ratio computation when the cheap upper bounds already fall below
the cutoff. These tests count the comparisons of each kind, since the time that they
take says as much about the load of the machine.
"""

import sys
import time
from pathlib import Path

import pytest

# Add src to path for direct import
src_path = Path(__file__).parent.parent.parent.parent.parent / "src"
sys.path.insert(0, str(src_path))

from collections import Counter
from difflib import SequenceMatcher

from qontinui_schemas.accessibility import (
    AccessibilityBackend,
    AccessibilityBounds,
    AccessibilityNode,
    AccessibilityRole,
    AccessibilitySnapshot,
)

from qontinui.hal.implementations.accessibility import uia_semantic
from qontinui.hal.implementations.accessibility.uia_semantic import (
    SemanticSearchCache,
    _extract_name_keywords,
    _flatten_nodes,
    _sieve_ratio,
    fuzzy_match_nodes,
)

# ---------------------------------------------------------------------------
# Helpers shared with test_uia_semantic.py
# ---------------------------------------------------------------------------


def _make_node(
    ref: str = "@e1",
    role: AccessibilityRole = AccessibilityRole.BUTTON,
    name: str | None = None,
    value: str | None = None,
    automation_id: str | None = None,
    is_interactive: bool = True,
    children: list[AccessibilityNode] | None = None,
    bounds: AccessibilityBounds | None = None,
) -> AccessibilityNode:
    """Helper to build an AccessibilityNode for testing."""
    return AccessibilityNode(
        ref=ref,
        role=role,
        name=name,
        value=value,
        automation_id=automation_id,
        is_interactive=is_interactive,
        children=children or [],
        bounds=bounds,
    )


def _make_snapshot(nodes: list[AccessibilityNode]) -> AccessibilitySnapshot:
    """Wrap a list of nodes under a root and return a snapshot."""
    root = _make_node(
        ref="@root",
        role=AccessibilityRole.APPLICATION,
        name="Test App",
        is_interactive=False,
        children=nodes,
    )
    return AccessibilitySnapshot(
        root=root,
        timestamp=time.time(),
        backend=AccessibilityBackend.UIA,
        total_nodes=1 + len(nodes),
        interactive_nodes=sum(1 for n in nodes if n.is_interactive),
    )


# ---------------------------------------------------------------------------
# Snapshot fixture
# ---------------------------------------------------------------------------


def _make_large_snapshot(num_nodes: int = 300) -> AccessibilitySnapshot:
    """Create a snapshot with many varied nodes to stress the sieve."""
    common_names = [
        "Save",
        "Cancel",
        "OK",
        "Submit",
        "Close",
        "Open",
        "New",
        "Delete",
        "Edit",
        "Copy",
        "Paste",
        "Cut",
        "Undo",
        "Redo",
        "Help",
        "About",
        "Settings",
        "Preferences",
        "File",
        "View",
    ]
    long_names = [
        "Save Document As PDF",
        "Open Recent File",
        "Export To Spreadsheet",
        "Import Configuration File",
        "Print Preview Document",
        "Close Without Saving",
        "Find And Replace Text",
        "Format Selected Paragraph",
        "Insert Table From File",
        "Navigate To Home Screen",
        "Zoom In To Fit Window",
        "Show All Hidden Items",
        "Collapse All Tree Nodes",
        "Expand Selected Subtree",
        "Reset To Default Values",
    ]
    roles_cycle = [
        AccessibilityRole.BUTTON,
        AccessibilityRole.TEXTBOX,
        AccessibilityRole.LINK,
        AccessibilityRole.MENUITEM,
        AccessibilityRole.CHECKBOX,
    ]

    nodes: list[AccessibilityNode] = []
    for i in range(num_nodes):
        style = i % 4
        if style == 0:
            name = common_names[i % len(common_names)]
        elif style == 1:
            noun = ["Button", "Item", "Entry", "Option", "Field"][i % 5]
            name = f"{noun} {i // 4 + 1}"
        elif style == 2:
            name = long_names[i % len(long_names)]
        else:
            base = common_names[i % len(common_names)]
            name = f"{base} {i}"

        role = roles_cycle[i % len(roles_cycle)]
        ref = f"@e{i + 1}"
        nodes.append(_make_node(ref=ref, role=role, name=name))

    return _make_snapshot(nodes)


# ---------------------------------------------------------------------------
# Benchmark test class
# ---------------------------------------------------------------------------


Compared = Counter[str]


@pytest.fixture
def compared(monkeypatch: pytest.MonkeyPatch) -> Compared:
    """How often each comparison of two strings was made, by its name."""
    made: Compared = Counter()

    class CountingMatcher(SequenceMatcher):
        def real_quick_ratio(self) -> float:
            made["real_quick_ratio"] += 1
            return super().real_quick_ratio()

        def quick_ratio(self) -> float:
            made["quick_ratio"] += 1
            return super().quick_ratio()

        def ratio(self) -> float:
            made["ratio"] += 1
            return super().ratio()

    monkeypatch.setattr(uia_semantic, "SequenceMatcher", CountingMatcher)
    return made


class TestFuzzyMatchPerformance:
    """What the progressive ratio sieve saves in fuzzy_match_nodes."""

    def test_progressive_sieve_computes_few_full_ratios(self, compared: Compared):
        """The sieve computes the expensive ratio() for under 10% of the pairs.

        With min_score=0.6, approximately 94%+ of pairs are pruned by the cheap
        passes (real_quick_ratio, then quick_ratio, which is dearer than the first).
        What it lets through has the score that ratio() alone gives.
        """
        snapshot = _make_large_snapshot(300)
        interactive_nodes = _flatten_nodes(snapshot.root, interactive_only=True)
        node_names = [(n.name or "").lower() for n in interactive_nodes if n.name]

        queries = [
            "Save Document button",
            "the search text field",
            "Cancel dialog",
            "preferences settings menu",
            "copy clipboard",
        ]
        min_score = 0.6
        pairs = [
            (text, name)
            for q in queries
            for text in [*_extract_name_keywords(q), q.lower()]
            for name in node_names
        ]

        scores = [_sieve_ratio(text, name, min_score) for text, name in pairs]

        assert compared["real_quick_ratio"] == len(pairs)
        assert compared["quick_ratio"] < 0.75 * len(pairs)
        assert compared["ratio"] < 0.1 * len(pairs)
        for (text, name), score in zip(pairs, scores, strict=True):
            full = SequenceMatcher(None, text, name).ratio()
            assert score == full or (score == 0.0 and full < min_score)

    def test_a_repeated_query_compares_nothing_again(self, compared: Compared):
        """The cache has the ratio of every pair, those of pruned ones too."""
        snapshot = _make_large_snapshot(300)
        cache = SemanticSearchCache()

        queries = [
            "Save button",
            "Save Document",
            "Save Changes",
            "Save File",
            "Save As",
        ]

        def search() -> list[list[tuple[str, float]]]:
            return [
                [
                    (match.node.ref, match.score)
                    for match in fuzzy_match_nodes(
                        q, snapshot, min_score=0.3, cache=cache
                    )
                ]
                for q in queries
            ]

        cold = search()
        assert compared["real_quick_ratio"] > 0
        compared.clear()
        warm = search()

        assert not compared
        assert warm == cold

    def test_sieve_prunes_high_fraction_of_pairs(self):
        """With min_score=0.6 on 300 varied nodes, the sieve prunes >= 90% of pairs.

        This validates that the speedup is structural — most node names are
        dissimilar enough to the query keywords that real_quick_ratio() or
        quick_ratio() eliminates them before the expensive full ratio() runs.
        """
        snapshot = _make_large_snapshot(300)
        interactive_nodes = _flatten_nodes(snapshot.root, interactive_only=True)
        node_names = [(n.name or "").lower() for n in interactive_nodes if n.name]

        queries = [
            "Save Document button",
            "the search text field",
            "Cancel dialog",
            "preferences settings menu",
            "copy clipboard",
        ]
        min_score = 0.6
        kws_list = [_extract_name_keywords(q) for q in queries]

        pruned = 0
        total = 0
        for kws, q in zip(kws_list, queries, strict=False):
            q_lower = q.lower()
            for name in node_names:
                for kw in kws:
                    total += 1
                    sm = SequenceMatcher(None, kw, name)
                    if (
                        sm.real_quick_ratio() < min_score
                        or sm.quick_ratio() < min_score
                    ):
                        pruned += 1
                total += 1
                sm = SequenceMatcher(None, q_lower, name)
                if sm.real_quick_ratio() < min_score or sm.quick_ratio() < min_score:
                    pruned += 1

        prune_pct = 100.0 * pruned / total
        print(
            f"\nSieve prune rate (min_score={min_score}): {pruned}/{total} = {prune_pct:.1f}%"
        )

        assert prune_pct >= 90.0, (
            f"Expected sieve to prune >= 90% of pairs at min_score={min_score}, "
            f"got {prune_pct:.1f}% ({pruned}/{total})"
        )

    def test_a_query_without_a_match_computes_few_full_ratios(
        self, compared: Compared, monkeypatch: pytest.MonkeyPatch
    ):
        """On a 300-node tree with no strong matches, a call walks the tree twice and
        rules out nearly every pair without its full ratio.
        """
        snapshot = _make_large_snapshot(300)
        visited: list[str] = []
        flatten = uia_semantic._flatten_nodes

        def visit(node: AccessibilityNode, interactive_only: bool = True):
            visited.append(node.ref)
            return flatten(node, interactive_only)

        monkeypatch.setattr(uia_semantic, "_flatten_nodes", visit)

        # A query with no matches in our node tree
        fuzzy_match_nodes("xyzzy quantum frobnitz", snapshot, min_score=0.5)

        # For the interactive nodes, and for the labels next to them
        assert len(visited) == 2 * snapshot.total_nodes
        # 3 keywords and the query, with the name and the name with its role. All of
        # them are lower case, which leaves 3 of the 4 matching modes
        assert 0 < compared["real_quick_ratio"] <= 300 * 4 * 2 * 3
        assert compared["ratio"] < 0.02 * compared["real_quick_ratio"]
