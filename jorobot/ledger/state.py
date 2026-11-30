"""Run the idle nodes in order.

Nodes are functions ``(state, context) -> state``. When langgraph is
installed (``pip install -e '.[ledger]'``, MIT) they run as a ``StateGraph``.
Otherwise ``_run_linear`` calls them in ``order``. Both paths must keep the
same trace: the node names, in the order given. The graph has no branches;
accept/reject happens inside ``node_commit``, not as an edge.

LangGraph only receives the ledger dict. ``context`` (config, endpoint,
candidates, numpy vectors) is closed over by the wrapper and must not be
stored on the ledger.

Do not annotate the inner wrapper ``_node``. Under
``from __future__ import annotations`` a stringified ``LedgerState`` hint
makes langgraph degrade the node input schema to ``{}``, the state dict is
dropped, and the next node raises ``KeyError``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from .schema import LedgerState

try:  # optional dependency
    from langgraph.graph import END, StateGraph

    HAVE_LANGGRAPH = True
except ImportError:  # pragma: no cover - exercised only without langgraph
    HAVE_LANGGRAPH = False


NodeFn = Callable[[LedgerState, dict[str, Any]], LedgerState]


class PipelineResult:
    """The ledger after the last node, plus the node names that ran.

    ``trace`` is the requested order. It is not a log of conditional edges;
    this runner does not have any.
    """

    def __init__(self, state: LedgerState, trace: list[str]):
        self.state = state
        self.trace = trace  # node names in execution order


def run_pipeline(
    state: LedgerState,
    nodes: dict[str, NodeFn],
    order: list[str],
    context: dict[str, Any],
) -> PipelineResult:
    """Execute ``nodes`` in ``order``, threading ``state`` and closing over ``context``.

    ``context`` is not serialized. Put only JSON-safe data on ``state``.
    """
    if HAVE_LANGGRAPH:
        return _run_langgraph(state, nodes, order, context)
    return _run_linear(state, nodes, order, context)


def _run_linear(
    state: LedgerState,
    nodes: dict[str, NodeFn],
    order: list[str],
    context: dict[str, Any],
) -> PipelineResult:
    trace: list[str] = []
    for name in order:
        state = nodes[name](state, context)
        trace.append(name)
    return PipelineResult(state, trace)


def _run_langgraph(
    state: LedgerState,
    nodes: dict[str, NodeFn],
    order: list[str],
    context: dict[str, Any],
) -> PipelineResult:
    # LangGraph nodes receive (state) only; context is closed over.
    # NOTE: the inner wrapper must stay UNANNOTATED — langgraph inspects node
    # type hints, and under `from __future__ import annotations` a stringified
    # TypedDict hint silently degrades the node's input schema to {}.
    def wrap(fn: NodeFn):  # type: ignore[no-untyped-def]
        def _node(st):  # type: ignore[no-untyped-def]
            return fn(st, context)

        return _node

    graph: Any = StateGraph(dict)  # type: ignore[call-arg]
    for name in order:
        graph.add_node(name, wrap(nodes[name]))
    for a, b in zip(order, order[1:]):
        graph.add_edge(a, b)
    graph.set_entry_point(order[0])
    graph.add_edge(order[-1], END)
    compiled = graph.compile()
    result = compiled.invoke(dict(state))
    return PipelineResult(result, list(order))  # type: ignore[arg-type]
