from __future__ import annotations

from langgraph.graph import END, StateGraph

from agents.nodes import AnswerGenerator, QueryAnalyzer, RetrievalPlanner, Retriever, Verifier
from agents.state import AgentState


def create_agent_graph(
    query_analyzer: QueryAnalyzer,
    retrieval_planner: RetrievalPlanner,
    retriever: Retriever,
    answer_generator: AnswerGenerator,
    verifier: Verifier,
):
    workflow = StateGraph(AgentState)

    workflow.add_node("analyze_query", query_analyzer)
    workflow.add_node("plan_retrieval", retrieval_planner)
    workflow.add_node("retrieve", retriever)
    workflow.add_node("generate_answer", answer_generator)
    workflow.add_node("verify", verifier)

    workflow.add_edge("analyze_query", "plan_retrieval")
    workflow.add_edge("plan_retrieval", "retrieve")
    workflow.add_edge("retrieve", "generate_answer")
    workflow.add_conditional_edges(
        "generate_answer",
        _should_verify,
        {"verify": "verify", "end": END},
    )
    workflow.add_conditional_edges(
        "verify",
        _should_retrieve_more,
        {"retrieve": "retrieve", "end": END},
    )

    workflow.set_entry_point("analyze_query")
    return workflow.compile()


def _should_verify(state: AgentState) -> str:
    if state.get("retrieved_docs"):
        return "verify"
    return "end"


def _should_retrieve_more(state: AgentState) -> str:
    if state.get("needs_more_context"):
        return "retrieve"
    return "end"
