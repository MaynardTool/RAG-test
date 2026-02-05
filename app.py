from __future__ import annotations

import json
import logging
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import streamlit as st
from dotenv import load_dotenv

from agents.graph import create_agent_graph
from agents.nodes import AnswerGenerator, NodeConfig, QueryAnalyzer, RetrievalPlanner, Retriever, Verifier
from agents.state import AgentState
from utils.config_manager import ConfigManager
from utils.conversation_manager import ConversationManager
from utils.prompt_builder import PromptBuilder
from utils.database_manager import DatabaseManager
from utils.document_processor import DocumentProcessor
from utils.llm_provider import LLMConfig, get_env_key
from utils.paths import AppPaths
from utils.vector_store_manager import VectorStoreManager

load_dotenv()

ROOT = Path(__file__).parent
CONFIG = ConfigManager(ROOT / "config" / "config.yaml", ROOT / "config" / "prompt_config.yaml")
APP_CONFIG = CONFIG.load_config()
PROMPTS = CONFIG.load_prompt_config()
PROMPT_BUILDER = PromptBuilder(PROMPTS)
PATHS = AppPaths.from_config(ROOT, APP_CONFIG)

logging.basicConfig(
    level=getattr(logging, APP_CONFIG["logging"]["level"], logging.INFO),
    filename=APP_CONFIG["logging"]["file"],
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def get_db() -> DatabaseManager:
    return DatabaseManager(PATHS.db_path)


@st.cache_resource(show_spinner=False)
def get_vector_store() -> VectorStoreManager:
    return VectorStoreManager(str(PATHS.vector_db))


def init_session_state() -> None:
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("selected_notebook", None)
    st.session_state.setdefault("llm_provider", "openai")
    st.session_state.setdefault("llm_model", APP_CONFIG["llm_providers"]["openai"]["models"][0])
    st.session_state.setdefault("temperature", 0.2)
    st.session_state.setdefault("max_tokens", 1024)
    st.session_state.setdefault("last_run_id", None)
    st.session_state.setdefault("stream_responses", True)
    st.session_state.setdefault("embedding_provider", "openai")
    st.session_state.setdefault("embedding_model", APP_CONFIG["llm_providers"]["openai"]["embedding_model"])


def sidebar_notebook_manager(db: DatabaseManager) -> None:
    st.sidebar.header("📚 NOTEBOOK MANAGEMENT")
    new_name = st.sidebar.text_input("Notebook Name", key="notebook_name")
    if st.sidebar.button("Create Notebook"):
        if not new_name or len(new_name.strip()) < 3:
            st.sidebar.error("Notebook name must be at least 3 characters.")
        else:
            try:
                notebook = db.create_notebook(new_name.strip())
                (PATHS.uploads / notebook.name).mkdir(parents=True, exist_ok=True)
                st.sidebar.success(f"Created notebook '{notebook.name}'")
            except Exception as exc:
                st.sidebar.error(f"Failed to create notebook: {exc}")

    notebooks = db.list_notebooks()
    options = {n.name: n.id for n in notebooks}
    notebook_names = list(options.keys())
    selected_name = st.sidebar.selectbox("Select Notebook", notebook_names if notebook_names else [""])
    if selected_name in options:
        st.session_state.selected_notebook = options[selected_name]

    if st.sidebar.button("Delete Selected Notebook"):
        notebook_id = st.session_state.selected_notebook
        if not notebook_id:
            st.sidebar.warning("Select a notebook first.")
        else:
            notebook = next((n for n in notebooks if n.id == notebook_id), None)
            if notebook:
                try:
                    db.delete_notebook(notebook_id)
                    collection = f"notebook_{notebook_id}"
                    get_vector_store().delete_collection(collection)
                    shutil.rmtree(PATHS.uploads / notebook.name, ignore_errors=True)
                    st.sidebar.success("Notebook deleted.")
                    st.session_state.selected_notebook = None
                except Exception as exc:
                    st.sidebar.error(f"Failed to delete: {exc}")


def sidebar_llm_config() -> None:
    st.sidebar.header("🔧 LLM CONFIGURATION")
    provider = st.sidebar.selectbox(
        "LLM Provider",
        list(APP_CONFIG["llm_providers"].keys()),
        index=list(APP_CONFIG["llm_providers"].keys()).index(st.session_state.llm_provider),
    )
    models = APP_CONFIG["llm_providers"][provider]["models"]
    model = st.sidebar.selectbox("LLM Model", models)
    temperature = st.sidebar.slider("Temperature", 0.0, 1.0, st.session_state.temperature, 0.05)
    max_tokens = st.sidebar.slider("Max Tokens", 128, 4096, st.session_state.max_tokens, 64)
    stream = st.sidebar.checkbox("Stream Responses", value=True)

    st.sidebar.subheader("Embeddings")
    embed_provider_options = [
        key
        for key, cfg in APP_CONFIG["llm_providers"].items()
        if cfg.get("embedding_model")
    ]
    embed_provider = st.sidebar.selectbox(
        "Embedding Provider",
        embed_provider_options,
        index=embed_provider_options.index(st.session_state.embedding_provider)
        if st.session_state.embedding_provider in embed_provider_options
        else 0,
    )
    embed_model_default = APP_CONFIG["llm_providers"][embed_provider]["embedding_model"]
    embed_model = st.sidebar.selectbox("Embedding Model", [embed_model_default])

    st.session_state.llm_provider = provider
    st.session_state.llm_model = model
    st.session_state.temperature = temperature
    st.session_state.max_tokens = max_tokens
    st.session_state.stream_responses = stream
    st.session_state.embedding_provider = embed_provider
    st.session_state.embedding_model = embed_model

    st.sidebar.expander("Usage Guide", expanded=False).markdown(
        """
        - Upload files or add URLs in the Documents tab.
        - Click **Process Files** to embed and index.
        - Ask questions in the Chat tab.
        - Use Analytics to inspect agent runs and provide feedback.
        """
    )


def build_llm_config() -> LLMConfig:
    provider = st.session_state.llm_provider
    provider_cfg = APP_CONFIG["llm_providers"][provider]
    api_key = get_env_key(provider)
    return LLMConfig(
        provider=provider,
        model=st.session_state.llm_model,
        api_key=api_key,
        base_url=provider_cfg.get("base_url"),
        embedding_model=provider_cfg.get("embedding_model"),
    )


def build_embedding_config() -> LLMConfig:
    provider = st.session_state.embedding_provider
    provider_cfg = APP_CONFIG["llm_providers"][provider]
    api_key = get_env_key(provider)
    return LLMConfig(
        provider=provider,
        model=st.session_state.embedding_model,
        api_key=api_key,
        base_url=provider_cfg.get("base_url"),
        embedding_model=st.session_state.embedding_model,
    )


def require_api_key(provider: str, api_key: str | None) -> bool:
    if provider in {"openai", "openrouter", "cerebras", "gemini"} and not api_key:
        st.error(f"Missing API key for {provider}. Check your .env file.")
        return False
    return True


def documents_tab(db: DatabaseManager, notebook_id: int) -> None:
    st.subheader("📄 Documents")
    notebook = next((n for n in db.list_notebooks() if n.id == notebook_id), None)
    if not notebook:
        st.info("Select or create a notebook first.")
        return

    st.markdown("### File Upload")
    uploads = st.file_uploader("Upload files", type=["pdf", "txt", "md", "docx"], accept_multiple_files=True)
    if uploads:
        dest_dir = PATHS.uploads / notebook.name
        dest_dir.mkdir(parents=True, exist_ok=True)
        for uploaded in uploads:
            file_path = dest_dir / uploaded.name
            with file_path.open("wb") as f:
                f.write(uploaded.getbuffer())
            db.add_document(notebook_id, "file", str(file_path), uploaded.name)
        st.success("Files uploaded and registered. Click Process Files to index.")

    st.markdown("### URL Management")
    url = st.text_input("Add URL")
    if st.button("Add Document"):
        if not url:
            st.warning("Provide a URL.")
        else:
            db.add_document(notebook_id, "url", url, url)
            st.success("URL added. Click Process Files to index.")

    documents = db.list_documents(notebook_id)
    if documents:
        st.markdown("### Existing Documents Metadata")
        for doc in documents:
            cols = st.columns([4, 2, 2, 2, 1])
            cols[0].markdown(f"**{doc.title}**\n\n{doc.source_path}")
            if doc.source_type == "file" and Path(doc.source_path).exists():
                size_kb = Path(doc.source_path).stat().st_size / 1024
                modified = datetime.fromtimestamp(Path(doc.source_path).stat().st_mtime).isoformat()
                cols[1].write(f"Size: {size_kb:.1f} KB")
                cols[2].write(f"Modified: {modified}")
            else:
                cols[1].write("Size: N/A")
                cols[2].write("Modified: N/A")
            cols[3].write(f"Chunks: {doc.chunk_count} | {'Processed' if doc.processed else 'Pending'}")
            if cols[4].button("Delete", key=f"del_doc_{doc.id}"):
                if doc.source_type == "file":
                    try:
                        Path(doc.source_path).unlink(missing_ok=True)
                    except Exception:
                        pass
                db.delete_document(doc.id)
                st.rerun()

    cols = st.columns([1, 1])
    if cols[0].button("Process Files"):
        process_documents(db, notebook_id)
    if cols[1].button("Reset Notebook Index"):
        try:
            get_vector_store().delete_collection(f"notebook_{notebook_id}")
        except Exception:
            pass
        db.reset_documents(notebook_id)
        st.success("Notebook index reset. Re-process files to rebuild embeddings.")
        st.rerun()


def process_documents(db: DatabaseManager, notebook_id: int) -> None:
    documents = db.list_documents(notebook_id)
    processor = DocumentProcessor(
        chunk_size=APP_CONFIG["chunking"]["chunk_size"],
        chunk_overlap=APP_CONFIG["chunking"]["chunk_overlap"],
        separators=APP_CONFIG["chunking"]["separators"],
    )
    vector_store = get_vector_store()
    collection_name = f"notebook_{notebook_id}"
    embedding_config = build_embedding_config()
    if not require_api_key(embedding_config.provider, embedding_config.api_key):
        return
    conversation = ConversationManager(embedding_config)
    st.session_state.embedding_provider = embedding_config.provider
    st.session_state.embedding_model = embedding_config.embedding_model

    pending = [doc for doc in documents if not doc.processed]
    if not pending:
        st.info("No new documents to process.")
        return

    progress = st.progress(0)
    total = len(pending)
    for idx, doc in enumerate(pending, start=1):
        try:
            if doc.source_type == "file":
                chunks, meta = processor.process_file(doc.source_path, doc.source_type)
            else:
                chunks, meta = processor.process_url(doc.source_path)
            enriched = []
            embeddings = []
            for chunk in chunks:
                metadata = {
                    "source": meta.get("source", doc.title),
                    "source_type": doc.source_type,
                    "page": chunk.metadata.get("page", "N/A"),
                    "chunk_index": chunk.metadata.get("chunk_index", "0"),
                    "notebook_id": str(notebook_id),
                    "created_at": datetime.utcnow().isoformat(),
                }
                embeddings.append(conversation.embed(chunk.text))
                enriched.append(
                    {
                        "chunk_id": f"{doc.id}-{chunk.metadata.get('chunk_index', '0')}",
                        "text": chunk.text,
                        "metadata": metadata,
                    }
                )
            vector_store.add_documents(collection_name, enriched, embeddings=embeddings)
            if doc.source_type == "url" and meta.get("title"):
                db.update_document_metadata(doc.id, meta["title"], len(enriched))
            else:
                db.update_document_processed(doc.id, len(enriched))
        except Exception as exc:
            logger.exception("Failed to process document %s: %s", doc.source_path, exc)
            st.error(f"Failed to process {doc.title}: {exc}")
        progress.progress(idx / total)
    st.success("Processing complete.")


def chat_tab(db: DatabaseManager, notebook_id: int) -> None:
    st.subheader("💬 Chat")
    if not notebook_id:
        st.info("Select or create a notebook first.")
        return

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Sources"):
                    st.json(message["sources"])

    query = st.chat_input("Ask a question...")
    if query:
        llm_config = build_llm_config()
        if not require_api_key(llm_config.provider, llm_config.api_key):
            return
        conversation = ConversationManager(llm_config)
        embedding_config = build_embedding_config()
        if not require_api_key(embedding_config.provider, embedding_config.api_key):
            return
        embedding_conversation = ConversationManager(embedding_config)
        if st.session_state.embedding_provider and (
            st.session_state.embedding_provider != embedding_config.provider
            or st.session_state.embedding_model != embedding_config.embedding_model
        ):
            st.warning(
                "The current LLM/embedding provider differs from the one used to process documents. "
                "Please re-process the notebook with the selected provider to avoid embedding mismatch."
            )
            return
        node_config = NodeConfig(
            temperature=st.session_state.temperature,
            max_tokens=st.session_state.max_tokens,
            retrieval_top_k=APP_CONFIG["retrieval"]["top_k"],
            similarity_threshold=APP_CONFIG["retrieval"]["similarity_threshold"],
            hybrid_weight=APP_CONFIG["retrieval"]["hybrid_weight"],
            enable_rerank=APP_CONFIG["retrieval"]["enable_rerank"],
            min_citations=APP_CONFIG["agent"]["min_citations"],
        )
        graph = create_agent_graph(
            QueryAnalyzer(PROMPT_BUILDER, conversation, node_config),
            RetrievalPlanner(PROMPT_BUILDER, conversation, node_config),
            Retriever(
                get_vector_store(),
                f"notebook_{notebook_id}",
                node_config,
                node_config.enable_rerank,
                embed_fn=embedding_conversation.embed,
            ),
            AnswerGenerator(PROMPT_BUILDER, conversation, node_config),
            Verifier(PROMPT_BUILDER, conversation, node_config),
        )

        chat_history = "\n".join(
            [f"{m['role']}: {m['content']}" for m in st.session_state.chat_history[-6:]]
        )
        state: AgentState = {
            "query": query,
            "chat_history": chat_history,
            "stream_only": st.session_state.stream_responses,
        }

        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            result_state = graph.invoke(state)
            answer = result_state.get("answer") or "I couldn't find enough information."
            if st.session_state.stream_responses and result_state.get("run_log", {}).get("answer_generator_prompt"):
                prompt = result_state["run_log"]["answer_generator_prompt"]
                answer = st.write_stream(
                    conversation.stream(prompt, st.session_state.temperature, st.session_state.max_tokens)
                )
            else:
                st.markdown(answer)
            sources = result_state.get("sources", [])
            if sources:
                with st.expander("Sources"):
                    st.json(sources)

        st.session_state.chat_history.append({"role": "user", "content": query})
        st.session_state.chat_history.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )

        run_id = db.log_run(
            notebook_id=notebook_id,
            query=query,
            answer=answer,
            sources=sources,
            prompt=result_state.get("run_log", {}).get("answer_generator_prompt", ""),
            analysis=result_state.get("analysis", ""),
        )
        st.session_state.last_run_id = run_id

    cols = st.columns(3)
    if cols[0].button("Clear History"):
        st.session_state.chat_history = []
    if cols[1].button("Export JSON"):
        st.download_button(
            "Download",
            json.dumps(st.session_state.chat_history, indent=2),
            file_name="chat_history.json",
        )
    if cols[2].button("Export Markdown"):
        md = "\n\n".join(
            [f"**{m['role'].title()}**: {m['content']}" for m in st.session_state.chat_history]
        )
        st.download_button("Download", md, file_name="chat_history.md")


def analytics_tab(db: DatabaseManager, notebook_id: int) -> None:
    st.subheader("📊 Analytics")
    if not notebook_id:
        st.info("Select or create a notebook first.")
        return
    runs = db.list_runs(notebook_id)
    if not runs:
        st.info("No runs recorded yet.")
        return

    run_options = {f"Run {r['id']} - {r['created_at']}": r["id"] for r in runs}
    selected_label = st.selectbox("View last run details", list(run_options.keys()))
    run_id = run_options[selected_label]
    run = db.get_run(run_id)

    if run:
        st.markdown("### Run Details")
        st.json(
            {
                "query": run["query"],
                "answer": run["answer"],
                "sources": json.loads(run["sources"]),
                "analysis": run["analysis"],
                "prompt": run["prompt"],
            }
        )

        st.markdown("### Feedback")
        feedback = db.get_feedback(run_id)
        if feedback:
            st.success(f"Rating: {feedback['rating']} | Comment: {feedback['comment']}")
        else:
            cols = st.columns([1, 1, 3])
            rating = None
            if cols[0].button("👍"):
                rating = 1
            if cols[1].button("👎"):
                rating = -1
            comment = cols[2].text_input("Optional comment", key=f"fb_comment_{run_id}")
            if rating is not None:
                db.add_feedback(run_id, rating, comment)
                st.rerun()

    st.markdown("### Notebook Report")
    if st.button("Export Notebook Report"):
        report = build_notebook_report(db, notebook_id)
        st.download_button("Download Report", json.dumps(report, indent=2), file_name="notebook_report.json")


def build_notebook_report(db: DatabaseManager, notebook_id: int) -> Dict:
    docs = db.list_documents(notebook_id)
    runs = db.list_runs(notebook_id)
    return {
        "notebook_id": notebook_id,
        "document_count": len(docs),
        "documents": [doc.__dict__ for doc in docs],
        "embedding_config": {
            "provider": st.session_state.llm_provider,
            "model": st.session_state.llm_model,
            "chunk_size": APP_CONFIG["chunking"]["chunk_size"],
            "chunk_overlap": APP_CONFIG["chunking"]["chunk_overlap"],
        },
        "recent_runs": runs[:10],
    }


def main() -> None:
    st.set_page_config(page_title=APP_CONFIG["app"]["name"], layout="wide")
    st.title(APP_CONFIG["app"]["name"])

    init_session_state()
    db = get_db()

    sidebar_notebook_manager(db)
    sidebar_llm_config()

    tabs = st.tabs(["📄 Documents", "💬 Chat", "📊 Analytics"])
    notebook_id = st.session_state.selected_notebook
    with tabs[0]:
        documents_tab(db, notebook_id)
    with tabs[1]:
        chat_tab(db, notebook_id)
    with tabs[2]:
        analytics_tab(db, notebook_id)


if __name__ == "__main__":
    main()
