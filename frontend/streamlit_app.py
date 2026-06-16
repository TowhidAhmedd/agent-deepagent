"""
AgentForge AI — Streamlit Frontend
Professional chat interface with:
  • API key authentication
  • Agent execution trace viewer
  • Graph RAG entity viewer
  • Knowledge base management
  • Memory inspector
"""

from datetime import datetime
from typing import Optional

import requests
import streamlit as st

# ── page config (must be first) ───────────────────────────────────────────────

st.set_page_config(
    page_title="AgentForge AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── constants ─────────────────────────────────────────────────────────────────

API_BASE = "http://localhost:8000"

AGENT_STEPS = [
    ("🧠 Memory Load",    "memory_load"),
    ("🔍 Intent Analysis","intent_analyzer"),
    ("📋 Planning",       "planner"),
    ("🌐 Research",       "researcher"),
    ("📚 RAG Retrieval",  "rag_agent"),
    ("⚙️ Task Execution", "task_executor"),
    ("✅ Verification",   "verifier"),
    ("💾 Memory Save",    "memory_save"),
]

# ── CSS ───────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
.agent-header {
    background: linear-gradient(135deg,#6C63FF 0%,#FF6584 100%);
    padding:1.5rem 2rem; border-radius:12px;
    margin-bottom:1.5rem; text-align:center;
}
.agent-header h1 { color:white; margin:0; font-size:2rem; }
.agent-header p  { color:rgba(255,255,255,.85); margin:.3rem 0 0; }

.user-msg {
    background:linear-gradient(135deg,#6C63FF,#9B8BFF); color:white;
    padding:.8rem 1.2rem; border-radius:18px 18px 4px 18px;
    margin:.5rem 0 .5rem 20%; box-shadow:0 2px 8px rgba(108,99,255,.3);
}
.agent-msg {
    background:#2A2A3C; color:#CDD6F4;
    padding:.8rem 1.2rem; border-radius:18px 18px 18px 4px;
    margin:.5rem 20% .5rem 0; border:1px solid #3A3A5C;
}
.step-card { background:#2A2A3C; border:1px solid #3A3A5C;
    border-radius:8px; padding:.6rem 1rem; margin:.3rem 0;
    font-size:.85rem; color:#CDD6F4; }
.step-done    { border-left:3px solid #A6E3A1; }
.step-pending { border-left:3px solid #45475A; opacity:.5; }
.graph-node {
    background:#1E1E2E; border:1px solid #6C63FF;
    border-radius:6px; padding:.4rem .8rem; margin:.2rem 0;
    font-size:.82rem; color:#CDD6F4;
}
.graph-rel  { color:#FF6584; font-size:.78rem; margin-left:1.2rem; }
#MainMenu,footer,header { visibility:hidden; }
.block-container { padding-top:1rem; }
</style>
""", unsafe_allow_html=True)


# ── session state ─────────────────────────────────────────────────────────────

def _init():
    defaults = {
        "messages":        [],
        "session_id":      None,
        "execution_trace": [],
        "graph_rag_data":  [],
        "api_key":         "",
        "api_connected":   False,
        "auth_mode":       False,   # True when server requires a key
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init()


# ── API helpers ───────────────────────────────────────────────────────────────

def _headers() -> dict:
    """Build request headers — include API key if one is stored."""
    h = {"Content-Type": "application/json"}
    if st.session_state.api_key:
        h["X-API-Key"] = st.session_state.api_key
    return h


def _api(method: str, path: str, **kwargs) -> Optional[requests.Response]:
    try:
        r = requests.request(
            method, f"{API_BASE}{path}",
            headers=_headers(), timeout=120, **kwargs
        )
        return r
    except requests.exceptions.ConnectionError:
        return None
    except Exception:
        return None


def api_health() -> dict:
    r = _api("GET", "/health")
    return r.json() if r and r.ok else {}


def api_chat(query: str, session_id: Optional[str]) -> dict:
    r = _api("POST", "/chat", json={"query": query, "session_id": session_id})
    if r is None:
        raise ConnectionError("Cannot reach backend")
    if r.status_code == 401:
        raise PermissionError("API key required — enter your key in the sidebar.")
    if r.status_code == 403:
        raise PermissionError("Invalid API key.")
    r.raise_for_status()
    return r.json()


def api_upload(file_bytes: bytes, filename: str) -> dict:
    r = requests.post(
        f"{API_BASE}/upload",
        files={"file": (filename, file_bytes)},
        headers={"X-API-Key": st.session_state.api_key} if st.session_state.api_key else {},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()


def api_list_docs() -> list:
    r = _api("GET", "/documents")
    return r.json().get("documents", []) if r and r.ok else []


def api_delete_doc(name: str) -> bool:
    r = _api("DELETE", f"/documents/{name}")
    return bool(r and r.ok)


def api_memory(session_id: str) -> dict:
    r = _api("GET", "/memory", params={"session_id": session_id})
    return r.json() if r and r.ok else {}


def api_clear_memory(session_id: str) -> bool:
    r = _api("DELETE", "/memory", params={"session_id": session_id})
    return bool(r and r.ok)


def api_stats() -> dict:
    r = _api("GET", "/stats")
    return r.json() if r and r.ok else {}


def api_create_key(label: str, master_key: str) -> dict:
    r = requests.post(
        f"{API_BASE}/auth/keys",
        json={"label": label},
        headers={"X-API-Key": master_key},
        timeout=10,
    )
    r.raise_for_status()
    return r.json()


def api_list_keys(master_key: str) -> list:
    r = requests.get(
        f"{API_BASE}/auth/keys",
        headers={"X-API-Key": master_key},
        timeout=10,
    )
    r.raise_for_status()
    return r.json().get("keys", [])


def api_revoke_key(key_id: str, master_key: str) -> bool:
    r = requests.delete(
        f"{API_BASE}/auth/keys/{key_id}",
        headers={"X-API-Key": master_key},
        timeout=10,
    )
    return r.ok


# ══════════════════════════════════════════════════════════════════════════════
#  Sidebar
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🤖 AgentForge AI")
    st.markdown("*Autonomous Deep Agent Platform*")
    st.divider()

    # ── API Key input ──────────────────────────────────────────────────────
    st.markdown("### 🔑 API Key")
    key_input = st.text_input(
        "Your API key",
        value=st.session_state.api_key,
        type="password",
        placeholder="agf_xxxxxxxx  (or leave blank if open)",
        label_visibility="collapsed",
    )
    if key_input != st.session_state.api_key:
        st.session_state.api_key = key_input
        st.rerun()

    # ── Connection status ──────────────────────────────────────────────────
    health = api_health()
    if health:
        st.session_state.api_connected = True
        st.session_state.auth_mode     = health.get("api_key_auth_enabled", False)

        st.success("🟢 Backend Connected")
        col1, col2 = st.columns(2)
        with col1:
            st.caption(f"**Model**\n`{health.get('model','?')}`")
            st.caption(f"**Pinecone**\n{'✅' if health.get('pinecone_configured') else '❌'}")
        with col2:
            st.caption(f"**Provider**\n`{health.get('llm_provider','?')}`")
            st.caption(f"**Neo4j**\n{'✅' if health.get('neo4j_configured') else '❌'}")

        if st.session_state.auth_mode:
            if st.session_state.api_key:
                st.info("🔐 Auth mode ON · key set")
            else:
                st.warning("🔐 Auth mode ON · key missing!")
        else:
            st.caption("🔓 Open mode (no key needed)")
    else:
        st.session_state.api_connected = False
        st.error("🔴 Backend Offline")
        st.code("uvicorn backend.main:app --reload", language="bash")

    st.divider()

    # ── Session ───────────────────────────────────────────────────────────
    st.markdown("### 💬 Session")
    if st.session_state.session_id:
        st.caption(f"`{st.session_state.session_id[:20]}...`")
    if st.button("🔄 New Session", use_container_width=True):
        for k in ["messages","session_id","execution_trace","graph_rag_data"]:
            st.session_state[k] = [] if k != "session_id" else None
        st.rerun()
    if st.session_state.session_id:
        if st.button("🗑️ Clear Memory", use_container_width=True):
            if api_clear_memory(st.session_state.session_id):
                st.success("Memory cleared")
            else:
                st.warning("Clear failed")

    st.divider()

    # ── Stats ─────────────────────────────────────────────────────────────
    st.markdown("### 📊 Stats")
    if st.button("↻ Refresh", use_container_width=True):
        st.session_state.platform_stats = api_stats()
    stats = getattr(st.session_state, "platform_stats", {})
    if stats:
        st.caption(f"**Docs:** {stats.get('documents_on_disk',0)}")
        vs = stats.get("vector_store", {})
        gs = stats.get("graph_store",  {})
        st.caption(f"**Vectors:** {vs.get('total_vectors','N/A')}")
        st.caption(f"**Graph entities:** {gs.get('entity_count','N/A') if gs.get('available') else 'Neo4j off'}")


# ══════════════════════════════════════════════════════════════════════════════
#  Main layout
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="agent-header">
    <h1>🤖 AgentForge AI</h1>
    <p>Autonomous Deep Agent Platform — Graph RAG · Multi-agent · API Key Auth</p>
</div>
""", unsafe_allow_html=True)

col_chat, col_right = st.columns([3, 2])

# ══════════════════════════════════════════════════════════════════════════════
#  Left column — Chat
# ══════════════════════════════════════════════════════════════════════════════

with col_chat:
    st.markdown("### 💬 Agent Chat")

    chat_box = st.container(height=460)
    with chat_box:
        if not st.session_state.messages:
            st.markdown("""
            <div style="text-align:center;padding:3rem;color:#7F849C;">
                <div style="font-size:3rem;">🤖</div>
                <div style="margin-top:1rem;">Ask me anything complex.</div>
                <div style="font-size:.85rem;margin-top:.5rem;">
                    Research · Document QA · Graph Analysis · Reports
                </div>
            </div>""", unsafe_allow_html=True)

        for msg in st.session_state.messages:
            ts = msg.get("timestamp","")
            if msg["role"] == "user":
                st.markdown(
                    f'<div class="user-msg">👤 {msg["content"]}'
                    f'<br><small style="opacity:.6">{ts}</small></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="agent-msg">🤖 {msg["content"]}'
                    f'<br><small style="opacity:.6">{ts}</small></div>',
                    unsafe_allow_html=True,
                )

    with st.form("chat_form", clear_on_submit=True):
        user_input = st.text_area(
            "Message", height=80, label_visibility="collapsed",
            placeholder="Ask a complex question or give a multi-step task…",
        )
        col_send, col_clr = st.columns([4,1])
        with col_send:
            submitted = st.form_submit_button("▶ Run Agent", use_container_width=True, type="primary")
        with col_clr:
            st.form_submit_button("✕", use_container_width=True)

    if submitted and user_input.strip():
        if not st.session_state.api_connected:
            st.error("Backend offline.")
        else:
            ts = datetime.now().strftime("%H:%M:%S")
            st.session_state.messages.append(
                {"role":"user","content":user_input.strip(),"timestamp":ts}
            )
            with st.spinner("🤖 Agent working…"):
                try:
                    resp = api_chat(user_input.strip(), st.session_state.session_id)
                    st.session_state.session_id      = resp.get("session_id")
                    st.session_state.execution_trace = resp.get("execution_trace",[])

                    # Extract graph_rag_context from trace if present
                    graph_data = []
                    for tr in resp.get("execution_trace",[]):
                        if tr.get("node") == "rag_agent":
                            graph_data = tr.get("graph_entities_detail",[])
                    st.session_state.graph_rag_data = graph_data

                    st.session_state.messages.append({
                        "role":      "assistant",
                        "content":   resp.get("final_answer","No answer."),
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                    })
                    st.rerun()
                except PermissionError as e:
                    st.error(f"🔐 {e}")
                except ConnectionError:
                    st.error("🔴 Cannot reach backend.")
                except Exception as e:
                    st.error(f"❌ {e}")

    # Quick examples
    st.divider()
    st.markdown("**💡 Try these:**")
    ex_cols = st.columns(3)
    examples = [
        ("🔬 Research", "Research the latest developments in quantum computing and summarize key breakthroughs"),
        ("📊 Analysis",  "Compare microservices vs monolithic architecture and create a structured report"),
        ("📄 Doc QA",    "What are the main findings in the uploaded documents?"),
    ]
    for col,(title,prompt) in zip(ex_cols,examples):
        with col:
            if st.button(title, use_container_width=True, key=f"ex_{title}"):
                st.toast(f"Copied: {prompt[:40]}…")


# ══════════════════════════════════════════════════════════════════════════════
#  Right column — tabs
# ══════════════════════════════════════════════════════════════════════════════

with col_right:
    tab_trace, tab_graph, tab_docs, tab_mem, tab_keys = st.tabs(
        ["🔄 Execution", "🔶 Graph RAG", "📂 Docs", "🧠 Memory", "🔑 Keys"]
    )

    # ── Execution Trace ──────────────────────────────────────────────────
    with tab_trace:
        st.markdown("### Agent Pipeline")
        trace = st.session_state.execution_trace
        executed = {t.get("node") for t in trace}

        for label, node_key in AGENT_STEPS:
            if node_key in executed:
                nd = next((t for t in trace if t.get("node")==node_key),{})
                with st.expander(f"✅ {label}", expanded=False):
                    if node_key == "intent_analyzer":
                        st.markdown(f"**Intent:** `{nd.get('output',{}).get('intent','N/A')}`")
                    elif node_key == "planner":
                        tasks = nd.get("raw_plan",{}).get("tasks",[])
                        for t in tasks:
                            st.markdown(f"  {t.get('step','')}. {t.get('description','')}")
                    elif node_key == "researcher":
                        st.markdown(f"**Results:** {nd.get('results_count',0)}")
                    elif node_key == "rag_agent":
                        st.markdown(f"**Vector chunks:** {nd.get('vector_docs',0)}")
                        st.markdown(f"**Graph entities:** {nd.get('graph_entities',0)}")
                        neo4j = nd.get("neo4j_available", False)
                        st.markdown(f"**Neo4j:** {'✅ connected' if neo4j else '❌ not configured'}")
                    elif node_key == "task_executor":
                        st.markdown(f"**Task:** {nd.get('task','N/A')}")
                    elif node_key == "verifier":
                        passed = nd.get("passed",False)
                        scores = nd.get("scores",{})
                        st.markdown(f"**Result:** {'✅ Passed' if passed else '⚠️ Failed'}")
                        for k,v in scores.items():
                            st.progress(v/10, text=f"{k.title()}: {v}/10")
                    ts = nd.get("timestamp","")[:19].replace("T"," ")
                    if ts: st.caption(f"⏱ {ts}")
            else:
                st.markdown(f'<div class="step-card step-pending">⏳ {label}</div>',
                            unsafe_allow_html=True)

        if trace and st.button("📋 Raw trace", use_container_width=True):
            st.json(trace)

    # ── Graph RAG viewer ─────────────────────────────────────────────────
    with tab_graph:
        st.markdown("### 🔶 Graph RAG — Knowledge Graph")

        # Get Neo4j status from health
        health_data = api_health()
        neo4j_on = health_data.get("neo4j_configured", False)

        if not neo4j_on:
            st.info(
                "Neo4j is not configured.\n\n"
                "Add to `.env`:\n"
                "```\n"
                "NEO4J_URI=bolt://localhost:7687\n"
                "NEO4J_USER=neo4j\n"
                "NEO4J_PASSWORD=your_password\n"
                "```\n\n"
                "Or use [Neo4j AuraDB Free](https://neo4j.com/cloud/platform/aura-graph-database/) (cloud)."
            )
        else:
            st.success("✅ Neo4j connected")

            # Stats
            stats = api_stats()
            gs = stats.get("graph_store", {})
            c1, c2 = st.columns(2)
            with c1: st.metric("Entities",      gs.get("entity_count",0))
            with c2: st.metric("Relationships",  gs.get("relation_count",0))

            st.divider()

            # Graph results from last RAG call
            trace = st.session_state.execution_trace
            rag_node = next((t for t in trace if t.get("node")=="rag_agent"), {})
            g_count  = rag_node.get("graph_entities", 0)

            if g_count:
                st.markdown(f"**Last query found {g_count} graph entities.**")
                st.markdown("*Detailed entity view available after next query.*")
            elif trace:
                st.markdown("Last query returned no graph entities.")
            else:
                st.markdown("Run a query to see graph results here.")

        st.divider()
        st.markdown("**How Graph RAG works:**")
        st.markdown("""
        1. **Ingest** — LLM extracts entities & relationships from each document
        2. **Store** — saved to Neo4j as nodes + edges  
        3. **Retrieve** — keyword search finds related entities  
        4. **Fuse** — vector chunks + graph context sent together to LLM  
        5. **Answer** — richer, relationship-aware response
        """)

    # ── Documents ─────────────────────────────────────────────────────────
    with tab_docs:
        st.markdown("### Knowledge Base")
        st.markdown("**Upload Document**")

        uploaded = st.file_uploader(
            "Choose file", type=["pdf","txt","docx","md"],
            label_visibility="collapsed",
        )
        if uploaded and st.button("📤 Index (Vector + Graph)", use_container_width=True, type="primary"):
            with st.spinner("Ingesting into Pinecone + Neo4j…"):
                try:
                    res = api_upload(uploaded.getvalue(), uploaded.name)
                    st.success(
                        f"✅ **{res['filename']}** indexed!\n\n"
                        f"- Vector chunks: {res['chunks_created']}\n"
                        f"- Pinecone vectors: {res['vectors_upserted']}\n"
                        f"- Graph entities: {res['graph_entities']}\n"
                        f"- Graph relations: {res['graph_relations']}\n"
                        f"- Graph status: `{res['graph_status']}`"
                    )
                except Exception as e:
                    st.error(f"Upload failed: {e}")

        st.divider()
        docs = api_list_docs()
        st.markdown(f"**{len(docs)} Documents**")
        if not docs:
            st.info("No documents yet.")
        for doc in docs:
            with st.expander(f"📄 {doc['name']}", expanded=False):
                st.caption(f"Type: `{doc['type']}` · Size: {doc['size_kb']} KB")
                st.caption(f"Modified: {doc['modified'][:10]}")
                if st.button("🗑️ Delete", key=f"del_{doc['name']}", use_container_width=True):
                    if api_delete_doc(doc["name"]):
                        st.success("Deleted")
                        st.rerun()

    # ── Memory inspector ──────────────────────────────────────────────────
    with tab_mem:
        st.markdown("### Long-Term Memory")
        if not st.session_state.session_id:
            st.info("Start a conversation first.")
        else:
            if st.button("🔄 Load Memories", use_container_width=True):
                st.session_state.mem_data = api_memory(st.session_state.session_id)
            md = getattr(st.session_state,"mem_data",{})
            if md:
                s = md.get("stats",{})
                c1,c2 = st.columns(2)
                with c1: st.metric("Short-term", s.get("short_term_count",0))
                with c2: st.metric("Long-term",  s.get("long_term_count","N/A"))
                for m in md.get("memories",[]):
                    with st.expander(f"[{m.get('memory_type','')}] {m.get('content','')[:50]}…"):
                        st.caption(f"Score: {m.get('score',0):.2f} · {m.get('timestamp','')[:10]}")
                        st.markdown(m.get("content","")[:300])
            else:
                st.info("Click 'Load Memories'.")

    # ── Key Management ────────────────────────────────────────────────────
    with tab_keys:
        st.markdown("### 🔑 API Key Management")
        st.markdown(
            "Share API keys with anyone who needs to use this backend. "
            "They send the key as `X-API-Key` header."
        )
        st.info("**Master key required** for all operations here.")

        master_input = st.text_input(
            "Master API key", type="password",
            placeholder="Enter your MASTER_API_KEY from .env",
            key="master_key_input",
        )

        st.divider()
        st.markdown("**Create a new key**")
        label_input = st.text_input("Label", placeholder="e.g. 'Alice testing', 'Frontend app'")
        if st.button("➕ Create Key", use_container_width=True, type="primary",
                     disabled=not(master_input and label_input)):
            try:
                result = api_create_key(label_input, master_input)
                st.success("Key created! Copy it now — it won't be shown again.")
                st.code(result["key"], language="text")
                col1, col2 = st.columns(2)
                with col1: st.caption(f"**ID:** `{result['key_id']}`")
                with col2: st.caption(f"**Label:** {result['label']}")
            except Exception as e:
                st.error(f"Failed: {e}")

        st.divider()
        st.markdown("**All Keys**")
        if st.button("🔄 Load Keys", use_container_width=True, disabled=not master_input):
            try:
                st.session_state.key_list = api_list_keys(master_input)
            except Exception as e:
                st.error(f"Failed: {e}")

        for k in getattr(st.session_state,"key_list",[]):
            active = k.get("active", False)
            icon   = "🟢" if active else "🔴"
            with st.expander(f"{icon} {k['label']} · `{k['key_id']}`", expanded=False):
                st.caption(f"Created: {k.get('created_at','')[:10]}")
                st.caption(f"Uses: {k.get('use_count',0)} · Last: {(k.get('last_used') or 'never')[:10]}")
                st.caption(f"Status: {'Active' if active else 'Revoked'}")
                if active and st.button("🚫 Revoke", key=f"rev_{k['key_id']}", use_container_width=True):
                    if api_revoke_key(k["key_id"], master_input):
                        st.success("Revoked")
                        st.session_state.key_list = api_list_keys(master_input)
                        st.rerun()
