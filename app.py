import os

import streamlit as st
from httpx import HTTPStatusError

from agents import ResearchError, model_name, run_research


st.set_page_config(page_title="Research Desk", page_icon="📑", layout="wide")
st.markdown("""
<style>
.block-container { max-width: 1120px; padding-top: 3.5rem; }
.st-key-desk_header h1 {
    font-family: Georgia, serif;
    font-size: clamp(2.5rem, 7vw, 4.6rem);
    font-weight: 500;
    letter-spacing: -.055em;
    line-height: 1.05;
}
</style>
""", unsafe_allow_html=True)

with st.container(key="desk_header"):
    st.title("Research Desk")
    st.write("Turn a question into a sourced report and an editorial review.")

input_column, workflow_column = st.columns([2, 1], gap="large")
with input_column:
    with st.form("research_topic", border=True):
        topic = st.text_area(
            "Research question",
            placeholder="How do heat pumps perform in cold climates?",
            max_chars=600,
        )
        submitted = st.form_submit_button("Run research", type="primary")

with workflow_column:
    with st.container(border=True):
        st.subheader("Workflow")
        st.write("Search → Read → Write → Review")
        st.caption(f"Local via Ollama · {model_name()}")

has_tavily_key = bool(os.getenv("TAVILY_API_KEY", "").strip())
if not has_tavily_key:
    st.warning("Set TAVILY_API_KEY in the project .env file, then restart the app.")

if submitted and not topic.strip():
    st.warning("Enter a research question to begin.")
elif submitted and has_tavily_key:
    st.session_state.pop("research_result", None)
    progress = st.status("Starting research")

    def update_progress(stage: str):
        progress.update(label=stage)
        progress.write(stage)

    try:
        st.session_state.research_result = run_research(topic.strip(), update_progress)
    except ResearchError as error:
        progress.update(label=str(error), state="error")
    except HTTPStatusError as error:
        progress.update(label="Research stopped", state="error")
        st.error(f"A request returned HTTP {error.response.status_code}. Check your Tavily access and try again.")
    except Exception as error:
        progress.update(label="Research stopped", state="error")
        st.error(f"The workflow couldn’t finish ({type(error).__name__}). Check Ollama and Tavily, then try again.")
    else:
        progress.update(label="Research complete", state="complete")

result = st.session_state.get("research_result")
if result:
    st.divider()
    st.text(result["topic"])
    report_tab, sources_tab, review_tab = st.tabs(["Report", "Sources", "Review"])
    with report_tab:
        st.download_button("Download Markdown", result["report"], "research-report.md", "text/markdown")
        st.markdown(result["report"])
    with sources_tab:
        if not any(source.get("page_text") for source in result["sources"]):
            st.info("Full page text was unavailable. The report uses search excerpts.")
        for source in result["sources"]:
            with st.expander(f"{source['number']}. {source['title']}"):
                st.link_button("Open source", source["url"])
                if source.get("page_text"):
                    st.text(source["page_text"])
                else:
                    st.text(source["snippet"])
    with review_tab:
        st.markdown(result["review"])
