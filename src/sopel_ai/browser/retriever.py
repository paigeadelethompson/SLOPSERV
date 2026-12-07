"""Retriever over the current browser session's page index."""

from __future__ import annotations

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables.config import ensure_config
from langchain_core.tools import ToolException
from pydantic import ConfigDict

from sopel_ai.browser.worker import BrowserPool

_NO_PAGES = "No pages indexed yet; open a page with browser_open first."


class BrowserRetriever(BaseRetriever):
    """Search the page index of the session in the current run config."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    pool: BrowserPool
    k: int = 5

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        del run_manager
        config = ensure_config()
        session_id = str(config.get("configurable", {}).get("thread_id", ""))
        if not session_id:
            raise ToolException("browser error: no session context")
        worker = self.pool.existing(session_id)
        if worker is None or worker.index is None:
            return [Document(page_content=_NO_PAGES)]
        try:
            hits = worker.index.search(query, self.k)
        except Exception as exc:
            raise ToolException(f"embedding failed: {type(exc).__name__}: {exc}") from exc
        if not hits:
            return [Document(page_content="No matching page text found.")]
        return [
            Document(
                page_content=f"{hit.title} ({hit.url}) [{hit.score:.2f}]\n{hit.text}",
                metadata={
                    "url": hit.url,
                    "title": hit.title,
                    "score": hit.score,
                },
            )
            for hit in hits
        ]
