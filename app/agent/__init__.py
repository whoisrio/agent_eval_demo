from .general_agent.agent import create_react_agent, SYSTEM_PROMPT as REACT_PROMPT
from .rag_agent.ragagent import create_rag_agent, SYSTEM_PROMPT as RAG_PROMPT

__all__ = [
    "create_react_agent",
    "REACT_PROMPT",
    "create_rag_agent",
    "RAG_PROMPT",
]
