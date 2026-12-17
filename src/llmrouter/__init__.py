"""llm-cost-router: send each LLM request to the cheapest model that can
handle it, stay inside a budget, and survive model failures. Fully offline."""

from .budget import Budget
from .router import Outcome, Router, RouterConfig
from .workload import Request, generate

__all__ = ["Budget", "Outcome", "Request", "Router", "RouterConfig", "generate"]
__version__ = "0.1.0"
