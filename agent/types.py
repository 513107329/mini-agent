from enum import Enum

Budget = {"max_tokens_budget": 15000}


class StopReason(str, Enum):
    INTERRUPTED = "interrupted"
    COMPLETED = "completed"
    BUDGET = "budget"
    TIMEOUT = "timeout"
    CONVERGED = "converged"
    MAX_ITER = "max_iter"
    ERROR = "error"
