import time

class AdaptiveBudgetAllocator:
    """
    Budget Allocator and Submission Guard.
    Ensures that long-running problems do not exhaust the 9-hour competition limit,
    preventing catastrophic Timeout Errors.
    """
    def __init__(self, notebook_limit: int = 17400, base_timeout: int = 300, high_timeout: int = 900):
        # Default Kaggle limit is slightly under 9 hours (32400s) to be safe.
        self.notebook_limit = notebook_limit
        self.base_timeout = base_timeout
        self.high_timeout = high_timeout
        self.start_time = time.time()

    def solve_with_flat_budget(self, problems_remaining: int) -> int:
        """
        CRITICAL TRICK 3: Flat Budget Allocation
        Allocates compute to ensure every problem gets a fair attempt.
        Reserves the base timeout for all remaining problems before giving 
        surplus time to the current problem.
        
        Returns the allocated time budget in seconds for the current problem.
        """
        time_elapsed = time.time() - self.start_time
        time_left = self.notebook_limit - time_elapsed
        
        # Reserve time for all FUTURE problems
        reserved = (problems_remaining - 1) * self.base_timeout
        
        # Allocate whatever is left to the current problem, bounded by limits
        budget = time_left - reserved
        
        # Clamp the budget between base_timeout and high_timeout
        budget = min(max(budget, self.base_timeout), self.high_timeout)
        
        return int(budget)
