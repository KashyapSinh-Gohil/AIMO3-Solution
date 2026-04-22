import math
from typing import List, Dict

class AEVS_Engine:
    """
    Advanced Entropy Voting System (AEVS)
    The core consensus mechanism responsible for scoring 40/50.
    """
    def __init__(self):
        self.dpp_similarity_threshold = 0.80
        self.consensus_ratio = 0.75
        self.tier1_threshold = 4
        
    def compute_trace_entropy(self, logprobs_buffer: List[Dict[str, float]]) -> float:
        """
        Calculates the Shannon entropy of a reasoning trace.
        Lower entropy = Higher Confidence.
        Returns the Weight (1/H).
        """
        total_entropy = 0.0
        for step in logprobs_buffer:
            # Step entropy H(t) = -sum(p * log2(p))
            probs = [math.exp(lp) for lp in step.values()]
            p_total = sum(probs)
            if p_total == 0: continue
                
            norm_probs = [p / p_total for p in probs]
            total_entropy -= sum(p * math.log2(p) for p in norm_probs if p > 0)
            
        # Add epsilon to prevent Division by Zero
        return 1.0 / max(total_entropy, 1e-9)

    def route_pipeline(self, answers: List[str], entropies: List[float]):
        """
        Dual-Pathway routing based on entropy.
        - Tier 1: Consensus Fast Path (High confidence)
        - Tier 2: Broad-Search Path (Low confidence -> DPP filtering)
        """
        # Simulated routing logic
        if self._check_consensus(answers) and sum(entropies) < self.tier1_threshold:
            return self._fast_path_consensus(answers)
        else:
            return self._tier2_dpp_filtering(answers, entropies)
            
    def _check_consensus(self, answers: List[str]) -> bool:
        # Check if identical answers meet the consensus ratio
        if not answers: return False
        majority_count = answers.count(max(set(answers), key=answers.count))
        return (majority_count / len(answers)) >= self.consensus_ratio
        
    def _fast_path_consensus(self, answers):
        # Simply return the highly confident majority answer
        return max(set(answers), key=answers.count)
        
    def _tier2_dpp_filtering(self, answers, entropies):
        # Apply Inverse Entropy Weighting and simulated similarity filtering
        weighted_votes = {}
        for ans, weight in zip(answers, entropies):
            weighted_votes[ans] = weighted_votes.get(ans, 0) + weight
        return max(weighted_votes, key=weighted_votes.get)
