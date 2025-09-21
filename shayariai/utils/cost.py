# ==========================================================
# File: shayariai/utils/cost.py
# Purpose: Centralize token counting + cost estimate (USD + INR)
# Usage: from shayariai.utils.cost import CostTracker
# ==========================================================

import math

class CostTracker:
    """Track token counts and compute cost in USD + INR."""

    def __init__(self, usd_in=0.075, usd_out=0.30, usd_inr=88.0):
        self.usd_in = usd_in
        self.usd_out = usd_out
        self.usd_inr = usd_inr
        self.in_tokens = 0
        self.out_tokens = 0

    def add_io(self, input_text: str, output_text: str):
        """Add tokens from prompt+input vs output+interpretation."""
        self.in_tokens  += self._count_tokens(input_text)
        self.out_tokens += self._count_tokens(output_text)

    def _count_tokens(self, text: str) -> int:
        """Approximate tokens ≈ chars/4."""
        return 0 if not text else math.ceil(len(text)/4)

    def summary(self) -> str:
        """Return human-readable cost estimate."""
        usd_cost = (self.in_tokens/1_000_000)*self.usd_in + (self.out_tokens/1_000_000)*self.usd_out
        inr_cost = usd_cost * self.usd_inr
        return (
            f"\n🧮 Cost estimate:\n"
            f"  Input tokens:  ~{self.in_tokens:,}\n"
            f"  Output tokens: ~{self.out_tokens:,}\n"
            f"  USD rates (/1M): in=${self.usd_in:.3f}, out=${self.usd_out:.2f}\n"
            f"  Total ≈ ${usd_cost:.6f}  (~₹{inr_cost:.2f} @ ₹{self.usd_inr:.2f}/$)\n"
            f"ℹ️ Tokens are heuristic (chars/4). Treat as ballpark."
        )
