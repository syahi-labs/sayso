from .base import MODES, RefineResult


class NoneRefiner:
    name = "none"
    last_warmup_error = ""  # there is no backend to be unreachable

    def refine(self, text: str, mode: str) -> RefineResult:
        if mode not in MODES:
            raise ValueError(f"unknown refine mode: {mode}")
        return RefineResult(text=text, used_fallback=False, reason="", backend=self.name)

    def warmup(self, timeout_s: float | None = None) -> float:
        return 0.0
