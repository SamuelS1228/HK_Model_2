\
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Assumptions:
    start_year: int = 2026
    end_year: int = 2031
    repair_inflation: float = 0.05
    max_depreciation: float = 0.90
    replacement_cost_base_year: int = 2026
    replacement_cost_inflation: float = 0.05
    discount_rate: float = 0.10

    # Legacy single-age replacement assumption, still used by the original decision_engine.
    replacement_asset_age: int = 7

    # Open-ended solver replacement options. The solver evaluates every listed replacement age
    # against every possible replacement year for every asset.
    replacement_age_options: tuple[int, ...] = field(default_factory=lambda: (0, 3, 5, 7))

    min_replacement_age: int = 10
    cumulative_repair_trigger: float = 1.00
    min_economic_savings: float = 10_000.0
    unknown_model_year_default_age: int = 21
    historical_start_year: int = 2024
    historical_end_year: int = 2025
    historical_floor_min_age: int = 10
    repair_cost_basis: str = "standardized_replacement_depreciated_value"
    use_cumulative_trigger: bool = True
    use_economic_trigger: bool = True

    @property
    def residual_floor_pct(self) -> float:
        return 1.0 - self.max_depreciation

    @property
    def years(self) -> list[int]:
        return list(range(self.start_year, self.end_year + 1))
