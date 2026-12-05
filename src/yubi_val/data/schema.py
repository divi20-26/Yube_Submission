from pydantic import BaseModel, ConfigDict, Field, field_validator


class BondRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    bond_id: str
    timestamp: str
    rating: str
    sector: str
    maturity_years: float = Field(gt=0)
    coupon: float = Field(ge=0, le=500)
    frequency: int
    day_count: str
    issue_size: float = Field(gt=0)
    seniority: str
    callable: int = Field(ge=0, le=1)
    days_since_trade: float = Field(ge=0)
    avg_volume: float = Field(ge=0)
    bid_ask_bps: float = Field(ge=0)
    benchmark_yield: float = Field(ge=-0.1, le=1)
    spread_bps: float | None = None
    price: float | None = Field(default=None, ge=0)

    @field_validator("rating")
    @classmethod
    def rating_allowed(cls, value: str) -> str:
        if value not in {"AAA", "AA", "A", "BBB", "BB", "B"}:
            raise ValueError("rating must be AAA, AA, A, BBB, BB, or B")
        return value

    @field_validator("frequency")
    @classmethod
    def frequency_allowed(cls, value: int) -> int:
        if value not in {1, 2, 4, 12}:
            raise ValueError("frequency must be 1, 2, 4, or 12")
        return value
