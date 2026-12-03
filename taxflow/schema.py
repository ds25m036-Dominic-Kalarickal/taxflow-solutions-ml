from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class Payment(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    amount_eur: float = Field(ge=1, le=1_000_000)
    payment_type: Literal['services','royalties','interest','other']
    cross_border: bool
    certificate_status: Literal['valid','missing','expired','not_applicable']
    contract_complete: bool
    vendor_data_complete: bool
    vendor_age_days: int = Field(ge=0, le=3650)
    previous_exceptions: int = Field(ge=0, le=20)
    days_to_payment: int = Field(ge=0, le=90)

FEATURES = list(Payment.model_fields)
CATEGORICAL = ['payment_type', 'certificate_status']
NUMERIC = [f for f in FEATURES if f not in CATEGORICAL]
