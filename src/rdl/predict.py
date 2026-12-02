"""Serves the readmission risk of one patient of the caller's clinic."""

import re
from datetime import date
from pathlib import Path

from src.core.constants import TENANT_PREFIX, TENANTS
from src.core.errors import CrossTenantAccessError
from src.core.schemas import RDLPrognosis, TenantContext
from src.rdl.graph import Row, Rows
from src.rdl.model import HIGH_RISK, MISSING, load_model, model_path

MODEL_NAME = "rdl-hetero-gnn"
OTHER_CLINIC = "This patient belongs to another clinic."


class Predictor:
    """Scores patients with the models of `models_dir`; FileNotFoundError when it holds no model at all."""

    def __init__(self, models_dir: Path | str) -> None:
        self._models_dir = Path(models_dir)
        if not any(model_path(self._models_dir, tenant).exists() for tenant in TENANTS):
            raise FileNotFoundError(MISSING)

    def predict(self, ctx: TenantContext, patient_id: str, rows: Rows) -> RDLPrognosis | None:
        """The risk at the patient's latest admission; None for an unknown patient or one never admitted.

        `rows` are the clinic's four tables, or only the patient's rows of them. Rows of another clinic, or an
        id of another clinic's patient, raise CrossTenantAccessError.
        """
        _check_tenant(ctx, patient_id, rows)
        if all(row["patient_id"] != patient_id for row in rows["patients"]):
            return None
        admissions = [row for row in rows["admissions"] if row["patient_id"] == patient_id]
        if not admissions:
            return None
        model = load_model(self._models_dir, ctx.tenant_id)
        (risk,) = model.scores(rows, [max(admissions, key=_admitted)])
        return RDLPrognosis(
            tenant_id=ctx.tenant_id,
            patient_id=patient_id,
            readmission_risk=risk,
            label="High" if risk >= HIGH_RISK else "Low",
            model=MODEL_NAME,
        )


def _check_tenant(ctx: TenantContext, patient_id: str, rows: Rows) -> None:
    others = "".join(prefix for tenant, prefix in TENANT_PREFIX.items() if tenant != ctx.tenant_id)
    foreign_id = re.fullmatch(rf"[{others}]-[0-9]{{4,}}", patient_id)
    if foreign_id or any(row["tenant_id"] != ctx.tenant_id for table in rows.values() for row in table):
        raise CrossTenantAccessError(OTHER_CLINIC)


def _admitted(admission: Row) -> tuple[date, date, str]:
    """Orders admissions by admit date; the same day by discharge date, a stay with none last, then by id."""
    admit, discharge = admission["admit_date"], admission["discharge_date"]
    return admit or date.min, discharge or date.max, admission["admission_id"]
