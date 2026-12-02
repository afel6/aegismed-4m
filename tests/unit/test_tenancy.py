import pytest

from src.core.errors import CrossTenantAccessError, TenantError
from src.core.schemas import TenantContext
from src.core.tenancy import check_patient_ids, tenant_context
from src.core.testing import make_ctx


@pytest.mark.parametrize("tenant", ["Clinic_A", "Clinic_B"])
@pytest.mark.parametrize("mode", ["CLOUD_NIM", "AIRGAPPED_LOCAL"])
def test_exact_tenant_gives_a_context(tenant, mode):
    ctx = tenant_context(tenant, mode)

    assert ctx == TenantContext(tenant_id=tenant, trace_id=ctx.trace_id, mode=mode)


def test_each_context_has_its_own_trace_id():
    first, second = (tenant_context("Clinic_A", "CLOUD_NIM") for _ in range(2))

    assert first.trace_id and second.trace_id and first.trace_id != second.trace_id


@pytest.mark.parametrize(
    "header",
    [
        None,
        "",
        "clinic_a",
        "CLINIC_A",
        "Clinic_C",
        "SHARED",
        " Clinic_A",
        "Clinic_A\n",
        "Clinic_A,Clinic_B",
        "Clinic_A' OR '1'='1",
    ],
)
def test_any_other_header_is_a_tenant_error(header):
    with pytest.raises(TenantError) as raised:
        tenant_context(header, "AIRGAPPED_LOCAL")

    assert str(raised.value) == "X-Tenant-ID must be exactly Clinic_A or Clinic_B."


@pytest.mark.parametrize(
    "tenant, text",
    [
        ("Clinic_A", "B-0001"),
        ("Clinic_A", "B-12345"),
        ("Clinic_B", "A-0001"),
        ("Clinic_A", "Prognosis of B-0001?"),
        ("Clinic_A", "B-0001'in durumu"),
        ("Clinic_A", "B-0001in durumu"),
        ("Clinic_A", "(B-0001)"),
        ("Clinic_A", "patient_B-0001"),
        ("Clinic_A", "X-B-0001"),
        ("Clinic_A", "A-0001 and B-0002"),
        ("Clinic_A", "9B-0001"),
        ("Clinic_A", "A-0001B-0002"),
        ("Clinic_A", "²B-0001"),
        ("Clinic_A", "①B-0001"),
        ("Clinic_A", "½B-0001"),
        ("Clinic_A", "ⅫB-0001"),
        ("Clinic_A", "first line\nB-0001"),
    ],
)
def test_patient_id_of_the_other_tenant_is_refused(tenant, text):
    with pytest.raises(CrossTenantAccessError) as raised:
        check_patient_ids(make_ctx(tenant), text)

    assert str(raised.value) == "The request names a patient of another clinic."


def test_every_text_is_checked():
    with pytest.raises(CrossTenantAccessError):
        check_patient_ids(make_ctx("Clinic_A"), "a question", "A-0001", "B-0001")


@pytest.mark.parametrize(
    "text",
    [
        "A-0001",
        "A-0001 and A-99999",
        "B-PROT-01",
        "B-001",
        "b-0001",
        "SUB-0001",
        "ÇB-0001",
        "B 0001",
        "C-0001",
        "hepatitis B",
        "",
    ],
)
def test_texts_without_a_foreign_patient_id_pass(text):
    check_patient_ids(make_ctx("Clinic_A"), text)


def test_no_text_passes():
    check_patient_ids(make_ctx("Clinic_B"))
