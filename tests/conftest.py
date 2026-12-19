import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SAMPLE = """MASTER SERVICES AGREEMENT

1. Fees and Payment. The Customer shall pay all fees within thirty (30) days of invoice.
Fees are non-refundable except as expressly stated in this Agreement.

2. Termination. Either party may terminate this Agreement with sixty (60) days written notice.
The Provider may suspend the service immediately if the Customer fails to pay.

3. Limitation of Liability. In no event shall the Provider's total liability exceed the fees
paid in the twelve months before the claim. Neither party is liable for indirect damages.

4. Indemnification. The Customer shall indemnify and hold harmless the Provider against any
third-party claim arising from the Customer's misuse of the service.

5. Governing Law. This Agreement is governed by the laws of India and disputes shall be
resolved exclusively by the courts of Chennai, Tamil Nadu.
"""


@pytest.fixture(scope="session")
def sample_path(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("docs") / "sample_contract.txt"
    p.write_text(SAMPLE, encoding="utf-8")
    return p


@pytest.fixture(scope="session")
def sample_index(sample_path):
    import contract_engine as ce
    return ce.ContractIndex(sample_path)
