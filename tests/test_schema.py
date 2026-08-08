import pytest
from pydantic import ValidationError

from fintone.schema import DomainRecord


def test_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        DomainRecord(
            id="1",
            text="A sufficiently long sentence.",
            label="neutral",
            source_id="s",
            issuer_id="i",
            license="synthetic-demo",
            secret="no",
        )
