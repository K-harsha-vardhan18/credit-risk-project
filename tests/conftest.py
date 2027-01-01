import pytest

from tests.made_up_data import make_credit_data


@pytest.fixture(scope="session")
def credit_data():
    return make_credit_data(n=1500)
