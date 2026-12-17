import pytest

from llmrouter.workload import generate


@pytest.fixture(scope="session")
def requests_():
    return generate()
