import pytest
from streamlit.testing.v1 import AppTest

from hdb_resale import config

pytestmark = pytest.mark.skipif(not config.MODEL_FILE.exists(), reason="run `python -m hdb_resale.train` first")


@pytest.mark.parametrize("address", [
    "3B Upp Boon Keng Rd",   # in the 2021 extract
    "405B Northshore Dr",    # first sold after 2021, placed from HDB open data
])
def test_app_values_a_flat(address):
    app = AppTest.from_file(str(config.ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not app.exception
    app.selectbox[0].select(address).run()
    assert not app.exception
    estimate = app.metric[0].value
    assert estimate.startswith("$") and 300_000 < int(estimate[1:].replace(",", "")) < 1_500_000
