"""Gate review I-3: Falcor's settings (``ctxpkg.view: structured``), transcripts 0 to 19 of 40.

Every compressed list and every summariser prompt is the one the plugin at 31eb74209e8 gives on the same
input (``ctxpkg_gate_support.check_seat``). The 40 are spread over two files a seat because the runner is
parallel per file.
"""

import pytest

from tests.plugins.ctxpkg_gate_support import check_seat, home


@pytest.mark.parametrize("chunk", [0, 1])
def test_falcors_compressed_list_is_the_base_commits_0_to_19(home, chunk, monkeypatch):
    check_seat(home, "falcor", chunk, monkeypatch)
