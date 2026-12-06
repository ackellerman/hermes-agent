"""Gate review I-1, the reviewer's 200 generated transcripts (seed 20261206): numbers 0 to 49.

Every unit that leaves the prompt is in exactly one stored entry and comes back through ``recall``
(``ctxpkg_gate_support.check_generated``). The 200 are spread over four files because the runner is parallel
per file.
"""

import pytest

from tests.plugins.ctxpkg_gate_support import check_generated, home


@pytest.mark.parametrize("first", [0, 25])
def test_generated_transcripts_0_to_49_lose_nothing(home, first):
    check_generated(home, first)
