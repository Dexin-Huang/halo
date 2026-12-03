from pathlib import Path

import pytest

from part_edit.run import parse_config

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/part_edit/inkling2/inkling2-mini-voice-thinker-o-proj.yaml"


def test_example_config_parses_with_overrides():
    cfg = parse_config([str(EXAMPLE), "--dial=0.02", "--seed=2"])
    assert (cfg.dial, cfg.seed, cfg.refreshes) == (0.02, 2, 3)
    assert ".layers.21." in cfg.part


def test_unknown_keys_are_refused():
    with pytest.raises(SystemExit, match="unknown key"):
        parse_config([str(EXAMPLE), "--dail=0.02"])
