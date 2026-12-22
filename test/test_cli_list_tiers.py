from click.testing import CliRunner

from ww_trainer.cli import train


def test_list_tiers_needs_no_training_options():
    result = CliRunner().invoke(train, ["--list-tiers"])
    assert result.exit_code == 0
    assert "ssl_small" in result.output


def test_training_without_wake_word_still_fails():
    result = CliRunner().invoke(train, ["--metadata", "x.csv"])
    assert result.exit_code != 0
    assert "Missing option '--wake-word'" in result.output
