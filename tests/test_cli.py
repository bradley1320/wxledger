"""CLI surface. Mirrors src/wxledger/cli.py."""

from wxledger.cli import build_parser, main


def test_parser_accepts_no_args():
    build_parser().parse_args([])


def test_main_returns_zero_and_names_itself(capsys):
    assert main([]) == 0
    assert "wxledger" in capsys.readouterr().out
