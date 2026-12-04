"""Multilingual entry point for the GigaAM Open ASR Leaderboard recipe."""

from run_eval import cli


if __name__ == "__main__":
    cli(multilingual=True)
