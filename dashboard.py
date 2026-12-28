"""Streamlit entry point outside the legacy auto-discovered pages directory."""

from runpy import run_module

if __name__ == "__main__":
    run_module("src.dashboard.app", run_name="__main__")
