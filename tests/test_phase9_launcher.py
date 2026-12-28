from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys

import psutil


spec = importlib.util.spec_from_file_location('scheduled_launcher',
    Path(__file__).resolve().parents[1] / 'scripts/run_daily_research.py')
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def test_launcher_writes_receipt_before_validating_arguments(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, 'DAILY', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['run_daily_research.py', '--no-arbitrary-date'])
    assert launcher.command_line() == 2
    recorded = json.loads(next((tmp_path / 'launches').glob('*.json')).read_text())
    assert recorded['status'] == 'invalid_arguments' and not recorded['acquired_lock']
    assert recorded['exit_code'] == 2


def test_restart_marks_dead_receipts_and_leaves_live_and_terminal_receipts(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, 'DAILY', tmp_path)
    current, body = launcher.new_receipt(datetime.now(timezone.utc))
    dead = current.with_name('daily_dead.json')
    live = current.with_name('daily_live.json')
    completed = current.with_name('daily_complete.json')
    launcher.save(dead, dict(body, status='lock_acquired', process_epoch=1.0))
    launcher.save(live, dict(body, process_epoch=psutil.Process().create_time()))
    launcher.save(completed, dict(body, status='completed'))
    launcher.reconcile_launches(current.parent, current, psutil)
    assert json.loads(dead.read_text())['status'] == 'interrupted'
    assert json.loads(live.read_text())['status'] == 'started'
    assert json.loads(completed.read_text())['status'] == 'completed'


def test_summary_tracks_publication_and_resolution_counts():
    result = launcher.summary({'steps': {'new_predictions': {'recorded': 0},
        'direction_resolution': {'resolved': 42, 'blocked': 3, 'private_fields': 'omitted'}}})
    assert result == {'new_predictions': {'recorded': 0}, 'direction_resolution': {'resolved': 42, 'blocked': 3}}
