# Generated with OpenAI Codex; see ATTRIBUTION.md.
import json
from pathlib import Path
import subprocess
import sys
import hashlib
import signal

from poker_bot.agents import load_policy
from poker_bot.env import PokerEnv
from poker_bot.training import PPOConfig, load_training


ROOT = Path(__file__).resolve().parents[1]


def train(*args):
    return subprocess.run([sys.executable, str(ROOT / "scripts/training/train.py"), *map(str, args)],
                          cwd=ROOT, text=True, capture_output=True, timeout=60)


def test_train_cli_resume_and_export(tmp_path, torch_single_threaded):
    output = tmp_path / "run"
    first = train("--updates", 1, "--rollout-steps", 32, "--num-envs", 2, "--epochs", 1,
                  "--output-dir", output)
    assert first.returncode == 0, first.stderr
    assert json.loads(first.stdout)["update"] == 1
    checkpoint = output / "training_latest.pt"
    agent = load_policy(output / "policy_latest.pt")
    observation = PokerEnv().reset(seed=0).observation
    assert observation.legal_action_mask[agent.act(observation)]
    assert load_training(checkpoint).completed_updates == 1
    second = train("--resume", checkpoint, "--updates", 2)
    assert second.returncode == 0, second.stderr
    assert json.loads(second.stdout)["update"] == 2
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert [row["update"] for row in rows] == [1, 2]
    assert json.loads((output / "run_config.json").read_text())["updates"] == 2
    assert load_training(checkpoint).completed_updates == 2
    refused = train("--updates", 1, "--output-dir", output)
    assert refused.returncode != 0 and "not empty" in refused.stderr
    refused = train("--resume", checkpoint, "--seed", 9)
    assert refused.returncode != 0 and "incompatible resume" in refused.stderr


def test_resume_recovers_missing_metric_and_export_and_new_output(tmp_path, torch_single_threaded):
    output = tmp_path / "first"
    result = train("--updates", 1, "--rollout-steps", 8, "--num-envs", 1, "--epochs", 1,
                   "--output-dir", output)
    assert result.returncode == 0, result.stderr
    (output / "metrics.jsonl").write_text('{"update":')
    (output / "policy_latest.pt").unlink()
    result = train("--resume", output / "training_latest.pt")
    assert result.returncode == 0, result.stderr
    assert json.loads((output / "metrics.jsonl").read_text())["update"] == 1
    assert (output / "policy_latest.pt").exists()
    another = tmp_path / "another"
    result = train("--resume", output / "training_latest.pt", "--output-dir", another, "--updates", 2)
    assert result.returncode == 0, result.stderr
    result = train("--resume", another / "training_latest.pt", "--updates", 3)
    assert result.returncode == 0, result.stderr
    assert [json.loads(line)["update"] for line in (another / "metrics.jsonl").read_text().splitlines()] == [1, 2, 3]


def test_default_config_matches_committed_file():
    assert PPOConfig.from_json(ROOT / "configs/ppo_fixed.json") == PPOConfig()


def test_self_play_cli_retains_bounded_generations_and_verified_artifacts(tmp_path):
    output = tmp_path / "self_play"
    result = train("--opponent", "self_play", "--num-workers", 2, "--num-envs", 4,
                   "--rollout-steps", 32, "--epochs", 1, "--updates", 4, "--pool-interval", 1,
                   "--checkpoint-interval", 2, "--output-dir", output)
    assert result.returncode == 0, result.stderr
    assert len(list(output.glob("training_[0-9]*.pt"))) == 2
    assert [path.name for path in sorted(output.glob("policy_[0-9]*.pt"))] == ["policy_000002.pt", "policy_000004.pt"]
    manifest = json.loads((output / "artifacts.json").read_text())
    for name, expected in manifest["files"].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == expected
    assert json.loads((output / "status.json").read_text())["parameter_change_l2_this_invocation"] > 0
    with load_training(output / "training_latest.pt") as trainer:
        assert trainer.completed_updates == 4


def test_advance_signal_saves_resumable_boundary(tmp_path):
    output = tmp_path / "signal"
    process = subprocess.Popen([sys.executable, "scripts/training/train.py", "--opponent", "self_play", "--updates", "10000",
                                "--num-envs", "2", "--rollout-steps", "32", "--epochs", "1", "--output-dir", str(output)],
                               cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        first = process.stdout.readline()
        assert json.loads(first)["update"] == 1
        process.send_signal(signal.SIGUSR1)
        _, error = process.communicate(timeout=30)
        assert process.returncode == 0, error
        assert json.loads((output / "status.json").read_text())["state"] == "interrupted"
        with load_training(output / "training_latest.pt") as trainer:
            assert 1 <= trainer.completed_updates < 10000
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
