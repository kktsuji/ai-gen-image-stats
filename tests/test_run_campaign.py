"""Tests for scripts/run_campaign.py (campaign driver)."""

import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from scripts import run_campaign as rc
from tests.test_campaign_config import _base, _sweep


def _fake_process(returncode, stdout="", stderr="", before=None):
    """subprocess.run stand-in that writes to the file objects it is given,
    like a real child process does."""

    def run(cmd, **kwargs):
        if before is not None:
            before()
        kwargs["stdout"].write(stdout.encode("utf-8"))
        kwargs["stderr"].write(stderr.encode("utf-8"))
        return subprocess.CompletedProcess(cmd, returncode)

    return run


def _make_campaign(root: Path, sweep=None) -> Path:
    """Series folder with shared/ and one campaign; returns the campaign dir."""
    campaign = root / "series" / "01-test"
    (campaign / "configs").mkdir(parents=True)
    (root / "series" / "shared" / "splits").mkdir(parents=True)
    (campaign / "configs" / "sweep.yaml").write_text(yaml.safe_dump(sweep or _sweep()))
    (campaign / "configs" / "base.yaml").write_text(yaml.safe_dump(_base()))
    return campaign


# A stand-in for the Python interpreter: invoked as `<fake> -m src.main <config>`,
# it records the config it received and writes the done marker (or fails when
# the run name contains "maha", to exercise failure handling).
FAKE_PYTHON = f"""#!{sys.executable}
import json, sys, yaml, pathlib
cfg_path = sys.argv[3]
cfg = yaml.safe_load(open(cfg_path))
out = pathlib.Path(cfg["output"]["base_dir"])
if "maha" in str(out):
    sys.stderr.write("boom\\n")
    sys.exit(3)
(out / "reports").mkdir(parents=True, exist_ok=True)
(out / "reports" / "evaluation.json").write_text(json.dumps(cfg))
"""


@pytest.fixture
def fake_python(tmp_path):
    path = tmp_path / "fake_python"
    path.write_text(FAKE_PYTHON)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


@pytest.mark.unit
class TestExpandOnly:
    def test_writes_portable_configs_and_runs_nothing(self, tmp_path):
        campaign = _make_campaign(tmp_path)
        with patch.object(rc, "run_one") as mock_run:
            summary = rc.run_campaign(campaign, expand_only=True)
        mock_run.assert_not_called()
        assert summary["runs"] == 16 and summary["conditions"] == 4
        stored = yaml.safe_load(
            (campaign / "configs/runs/ad-knn-rn50/split1_seed0.yaml").read_text()
        )
        assert stored["data"]["split_file"] == "../shared/splits/s1.json"
        assert stored["output"]["base_dir"] == "runs/split1/ad-frozen/ad-knn-rn50/seed0"

    def test_only_filters_and_done_runs_skipped(self, tmp_path):
        campaign = _make_campaign(tmp_path)
        done = campaign / "runs/split0/ad-frozen/ad-knn-rn50/seed0/reports"
        done.mkdir(parents=True)
        (done / "evaluation.json").write_text("{}")
        summary = rc.run_campaign(campaign, expand_only=True, only="knn-rn50")
        assert summary["selected"] == 4
        assert summary["skipped_done"] == 1

    def test_force_includes_done_runs(self, tmp_path):
        campaign = _make_campaign(tmp_path)
        done = campaign / "runs/split0/ad-frozen/ad-knn-rn50/seed0/reports"
        done.mkdir(parents=True)
        (done / "evaluation.json").write_text("{}")
        with patch.object(rc, "run_one", return_value=True) as mock_run:
            summary = rc.run_campaign(campaign, only="knn-rn50", force=True)
        assert mock_run.call_count == 4
        assert summary["succeeded"] == 4 and summary["skipped_done"] == 0


@pytest.mark.unit
class TestRunOne:
    def test_resolved_config_passed_and_temp_removed(self, tmp_path):
        campaign = _make_campaign(tmp_path)
        _, runs = rc.load_campaign(campaign)
        seen = {}

        def fake_run(cmd, **kwargs):
            seen["cmd"] = cmd
            seen["cwd"] = kwargs["cwd"]
            seen["config"] = yaml.safe_load(Path(cmd[3]).read_text())

            class Result:
                returncode = 0
                stderr = ""

            return Result()

        with patch.object(rc.subprocess, "run", side_effect=fake_run):
            ok = rc.run_one(campaign.resolve(), runs[0], ["data.split_file"])

        assert ok
        assert seen["cmd"][1:3] == ["-m", "src.main"]
        assert seen["cwd"] == rc.REPO_ROOT
        assert seen["config"]["output"]["base_dir"] == str(
            campaign.resolve() / runs[0].output_dir
        )
        assert seen["config"]["data"]["split_file"] == str(
            (campaign / "../shared/splits/s0.json").resolve()
        )
        assert not Path(seen["cmd"][3]).exists()


@pytest.mark.unit
class TestFailureReporting:
    @pytest.mark.parametrize(
        "stdout,stderr,expected",
        [
            ("line1\nRuntimeError: CUDA out of memory\n", "", "CUDA out of memory"),
            # A noisy stderr (warnings) must not hide the error logged to stdout.
            (
                "INFO start\nERROR Experiment failed: CUDA out of memory\n",
                "UserWarning: deprecated\n100%|####| 10/10\n",
                "ERROR Experiment failed: CUDA out of memory",
            ),
        ],
    )
    def test_error_tail_and_log_dir_reported(
        self, tmp_path, caplog, stdout, stderr, expected
    ):
        campaign = _make_campaign(tmp_path)
        _, runs = rc.load_campaign(campaign)

        with (
            patch.object(
                rc.subprocess, "run", side_effect=_fake_process(1, stdout, stderr)
            ),
            caplog.at_level("ERROR"),
        ):
            ok = rc.run_one(campaign.resolve(), runs[0], [])
        assert not ok
        assert expected in caplog.text
        assert "run logs:" in caplog.text and runs[0].output_dir in caplog.text


@pytest.mark.unit
class TestTailText:
    def test_only_last_bytes_read(self):
        import tempfile

        with tempfile.TemporaryFile() as f:
            f.write(b"A" * 1000 + b"END")
            assert rc._tail_text(f, max_bytes=10) == "AAAAAAAEND"
            assert rc._tail_text(f).endswith("END") and len(rc._tail_text(f)) == 1003

    def test_invalid_utf8_replaced(self):
        import tempfile

        with tempfile.TemporaryFile() as f:
            f.write("é".encode("utf-8")[1:] + b"ok")
            assert rc._tail_text(f).endswith("ok")


@pytest.mark.unit
class TestFormatFailureOutput:
    def test_stdout_first_then_stderr(self):
        out = rc.format_failure_output("a\nb\nERROR boom\n", "warn1\nwarn2\n")
        assert out.index("ERROR boom") < out.index("warn2")
        assert out.splitlines()[0] == "--- stdout (last 3 lines) ---"

    def test_tails_are_bounded(self):
        out = rc.format_failure_output(
            "\n".join(f"o{i}" for i in range(20)),
            "\n".join(f"e{i}" for i in range(20)),
        )
        assert "o11" not in out and "o12" in out and "o19" in out
        assert "e15" not in out and "e16" in out

    def test_no_output(self):
        assert rc.format_failure_output(None, "") == "(no output)"


def _done(campaign: Path, output_dir: str) -> None:
    reports = campaign / output_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "evaluation.json").write_text("{}")


@pytest.mark.unit
class TestStoredConfigsAndStaleRuns:
    def _edit_base(self, campaign: Path, normal_pool: str) -> None:
        base = _base()
        base["data"]["normal_pool"] = normal_pool
        (campaign / "configs" / "base.yaml").write_text(yaml.safe_dump(base))

    def test_completed_run_config_kept_and_flagged_stale(self, tmp_path):
        campaign = _make_campaign(tmp_path)
        rc.run_campaign(campaign, expand_only=True)
        _done(campaign, "runs/split0/ad-frozen/ad-knn-rn50/seed0")
        stored = campaign / "configs/runs/ad-knn-rn50/split0_seed0.yaml"
        pending = campaign / "configs/runs/ad-knn-rn50/split1_seed0.yaml"

        self._edit_base(campaign, "suspicious")
        summary = rc.run_campaign(campaign, expand_only=True)

        assert summary["stale"] == ["configs/runs/ad-knn-rn50/split0_seed0.yaml"]
        assert yaml.safe_load(stored.read_text())["data"]["normal_pool"] == "all"
        assert (
            yaml.safe_load(pending.read_text())["data"]["normal_pool"] == "suspicious"
        )

    def test_unchanged_sweep_has_no_stale_runs(self, tmp_path):
        campaign = _make_campaign(tmp_path)
        rc.run_campaign(campaign, expand_only=True)
        _done(campaign, "runs/split0/ad-frozen/ad-knn-rn50/seed0")
        assert rc.run_campaign(campaign, expand_only=True)["stale"] == []

    def test_completed_run_without_stored_config_gets_one(self, tmp_path):
        campaign = _make_campaign(tmp_path)
        _done(campaign, "runs/split0/ad-frozen/ad-knn-rn50/seed0")
        summary = rc.run_campaign(campaign, expand_only=True)
        assert summary["stale"] == []
        assert (campaign / "configs/runs/ad-knn-rn50/split0_seed0.yaml").exists()

    def test_force_overwrites_only_rerun_selection(self, tmp_path):
        campaign = _make_campaign(tmp_path)
        rc.run_campaign(campaign, expand_only=True)
        _done(campaign, "runs/split0/ad-frozen/ad-knn-rn50/seed0")
        _done(campaign, "runs/split0/ad-frozen/ad-maha-rn50/seed0")
        self._edit_base(campaign, "suspicious")
        with patch.object(rc, "run_one", return_value=True):
            summary = rc.run_campaign(campaign, only="knn-rn50", force=True)

        knn = campaign / "configs/runs/ad-knn-rn50/split0_seed0.yaml"
        maha = campaign / "configs/runs/ad-maha-rn50/split0_seed0.yaml"
        assert yaml.safe_load(knn.read_text())["data"]["normal_pool"] == "suspicious"
        assert yaml.safe_load(maha.read_text())["data"]["normal_pool"] == "all"
        assert summary["stale"] == ["configs/runs/ad-maha-rn50/split0_seed0.yaml"]

    def test_main_returns_nonzero_when_stale(self, tmp_path):
        campaign = _make_campaign(tmp_path)
        rc.run_campaign(campaign, expand_only=True)
        _done(campaign, "runs/split0/ad-frozen/ad-knn-rn50/seed0")
        self._edit_base(campaign, "suspicious")
        assert rc.main([str(campaign), "--expand-only"]) == 1


@pytest.mark.unit
class TestForceAndStaleEdgeCases:
    def _setup_stale(self, tmp_path):
        campaign = _make_campaign(tmp_path)
        rc.run_campaign(campaign, expand_only=True)
        _done(campaign, "runs/split0/ad-frozen/ad-knn-rn50/seed0")
        base = _base()
        base["data"]["normal_pool"] = "suspicious"
        (campaign / "configs" / "base.yaml").write_text(yaml.safe_dump(base))
        return campaign

    def test_expand_only_with_force_keeps_records(self, tmp_path):
        campaign = self._setup_stale(tmp_path)
        stored = campaign / "configs/runs/ad-knn-rn50/split0_seed0.yaml"
        marker = (
            campaign / "runs/split0/ad-frozen/ad-knn-rn50/seed0/reports/evaluation.json"
        )

        summary = rc.run_campaign(campaign, expand_only=True, force=True)

        assert yaml.safe_load(stored.read_text())["data"]["normal_pool"] == "all"
        assert summary["stale"] == ["configs/runs/ad-knn-rn50/split0_seed0.yaml"]
        assert marker.exists()

    def test_failed_forced_rerun_is_retried_later(self, tmp_path):
        campaign = self._setup_stale(tmp_path)
        marker = (
            campaign / "runs/split0/ad-frozen/ad-knn-rn50/seed0/reports/evaluation.json"
        )
        target = ("ad-knn-rn50", 0, 0)

        with patch.object(rc, "run_one", return_value=False):
            rc.run_campaign(campaign, only="knn-rn50", force=True)
        assert not marker.exists()  # the old result no longer counts as done

        seen = []
        with patch.object(
            rc,
            "run_one",
            side_effect=lambda c, r, k, **kw: (
                seen.append((r.name, r.split, r.seed)) or True
            ),
        ):
            summary = rc.run_campaign(campaign, only="knn-rn50")
        assert target in seen
        assert summary["stale"] == []

    def test_stale_outside_only_selection_does_not_fail(self, tmp_path):
        campaign = self._setup_stale(tmp_path)  # stale run is ad-knn-rn50
        with patch.object(rc, "run_one", return_value=True):
            assert rc.main([str(campaign), "--only", "maha"]) == 0
            summary = rc.run_campaign(campaign, only="maha")
        assert summary["stale"] == ["configs/runs/ad-knn-rn50/split0_seed0.yaml"]
        assert summary["stale_selected"] == []

    def test_stale_inside_only_selection_fails(self, tmp_path):
        campaign = self._setup_stale(tmp_path)
        with patch.object(rc, "run_one", return_value=True):
            assert rc.main([str(campaign), "--only", "knn-rn50"]) == 1


@pytest.mark.unit
class TestFinalReviewFixes:
    def test_failed_run_marker_removed(self, tmp_path):
        """A run that wrote its done marker and then failed must not count as done."""
        campaign = _make_campaign(tmp_path)
        _, runs = rc.load_campaign(campaign)
        run = runs[0]
        marker = campaign.resolve() / run.output_dir / "reports/evaluation.json"

        def write_marker():
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("{}")  # written before the failure

        fake_run = _fake_process(1, "ERROR late failure", "", before=write_marker)

        with patch.object(rc.subprocess, "run", side_effect=fake_run):
            ok = rc.run_one(
                campaign.resolve(), run, [], done_marker="reports/evaluation.json"
            )
        assert not ok
        assert not marker.exists()

    def test_successful_run_keeps_marker(self, tmp_path):
        campaign = _make_campaign(tmp_path)
        _, runs = rc.load_campaign(campaign)
        run = runs[0]
        marker = campaign.resolve() / run.output_dir / "reports/evaluation.json"

        def fake_run(cmd, **kwargs):
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("{}")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with patch.object(rc.subprocess, "run", side_effect=fake_run):
            assert rc.run_one(
                campaign.resolve(), run, [], done_marker="reports/evaluation.json"
            )
        assert marker.exists()

    def test_expand_only_force_counts_done_runs_as_skipped(self, tmp_path):
        campaign = _make_campaign(tmp_path)
        _done(campaign, "runs/split0/ad-frozen/ad-knn-rn50/seed0")
        summary = rc.run_campaign(campaign, expand_only=True, force=True)
        assert summary["skipped_done"] == 1
        assert summary["selected"] == 16


@pytest.mark.unit
class TestInterpreterNotStartable:
    def test_missing_python_is_a_run_failure(self, tmp_path, caplog):
        campaign = _make_campaign(tmp_path)
        _, runs = rc.load_campaign(campaign)
        run = runs[0]
        marker = campaign.resolve() / run.output_dir / "reports/evaluation.json"
        marker.parent.mkdir(parents=True)
        marker.write_text("{}")
        with caplog.at_level("ERROR"):
            ok = rc.run_one(
                campaign.resolve(),
                run,
                [],
                python=str(tmp_path / "no-such-python"),
                done_marker="reports/evaluation.json",
            )
        assert not ok
        assert "could not start" in caplog.text
        assert not marker.exists()

    def test_campaign_continues_after_unstartable_run(self, tmp_path):
        campaign = _make_campaign(tmp_path)
        orig = rc.run_one
        with patch.object(
            rc,
            "run_one",
            side_effect=lambda c, r, k, **kw: orig(
                c, r, k, python=str(tmp_path / "no-such-python"), **kw
            ),
        ):
            summary = rc.run_campaign(campaign, only="knn-rn50")
        assert len(summary["failed"]) == 4 and summary["succeeded"] == 0


@pytest.mark.unit
class TestSplitKeyAlwaysResolved:
    def test_split_key_resolved_without_path_keys(self, tmp_path):
        sweep = _sweep()
        sweep["path_keys"] = ["feature_extraction.cache_dir"]  # split key omitted
        campaign = _make_campaign(tmp_path, sweep=sweep)
        seen = []
        with patch.object(
            rc, "run_one", side_effect=lambda c, r, k, **kw: seen.append(k) or True
        ):
            rc.run_campaign(campaign, only="knn-rn50")
        assert seen and all(k[0] == "data.split_file" for k in seen)
        assert all(k.count("data.split_file") == 1 for k in seen)


@pytest.mark.component
class TestEndToEnd:
    def test_runs_resume_and_failures(self, tmp_path, fake_python):
        campaign = _make_campaign(tmp_path)
        # Run through the real subprocess path with the fake interpreter.
        orig = rc.run_one
        with patch.object(
            rc,
            "run_one",
            side_effect=lambda c, r, k, **kw: orig(c, r, k, python=fake_python, **kw),
        ):
            summary = rc.run_campaign(campaign, jobs=2)

        assert summary["succeeded"] == 8  # knn conditions
        assert len(summary["failed"]) == 8  # maha conditions fail
        written = json.loads(
            (
                campaign
                / "runs/split1/ad-frozen/ad-knn-incv3/seed1/reports/evaluation.json"
            ).read_text()
        )
        assert written["compute"]["seed"] == 1
        assert os.path.isabs(written["data"]["split_file"])

        # Second pass: completed runs are skipped, failed ones are retried.
        with patch.object(
            rc,
            "run_one",
            side_effect=lambda c, r, k, **kw: orig(c, r, k, python=fake_python, **kw),
        ) as again:
            summary2 = rc.run_campaign(campaign)
        assert summary2["skipped_done"] == 8
        assert again.call_count == 8

    def test_main_exit_codes(self, tmp_path):
        campaign = _make_campaign(tmp_path)
        assert rc.main([str(campaign), "--expand-only"]) == 0
        with patch.object(rc, "run_one", return_value=False):
            assert rc.main([str(campaign), "--only", "knn-rn50"]) == 1

    def test_main_uses_other_sweep_file(self, tmp_path):
        campaign = _make_campaign(tmp_path)
        sweep = _sweep()
        sweep["family"] = "clf"
        sweep["name_template"] = "train-{method}-{backbone}"
        (campaign / "configs" / "sweep-train.yaml").write_text(yaml.safe_dump(sweep))
        assert (
            rc.main([str(campaign), "--expand-only", "--sweep", "sweep-train.yaml"])
            == 0
        )
        stored = yaml.safe_load(
            (campaign / "configs/runs/train-knn-rn50/split0_seed0.yaml").read_text()
        )
        assert stored["output"]["base_dir"] == "runs/split0/clf/train-knn-rn50/seed0"
        assert not (campaign / "configs/runs/ad-knn-rn50").exists()

    def test_shared_name_stops_before_writing(self, tmp_path):
        campaign = _make_campaign(tmp_path)
        other = _sweep()
        other["family"] = "clf"
        (campaign / "configs" / "sweep-train.yaml").write_text(yaml.safe_dump(other))
        with pytest.raises(ValueError, match="unique across"):
            rc.main([str(campaign), "--expand-only", "--sweep", "sweep-train.yaml"])
        assert not (campaign / "configs" / "runs").exists()

    def test_main_rejects_bad_jobs(self, tmp_path):
        with pytest.raises(SystemExit):
            rc.main([str(tmp_path), "--jobs", "0"])


# Like FAKE_PYTHON, but also writes three checkpoint files, as a classifier run does.
FAKE_PYTHON_CKPT = FAKE_PYTHON.replace(
    '(out / "reports").mkdir(parents=True, exist_ok=True)\n',
    '(out / "reports").mkdir(parents=True, exist_ok=True)\n'
    '(out / "checkpoints").mkdir(parents=True, exist_ok=True)\n'
    'for name in ("best_model.pth", "checkpoint_epoch_1.pth", "final_model.pth"):\n'
    '    (out / "checkpoints" / name).write_bytes(name.encode() + str(out).encode())\n',
)


@pytest.fixture
def fake_python_ckpt(tmp_path):
    path = tmp_path / "fake_python_ckpt"
    path.write_text(FAKE_PYTHON_CKPT)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def _run_with(campaign, python, **kwargs):
    orig = rc.run_one
    with patch.object(
        rc,
        "run_one",
        side_effect=lambda c, r, k, **kw: orig(c, r, k, python=python, **kw),
    ):
        return rc.run_campaign(campaign, **kwargs)


@pytest.mark.unit
class TestRemoveAfterDone:
    PATTERNS = ["checkpoints/best_model.pth", "checkpoints/checkpoint_epoch_*.pth"]

    def _campaign(self, tmp_path, patterns=None):
        sweep = _sweep()
        if patterns is not None:
            sweep["remove_after_done"] = patterns
        return _make_campaign(tmp_path, sweep)

    def test_removes_matches_and_logs_hashes(self, tmp_path, fake_python_ckpt):
        campaign = self._campaign(tmp_path, self.PATTERNS)
        summary = _run_with(campaign, fake_python_ckpt, only="knn-rn50", jobs=2)
        assert summary["succeeded"] == 4
        out = campaign / "runs/split0/ad-frozen/ad-knn-rn50/seed0"
        assert (out / "checkpoints/final_model.pth").exists()
        assert (out / "reports/evaluation.json").exists()
        assert not (out / "checkpoints/best_model.pth").exists()
        assert not (out / "checkpoints/checkpoint_epoch_1.pth").exists()

        import csv
        import hashlib

        rows = list(csv.DictReader((campaign / "reports/removed_files.csv").open()))
        assert len(rows) == 8  # 2 files x 4 runs
        row = next(
            r
            for r in rows
            if r["path"]
            == "runs/split0/ad-frozen/ad-knn-rn50/seed0/checkpoints/best_model.pth"
        )
        expected = b"best_model.pth" + str(out.resolve()).encode()
        assert row["sha256"] == hashlib.sha256(expected).hexdigest()
        assert int(row["bytes"]) == len(expected)
        assert row["run"] == "runs/split0/ad-frozen/ad-knn-rn50/seed0"

    def test_failed_run_keeps_everything(self, tmp_path):
        campaign = self._campaign(tmp_path, self.PATTERNS)
        _, runs = rc.load_campaign(campaign)
        run = runs[0]
        out = campaign.resolve() / run.output_dir
        (out / "checkpoints").mkdir(parents=True)
        (out / "checkpoints/best_model.pth").write_bytes(b"x")

        def fail(cmd, **kwargs):
            (out / "reports").mkdir(parents=True, exist_ok=True)
            (out / "reports/evaluation.json").write_text("{}")
            return subprocess.CompletedProcess(cmd, 1)

        with patch.object(rc.subprocess, "run", side_effect=fail):
            ok = rc.run_one(
                campaign.resolve(),
                run,
                ["data.split_file"],
                done_marker="reports/evaluation.json",
                remove_after_done=self.PATTERNS,
            )
        assert not ok
        assert (out / "checkpoints/best_model.pth").exists()
        assert not (campaign / "reports/removed_files.csv").exists()

    def test_success_without_marker_keeps_files(self, tmp_path):
        campaign = self._campaign(tmp_path, self.PATTERNS)
        _, runs = rc.load_campaign(campaign)
        run = runs[0]
        out = campaign.resolve() / run.output_dir
        (out / "checkpoints").mkdir(parents=True)
        (out / "checkpoints/best_model.pth").write_bytes(b"x")
        with patch.object(rc.subprocess, "run", side_effect=_fake_process(0)):
            ok = rc.run_one(
                campaign.resolve(),
                run,
                ["data.split_file"],
                done_marker="reports/evaluation.json",
                remove_after_done=self.PATTERNS,
            )
        assert ok
        assert (out / "checkpoints/best_model.pth").exists()

    def test_absent_key_removes_nothing(self, tmp_path, fake_python_ckpt):
        campaign = self._campaign(tmp_path)
        _run_with(campaign, fake_python_ckpt, only="knn-rn50")
        out = campaign / "runs/split0/ad-frozen/ad-knn-rn50/seed0/checkpoints"
        assert sorted(p.name for p in out.iterdir()) == [
            "best_model.pth",
            "checkpoint_epoch_1.pth",
            "final_model.pth",
        ]
        assert not (campaign / "reports/removed_files.csv").exists()

    def test_never_removes_marker_dirs_or_symlinks(self, tmp_path):
        campaign = self._campaign(tmp_path)
        _, runs = rc.load_campaign(campaign)
        run = runs[0]
        out = campaign.resolve() / run.output_dir
        (out / "reports").mkdir(parents=True)
        (out / "reports/evaluation.json").write_text("{}")
        (out / "checkpoints/sub").mkdir(parents=True)
        target = tmp_path / "elsewhere.pth"
        target.write_bytes(b"keep")
        (out / "checkpoints/link.pth").symlink_to(target)
        (out / "checkpoints/a.pth").write_bytes(b"a")
        n = rc.remove_outputs(
            campaign.resolve(),
            run,
            ["reports/*", "checkpoints/*"],
            "reports/evaluation.json",
        )
        assert n == 1
        assert (out / "reports/evaluation.json").exists()
        assert (out / "checkpoints/sub").is_dir()
        assert (out / "checkpoints/link.pth").is_symlink() and target.exists()
        assert not (out / "checkpoints/a.pth").exists()

    def test_removal_error_does_not_fail_run(self, tmp_path):
        campaign = self._campaign(tmp_path, self.PATTERNS)
        _, runs = rc.load_campaign(campaign)
        run = runs[0]
        out = campaign.resolve() / run.output_dir
        (out / "reports").mkdir(parents=True)
        (out / "reports/evaluation.json").write_text("{}")
        with (
            patch.object(rc.subprocess, "run", side_effect=_fake_process(0)),
            patch.object(rc, "remove_outputs", side_effect=OSError("denied")),
        ):
            ok = rc.run_one(
                campaign.resolve(),
                run,
                ["data.split_file"],
                done_marker="reports/evaluation.json",
                remove_after_done=self.PATTERNS,
            )
        assert ok

    def test_unreadable_file_skipped_others_removed(self, tmp_path):
        campaign = self._campaign(tmp_path)
        _, runs = rc.load_campaign(campaign)
        run = runs[0]
        out = campaign.resolve() / run.output_dir
        (out / "checkpoints").mkdir(parents=True)
        for name in ("a.pth", "b.pth", "c.pth"):
            (out / "checkpoints" / name).write_bytes(name.encode())
        orig = rc._sha256

        def flaky(path):
            if path.name == "b.pth":
                raise OSError("unreadable")
            return orig(path)

        with patch.object(rc, "_sha256", side_effect=flaky):
            n = rc.remove_outputs(
                campaign.resolve(),
                run,
                ["checkpoints/*.pth"],
                "reports/evaluation.json",
            )
        assert n == 2
        assert (out / "checkpoints/b.pth").exists()
        assert not (out / "checkpoints/a.pth").exists()
        assert not (out / "checkpoints/c.pth").exists()
        import csv

        rows = list(csv.DictReader((campaign / "reports/removed_files.csv").open()))
        assert [Path(r["path"]).name for r in rows] == ["a.pth", "c.pth"]

    def test_unlink_failure_not_logged(self, tmp_path):
        campaign = self._campaign(tmp_path)
        _, runs = rc.load_campaign(campaign)
        run = runs[0]
        out = campaign.resolve() / run.output_dir
        (out / "checkpoints").mkdir(parents=True)
        (out / "checkpoints/a.pth").write_bytes(b"a")
        with patch.object(Path, "unlink", side_effect=PermissionError("denied")):
            n = rc.remove_outputs(
                campaign.resolve(),
                run,
                ["checkpoints/*.pth"],
                "reports/evaluation.json",
            )
        assert n == 0
        assert (out / "checkpoints/a.pth").exists()
        assert not (campaign / "reports/removed_files.csv").exists()

    def test_files_under_symlinked_dir_kept(self, tmp_path):
        campaign = self._campaign(tmp_path)
        _, runs = rc.load_campaign(campaign)
        run = runs[0]
        out = campaign.resolve() / run.output_dir
        out.mkdir(parents=True)
        archive = tmp_path / "archive"
        archive.mkdir()
        (archive / "best_model.pth").write_bytes(b"keep")
        (out / "checkpoints").symlink_to(archive, target_is_directory=True)
        n = rc.remove_outputs(
            campaign.resolve(),
            run,
            ["checkpoints/best_model.pth"],
            "reports/evaluation.json",
        )
        assert n == 0
        assert (archive / "best_model.pth").exists()

    def test_done_runs_cleaned_on_next_invocation(self, tmp_path, fake_python_ckpt):
        # First pass without the field (or interrupted before cleanup) ...
        campaign = self._campaign(tmp_path)
        _run_with(campaign, fake_python_ckpt, only="knn-rn50")
        out = campaign / "runs/split0/ad-frozen/ad-knn-rn50/seed0/checkpoints"
        assert (out / "best_model.pth").exists()
        sweep = _sweep()
        sweep["remove_after_done"] = self.PATTERNS
        (campaign / "configs/sweep.yaml").write_text(yaml.safe_dump(sweep))
        # ... expand-only removes nothing ...
        rc.run_campaign(campaign, expand_only=True, only="knn-rn50")
        assert (out / "best_model.pth").exists()
        # ... the next run skips the done runs but cleans them.
        with patch.object(rc, "run_one") as never:
            summary = rc.run_campaign(campaign, only="knn-rn50")
        assert never.call_count == 0
        assert summary["skipped_done"] == 4
        assert sorted(p.name for p in out.iterdir()) == ["final_model.pth"]
        import csv

        rows = list(csv.DictReader((campaign / "reports/removed_files.csv").open()))
        assert len(rows) == 8

    def test_log_write_failure_keeps_going(self, tmp_path, caplog):
        campaign = self._campaign(tmp_path)
        _, runs = rc.load_campaign(campaign)
        run = runs[0]
        out = campaign.resolve() / run.output_dir
        (out / "checkpoints").mkdir(parents=True)
        for name in ("a.pth", "b.pth"):
            (out / "checkpoints" / name).write_bytes(name.encode())
        (campaign / "reports").mkdir()
        (campaign / "reports/removed_files.csv").mkdir()  # cannot be opened as a file
        with caplog.at_level("ERROR"):
            n = rc.remove_outputs(
                campaign.resolve(),
                run,
                ["checkpoints/*.pth"],
                "reports/evaluation.json",
            )
        assert n == 2
        assert not any((out / "checkpoints").iterdir())
        assert caplog.text.count("could not log it") == 2
        import hashlib

        for name in ("a.pth", "b.pth"):  # each record, hash included, is in the log
            assert hashlib.sha256(name.encode()).hexdigest() in caplog.text
