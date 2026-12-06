from unittest import TestCase
from unittest.mock import Mock

from tools.kaifeng_monitor import PortalLogs, project_files, slurm_activity


class KaifengMonitorTest(TestCase):
    def test_queue_follows_resubmission_and_distinguishes_absence_from_outage(self):
        jobs = dict(error=False, stale=False, updated=100, data=[])
        payload = dict(username="account", jobs=jobs)
        def read():
            return slurm_activity(payload, "account", "training-128")
        other = dict(username="account", name="training-64", id=1, state="RUNNING")
        pending = dict(other, name="training-128", id=2, state="PENDING")
        active = dict(pending, id=3, state="RUNNING")
        jobs["data"] = [other, dict(active, username="different"), pending, active]
        self.assertEqual(read(), dict(state="running", job_id="3", checked_at=100, source="slurm"))
        jobs["data"].pop()
        self.assertEqual(read()["state"], "pending")
        jobs["data"].pop()
        self.assertEqual(read()["state"], "stopped")
        jobs["stale"] = True
        self.assertEqual(read()["state"], "unknown")
        jobs.update(stale=False, error=True)
        self.assertEqual(read()["state"], "unknown")

    def test_committed_metrics_and_resumed_log_share_one_curve(self):
        ref = dict(run_id="gmac", label="开封", ascension=20)
        row = dict(round=1, col_s=40, upd_s=47, n_steps=12, ep_n=100, ep_fl=20,
                   ep_a1=80, ep_a2=13, ep_a3=2, ep_hw=1, ep_tr=0, u_vf=1.25)
        ev = dict(games=256, act1_clears=33, act2_clears=8, act3_clears=2, heart_wins=1,
                  avg_floor=18, avg_reward=0.12)
        history = dict(args=dict(out_dir="/runs/gmac", critic_target_mode="gmac", w_max=0,
                                 num_envs=1536, horizon=384), world_size=2, rounds=[row],
                       evals=[dict(round=1, no_search=ev)])
        line = ("[R002] col=40.0s upd=47.0s (12st) | ep=30 fl=20.0 a1=20 a2=5 a3=1 hw=1 tr=0"
                " | ev(u/c/e)=0.1/0.2/0.3 ent(u/c)=0.4/0.5 kl=0.004 clp=0.03 gn=1.01 lr=2.5e-4"
                " | prof: col(step=0.1) upd(e=0.2 sync=0.9 opt=0.1)")
        log = "\n".join((line, line.replace("R002", "R003"), "resumed -> start_round=2",
                         line.replace("ep=30", "ep=25")))
        state = project_files(ref, history, log, dict(round=1, world_size=2))
        with self.assertRaisesRegex(ValueError, "档数"):
            project_files(dict(ref, value_bins=128), history, log, dict(round=1, world_size=2))
        first, second = state["rows"]
        self.assertEqual(first["v2/stage2_u_vf"], 1.25)
        self.assertEqual(first["v2/eval_act1_clears_rate"], 33 / 256)
        self.assertEqual(second["training_games"], 25)
        self.assertEqual(second["global_timesteps"], 2 * 1179648)
        self.assertEqual(second["v2/stage2_sync_s"], 0.9)
        self.assertNotIn("v2/mean_return", second)
        self.assertEqual([r["alive"] for r in state["ranks"]], [None, None])
        self.assertFalse(state["inventory_available"])

    def test_expired_session_reauthenticates_and_reads_base64(self):
        client = PortalLogs(dict(run_id="gmac", portal_user="account"))
        client.signed_in = True
        client.login = Mock()
        expired = Mock(is_redirect=True)
        content = Mock(is_redirect=False, status_code=200, headers={"Content-Type": "application/json"})
        content.json.return_value = dict(content="e30=", format="base64")
        client.session.get = Mock(side_effect=[expired, content])
        self.assertEqual(client.file("history.json"), "{}")
        client.login.assert_called_once()
