"""Small integration checks, not scheduling-performance experiments."""
import copy
from contextlib import contextmanager
from tempfile import NamedTemporaryFile
import unittest
from unittest.mock import patch

import numpy as np
import salabim as sim
import torch

import components
import config as cfg
from brain_Transformer import Agent
from env_PMSP import EnvPMSP
from experiments import DEV, TEST, TRAIN, create_environment, instance_seed
from family_relations import FamilyRelationEncoder, FamilyStateEncoder

torch.set_num_threads(1)


@contextmanager
def environment(nf=8, specs=None, batches=None, matrix=None):
    simulation = sim.Environment(trace=False)
    specs = specs if specs is not None else [(5 + i % 3, 10 + i, i % nf + 1) for i in range(max(nf, 8))]
    batches = batches if batches is not None else [[(2, 30, 1), (3, 40, nf)]]
    jobs = [components.Job(prc_time=p, due_date=d, label=f, env=simulation) for p, d, f in specs]
    arrivals = [[components.Job(prc_time=p, due_date=d, label=f, env=simulation) for p, d, f in batch]
                for batch in batches]
    machines = [components.MachLow(wait_line=sim.Queue(env=simulation), env=simulation)]
    with patch.multiple(cfg, num_init_job=len(jobs), num_all_machine=1, num_job_family=nf), \
            patch.object(components, 'machs', machines):
        yield EnvPMSP(jobs, arrivals, machines, setup_matrix=matrix)


class MinimalChainTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)

    def test_fre_shape_and_family_relabeling(self):
        fre = FamilyRelationEncoder()
        matrix = torch.tensor([[0., 4., 16.], [8., 0., 12.], [14., 6., 0.]])
        permutation = torch.tensor([2, 0, 1])  # New order lists old node IDs.
        reordered = matrix[permutation][:, permutation]
        torch.testing.assert_close(fre(matrix, 0)[permutation], fre(reordered, 1))
        self.assertFalse(torch.allclose(fre(matrix, 0), fre(matrix, 1)))
        for count in (8, 12, 16, 32):
            costs = torch.full((count, count), 10.).fill_diagonal_(0)
            self.assertEqual(fre(costs, 0).shape, (count, cfg.relation_dim))

    def test_salabim_timing_arrival_gap_and_reset(self):
        with environment(2, [(1, 10, 1)], [[(1, 22, 2)]], np.array([[0, 4], [8, 0]])) as env:
            for _ in range(2):
                env.reset()
                obs, _, done, _ = env.step(0)
                self.assertFalse(done)
                self.assertEqual(obs['job_count'], 1)
                _, _, done, _ = env.step(0)
                self.assertTrue(done)
                self.assertEqual(env.total_tardiness, -3)
                self.assertAlmostEqual(env.machs[0].acm_time, 25)
                self.assertAlmostEqual(env.sim_env.now() - env._sim_origin, 25)
                self.assertEqual(len(env.machs[0].wait_line), 0)

    def test_directional_setup_in_both_timing_paths(self):
        with environment(2, [(1, 100, 1), (1, 100, 2), (1, 100, 1)], [],
                         np.array([[0, 4], [8, 0]])) as env:
            env.reset()
            for _ in range(3):
                _, _, done, _ = env.step(0)
            self.assertTrue(done)
            self.assertAlmostEqual(env.machs[0].acm_time, 15)
            self.assertAlmostEqual(env.sim_env.now() - env._sim_origin, 15)

    def test_padding_and_same_family_information(self):
        with environment(8) as env:
            a = env.reset()
        with environment(32) as env:
            b = env.reset()
        agent = Agent(cfg.input_size, batch_size=4, n_epochs=1)
        probabilities = agent.actor([a, b]).probs
        torch.testing.assert_close(probabilities[0, :a['job_count']], agent.actor(a).probs[0, :a['job_count']])
        self.assertTrue((probabilities[0, a['job_count']:] == 0).all())
        self.assertTrue((probabilities[1, b['job_count']:] == 0).all())
        altered = copy.deepcopy(a)
        altered['family_ids'][1] = altered['family_ids'][0]
        encoder = FamilyStateEncoder(cfg.input_size)
        self.assertFalse(torch.equal(encoder(a)[3], encoder(altered)[3]))

    def test_end_to_end_update_and_same_weights_across_family_counts(self):
        agent = Agent(cfg.input_size, batch_size=4, n_epochs=1)
        before = {name: [p.detach().clone() for p in getattr(agent, name).state_encoder.fre.parameters()]
                  for name in ('actor', 'critic')}
        shapes = {name: p.shape for name, p in agent.actor.named_parameters()}
        for nf in (8, 12, 16, 32):
            with environment(nf) as env:
                obs = env.reset()
                done = False
                while not done:
                    action, probability, value = agent.choose_action(obs)
                    nxt, reward, done, _ = env.step(action)
                    if nf == 8:
                        agent.remember(obs, action, probability, value, reward, done)
                    obs = nxt
                self.assertEqual(env.counts, max(nf, 8) + 2)
                if nf == 8:
                    agent.learn()
        for name in ('actor', 'critic'):
            params = list(getattr(agent, name).state_encoder.fre.parameters())
            self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before[name], params)))
        self.assertEqual(shapes, {name: p.shape for name, p in agent.actor.named_parameters()})
        with NamedTemporaryFile(suffix=".pt") as actor_file, NamedTemporaryFile(suffix=".pt") as critic_file:
            agent.actor.checkpoint_file = actor_file.name
            agent.critic.checkpoint_file = critic_file.name
            agent.save_models()
            loaded = Agent(cfg.input_size)
            loaded.actor.checkpoint_file = actor_file.name
            loaded.critic.checkpoint_file = critic_file.name
            loaded.load_models()
            with environment(32) as env:
                obs = env.reset()
                torch.testing.assert_close(agent.actor(obs).probs, loaded.actor(obs).probs)

    def test_policy_and_environment_are_invariant_to_consistent_family_relabeling(self):
        costs = np.array([[0, 4, 16], [8, 0, 12], [14, 6, 0]], dtype=np.float32)
        permutation = np.array([2, 0, 1])
        relabeled_costs = np.empty_like(costs)
        relabeled_costs[np.ix_(permutation, permutation)] = costs
        jobs = [(2, 15, 1), (3, 27, 2), (4, 32, 3), (1, 29, 1)]
        relabeled_jobs = [(p, d, int(permutation[f - 1]) + 1) for p, d, f in jobs]
        agent = Agent(cfg.input_size)

        def dispatch(specs, matrix):
            with environment(3, specs, [], matrix) as env:
                observations, rewards = [], []
                obs = env.reset()
                done = False
                while not done:
                    observations.append(obs)
                    action = agent.greedy_action(obs)
                    obs, reward, done, _ = env.step(action)
                    rewards.append(reward)
                return observations, rewards

        original, rewards = dispatch(jobs, costs)
        relabeled, relabeled_rewards = dispatch(relabeled_jobs, relabeled_costs)
        np.testing.assert_allclose(rewards, relabeled_rewards)
        with torch.no_grad():
            for first, second in zip(original, relabeled):
                torch.testing.assert_close(agent.actor(first).probs, agent.actor(second).probs)
                torch.testing.assert_close(agent.critic(first), agent.critic(second))

    def test_query_and_equal_local_cost_global_information(self):
        matrix = np.array([[0, 5, 5, 8], [5, 0, 7, 3], [5, 7, 0, 15], [8, 3, 15, 0]], dtype=np.float32)
        state = dict(state=np.zeros((4, cfg.input_size), dtype=np.float32), setup_matrix=matrix,
                     family_ids=np.array([1, 2, 3, 4]), current_family=1, job_count=4)
        global_encoder = FamilyStateEncoder(cfg.input_size, "local-global")
        local_encoder = FamilyStateEncoder(cfg.input_size, "local")
        encoded = global_encoder(state)[0][0]
        self.assertEqual(encoded[1, cfg.input_size].item(), encoded[2, cfg.input_size].item())
        self.assertFalse(torch.allclose(encoded[1, -cfg.relation_dim:], encoded[2, -cfg.relation_dim:]))
        global_differences = []
        for count in (8, 12, 16, 32):
            env = create_environment(count, 52)
            obs = env.reset()
            first = dict(obs, current_family=1)
            second = dict(obs, current_family=2)
            difference = (global_encoder(first)[0][..., -cfg.relation_dim:]
                          - global_encoder(second)[0][..., -cfg.relation_dim:]).abs().max().item()
            self.assertGreater(difference, 0.0)
            global_differences.append(f"{count}={difference:.4g}")
        print("Query change, maximum feature difference:", ", ".join(global_differences), flush=True)

        modified = matrix.copy()
        modified[1, 3] += 20
        other = dict(state, setup_matrix=modified)
        torch.testing.assert_close(local_encoder(state)[0], local_encoder(other)[0])
        self.assertIsNone(local_encoder(state)[3])
        self.assertIsNone(global_encoder(state)[3])

    def test_dataset_splits_and_matched_workload(self):
        train = instance_seed(1337, TRAIN, 0)
        self.assertNotEqual(train, instance_seed(1337, TRAIN, 1))
        self.assertEqual(len({train, instance_seed(1337, DEV, 0), instance_seed(1337, TEST, 0)}), 3)
        seed = instance_seed(1337, TEST, 0)
        env8 = create_environment(8, seed)
        env32 = create_environment(32, seed)
        jobs8 = env8.init_jobs + [job for batch in env8.new_jobs for job in batch]
        jobs32 = env32.init_jobs + [job for batch in env32.new_jobs for job in batch]
        self.assertIsNot(env8.sim_env, env32.sim_env)
        self.assertEqual([m.mch_typ for m in env8.machs], [m.mch_typ for m in env32.machs])
        self.assertEqual([(j.prc_time, j.due_date) for j in jobs8], [(j.prc_time, j.due_date) for j in jobs32])
        self.assertEqual({j.label for j in jobs8}, set(range(1, 9)))
        self.assertEqual({j.label for j in jobs32}, set(range(1, 33)))

    def test_advantage_stops_at_episode_boundary(self):
        agent = Agent(cfg.input_size)
        rewards = np.array([1.0, 2.0, 100.0, 3.0])
        dones = np.array([False, True, False, True])
        actual = agent._advantages(rewards, np.zeros(4), dones, bootstrap_value=500.0)
        decay = agent.gamma * agent.gae_lambda
        np.testing.assert_allclose(actual, [1 + decay * 2, 2, 100 + decay * 3, 3])


if __name__ == '__main__':
    unittest.main()
