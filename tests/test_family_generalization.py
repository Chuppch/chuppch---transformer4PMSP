"""Small integration checks, not scheduling-performance experiments."""
import copy
from contextlib import contextmanager
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import salabim as sim
import torch

import components
import config as cfg
from brain_Transformer import Agent
from env_PMSP import EnvPMSP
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
        with tempfile.TemporaryDirectory() as directory:
            for name in ('actor', 'critic'):
                getattr(agent, name).checkpoint_file = str(Path(directory) / (name + '.pt'))
            agent.save_models()
            loaded = Agent(cfg.input_size)
            for name in ('actor', 'critic'):
                getattr(loaded, name).checkpoint_file = getattr(agent, name).checkpoint_file
            loaded.load_models()
            with environment(32) as env:
                obs = env.reset()
                torch.testing.assert_close(agent.actor(obs).probs, loaded.actor(obs).probs)


if __name__ == '__main__':
    unittest.main()
