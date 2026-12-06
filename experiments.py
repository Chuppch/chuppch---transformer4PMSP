"""Train on 8 families, select on held-out 8-family instances, then test transfer."""

import argparse
import csv
from copy import deepcopy
from pathlib import Path

import numpy as np
import salabim as sim
import torch

import config as cfg
from brain_Transformer import Agent, setup_seed
from components import Job, MachHigh, MachLow, generate_l2_setup_matrix
from env_PMSP import EnvPMSP


TRAIN_FAMILIES = 8
TEST_FAMILIES = (8, 12, 16, 32)
METHODS = ("one-hot", "local", "local-global")
TRAIN, DEV, TEST = range(3)


def instance_seed(seed, split, index):
    return int(np.random.SeedSequence([seed, split, index]).generate_state(1, dtype=np.uint64)[0])


def create_environment(num_families, seed):
    workload_seed, family_seed, setup_seed_sequence = np.random.SeedSequence(seed).spawn(3)
    workload = np.random.default_rng(workload_seed)
    families = np.random.default_rng(family_seed)
    setup_matrix = generate_l2_setup_matrix(num_families, np.random.default_rng(setup_seed_sequence))

    job_count = cfg.num_init_job + len(cfg.arrive_time_lst) * cfg.num_job_in_batch
    # Keep family frequencies balanced and include every family in the instance.
    labels = np.resize(families.permutation(np.arange(1, num_families + 1)), job_count)
    families.shuffle(labels)
    durations = workload.uniform(5.0, 15.0, size=job_count)
    # Use the training configuration's due-date bounds for all family counts.
    minimum_due, maximum_due = cfg.due_date_bounds(TRAIN_FAMILIES)
    lower_bounds = [minimum_due] * cfg.num_init_job
    for arrival in cfg.arrive_time_lst:
        lower_bounds.extend([min(minimum_due, arrival + cfg.setup_time + 15)] * cfg.num_job_in_batch)
    due_dates = workload.uniform(lower_bounds, maximum_due)

    simulation = sim.Environment(trace=False)
    machines = [
        machine_type(wait_line=sim.Queue(env=simulation), env=simulation)
        for machine_type, count in ((MachHigh, cfg.num_fast_machine), (MachLow, cfg.num_slow_machine))
        for _ in range(count)
    ]
    jobs = [
        Job(prc_time=float(duration), due_date=float(due), label=int(label), machines=machines, env=simulation)
        for duration, due, label in zip(durations, due_dates, labels)
    ]
    arrivals = [
        jobs[start:start + cfg.num_job_in_batch]
        for start in range(cfg.num_init_job, job_count, cfg.num_job_in_batch)
    ]
    return EnvPMSP(jobs[:cfg.num_init_job], arrivals, machines, setup_matrix=setup_matrix)


def rollout(agent, env, train=False):
    observation = env.reset()
    done = False
    score = 0.0
    while not done:
        if train:
            action, log_prob, value = agent.choose_action(observation)
        else:
            action = agent.greedy_action(observation)
        next_observation, reward, done, _ = env.step(action)
        if train:
            agent.remember(observation, action, log_prob, value, reward, done)
        score += reward
        observation = next_observation
    return -float(env.total_tardiness), score


def evaluate(agent, num_families, seeds):
    agent.actor.eval()
    agent.critic.eval()
    return [rollout(agent, create_environment(num_families, seed))[0] for seed in seeds]


def train_and_test(method, args, rows, output_dir):
    cfg.use_family_relations = method != "one-hot"
    cfg.input_size = 3 + cfg.num_machine_family + (0 if cfg.use_family_relations else 2 * cfg.max_job_family)
    cfg.d_max = cfg.due_date_bounds(TRAIN_FAMILIES)[1]
    setup_seed(args.seed)
    agent = Agent(cfg.input_size, alpha=cfg.alpha, batch_size=cfg.batch_size, n_epochs=cfg.n_epochs,
                  relation_mode=method)
    dev_seeds = [instance_seed(args.seed, DEV, i) for i in range(args.dev_instances)]
    best_metric = float("inf")
    best_checkpoint = None
    decay_count = 0

    for episode in range(1, args.episodes + 1):
        seed = instance_seed(args.seed, TRAIN, episode - 1)
        env = create_environment(TRAIN_FAMILIES, seed)
        agent.actor.train()
        agent.critic.train()
        tardiness, reward = rollout(agent, env, train=True)
        agent.learn()
        lr = agent.lr
        if decay_count < cfg.num_decay and env.optimal_found:
            agent.learning_rate_change()
            decay_count += 1
        rows.append(dict(method=method, split="train", episode=episode, families=TRAIN_FAMILIES,
                         seed=seed, total_tardiness=tardiness, reward=reward, learning_rate=lr))
        print(f"{method} train episode={episode} seed={seed} tardiness={tardiness:.4f} reward={reward:.4f} "
              f"lr={lr:g} next_lr={agent.lr:g}", flush=True)
        if episode % args.eval_every == 0 or episode == args.episodes:
            dev = evaluate(agent, TRAIN_FAMILIES, dev_seeds)
            rows.extend(dict(method=method, split="dev", episode=episode, families=TRAIN_FAMILIES,
                             seed=seed, total_tardiness=value) for seed, value in zip(dev_seeds, dev))
            metric = float(np.mean(dev))
            print(f"{method} dev episode={episode} mean_tardiness={metric:.4f}", flush=True)
            if metric < best_metric:
                best_metric = metric
                best_checkpoint = dict(episode=episode, method=method, seed=args.seed,
                                       dev_tardiness=metric, actor=deepcopy(agent.actor.state_dict()),
                                       critic=deepcopy(agent.critic.state_dict()))

    agent.actor.load_state_dict(best_checkpoint["actor"])
    agent.critic.load_state_dict(best_checkpoint["critic"])
    print(f"{method} selected episode={best_checkpoint['episode']} dev_tardiness={best_metric:.4f}", flush=True)
    if output_dir is not None:
        path = output_dir / f"pmsp-{args.seed}-{method}.pt"
        with path.open("xb") as file:
            torch.save(best_checkpoint, file)

    # Instantiate test cases only once model selection is complete.
    test_seeds = [instance_seed(args.seed, TEST, i) for i in range(args.test_instances)]
    baseline = None
    for count in TEST_FAMILIES:
        if method == "one-hot" and count > cfg.max_job_family:
            rows.append(dict(method=method, split="test-summary", families=count, status="unsupported"))
            print(f"{method} test families={count} unsupported (capacity={cfg.max_job_family})", flush=True)
            continue
        values = evaluate(agent, count, test_seeds)
        rows.extend(dict(method=method, split="test", episode=best_checkpoint["episode"], families=count,
                         seed=seed, total_tardiness=value) for seed, value in zip(test_seeds, values))
        average = float(np.mean(values))
        if count == TRAIN_FAMILIES:
            baseline = average
        delta = average - baseline
        degradation = 100.0 * delta / baseline if baseline > 0 else None
        rows.append(dict(method=method, split="test-summary", episode=best_checkpoint["episode"],
                         families=count, total_tardiness=average, delta_vs_8=delta,
                         degradation_pct=degradation, status="ok"))
        relative = f"{degradation:+.2f}%" if degradation is not None else "n/a"
        print(f"{method} test families={count} mean_tardiness={average:.4f} "
              f"delta_vs_8={delta:+.4f} degradation={relative}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("all",) + METHODS, default="all")
    parser.add_argument("--episodes", type=int, default=cfg.num_episode)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--dev-instances", type=int, default=8)
    parser.add_argument("--test-instances", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, help="Save checkpoints and metrics in an existing directory")
    args = parser.parse_args()
    if min(args.episodes, args.eval_every, args.dev_instances, args.test_instances, args.threads) < 1:
        parser.error("episodes, evaluation interval, set sizes and threads must be positive")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be an unsigned 32-bit integer")

    methods = METHODS if args.method == "all" else (args.method,)
    output_dir = args.output_dir
    if output_dir is not None:
        if not output_dir.is_dir():
            parser.error("--output-dir must already exist")
        metrics_path = output_dir / f"pmsp-{args.seed}-{args.method}-metrics.csv"
        files = [metrics_path] + [output_dir / f"pmsp-{args.seed}-{method}.pt" for method in methods]
        existing = next((path for path in files if path.exists()), None)
        if existing is not None:
            parser.error(f"output already exists: {existing}")

    torch.set_num_threads(args.threads)
    rows = []
    for method in methods:
        train_and_test(method, args, rows, output_dir)
    if output_dir is not None:
        with metrics_path.open("x", newline="", encoding="utf-8") as file:
            fields = ("method", "split", "episode", "families", "seed", "total_tardiness", "reward",
                      "learning_rate", "delta_vs_8", "degradation_pct", "status")
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"metrics: {metrics_path}")


if __name__ == "__main__":
    main()
