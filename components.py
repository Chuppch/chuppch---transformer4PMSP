import numpy as np
import salabim as sim
import config as cfg


class Job(sim.Component):

    def setup(self, prc_time, due_date, label, machines=None):
        # prc_time is the processing time of the job
        # due_date is due date
        # label show the job will be processed by which machine(1 or 2)
        # if label == -1, means this job have not been allocated
        self.prc_time = prc_time
        self.due_date = due_date
        self.label = label
        self.machines = machines

    def process(self):
        for mach in (machs if self.machines is None else self.machines):
            if mach.ispassive():
                mach.activate()
                break  # activate at most one machine
        yield self.passivate()


class MachHigh(sim.Component):
    def setup(self, wait_line, acm_time=0, num_jobs=0, lst_job=-1, mch_typ=1):
        self.wait_line = wait_line
        self.acm_time = acm_time
        self.num_jobs = num_jobs
        self.lst_job = lst_job
        self.mch_typ = mch_typ

    def process(self):
        while True:
            while len(self.wait_line) == 0:
                yield self.passivate()
            self.job = self.wait_line.pop()
            if hasattr(self.job, 'scheduled_setup'):
                yield self.hold(max(0, self.job.scheduled_start - self.env.now()))
                yield self.hold(self.job.prc_time * cfg.high_spd_fkt + self.job.scheduled_setup)
            elif self.lst_job == self.job.label:
                yield self.hold(self.job.prc_time * cfg.high_spd_fkt)
            else:
                yield self.hold(self.job.prc_time * cfg.high_spd_fkt + cfg.setup_time)
            self.lst_job = self.job.label
            self.job.activate()


class MachLow(sim.Component):
    def setup(self, wait_line, acm_time=0, num_jobs=0, lst_job=-1, mch_typ=2):
        self.wait_line = wait_line
        self.acm_time = acm_time
        self.num_jobs = num_jobs
        self.lst_job = lst_job
        self.mch_typ = mch_typ

    def process(self):
        while True:
            while len(self.wait_line) == 0:
                yield self.passivate()
            self.job = self.wait_line.pop()
            if hasattr(self.job, 'scheduled_setup'):
                yield self.hold(max(0, self.job.scheduled_start - self.env.now()))
                yield self.hold(self.job.prc_time + self.job.scheduled_setup)
            elif self.lst_job == self.job.label:
                yield self.hold(self.job.prc_time)
            else:
                yield self.hold(self.job.prc_time + cfg.setup_time)
            self.lst_job = self.job.label
            self.job.activate()


def generate_l2_setup_matrix(num_families, rng, beta=0.5):
    groups = np.array_split(rng.permutation(num_families), 4)
    group_of = np.empty(num_families, dtype=int)
    for group_id, families in enumerate(groups):
        group_of[families] = group_id

    same_group = group_of[:, None] == group_of[None, :]
    base_cost = np.where(same_group, beta, 1.0)
    setup_matrix = base_cost * rng.uniform(0.9, 1.1, size=base_cost.shape)
    np.fill_diagonal(setup_matrix, 0.0)

    # With only one family, there are no cross-family costs to normalize.
    if num_families > 1:
        different_family = ~np.eye(num_families, dtype=bool)
        setup_matrix *= 10.0 / setup_matrix[different_family].mean()

    return setup_matrix


env = sim.Environment(trace=False)

# instantiate class Jobs
jobs_0 = [Job(prc_time=sim.Uniform(5, 15).sample(),
              due_date=sim.Uniform(cfg.d_min, cfg.d_max).sample(),
              label=sim.IntUniform(1, cfg.num_job_family).sample()) for _ in range(cfg.num_init_job)]

new_jobs = []
for i in range(cfg.num_batch):
    new_jobs.append([Job(prc_time=sim.Uniform(5, 15).sample(),
                         due_date=sim.Uniform(min(cfg.d_min, cfg.arrive_time_lst[i] +
                                                  cfg.setup_time + 15), cfg.d_max).sample(),
                         label=sim.IntUniform(1, cfg.num_job_family).sample())
                     for _ in range(cfg.num_job_in_batch)])

jobs = list(jobs_0)

# instantiate class Machine
mach_A = [MachHigh(wait_line=sim.Queue("wait_line_A{}".format(i))) for i in range(cfg.num_fast_machine)]
mach_B = [MachLow(wait_line=sim.Queue("wait_line_B{}".format(i))) for i in range(cfg.num_slow_machine)]
machs = mach_A + mach_B
