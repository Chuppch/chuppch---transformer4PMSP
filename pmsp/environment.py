"""Instance-driven dispatch environment with raw observations."""

from numbers import Integral

from . import config


class Env:
    """Schedule the job at the selected position on the next available machine."""

    def __init__(self, inst):
        self.inst = inst
        self._arrivals = inst["arrival"]
        self._batches = [[] for _ in range(len(self._arrivals) + 1)]
        for job, batch in enumerate(inst["batch"]):
            self._batches[batch].append(job)
        self._processing_factors = [
            config.PROCESSING_FACTORS[machine_type] for machine_type in inst["machine_type"]
        ]
        self.reset()

    def reset(self) -> dict:
        self._jobs = self._batches[0].copy()
        self._tau = [0.0] * len(self._processing_factors)
        self._last = [0] * len(self._processing_factors)
        self._machine = 0
        self._next_batch = 1
        self.total_tardiness = 0.0
        self._done = not self._jobs and len(self._arrivals) == 0
        return self._observation()

    def _observation(self):
        return {
            "jobs": self._jobs.copy(),
            "tau": self._tau.copy(),
            "last": self._last.copy(),
            "m": self._machine,
        }

    def _next_machine(self):
        return min(range(len(self._tau)), key=self._tau.__getitem__)

    def _release_next_batch(self):
        if self._next_batch > len(self._arrivals):
            return
        arrival = float(self._arrivals[self._next_batch - 1])
        if self._tau[self._machine] < arrival:
            if self._jobs:
                return
            self._tau = [max(time, arrival) for time in self._tau]
            self._machine = self._next_machine()
        self._jobs.extend(self._batches[self._next_batch])
        self._next_batch += 1

    def step(self, n) -> tuple:
        if self._done:
            raise ValueError("episode has ended")
        if not isinstance(n, Integral) or isinstance(n, bool) or not 0 <= n < len(self._jobs):
            raise ValueError("action must be a valid candidate position")

        job = self._jobs[n]
        machine = self._machine
        families = self.inst["family"]
        family = int(families[job])
        previous = self._last[machine]
        setup = 0.0
        shaping = 0
        if previous == family:
            shaping = config.SETUP_SHAPING
        elif previous:
            setup = float(self.inst["S"][previous - 1][family - 1])
            if any(families[candidate] == previous for candidate in self._jobs):
                shaping = -config.SETUP_SHAPING

        processing_time = float(self.inst["p"][job]) * self._processing_factors[machine]
        completion = self._tau[machine] + processing_time + setup
        tardiness = max(0.0, completion - float(self.inst["d"][job]))
        reward = shaping - tardiness
        self.total_tardiness += tardiness
        self._tau[machine] = completion
        self._last[machine] = family
        self._jobs.pop(n)

        self._machine = self._next_machine()
        self._release_next_batch()
        self._done = not self._jobs and self._next_batch > len(self._arrivals)
        if self._done and self.total_tardiness < config.FINAL_BONUS_THRESHOLD:
            reward += config.FINAL_BONUS

        info = {
            "job": job,
            "machine": machine,
            "setup": setup,
            "completion": completion,
            "tardiness": tardiness,
        }
        return self._observation(), reward, self._done, info
