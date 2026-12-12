"""Caller-specified multi-epoch reuse of one fixed trajectory batch.

Each epoch applies the baseline update once: targets and advantages are
rebuilt from the policy carried into that epoch, behavior probabilities
always come from the stored rows, targets stay frozen for that epoch's
gradient, and momentum follows the baseline convention across epochs.  No
probability-change limits are added.  Recurrent hidden states are
re-interpreted every epoch by replaying each fragment from its own initial
hidden state under the epoch's policy; no numeric state is shared between
epochs.  The batch is held once, so retained trajectories never grow with
the epoch count.  A batch publishes its final policy exactly once, and only
after every requested epoch is confirmed.
"""
from dataclasses import dataclass
from .learner import TrainState, apply


@dataclass(frozen=True)
class EpochResult:
    """Confirmed outcome of one epoch.

    ``results`` holds the per-fragment frozen targets, advantages and
    gradients of this epoch; ``gradient`` is the transition-weighted batch
    gradient; ``theta``/``momentum``/``version``/``step`` describe the
    train state committed at the end of this epoch.
    """
    epoch: int
    results: tuple
    gradient: tuple
    momentum: tuple
    theta: tuple
    version: int
    step: int


class EpochSession:
    """Resumable multi-epoch training over one fixed batch.

    The session confirms epochs strictly in order.  A failure inside an
    epoch leaves the model and momentum exactly as they were at the start
    of that epoch, previously confirmed epochs stay confirmed, and the
    next ``run_epoch`` call retries the same epoch instead of advancing
    past it.  The batch is referenced once and never copied per epoch.
    """

    def __init__(self, state, fragments, epochs, lr=0.01, beta=0.9):
        if not isinstance(state, TrainState):
            raise TypeError('TrainState required')
        fragments = tuple(fragments)
        if not fragments:
            raise ValueError('empty batch')
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError('positive epoch count required')
        if lr <= 0 or not 0 <= beta < 1:
            raise ValueError('invalid update')
        self._fragments = fragments
        self._epochs = epochs
        self._lr = lr
        self._beta = beta
        self._state = state
        self._confirmed = []
        self._published = False

    @property
    def fragments(self):
        """The single retained copy of the input batch."""
        return self._fragments

    @property
    def epochs(self):
        return self._epochs

    @property
    def completed(self):
        return len(self._confirmed)

    @property
    def remaining(self):
        return self._epochs - len(self._confirmed)

    @property
    def done(self):
        return not self.remaining

    @property
    def state(self):
        """Train state at the start of the next epoch; the final state once done."""
        return self._state

    @property
    def results(self):
        """Confirmed per-epoch results, in order."""
        return tuple(self._confirmed)

    def run_epoch(self):
        """Confirm the next epoch and return its result.

        On any exception the session keeps the epoch-start model and
        momentum, keeps every previously confirmed epoch, and a later call
        retries this same epoch without advancing the epoch counter.
        """
        if self.done:
            raise ValueError('all epochs already confirmed')
        state, results, gradient = apply(self._state, self._fragments, self._lr, self._beta)
        confirmed = EpochResult(len(self._confirmed), results, gradient,
                                state.momentum, state.policy.theta,
                                state.policy.version, state.step)
        self._state = state
        self._confirmed.append(confirmed)
        return confirmed

    def run(self):
        """Confirm every remaining epoch in order.

        Returns the final train state and the confirmed per-epoch results.
        A failure stops the run at the failing epoch; calling ``run`` again
        resumes from that epoch's start, never from a later epoch.
        """
        while not self.done:
            self.run_epoch()
        return self._state, self.results

    def publish(self, publisher):
        """Publish the final policy once, only after every epoch is confirmed."""
        if not self.done:
            raise ValueError('unconfirmed epochs remain')
        if self._published:
            raise ValueError('final policy already published')
        publisher.publish(self._state.policy)
        self._published = True
        return self._state.policy


def update_epochs(state, fragments, epochs, lr=0.01, beta=0.9):
    """Run ``epochs`` baseline updates over one batch.

    Returns the final train state and the confirmed per-epoch results.
    """
    return EpochSession(state, fragments, epochs, lr, beta).run()
