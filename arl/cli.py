import json
import time
from .learner import TrainState
from .epochs import EpochSession
from .publication import Publisher
from .handoff import Samplers

def run(actors=2,rounds=4,length=8,epochs=1):
    state=TrainState();publication=Publisher(state.policy)
    reports=[];start=time.perf_counter()
    with Samplers(actors,rounds,length) as sampling:
        for r in range(rounds):
            # Alternating old/new snapshots exercises genuine behavior lag.
            chosen=publication.snapshot() if r%2==0 else old
            old=publication.snapshot()
            sampling.dispatch(chosen)
            batch=[sampling.receive() for _ in range(actors)]
            batch.sort(key=lambda f:f.identity)
            # Every epoch of this batch is confirmed before the final policy
            # is published to the samplers, and it is published exactly once.
            session=EpochSession(state,batch,epochs)
            state,confirmed=session.run()
            session.publish(publication)
            losses=[[x.loss for x in e.results] for e in confirmed]
            reports.append({'step':state.step,'version':state.policy.version,
                'behavior_versions':[f.version for f in batch],
                'identities':[f.identity for f in batch],
                'transitions':sum(x.count for x in confirmed[-1].results),
                'loss':losses[-1],'epoch_losses':losses})
        pids=sorted(sampling.pids)
    return {'sampler_pids':pids,'reports':reports,'theta':state.policy.theta,
            'momentum':state.momentum,'seconds':time.perf_counter()-start}

if __name__=='__main__':print(json.dumps(run(),indent=2))
