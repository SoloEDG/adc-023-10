import gc
import unittest
from unittest import mock
from arl.model import Policy
from arl.sampling import Actor
from arl.fragments import Fragment, Transition, replay
from arl.correction import weights
from arl.targets import construct
from arl.learner import TrainState, apply, combine, frozen_loss, update
from arl.epochs import EpochSession, update_epochs
from arl.publication import Publisher
from arl.cli import run

SEED=30
ACTORS=8
EPISODES=128
MAX_STEPS=64

def batch(policy=None,seed=SEED):
    """128 full episodes, at most 64 steps each, sampled under seed 30."""
    policy=policy or Policy()
    out=[]
    for i in range(ACTORS):
        actor=Actor(i,seed=seed)
        for _ in range(EPISODES//ACTORS):
            out.append(actor.sample(policy,MAX_STEPS))
    return tuple(out)

def reference(state,fragments,epochs,lr=0.01,beta=0.9):
    """Same-semantics reference: copy the input and fully recompute every epoch."""
    current=state
    confirmed=[]
    for _ in range(epochs):
        copied=tuple(f for f in fragments)
        current,results=update(current,copied,lr,beta)
        confirmed.append((copied,results,combine(results),current))
    return current,confirmed

def assert_epoch_matches(case,got,want):
    _,results,gradient,state=want
    for g,w in zip(got.results,results):
        for x,y in zip(g.targets,w.targets):
            case.assertAlmostEqual(x,y,delta=1e-10)
        for x,y in zip(g.advantages,w.advantages):
            case.assertAlmostEqual(x,y,delta=1e-10)
        for x,y in zip(g.gradient,w.gradient):
            case.assertAlmostEqual(x,y,delta=1e-9)
    for x,y in zip(got.gradient,gradient):
        case.assertAlmostEqual(x,y,delta=1e-9)
    for x,y in zip(got.theta,state.policy.theta):
        case.assertAlmostEqual(x,y,delta=1e-9)
    for x,y in zip(got.momentum,state.momentum):
        case.assertAlmostEqual(x,y,delta=1e-9)

class MultiEpoch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fragments=batch()

    def test_batch_contract(self):
        fs=self.fragments
        self.assertEqual(len(fs),EPISODES)
        for f in fs:
            self.assertLessEqual(len(f.rows),MAX_STEPS)
            last=f.rows[-1]
            self.assertTrue(last.terminated or last.truncated)
        self.assertTrue(all(f.version==0 for f in fs))

    def test_reference_match_onpolicy_start(self):
        # Behavior version equals the initial target policy version; later
        # epochs diverge from it as the target policy keeps updating.
        fs=self.fragments
        for epochs in (1,2,3,4):
            state=TrainState()
            final,confirmed=update_epochs(state,fs,epochs)
            want_state,want=reference(state,fs,epochs)
            self.assertEqual(final,want_state)
            self.assertEqual(len(confirmed),epochs)
            for e,(got,held) in enumerate(zip(confirmed,want)):
                self.assertEqual(got.epoch,e)
                self.assertEqual(got.version,e+1)
                self.assertEqual(got.step,e+1)
                self.assertEqual(len(got.results),len(fs))
                assert_epoch_matches(self,got,held)
            # Epoch 1 is on-policy: rho=c=1 collapses targets to observed returns.
            first=confirmed[0]
            for f,r in zip(fs,first.results):
                g=replay(state.policy,f)[4];expected=[]
                for row in reversed(f.rows):
                    g=row.reward+(0 if row.terminated else .97*g)
                    expected.append(g)
                for x,z in zip(r.targets,reversed(expected)):
                    self.assertAlmostEqual(x,z,places=12)
            if epochs>1:
                # Later epochs are off-policy against the frozen behavior rows.
                f=fs[0]
                _,_,logp,_,_=replay(Policy(1,confirmed[0].theta),f)
                rho,_=weights(logp,tuple(x.behavior_logp for x in f.rows))
                self.assertTrue(any(abs(x-1)>1e-12 for x in rho))

    def test_reference_match_offpolicy_start(self):
        # Behavior version and probabilities differ from every epoch's target.
        fs=self.fragments
        theta=(0.5,0.6,-0.2,0.8,0.2,0.7,-0.1)
        state=TrainState(Policy(3,theta),(0.01,)*7,7)
        for epochs in (1,2,3,4):
            final,confirmed=update_epochs(state,fs,epochs)
            want_state,want=reference(state,fs,epochs)
            self.assertEqual(final,want_state)
            for e,(got,held) in enumerate(zip(confirmed,want)):
                self.assertEqual(got.version,state.policy.version+e+1)
                self.assertTrue(all(f.version<state.policy.version+e+1 for f in fs))
                assert_epoch_matches(self,got,held)
            f=fs[0]
            _,_,logp,_,_=replay(state.policy,f)
            self.assertNotEqual(logp,tuple(x.behavior_logp for x in f.rows))
            rho,_=weights(logp,tuple(x.behavior_logp for x in f.rows))
            self.assertTrue(any(abs(x-1)>1e-12 for x in rho))

    def test_recurrent_state_reinterpreted_each_epoch(self):
        fs=self.fragments
        session=EpochSession(TrainState(),fs,4)
        policies=[]
        while not session.done:
            policies.append(session.state.policy)
            session.run_epoch()
        for policy,got in zip(policies,session.results):
            for f,r in zip(fs,got.results):
                # Same observation history, re-interpreted under this epoch's policy.
                _,_,logp,values,boot=replay(policy,f)
                rho,c=weights(logp,tuple(x.behavior_logp for x in f.rows))
                y,adv=construct(f.rows,values,boot,rho,c)
                self.assertEqual(r.targets,y)
                self.assertEqual(r.advantages,adv)
        # No other epoch's numeric state can pass for the current epoch's result.
        for e in range(1,len(policies)):
            self.assertNotEqual(policies[e-1].theta,policies[e].theta)
            f=fs[0]
            _,_,logp,values,boot=replay(policies[e-1],f)
            rho,c=weights(logp,tuple(x.behavior_logp for x in f.rows))
            y,_=construct(f.rows,values,boot,rho,c)
            self.assertNotEqual(session.results[e].results[0].targets,y)

    def test_frozen_targets_within_epoch(self):
        fs=self.fragments
        session=EpochSession(TrainState(),fs,2)
        session.run_epoch()
        start=session.state
        got=session.run_epoch()
        f=fs[0];r=got.results[0]
        for j,g in enumerate(r.gradient):
            a=list(start.policy.theta);b=list(start.policy.theta)
            a[j]+=1e-6;b[j]-=1e-6
            numerical=(frozen_loss(Policy(0,tuple(a)),f,r.targets,r.advantages)
                -frozen_loss(Policy(0,tuple(b)),f,r.targets,r.advantages))/2e-6
            self.assertAlmostEqual(g,numerical,places=7)

    def test_retry_after_failure(self):
        fs=self.fragments
        session=EpochSession(TrainState(),fs,3)
        first=session.run_epoch()
        start=session.state
        calls={'n':0}
        real=apply
        def flaky(*args,**kwargs):
            calls['n']+=1
            if calls['n']==1:
                raise RuntimeError('injected epoch failure')
            return real(*args,**kwargs)
        with mock.patch('arl.epochs.apply',flaky):
            with self.assertRaises(RuntimeError):
                session.run_epoch()
            self.assertEqual(session.state,start)
            self.assertEqual(session.completed,1)
            self.assertEqual(session.results,(first,))
            retry=session.run_epoch()
            self.assertEqual(retry.epoch,1)
            self.assertEqual(session.completed,2)
            session.run()
        self.assertTrue(session.done)
        clean,_=update_epochs(TrainState(),fs,3)
        self.assertEqual(session.state,clean)
        self.assertEqual(session.state.step,3)

    def test_invalid_batch_failure(self):
        fs=self.fragments
        future=Actor(99,seed=SEED).sample(Policy(5),4)
        state=TrainState()
        session=EpochSession(state,fs+(future,),2)
        with self.assertRaises(ValueError):
            session.run_epoch()
        self.assertEqual(session.state,state)
        self.assertEqual(session.completed,0)
        with self.assertRaises(ValueError):
            session.run_epoch()
        self.assertEqual(session.completed,0)
        self.assertEqual(session.state,state)

    def test_publish_after_all_epochs_only(self):
        fs=self.fragments
        publication=Publisher(Policy())
        session=EpochSession(TrainState(),fs,3)
        session.run_epoch()
        with self.assertRaises(ValueError):
            session.publish(publication)
        self.assertEqual(publication.snapshot().version,0)
        session.run()
        final=session.publish(publication)
        self.assertEqual(final.version,3)
        self.assertEqual(publication.snapshot(),final)
        with self.assertRaises(ValueError):
            session.publish(publication)

    def test_trajectory_retention_flat(self):
        fs=self.fragments
        n=sum(len(f.rows) for f in fs)
        session=EpochSession(TrainState(),fs,4)
        self.assertEqual(len(session.fragments),EPISODES)
        self.assertTrue(all(a is b for a,b in zip(session.fragments,fs)))
        gc.collect()
        before=(sum(isinstance(o,Transition) for o in gc.get_objects()),
                sum(isinstance(o,Fragment) for o in gc.get_objects()))
        kept=[update_epochs(TrainState(),fs,e) for e in (1,2,3,4)]
        gc.collect()
        after=(sum(isinstance(o,Transition) for o in gc.get_objects()),
               sum(isinstance(o,Fragment) for o in gc.get_objects()))
        self.assertEqual(before,after)
        self.assertLessEqual(after[0],n)
        self.assertLessEqual(after[1],EPISODES)
        for _,confirmed in kept:
            for got in confirmed:
                self.assertEqual(len(got.results),EPISODES)
                for r in got.results:
                    self.assertIsInstance(r.targets,tuple)

    def test_validation(self):
        fs=self.fragments
        with self.assertRaises(ValueError):EpochSession(TrainState(),fs,0)
        with self.assertRaises(ValueError):EpochSession(TrainState(),fs,-1)
        with self.assertRaises(ValueError):EpochSession(TrainState(),fs,True)
        with self.assertRaises(ValueError):EpochSession(TrainState(),(),1)
        with self.assertRaises(ValueError):EpochSession(TrainState(),fs,1,lr=0)
        with self.assertRaises(ValueError):EpochSession(TrainState(),fs,1,beta=1)
        with self.assertRaises(TypeError):EpochSession(None,fs,1)
        with self.assertRaises(ValueError):update_epochs(TrainState(),fs,0)
        s=EpochSession(TrainState(),fs,1);s.run()
        with self.assertRaises(ValueError):s.run_epoch()

    def test_deterministic(self):
        fs=self.fragments
        self.assertEqual(update_epochs(TrainState(),fs,4),update_epochs(TrainState(),fs,4))

    def test_cli_epochs(self):
        a=run(epochs=3);b=run(epochs=3)
        self.assertEqual(a['reports'],b['reports'])
        self.assertEqual(a['theta'],b['theta'])
        self.assertEqual([r['version'] for r in a['reports']],[3,6,9,12])
        for r in a['reports']:
            self.assertEqual(len(r['epoch_losses']),3)
            self.assertEqual(r['loss'],r['epoch_losses'][-1])

if __name__=='__main__':unittest.main()
