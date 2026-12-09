import unittest
import numpy as np
from experiment import Policy, state, rollout, lazy_predict, N, C

class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.p=np.random.default_rng(1).dirichlet(np.ones(C),size=(12,N))

    def test_unqueried_predictions_never_enter_state(self):
        mask=np.zeros((12,N));mask[:,0]=1
        changed=self.p.copy();changed[:,1:]=99
        np.testing.assert_array_equal(state(self.p,mask),state(changed,mask))

    def test_stop_executes_only_first_model(self):
        policy=Policy(7);policy.w[2][:]=0;policy.w[3][:]=[-100,-100,-100,-100];policy.w[3][0]=100
        out,mask,_,orders=rollout(policy,self.p)
        np.testing.assert_allclose(out,self.p[:,0]);self.assertTrue(np.all(mask.sum(1)==1))
        class Model:
            def __init__(self,fail=False):self.fail=fail
            def predict_proba(self,x):
                if self.fail:raise AssertionError('Skipped classifier was executed')
                return np.ones((1,C))/C
        _,order=lazy_predict([Model(),Model(True),Model(True),Model(True)],policy,np.zeros(64))
        self.assertEqual(order,[0])

    def test_queries_update_state_without_duplicates(self):
        policy=Policy(7);policy.w[2][:]=0;policy.w[3][:]=[-100,3,2,1]
        out,mask,_,orders=rollout(policy,self.p)
        np.testing.assert_allclose(out,self.p.mean(1));self.assertTrue(np.all(mask==1))
        self.assertTrue(all(o==[0,1,2,3] for o in orders))

    def test_policy_probabilities_are_valid(self):
        mask=np.ones((12,N));mask[:,3]=0
        _,q=Policy(7).forward(state(self.p,mask),mask)
        np.testing.assert_allclose(q.sum(1),1)
        np.testing.assert_array_equal(q[:,1:3],0)

if __name__=='__main__': unittest.main()
