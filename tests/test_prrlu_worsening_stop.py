"""Validation worsening must stop at the current TT without snapshot storage."""

import hashlib
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from metrics.masks import prrlu_ttcross as cross


class WorseningMonitorTest(unittest.TestCase):
    def test_three_significant_increases_and_noise_band(self):
        monitor=cross._WorseningMonitor(3,.01,1)
        errors=[1.,1.005,1.011,1.015,1.023,1.025,1.035]
        stopped=[monitor.update(e,s) for s,e in enumerate(errors,1)]
        self.assertEqual(stopped,[False]*6+[True])
        self.assertFalse(hasattr(monitor,'__dict__'))
        self.assertEqual(monitor.increases,3)

    def test_significant_improvement_resets_the_count(self):
        monitor=cross._WorseningMonitor(3,.01,1)
        errors=[1.,1.1,1.2,.8,.9,1.,1.1]
        stopped=[monitor.update(e,s) for s,e in enumerate(errors,1)]
        self.assertEqual(stopped,[False]*6+[True])

    def test_warmup_and_validation_rank_readiness(self):
        monitor=cross._WorseningMonitor(1,.01,5)
        for sweep in range(1,5):self.assertFalse(monitor.update(float(sweep),sweep))
        self.assertFalse(monitor.update(5.,5,False))
        self.assertFalse(monitor.update(6.,6))
        self.assertTrue(monitor.update(7.,7))


class LastIterateTest(unittest.TestCase):
    def setUp(self):
        self.grid=np.random.default_rng(41).normal(size=(2,)*10)
        self.iv=np.zeros((4,10),dtype=np.int64)

    def oracle(self,indices):return self.grid[tuple(indices.T)]

    def test_returns_stopping_iterate_and_releases_previous_cores(self):
        errors=[1.,.8,.5,.4,.3,.31,.32,.33]
        fingerprints=[]
        previous=[]
        def fingerprint(cores):
            digest=hashlib.sha256()
            for g in cores:digest.update(g.tobytes())
            return digest.hexdigest()
        def validation(cores,indices):
            current=fingerprint(cores)
            if fingerprints and current!=fingerprints[-1]:
                self.assertTrue(all(ref() is None for ref in previous))
            previous[:]=[weakref.ref(g) for g in cores]
            fingerprints.append(current)
            error=errors[min(len(fingerprints)-1,len(errors)-1)]
            return np.full(len(indices),1+error)
        with patch.object(cross,'evaluate',new=validation):
            result=cross.fit(self.oracle,[2]*10,max_rank=25,max_sweeps=12,
                             rtol=0.,atol=0.,seed=7,dtype=np.float64,
                             I_vld=self.iv,y_vld=np.ones(4),e_vld=0.,
                             worsening_patience=3,worsening_rtol=.01,
                             worsening_min_sweeps=5)
        self.assertEqual(result.stop_reason,'error_worsening')
        self.assertEqual(result.sweeps,8)
        self.assertEqual(result.returned_iterate,'last')
        self.assertEqual(result.worsening_increases,3)
        self.assertEqual(fingerprint(result.cores),fingerprints[7])
        self.assertNotEqual(fingerprint(result.cores),fingerprints[4])
        self.assertEqual(result.ranks,result.rank_history[-1])
        self.assertEqual(result.relative_validation_error,result.validation_history[-1][1])

    def test_disabled_rule_preserves_sweep_limit(self):
        counter=[0]
        def validation(cores,indices):
            counter[0]+=1
            return np.full(len(indices),1.+counter[0])
        with patch.object(cross,'evaluate',new=validation):
            result=cross.fit(self.oracle,[2]*10,max_rank=25,max_sweeps=8,
                             rtol=0.,seed=7,I_vld=self.iv,y_vld=np.ones(4),e_vld=0.)
        self.assertEqual(result.stop_reason,'sweep_limit')
        self.assertEqual(result.sweeps,8)

    def test_requires_validation_and_valid_parameters(self):
        with self.assertRaisesRegex(ValueError,'requires'):
            cross.fit(self.oracle,[2]*10,worsening_patience=3)
        for kwargs in ({'worsening_patience':0},{'worsening_rtol':1.},
                       {'worsening_min_sweeps':0}):
            with self.assertRaises(ValueError):cross.fit(self.oracle,[2]*10,**kwargs)


if __name__=='__main__':unittest.main()
