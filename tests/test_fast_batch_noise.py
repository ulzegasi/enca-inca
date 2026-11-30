"""Noise precision, reproducibility, legacy compatibility and decoder alignment."""
import sys
import types
import unittest
from unittest.mock import patch
import numpy as np
from src.generators import DataGenerator_SolarDynamo_SDDE_Canonical as Generator


class FastBatchNoiseTest(unittest.TestCase):
    def make(self, **kwargs):
        return Generator(Tobs=3, Twarmup=2, dt=.1, model='original', **kwargs)

    def test_legacy_seeded_inputs_unchanged(self):
        g=self.make(); ref=self.make()
        theta,params,noise=g._prepare_batch_inputs(4,50)
        expected_theta=[]; expected_noise=[]
        for _ in range(4):
            expected_theta.append(ref._sample_theta())
            expected_noise.append(ref.prng.normal(0,1,50).astype(np.float32))
        np.testing.assert_array_equal(theta,expected_theta)
        np.testing.assert_array_equal(params,expected_theta)
        np.testing.assert_array_equal(noise,expected_noise)

    def test_fast_reproducible_and_float32_valued(self):
        a=self.make(batch_noise_mode='fast');b=self.make(batch_noise_mode='fast')
        first=a._prepare_batch_inputs(4,50)
        for x,y in zip(first,b._prepare_batch_inputs(4,50)):
            np.testing.assert_array_equal(x,y)
        noise=first[2]
        self.assertEqual(noise.dtype,np.float64)
        np.testing.assert_array_equal(noise,noise.astype(np.float32).astype(np.float64))
        self.assertFalse(np.array_equal(noise,a._prepare_batch_inputs(4,50)[2]))

    def test_normal_moments_and_independent_rows(self):
        _,_,noise=self.make(batch_noise_mode='fast')._prepare_batch_inputs(2,500000)
        self.assertLess(abs(noise.mean()),.005)
        self.assertLess(abs(noise.var()-1),.01)
        self.assertLess(abs(np.corrcoef(noise)[0,1]),.01)

    def test_decoder_receives_exact_simulator_noise_and_phase(self):
        for model,infer_phase in [('original',False),('jupiter',False),('jupiter',True)]:
            with self.subTest(model=model,infer_phase=infer_phase):
                captured={}
                def simulate(theta,eps,**kwargs):
                    captured.update(theta=theta.copy(),eps=eps.copy())
                    return np.zeros((len(theta),3))
                parent=types.ModuleType('sdde_model');parent.sn_from_noise_batch=simulate
                jupiter=types.ModuleType('sdde_model.solar_dynamo_jupiter')
                jupiter.sn_from_noise_batch=simulate;jupiter.JUPITER_ORBITAL_PERIOD_YEARS=11.86
                g=Generator(Tobs=3,Twarmup=2,dt=.1,model=model,infer_phase=infer_phase,
                            batch_noise_mode='fast',num_noise_channels=2)
                with patch.dict(sys.modules,{'sdde_model':parent,'sdde_model.solar_dynamo_jupiter':jupiter}):
                    x,params,noise=g.sample_batch(4)
                np.testing.assert_array_equal(noise[:,:,0],captured['eps'][:,20::10].astype(np.float32))
                np.testing.assert_array_equal(noise[:,:,0],noise[:,:,1])
                np.testing.assert_array_equal(params,captured['theta'][:,:params.shape[1]].astype(np.float32))
                self.assertEqual(params.shape[1],5 if model=='original' else 7 if infer_phase else 6)
                self.assertEqual(x.shape,(4,3,1))


if __name__=='__main__': unittest.main()
