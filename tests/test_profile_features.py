from pathlib import Path
import sys
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts/resilient_v2'))
from carbonglobe.profile_data import age_profile,initial_features,restore_future,tree_features,OFFSET,FACTOR


class ProfileFeatures(unittest.TestCase):
    def setUp(self):
        self.y=np.arange(3*15*7,dtype='float32').reshape(3,15,7)/10
        self.stats={'y_mean':np.zeros(7,dtype='float32'),'y_std':np.ones(7,dtype='float32')}

    def test_profile_is_known_initial_values_in_declared_order(self):
        p=age_profile(self.y)
        np.testing.assert_array_equal(p[:,:15],self.y[:,:,0])
        np.testing.assert_array_equal(p[:,15:],self.y[:,:,1])
        x,base=initial_features(self.y,self.stats,'profile')
        np.testing.assert_array_equal(x[:,7:],np.repeat(p,15,axis=0))
        np.testing.assert_array_equal(x[:,:7],self.y.reshape(-1,7))
        c,b=initial_features(self.y,self.stats,'control')
        np.testing.assert_array_equal(c[:,7:],0)
        np.testing.assert_array_equal(c[:,:7],x[:,:7])
        np.testing.assert_array_equal(base,b)

    def test_sibling_context_does_not_mix_sites(self):
        x,_=initial_features(self.y,self.stats,'profile')
        changed=self.y.copy();changed[1,4,0]+=10
        q,_=initial_features(changed,self.stats,'profile')
        np.testing.assert_array_equal(x[:15,7:],q[:15,7:])
        np.testing.assert_array_equal(x[30:,7:],q[30:,7:])
        self.assertTrue(np.all(q[15:30,11]-x[15:30,11]>9.9))

    def test_inverse_preserves_flux_sign_and_matches_known_encoding(self):
        y=self.y.copy();y[:,:,5]-=20
        z=y.astype('float64')*FACTOR+OFFSET
        np.testing.assert_array_equal(restore_future(z),y)
        self.assertLess(float(restore_future(z)[:,:,5].min()),0)

    def test_tree_gather_keeps_site_age_alignment(self):
        base=np.arange(45*416,dtype='float32').reshape(45,416)
        p=age_profile(self.y)
        rows=np.array([30,0,29,15,44])
        x=tree_features(base,p,rows,'profile')
        np.testing.assert_array_equal(x[:,:416],base[rows])
        np.testing.assert_array_equal(x[:,416:],p[rows//15])
        np.testing.assert_array_equal(tree_features(base,p,rows,'control')[:,416:],0)
        np.testing.assert_array_equal(tree_features(base,p,15,'profile'),tree_features(base,p,[15],'profile')[0])


if __name__=='__main__':unittest.main()
