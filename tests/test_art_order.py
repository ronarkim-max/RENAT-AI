import unittest
import numpy as np

from genesis import art_order as order
from genesis.art_perception import InsufficientEvidence
from scripts.art_order_bench import permutations


class DetailOrder(unittest.TestCase):
    def test_true_cycles(self):
        c=np.full((64,64),.4)
        np.fill_diagonal(c,.02)
        c[1,0]=.014
        self.assertTrue(order.assess(c)["consistent"])  # nearest alone loses a valid take
        c[0,2]=.022
        c[2,1]=.023
        self.assertFalse(order.assess(c)["consistent"])  # no pair swap is cheaper
        c[2,1]=.024
        self.assertFalse(order.assess(c)["consistent"])  # ties do not prove order

    def test_incompatible_or_blank(self):
        with self.assertRaises(InsufficientEvidence):
            order.costs(np.zeros((64,100,160,4),np.uint8),np.zeros((64,240,384,4),np.uint8))
        with self.assertRaises(InsufficientEvidence):
            order.assess(np.full((64,64),np.nan))
        c=np.eye(64)*.06+.4*(1-np.eye(64))
        self.assertFalse(order.assess(c)["consistent"])

    def test_pixels_and_repetition(self):
        grid=np.random.default_rng(750).integers(0,256,(64,20,32,4),dtype=np.uint8)
        coarse=grid.repeat(5,axis=1).repeat(5,axis=2)
        detail=grid.repeat(12,axis=1).repeat(12,axis=2)
        c=order.costs(coarse,detail)
        self.assertTrue(order.assess(c)["consistent"])
        for label,indices in permutations():
            self.assertFalse(order.assess(c[:,indices])["consistent"],label)
        detail[31]=detail[33]
        with self.assertRaises(InsufficientEvidence):
            order.verify(coarse,detail)
