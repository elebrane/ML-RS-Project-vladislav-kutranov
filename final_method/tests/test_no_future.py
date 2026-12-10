"""Features at a cutoff must not change when every row dated on/after the cutoff is deleted."""
import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import Data, day, PKG, OFFICIAL_CUTOFF
import features


class NoFuture(unittest.TestCase):
    def test_truncation_invariance(self):
        D = Data()
        users = (PKG / 'users.txt').read_text().split()
        for cutoff, us in ((OFFICIAL_CUTOFF, users), ('2021-05-01', users[:200])):
            c = day(cutoff)
            full, _ = features.build(D, cutoff, users=us, labels=False)
            keep = (D.tx, D.ai, D.ci, D.price, D.first_price_day)
            D.tx, D.ai, D.ci = D.tx[D.tx.day < c], D.ai[D.ai.day < c], D.ci[D.ci.day < c]
            D.price = D.price[D.price.index < c]
            D.first_price_day = np.where(D.first_price_day < c, D.first_price_day, 10 ** 9)
            cut, _ = features.build(D, cutoff, users=us, labels=False)
            D.tx, D.ai, D.ci, D.price, D.first_price_day = keep
            self.assertEqual(full.shape, cut.shape)
            np.testing.assert_array_equal(full.to_numpy(float), cut.to_numpy(float))


if __name__ == '__main__':
    unittest.main()
