import unittest
import torch

from models.image.frequency import fit, scales, spectrum
from scripts.frequency_experiment import fuse, select


class FrequencyTests(unittest.TestCase):
    def test_pooling_and_class_token(self):
        tokens=torch.arange(197.).reshape(1,197,1)
        full,small,tiny=scales(tokens)
        self.assertEqual([x.shape[1] for x in (full,small,tiny)],[197,50,5])
        self.assertEqual(small[0,1,0].item(),16)
        self.assertEqual(tiny[0,1,0].item(),91)
        for tensor in (small,tiny):
            self.assertTrue(torch.equal(tokens[:,0],tensor[:,0]))
        with self.assertRaises(ValueError):
            list(scales(tokens[:,:196]))

    def test_spectrum_finite_and_sensitive(self):
        pixels=torch.zeros(2,3,224,224)
        pixels[1,:,:,::2]=1
        features=spectrum(pixels)
        self.assertTrue(torch.isfinite(features).all())
        self.assertFalse(torch.allclose(features[0],features[1]))
        self.assertEqual(features.shape,(2,891))

    def test_preprocessing_fit_train_only(self):
        x=torch.tensor([[-1.,0.],[1.,0.]])
        y=torch.tensor([0.,1.])
        head,history=fit((x,y),(x*20+3,1-y),epochs=4)
        self.assertEqual(history["epoch"],0)
        self.assertTrue(torch.equal(head.mean,x.mean(0)))
        self.assertTrue(torch.isfinite(head(x)).all())

    def test_fusion_validation_only(self):
        rows=[dict(split="validation",label="fake",multiscale=.9,spectrum=.2),
              dict(split="validation",label="real",multiscale=.1,spectrum=.8)]
        weight=select(rows)
        self.assertEqual(weight,1)
        fuse(rows,.5)
        self.assertAlmostEqual(rows[0]["fake_score"],.55)
        rows[-1]["split"]="test"
        with self.assertRaises(ValueError):
            select(rows)

    def test_coverage_fit_rejects_holdout(self):
        from scripts.frequency_experiment import coverage_limits
        rows=[dict(split="validation",label="fake",fake_score=.7),
              dict(split="validation",label="real",fake_score=.2)]
        low,high=coverage_limits(rows,"fake_score")
        self.assertLess(low,high)
        self.assertTrue(.2<=low<high<=.7)
        rows[0]["split"]="external"
        with self.assertRaises(ValueError):
            coverage_limits(rows,"fake_score")
