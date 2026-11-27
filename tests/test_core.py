import unittest
from sceneclass.core import *

class TrainingModeTests(unittest.TestCase):
    def test_freezing_and_batchnorm(self):
        model = build('frozen', 6, False)
        self.assertTrue(all(n.startswith('fc.') for n,p in model.named_parameters() if p.requires_grad))
        train_mode(model, 'frozen')
        self.assertTrue(all(not m.training for m in model.modules() if isinstance(m, nn.BatchNorm2d)))

    def test_partial_layers(self):
        model = build('partial', 6, False)
        names = [n for n,p in model.named_parameters() if p.requires_grad]
        self.assertTrue(any(n.startswith('layer4.') for n in names))
        self.assertTrue(all(n.startswith(('layer4.', 'fc.')) for n in names))
