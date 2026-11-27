import copy
import time
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import f1_score, confusion_matrix

def build(mode, n_classes, pretrained):
    if mode == 'cnn':
        return nn.Sequential(nn.Conv2d(3,16,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32,n_classes))
    if mode not in ['frozen', 'partial', 'full']:
        raise ValueError('Unknown training mode')
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    for name, parameter in model.named_parameters():
        parameter.requires_grad = mode == 'full' or (mode == 'partial' and name.startswith('layer4.'))
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model

def train_mode(model, mode):
    model.train()
    # Frozen BatchNorm statistics are kept fixed independently of requires_grad.
    if mode in ['frozen', 'partial']:
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

def evaluate(model, loader):
    model.eval()
    labels, predictions = [], []
    with torch.inference_mode():
        for x, y in loader:
            labels.extend(y.tolist())
            predictions.extend(model(x).argmax(1).tolist())
    return {'accuracy': float(np.mean(np.array(labels) == predictions)),
            'macro_f1': float(f1_score(labels, predictions, average='macro', zero_division=0)),
            'confusion_matrix': confusion_matrix(labels, predictions).tolist()}

def run(data):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    if data.get('image_root'):
        weights = models.ResNet18_Weights.DEFAULT
        transform = weights.transforms()
        # Fixed preprocessing for all partitions; no augmentation confound.
        splits = [datasets.ImageFolder(str(data['image_root']) + '/' + split, transform=transform) for split in ['train','val','test']]
        if any(s.class_to_idx != splits[0].class_to_idx for s in splits):
            raise ValueError('Class directories must match across splits')
        n_classes = len(splits[0].classes)
    else:
        # A small synthetic smoke dataset, not Intel scene images.
        n_classes = 3
        splits = []
        for n in [72,24,24]:
            y = torch.arange(n) % n_classes
            x = torch.rand(n,3,32,32) * .15
            x[torch.arange(n), y] += .7
            splits.append(TensorDataset(x, y))
    loaders = [DataLoader(s, batch_size=24, shuffle=i == 0) for i,s in enumerate(splits)]
    model = build(data['mode'], n_classes, data['pretrained'])
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=data['learning_rate'])
    best, state, history = -1, None, []
    start = time.perf_counter()
    for epoch in range(data['epochs']):
        train_mode(model, data['mode'])
        losses = []
        for x,y in loaders[0]:
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        validation = evaluate(model, loaders[1])
        history.append({'epoch':epoch + 1, 'train_loss':float(np.mean(losses)), 'val_accuracy':validation['accuracy']})
        if validation['accuracy'] > best:
            best, state = validation['accuracy'], copy.deepcopy(model.state_dict())
    if state is None:
        raise ValueError('At least one training epoch is required')
    model.load_state_dict(state)
    return {'dataset':'supplied ImageFolder' if data.get('image_root') else 'synthetic color smoke test',
            'mode':data['mode'], 'pretrained':data['pretrained'], 'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
            'training_seconds':time.perf_counter() - start, 'history':history, 'test':evaluate(model, loaders[2])}
