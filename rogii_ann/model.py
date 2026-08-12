"""PyTorch ANN, dataset, training with early stopping, and checkpointing."""
import copy, random
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

class WellDataset(Dataset):
    def __init__(self, x, y): self.x=torch.tensor(x, dtype=torch.float32); self.y=torch.tensor(y, dtype=torch.float32).view(-1,1)
    def __len__(self): return len(self.x)
    def __getitem__(self, i): return self.x[i], self.y[i]

class TVTNet(nn.Module):
    def __init__(self, n_features, hidden=(256,128,64,32), dropout=.15):
        super().__init__(); layers=[]; last=n_features
        for width in hidden:
            layers += [nn.Linear(last,width), nn.BatchNorm1d(width), nn.LeakyReLU(), nn.Dropout(dropout)]; last=width
        layers.append(nn.Linear(last,1)); self.net=nn.Sequential(*layers)
    def forward(self,x): return self.net(x)

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def train_ann(x_train, y_train, x_val, y_val, config):
    device = "cuda" if torch.cuda.is_available() else "cpu"; model=TVTNet(x_train.shape[1],config.hidden_sizes,config.dropout).to(device)
    train=DataLoader(WellDataset(x_train,y_train), batch_size=config.batch_size, shuffle=True)
    opt=torch.optim.Adam(model.parameters(),lr=config.lr,weight_decay=1e-5); scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=4,factor=.5)
    best, best_state, wait, hist = float("inf"), None, 0, {"loss":[],"rmse":[]}
    for epoch in range(config.epochs):
        model.train(); losses=[]
        for x,y in train:
            x,y=x.to(device),y.to(device); opt.zero_grad(); loss=nn.functional.mse_loss(model(x),y); loss.backward(); opt.step(); losses.append(loss.item())
        model.eval()
        with torch.no_grad(): pred=model(torch.tensor(x_val,dtype=torch.float32,device=device)).cpu().numpy().ravel()
        rmse=float(np.sqrt(np.mean((pred-y_val)**2))); scheduler.step(rmse); hist["loss"].append(np.mean(losses)); hist["rmse"].append(rmse)
        print(f"epoch {epoch+1:03d} | train MSE {hist['loss'][-1]:.4f} | val RMSE {rmse:.3f}")
        if rmse < best: best,best_state,wait=rmse,copy.deepcopy(model.state_dict()),0
        else: wait+=1
        if wait >= config.patience: print("Early stopping."); break
    model.load_state_dict(best_state); return model, hist, best, device
