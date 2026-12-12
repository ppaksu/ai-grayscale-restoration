"""Train the corrected candidate-fusion model without touching the baseline."""
from __future__ import annotations
import argparse
import json
import random
import torch
from torch.nn import functional as F

from ai.models import AdaptiveFusionNet
from ai.pretrained import WEIGHTS, device
from ai.train import patches, fusion_examples
from restoration.io import load_sample


def edge_loss(pred, target):
    dx=F.l1_loss(pred[:,:,:,1:]-pred[:,:,:,:-1], target[:,:,:,1:]-target[:,:,:,:-1])
    dy=F.l1_loss(pred[:,:,1:,:]-pred[:,:,:-1,:], target[:,:,1:,:]-target[:,:,:-1,:])
    return (dx+dy)/2


def train(kind, train_patches, val_patches, epochs):
    x,c,y=fusion_examples(train_patches,kind,611 if kind=="noise" else 612)
    vx,vc,vy=fusion_examples(val_patches,kind,811 if kind=="noise" else 812)
    model=AdaptiveFusionNet().to(device())
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.0001)
    best=float("inf");best_record={}
    for epoch in range(epochs):
        model.train()
        for inds in torch.randperm(len(x)).split(16):
            pred,_,residual=model(x[inds].to(device()),c[inds].to(device()))
            target=y[inds].to(device())
            loss=F.l1_loss(pred,target)+.1*edge_loss(pred,target)+.001*residual.abs().mean()
            optimizer.zero_grad();loss.backward();optimizer.step()
        model.eval()
        with torch.inference_mode():
            losses=[];weights=[];residuals=[]
            for inds in torch.arange(len(vx)).split(16):
                pred,w,res=model(vx[inds].to(device()),vc[inds].to(device()))
                losses.append(F.l1_loss(pred,vy[inds].to(device()),reduction="sum").item())
                weights.append(w.mean(dim=(0,2,3)).cpu())
                residuals.append(res.abs().mean().item())
        mae=sum(losses)/vy.numel()*255
        if mae<best:
            best=mae
            best_record={"best_epoch":epoch+1,"validation_mae":mae,
                         "candidate_mae":[F.l1_loss(vc[:,i:i+1],vy).item()*255 for i in range(3)],
                         "mean_weights":torch.stack(weights).mean(0).tolist(),
                         "mean_abs_residual":sum(residuals)/len(residuals),
                         "validation_count":len(vx)}
            torch.save({k:v.cpu() for k,v in model.state_dict().items()},WEIGHTS/f"adaptive_{kind}.pt")
    return best_record


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--epochs",type=int,default=30)
    parser.add_argument("--train-patches",type=int,default=700)
    parser.add_argument("--val-patches",type=int,default=120)
    args=parser.parse_args()
    torch.manual_seed(20261211);random.seed(20261211)
    training=patches([load_sample("Pentagon"),load_sample("Snow")],args.train_patches,64,111)
    validation=patches([load_sample("Lena")],args.val_patches,64,112)
    record={"sources":{"training":["Pentagon","Snow"],"validation":["Lena"]},
            "seed":20261211,"epochs":args.epochs}
    for kind in ("noise","lowlight"):
        record[kind]=train(kind,training,validation,args.epochs)
        print(kind,record[kind],flush=True)
    (WEIGHTS/"adaptive_training_metrics.json").write_text(json.dumps(record,indent=2),encoding="utf-8")

if __name__=="__main__":main()
