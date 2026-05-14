import numpy as np
import torch
from torch.optim import Adam
from sklearn import metrics
from tqdm import tqdm
import os
import argparse
import shutil
from pides.utils.dataloader import get_data_loader
from pides.utils.train import set_logger, set_seed
from pides.utils.load_utils import load_data, load_model
import torch.nn as nn


def train(args):
    model = args.model

    # Define optimizer and learning rate scheduler
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_data_loader, valid_data_loader = get_data_loader(args, mode='train')  
    best_score = 1e9
    best_epoch = 0
 
    criterion = nn.MSELoss()
    for epoch in tqdm(range(args.max_epoch)):
        model.train()
        for batch in tqdm(train_data_loader):
            inputs = {}
            for k, v in batch.items():
                if k not in ['smiles_1', 'smiles_2', 'smiles_3', 'smiles_4',
                             'org_tpye_1', 'org_tpye_2', 'org_tpye_3', 'org_tpye_4',
                             'org_weight_1', 'org_weight_2', 'org_weight_3', 'org_weight_4']:
                    inputs[k] = v.to(args.device)

            label_true = inputs[args.dataset].unsqueeze(1)
            
            output, _ = model(inputs)

            loss_id = criterion(output, label_true)

            loss =  loss_id

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
        with torch.no_grad():
            valid_metric = evaluate(args, model, valid_data_loader)
        
        valid_score = valid_metric['MAE']
        args.logger.info(f"Epoch: {epoch}, Valid MAE: {valid_metric['MAE']:07.4f}, R2: {valid_metric['r2']:07.4f}, RMSE: {valid_metric['RMSE']:07.4f}")

        if valid_score < best_score:
            torch.save(model.state_dict(), os.path.join(args.save_dir, "best_model.pt"))
            best_score = valid_score
            best_epoch = epoch
            args.logger.info(f'current_best_score: {best_score:.4f}, best_epoch: {best_epoch}')

        elif epoch > best_epoch + args.max_bearable_epoch or epoch == args.max_epoch - 1:
                args.logger.info(f"training is Done!!")
                args.logger.info('valid')
                args.logger.info(f'current_best_score: {best_score:.4f}, best_epoch: {best_epoch}')
                torch.save(model.state_dict(), os.path.join(args.save_dir, "last_model.pt"))
                break
        else:
            args.logger.info(f'current_best_score: {best_score:.4f}, best_epoch: {best_epoch}')

def evaluate(args, model, dataloader):
    model.eval()
    y_pred = np.array([])
    y_true = np.array([])

    for batch in tqdm(dataloader):
        inputs = {}
        for k, v in batch.items():
            if k not in ['smiles_1', 'smiles_2', 'smiles_3', 'smiles_4',
                            'org_tpye_1', 'org_tpye_2', 'org_tpye_3', 'org_tpye_4',
                            'org_weight_1', 'org_weight_2', 'org_weight_3', 'org_weight_4']:
                inputs[k] = v.to(args.device)

        compound_class = inputs[args.dataset]
        output, _ = model(inputs)
        out_np = output[:, 0].detach().cpu().numpy()
        true_np = compound_class.detach().cpu().numpy()

        y_pred = np.concatenate((y_pred, out_np))
        y_true = np.concatenate((y_true, true_np))

    r2= metrics.r2_score(y_true, y_pred)
    mae = metrics.mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(metrics.mean_squared_error(y_true, y_pred))
 
    metric_eval = {
        'r2': round(r2, 4),
        'MAE': round(mae, 4),
        'RMSE': round(rmse, 4),
    }

    return metric_eval        


def build_argparse():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='label_2', type=str, help="label_1, label_2")
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--device', default='cuda:0', type=str)
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--arch_type', default='unimol', type=str)
    parser.add_argument('--pretrained_unimol_ckpt', default='pides/weights/unimol.pt', type=str)
    parser.add_argument('--dict_path', default='pides/weights/mol_dict.txt', type=str) 
    parser.add_argument('--save_dir', default='./ckpt', type=str) 
    parser.add_argument('--lr', default=0.0004, type=float)
    parser.add_argument('--max_epoch', default=80, type=int)
    parser.add_argument('--dropout', default=0.5, type=float)
    parser.add_argument('--batch_size', default=64, type=int)   
    parser.add_argument('--weight_decay', default=0.0, type=float)
    parser.add_argument("--max_bearable_epoch", type=int, default=50)

    args = parser.parse_args()
    
    args.save_dir = os.path.join(args.save_dir, args.dataset, args.arch_type, str(args.seed))
 
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)

    return args

def init_experiment():
    args = build_argparse()
    args.logger = set_logger(args)
    set_seed(args.seed)
    
    
    args = load_model(args)
    args = load_data(args)

    # Backup current python file
    current_file = os.path.abspath(__file__)
    destination = os.path.join(args.save_dir, os.path.basename(current_file))
    shutil.copy(current_file, destination)

    return args


if __name__ == '__main__':

    args = init_experiment()
    train(args)