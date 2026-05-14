import torch
import numpy as np
import os
import argparse
from pides.utils.load_utils import load_data, load_model
from pides.utils.dataloader import get_data_loader
from pides.utils.train import set_seed
import pandas as pd
from sklearn import metrics


def evaluate(args, dataloader):
    with torch.no_grad():
        args.model.eval()
        y_pred = []
        y_true = []

        extra_keys = [
            'smiles_1','smiles_2','smiles_3','smiles_4',
            'org_tpye_1','org_tpye_2','org_tpye_3','org_tpye_4',
            'org_weight_1','org_weight_2','org_weight_3','org_weight_4'
        ]
        collected = {k: [] for k in extra_keys}
        
        Xs = []

        for batch in dataloader:
            inputs = {}
            for k, v in batch.items():
                if k not in extra_keys:
                    inputs[k] = v.to(args.device) if hasattr(v, "to") else v
          
            compound_class = batch[args.dataset]
            output, _ = args.model(inputs)

            output_org = output * args.std + args.mean
            compound_class = compound_class * args.std + args.mean

            y_pred.extend(output_org[:, 0].detach().cpu().numpy().tolist())
            y_true.extend(compound_class.detach().cpu().numpy().tolist())

            for k in extra_keys:
                if k not in batch:
                    continue
                v = batch[k]
                if hasattr(v, "detach"):  # torch.Tensor
                    vals = v.detach().cpu().numpy()
                    if np.ndim(vals) == 0:
                        vals = [vals.item()]
                    else:
                        vals = vals.tolist()
                elif isinstance(v, np.ndarray):
                    vals = v.tolist()
                elif isinstance(v, (list, tuple)):
                    vals = list(v)
                else:
                    some_tensor = None
                    for vv in inputs.values():
                        if hasattr(vv, "size"):
                            some_tensor = vv
                            break
                    bs = int(some_tensor.size(0)) if some_tensor is not None else 1
                    vals = [v] * bs
                collected[k].extend(vals)

        r2 = metrics.r2_score(y_true, y_pred)
        mae = metrics.mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(metrics.mean_squared_error(y_true, y_pred))

    data = {'label': y_true, 'pred': y_pred}

    for k, vals in collected.items():
        if len(vals) == 0:
            continue
        new_k = k[4:] if k.startswith('org_') else k 
        data[new_k] = vals

    test_df = pd.DataFrame(data)

    save_pred_path = os.path.join(args.save_dir, 'test.csv')
    os.makedirs(args.save_dir, exist_ok=True)
    test_df.to_csv(save_pred_path, index=False)

    return r2, mae, rmse


def build_argparse():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arch_type', default='unimol', type=str)
    parser.add_argument('--dataset', default='label_2', type=str, help="label_1, label_2")
    parser.add_argument('--dict_path', default='./pides/weights/mol_dict.txt', type=str) 
    parser.add_argument('--load_ckpt_dir', default='./ckpt/', type=str)
    parser.add_argument('--device', default='cuda:0', type=str)
    parser.add_argument('--batch_size', default=16, type=int)
    parser.add_argument('--num_workers', default=7, type=int)
    
    parser.add_argument('--seed', default=0, type=int)


    args = parser.parse_args()

    args.load_ckpt_path = os.path.join(args.load_ckpt_dir, args.dataset, args.arch_type, str(args.seed), 'best_model.pt')
    args.save_dir = os.path.dirname(args.load_ckpt_path)
    print(args.save_dir)
    if not args.save_dir.endswith('/'):
        args.save_dir += '/'

    args = load_data(args)

    args.pretrained_unimol_ckpt = None
    args.dropout = 0.0
    args = load_model(args)

    return args


if __name__ == '__main__':
    args = build_argparse()
    df_list = []

    set_seed(1)
    
    state_dict = torch.load(args.load_ckpt_path, map_location=args.device)

    args.model.load_state_dict(state_dict)

    dataloader = get_data_loader(args, 'test') 
    results = evaluate(args, dataloader)

    r2, mae, rmse = results
    
    result_str = f"Test R2: {r2:07.4f}, MAE: {mae:07.4f}, RMSE: {rmse:07.4f}"
    print(result_str)
    
   