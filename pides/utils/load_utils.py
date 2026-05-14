import torch
import torch
from pides.models.model import PredModel
from pides.utils.arch_utils.unimol_utils import Dictionary
from pides.models.unimol.unimol import UniMolModel


def load_model(args):
    args.dictionary = Dictionary.load(args.dict_path) 

    encoder = UniMolModel(args.dictionary, args.dropout).to(args.device)
    if args.pretrained_unimol_ckpt is not None:
        state_dict = torch.load(args.pretrained_unimol_ckpt, map_location=args.device)
        encoder.load_state_dict(state_dict['model'], strict=False)
    args.model = PredModel(args, encoder).to(args.device)

    return args


def load_data(args):
    dataset_info = {
        'label_1': {'mean': 219.774274, 'std': 194.122259, 'path': './dataset/processed_split/'},
        'label_2': {'mean': 3.421147, 'std': 4.286181, 'path': './dataset/processed_split/'},  
    }
  
    if args.dataset in dataset_info:
        info = dataset_info[args.dataset]
        args.mean = info.get('mean', None)
        args.std = info.get('std', None)
        args.data_dir_path = info['path']
    return args