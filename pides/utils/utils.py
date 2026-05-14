import numpy as np
from rdkit import Chem
import numpy as np
from rdkit import RDLogger
import warnings
import torch
from .arch_utils.unimol_utils import coords2unimol, pad_1d, pad_1d_feat, pad_2d

RDLogger.DisableLog('rdApp.*') 
warnings.filterwarnings(action='ignore')


TYPE_1 = ['AA', 'AAm', 'DMAA', 'PEGMA', 'HEMA']
TYPE_2 = ['PEGDA', 'Bis', 'DPE']
TYPE_3 = ['DEAP']
TYPE_4 = ['EMIMBF4', 'EMIMPF6', 'EMIMEtOSO3', 'EMIMBr', 'EMIMCl', 'EMIMNTf2', 
          'LiCl']

# Canonical aliases for known typo variants in raw dataset.
TYPE_ALIASES = {
    'EMIMOEtSO3': 'EMIMEtOSO3',
}



def get_element_symbols(atomic_numbers):
    periodic_table = Chem.GetPeriodicTable()
    element_symbols = [periodic_table.GetElementSymbol(int(num)) for num in atomic_numbers]
    return element_symbols


def type2emd(type_, types):
    type_ = TYPE_ALIASES.get(type_, type_)
    one_hot_dict = {t: [1 if i == idx else 0 for i in range(len(types))] for idx, t in enumerate(types)}
    return one_hot_dict[type_]


class MolTransformFn(object):
    def __init__(self, args):
        self.arch_type = args.arch_type
        self.dataset = args.dataset
        self.dictionary = args.dictionary
        self.dictionary.add_symbol("[MASK]", is_special=True)
        self.mean = args.mean
        self.std = args.std
      
    def prepare_task(self, data):
        atom_list_1 = get_element_symbols(data['mol_1']['atomic_num'])
        atom_list_2 = get_element_symbols(data['mol_2']['atomic_num'])
        atom_list_3 = get_element_symbols(data['mol_3']['atomic_num'])

        output_1 = coords2unimol(atom_list_1, data['mol_1']['pos'], self.dictionary)
        output_2 = coords2unimol(atom_list_2, data['mol_2']['pos'], self.dictionary)
        output_3 = coords2unimol(atom_list_3, data['mol_3']['pos'], self.dictionary)

        if data['mol_4']['rdmol'] is None:
            output_4 = {}
            output_4['src_tokens'] = np.zeros_like(output_1['src_tokens']) + 3
            output_4['src_edge_type'] = np.zeros_like(output_1['src_edge_type']) 
            output_4['src_distance'] = np.zeros_like(output_1['src_distance']) 
            output_4['src_coord'] = np.zeros_like(output_1['src_coord'])
            data['type_4'] = [0] * len(TYPE_4) 
            data['weight_4'] = 0.0
            data['has_4'] = 0 
        else:   
            mol_4 = Chem.RemoveHs(data['mol_4']['rdmol'])
            atom_list_4 = get_element_symbols(data['mol_4']['atomic_num'])
            output_4 = coords2unimol(atom_list_4, data['mol_4']['pos'], self.dictionary)       
            data['type_4'] = type2emd(data['type_4'], TYPE_4)
            data['weight_4'] = data['weight_4']
            data['has_4'] = 1                    # <<< 新增：存在     

        batch = {
            **{f"{k}_1": v for k, v in output_1.items()},
            **{f"{k}_2": v for k, v in output_2.items()},
            **{f"{k}_3": v for k, v in output_3.items()},
            **{f"{k}_4": v for k, v in output_4.items()},
        }
    

        batch['type_1'] = type2emd(data['type_1'], TYPE_1)
        batch['type_2'] = type2emd(data['type_2'], TYPE_2)
        batch['type_3'] = type2emd(data['type_3'], TYPE_3)
        batch['type_4'] = data['type_4']
        batch['has_4'] = data['has_4'] 


        batch['weight_1'] = data['weight_1']
        batch['weight_2'] = data['weight_2']
        batch['weight_3'] = data['weight_3']
        batch['weight_4'] = data['weight_4']

        gate4 = float(batch.get('has_4', 0.0)) * float(batch.get('weight_4', 0.0))
        if gate4 == 0.0:
            batch['type_4'] = [0] * len(TYPE_4)
            batch['has_4'] = 0
            batch['weight_4'] = 0.0

            if 'src_tokens_4' in batch:
                batch['src_tokens_4'] = np.zeros_like(batch['src_tokens_4']) + 3
            for k in ('src_edge_type_4', 'src_distance_4', 'src_coord_4'):
                if k in batch:
                    batch[k] = np.zeros_like(batch[k])
            
        batch['org_tpye_1'] = data['type_1']
        batch['org_tpye_2'] = data['type_2']
        batch['org_tpye_3'] = data['type_3']
        
        batch['org_weight_1'] = data['weight_1']
        batch['org_weight_2'] = data['weight_2']
        batch['org_weight_3'] = data['weight_3']

        batch['smiles_1'] = data['mol_1']['smi']
        batch['smiles_2'] = data['mol_2']['smi']
        batch['smiles_3'] = data['mol_3']['smi']

        if data['mol_4']['rdmol'] is not None:
            batch['smiles_4'] = data['mol_4']['smi']
            batch['org_tpye_4'] = data['type_4']
            batch['org_weight_4'] = data['weight_4']
        else:
            batch['smiles_4'] = ''
            batch['org_tpye_4'] = ''
            batch['org_weight_4'] = 0.0


        batch['label_1'] = (float(data['label_1']) - self.mean) / self.std
        batch['label_2'] = (float(data['label_2']) - self.mean) / self.std

        return batch
    
    def __call__(self, data):
        batch = self.prepare_task(data)
        del data
        return batch
    

class MolCollateFn(object):
    """tbd"""
    def __init__(self, args):
        self.arch_type = args.arch_type

    def __call__(self, data_list):
     
        """tbd"""
        batch = {}
        
        max_node_num = 40

        batch['src_tokens_1'] = pad_1d([torch.tensor(x['src_tokens_1']) for x in data_list], max_node_num)
        batch['src_edge_type_1'] = pad_2d([torch.tensor(x['src_edge_type_1']) for x in data_list], max_node_num)
        batch['src_distance_1'] = pad_2d([torch.tensor(x['src_distance_1']) for x in data_list], max_node_num)
        batch['src_coord_1'] = pad_1d_feat([torch.tensor(x['src_coord_1']) for x in data_list], max_node_num)

        batch['src_tokens_2'] = pad_1d([torch.tensor(x['src_tokens_2']) for x in data_list], max_node_num)
        batch['src_edge_type_2'] = pad_2d([torch.tensor(x['src_edge_type_2']) for x in data_list], max_node_num)
        batch['src_distance_2'] = pad_2d([torch.tensor(x['src_distance_2']) for x in data_list], max_node_num)
        batch['src_coord_2'] = pad_1d_feat([torch.tensor(x['src_coord_2']) for x in data_list], max_node_num)
        
        batch['src_tokens_3'] = pad_1d([torch.tensor(x['src_tokens_3']) for x in data_list], max_node_num)
        batch['src_edge_type_3'] = pad_2d([torch.tensor(x['src_edge_type_3']) for x in data_list], max_node_num)
        batch['src_distance_3'] = pad_2d([torch.tensor(x['src_distance_3']) for x in data_list], max_node_num)
        batch['src_coord_3'] = pad_1d_feat([torch.tensor(x['src_coord_3']) for x in data_list], max_node_num)

        batch['src_tokens_4'] = pad_1d([torch.tensor(x['src_tokens_4']) for x in data_list], max_node_num)
        batch['src_edge_type_4'] = pad_2d([torch.tensor(x['src_edge_type_4']) for x in data_list], max_node_num)
        batch['src_distance_4'] = pad_2d([torch.tensor(x['src_distance_4']) for x in data_list], max_node_num)
        batch['src_coord_4'] = pad_1d_feat([torch.tensor(x['src_coord_4']) for x in data_list], max_node_num)


        batch['type_1'] = torch.tensor([d['type_1'] for d in data_list])
        batch['type_2'] = torch.tensor([d['type_2'] for d in data_list])
        batch['type_3'] = torch.tensor([d['type_3'] for d in data_list])
        batch['type_4'] = torch.tensor([d['type_4'] for d in data_list])

        batch['weight_1'] = torch.tensor([d['weight_1'] for d in data_list], dtype=torch.float32)
        batch['weight_2'] = torch.tensor([d['weight_2'] for d in data_list], dtype=torch.float32)
        batch['weight_3'] = torch.tensor([d['weight_3'] for d in data_list], dtype=torch.float32)
        batch['weight_4'] = torch.tensor([d['weight_4'] for d in data_list], dtype=torch.float32)

        batch['has_4'] = torch.tensor([d['has_4'] for d in data_list], dtype=torch.float32)

        batch['label_1'] = torch.tensor([d['label_1'] for d in data_list], dtype=torch.float32)
        batch['label_2'] = torch.tensor([d['label_2'] for d in data_list], dtype=torch.float32)


        batch['smiles_1'] = [d['smiles_1'] for d in data_list]
        batch['smiles_2'] = [d['smiles_2'] for d in data_list]
        batch['smiles_3'] = [d['smiles_3'] for d in data_list]
        batch['smiles_4'] = [d['smiles_4'] for d in data_list]
        batch['org_tpye_1'] = [d['org_tpye_1'] for d in data_list]
        batch['org_tpye_2'] = [d['org_tpye_2'] for d in data_list]
        batch['org_tpye_3'] = [d['org_tpye_3'] for d in data_list]
        batch['org_tpye_4'] = [d['org_tpye_4'] for d in data_list]
        batch['org_weight_1'] = [d['org_weight_1'] for d in data_list]
        batch['org_weight_2'] = [d['org_weight_2'] for d in data_list]
        batch['org_weight_3'] = [d['org_weight_3'] for d in data_list]
        batch['org_weight_4'] = [d['org_weight_4'] for d in data_list]
        return batch