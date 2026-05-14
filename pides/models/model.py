import torch
import torch.nn as nn
import torch.nn.functional as F

class PredModel(nn.Module):
    def __init__(self, args, encoder):
        super(PredModel, self).__init__()
        self.args = args
        self.encoder = encoder

        encoder_output_dim = 2080
      
        self.demb = nn.Linear(512, 512)

        self.decoder = nn.Sequential(
            nn.Linear(encoder_output_dim, 512),
            nn.ReLU(True),
            
            nn.BatchNorm1d(512),
            nn.Linear(512, 64),
            nn.ReLU(True),
            
            nn.BatchNorm1d(64),
            nn.Linear(64, 32),
            nn.ReLU(True),
            
            #output layer
            nn.Linear(32, 1)
        )

        self.weight_emb = nn.Linear(1, 8)


    def forward(self, batch):
        repr_1 = self.encoder(batch['src_tokens_1'], 
                            batch['src_coord_1'], 
                            batch['src_edge_type_1'], 
                            batch['src_distance_1'])

        repr_2 = self.encoder(batch['src_tokens_2'], 
                            batch['src_coord_2'], 
                            batch['src_edge_type_2'], 
                            batch['src_distance_2'])

        repr_3 = self.encoder(batch['src_tokens_3'], 
                            batch['src_coord_3'], 
                            batch['src_edge_type_3'], 
                            batch['src_distance_3'])

        repr_4 = self.encoder(batch['src_tokens_4'], 
                            batch['src_coord_4'], 
                            batch['src_edge_type_4'], 
                            batch['src_distance_4'])

        # d_1
        weight_feat_1 = self.weight_emb(batch['weight_1'].float().unsqueeze(1))
        feat_1 = torch.cat([repr_1, weight_feat_1], dim=1)

        # d_2
        weight_feat_2 = self.weight_emb(batch['weight_2'].float().unsqueeze(1))
        feat_2 = torch.cat([repr_2, weight_feat_2], dim=1)

        # d_3
        weight_feat_3 = self.weight_emb(batch['weight_3'].float().unsqueeze(1))
        feat_3 = torch.cat([repr_3, weight_feat_3], dim=1)

        # d_4
        weight_feat_4 = self.weight_emb(batch['weight_4'].float().unsqueeze(1))
        
        feat_4 = torch.cat([repr_4, weight_feat_4], dim=1)  # [B, D]
        # concatenate features
        combined_feats = torch.cat([feat_1, feat_2, feat_3, feat_4], dim=1)
        score = self.decoder(combined_feats)

        return score, repr
