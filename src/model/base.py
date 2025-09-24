from src.model.model import *


class Net(torch.nn.Module):
    def __init__(self, dataset, hidden_dim1 ,compress_dims, rel_type, dataset_s,
                 motif_mats, mw_initializer, att_act, motif_dropout,
                 att_dropout, hidden_dim2, kernel_initializer, bias_initializer, layer_dropout, output_dim):
        super(Net, self).__init__()
        self.layer_dropout = layer_dropout
        self.conv1 = MotifConv(dataset.num_features, hidden_dim1, compress_dims[0], rel_type, dataset_s, motif_mats,
                               mw_initializer, att_act, motif_dropout, att_dropout, aggr='sum')

        if len(compress_dims) > 1:
            self.conv2 = MotifConv(13 * compress_dims[0], hidden_dim2, compress_dims[1], rel_type, dataset_s,
                                   motif_mats,
                                   mw_initializer, att_act, motif_dropout, att_dropout, aggr='sum')
        else:
            self.register_parameter('conv2', None)

        self.dense = Linear(13 * compress_dims[-1], output_dim,
                            kernel_initializer=kernel_initializer,
                            bias_initializer=bias_initializer)


    def forward(self, g, h):
        h = F.dropout(h, p=self.layer_dropout[0], training=self.training)

        h = self.conv1(g, h)
        h = F.relu(h)

        h_p = F.dropout(h, p=self.layer_dropout[1], training=self.training)

        if self.conv2 is not None:
            h_p = self.conv2(g, h_p)
            h_p = F.relu(h_p)
            h_p = F.dropout(h_p, p=self.layer_dropout[1], training=self.training)
        # feat = h_p
        h = self.dense(h_p)

        return F.log_softmax(h, dim=1), h_p