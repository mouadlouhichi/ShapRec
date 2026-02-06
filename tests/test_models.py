import torch

from models.neural.gmf import GMF
from models.neural.mlp import MLP
from models.neural.neumf import NeuMF
from models.base_model import ModelOutput


def _random_input(num=8):
    users = torch.randint(0, 5, (num,))
    items = torch.randint(0, 7, (num,))
    labels = torch.rand(num)
    return users, items, labels


def test_gmf_forward_shapes():
    model = GMF(num_users=5, num_items=7, embedding_dim=8)
    u, i, y = _random_input()
    output = model(u, i, y)
    assert isinstance(output, ModelOutput)
    assert output.predictions.shape[0] == u.shape[0]
    assert output.loss is not None


def test_neumf_recommend():
    model = NeuMF(num_users=5, num_items=10, embedding_dim=4, hidden_dims=[8, 4])
    recs = model.recommend(user_id=0, top_k=3)
    assert len(recs) == 3
    assert isinstance(recs[0], tuple)


def test_mlp_embeddings():
    model = MLP(num_users=4, num_items=6, embedding_dim=6, hidden_dims=[8, 4])
    u_vec = model.get_user_embedding(torch.tensor([0, 1]))
    i_vec = model.get_item_embedding(torch.tensor([0, 2]))
    assert u_vec.shape[1] == model.embedding_dim
    assert i_vec.shape[1] == model.embedding_dim
