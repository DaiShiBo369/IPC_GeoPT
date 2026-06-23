import torch

from data_provider.data_factory import get_data
from models.model_factory import get_model


def count_parameters(model):
    total_params = 0
    for parameter in model.parameters():
        if parameter.requires_grad:
            total_params += parameter.numel()
    print(f"Total Trainable Params: {total_params}")
    return total_params


class Exp_Basic(object):
    def __init__(self, args):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dataset, self.train_loader, self.test_loader, args.shapelist = get_data(args)
        _, _, self.test_loader_full, _ = get_data(args, full_mesh=True)
        self.model = get_model(args).to(self.device)
        self.args = args
        print(self.args)
        print(self.model)
        print(f"Using device: {self.device}")
        count_parameters(self.model)

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
