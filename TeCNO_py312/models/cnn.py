import torchvision.models as models
import torch.nn as nn
import torch
from torchsummary import summary
# feel free to add to the list: https://pytorch.org/docs/stable/torchvision/models.html
from datetime import datetime
import torchvision.models as models
from torchvision.models import ResNet50_Weights


### TWO HEAD MODELS ###


class TwoHeadResNet50Model(nn.Module):
    def __init__(self, hparams):
        super(TwoHeadResNet50Model, self).__init__()
        # deprecated: pretrained argument
        # self.model = models.resnet50(pretrained=hparams.pretrained)  # veraltet
        # use weights enum instead
        self.model = models.resnet50(weights=ResNet50_Weights.DEFAULT if hparams.pretrained else None)
        # replace final layer with number of labels
        self.model.fc = Identity()
        # self.dropout = nn.Dropout(p=0.7)
        self.fc_phase = nn.Linear(2048, hparams.out_features)
        self.fc_tool = nn.Linear(2048, hparams.out_features)

    def forward(self, x):
        now = datetime.now()
        out_stem = self.model(x)
        # out_stem = self.dropout(out_stem)
        phase = self.fc_phase(out_stem)
        tool = self.fc_tool(out_stem)
        return out_stem, phase, tool

    @staticmethod
    def add_model_specific_args(parser):  # pragma: no cover
        resnet50model_specific_args = parser.add_argument_group(
            title='resnet50model specific args options')
        resnet50model_specific_args.add_argument("--pretrained",
                                                 action="store_true",
                                                 help="pretrained on imagenet")
        resnet50model_specific_args.add_argument(
            "--model_specific_batch_size_max", type=int, default=200)          # org: 80
        return parser


#### Identity Layer ####
class Identity(nn.Module):
    def __init__(self):
        super(Identity, self).__init__()

    def forward(self, x):
        return x
